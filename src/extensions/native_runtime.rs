//! Active deterministic native descriptor extension runtime.

use super::{
    Error, ExtensionInteraction, ExtensionRepairEvent, ExtensionToolDef, ExtensionToolRegistration,
    JsExtensionLoadSpec, JsExtensionRuntimeHandle, JsExtensionSnapshot,
    NativeRustExtensionLoadSpec, Result, extract_slash_command_name, parse_extension_tool_defs,
};
use crate::extensions_js::ModuleResolutionSnapshot;
use crate::tools::ToolUpdate;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use uuid::Uuid;

#[cfg(test)]
mod shutdown_tests;
mod streams;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct NativeRustExtensionDescriptor {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    api_version: String,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    slash_commands: Vec<Value>,
    #[serde(default)]
    shortcuts: Vec<Value>,
    #[serde(default)]
    message_renderers: Vec<String>,
    #[serde(default)]
    providers: Vec<Value>,
    #[serde(default)]
    mcp_servers: Vec<Value>,
    #[serde(default)]
    flags: Vec<Value>,
    #[serde(default)]
    event_hooks: Vec<String>,
    #[serde(default)]
    active_tools: Option<Vec<String>>,
    #[serde(default)]
    event_responses: HashMap<String, Value>,
    #[serde(default)]
    tool_outputs: HashMap<String, Value>,
    #[serde(default)]
    command_outputs: HashMap<String, Value>,
    #[serde(default)]
    shortcut_outputs: HashMap<String, Value>,
    #[serde(default)]
    provider_streams: HashMap<String, Vec<Value>>,
}

#[derive(Debug, Clone)]
struct NativeRustLoadedExtension {
    snapshot: JsExtensionSnapshot,
    event_responses: HashMap<String, Value>,
    tool_outputs: HashMap<String, Value>,
    command_outputs: HashMap<String, Value>,
    shortcut_outputs: HashMap<String, Value>,
    provider_streams: HashMap<String, Arc<[Value]>>,
}

#[derive(Debug, Default)]
struct NativeRustRuntimeState {
    extensions: Vec<NativeRustLoadedExtension>,
    tool_generation: Uuid,
    /// Name -> (executable owner, validated schema). Both are published by the
    /// same rebuild, so dispatch never reparses a different owner's raw row.
    tool_extension_index: HashMap<String, (usize, usize)>,
    command_extension_index: HashMap<String, usize>,
    shortcut_extension_index: HashMap<String, usize>,
    provider_stream_extension_index: HashMap<String, usize>,
    event_hook_extension_indexes: HashMap<String, Vec<usize>>,
    registered_tools: Vec<ExtensionToolDef>,
    streams: streams::StreamRegistry,
    flags: HashMap<(String, String), Value>,
    repair_events: Vec<ExtensionRepairEvent>,
}

impl NativeRustRuntimeState {
    fn load_extensions(
        &mut self,
        loaded: Vec<NativeRustLoadedExtension>,
    ) -> Vec<JsExtensionSnapshot> {
        let snapshots = loaded
            .iter()
            .map(|extension| extension.snapshot.clone())
            .collect::<Vec<_>>();
        self.extensions = loaded;
        self.tool_generation = Uuid::new_v4();
        self.reset_transient_state();
        self.rebuild_indexes();
        snapshots
    }

    fn rebuild_indexes(&mut self) {
        self.tool_extension_index.clear();
        self.command_extension_index.clear();
        self.shortcut_extension_index.clear();
        self.provider_stream_extension_index.clear();
        self.event_hook_extension_indexes.clear();
        self.registered_tools.clear();

        for (extension_index, extension) in self.extensions.iter().enumerate() {
            // Advertise and route the same validated row. A malformed earlier
            // descriptor must not claim a later owner's usable schema, and
            // duplicate valid names retain their first executable owner.
            for definition in parse_extension_tool_defs(&extension.snapshot.tools) {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    self.tool_extension_index.entry(definition.name.clone())
                {
                    entry.insert((extension_index, self.registered_tools.len()));
                    self.registered_tools.push(definition);
                }
            }

            for command in &extension.snapshot.slash_commands {
                if let Some(name) = extract_slash_command_name(command) {
                    self.command_extension_index
                        .entry(name)
                        .or_insert(extension_index);
                }
            }

            for shortcut in &extension.snapshot.shortcuts {
                if let Some(key_id) = shortcut.get("key_id").and_then(Value::as_str) {
                    self.shortcut_extension_index
                        .entry(key_id.to_string())
                        .or_insert(extension_index);
                }
            }

            for provider_id in extension.provider_streams.keys() {
                self.provider_stream_extension_index
                    .entry(provider_id.clone())
                    .or_insert(extension_index);
            }

            for hook in &extension.snapshot.event_hooks {
                self.event_hook_extension_indexes
                    .entry(hook.clone())
                    .or_default()
                    .push(extension_index);
            }
        }
    }

    fn find_tool_extension(&self, tool_name: &str) -> Option<&NativeRustLoadedExtension> {
        let (extension_index, _) = *self.tool_extension_index.get(tool_name)?;
        self.extensions.get(extension_index)
    }

    fn find_tool_definition(&self, tool_name: &str) -> Option<&ExtensionToolDef> {
        let (_, definition_index) = *self.tool_extension_index.get(tool_name)?;
        self.registered_tools.get(definition_index)
    }

    fn find_command_extension(&self, command_name: &str) -> Option<&NativeRustLoadedExtension> {
        let extension_index = *self.command_extension_index.get(command_name)?;
        self.extensions.get(extension_index)
    }

    fn find_shortcut_extension(&self, key_id: &str) -> Option<&NativeRustLoadedExtension> {
        let extension_index = *self.shortcut_extension_index.get(key_id)?;
        self.extensions.get(extension_index)
    }

    fn provider_stream_chunks(&self, provider_id: &str) -> Option<Arc<[Value]>> {
        let extension_index = *self.provider_stream_extension_index.get(provider_id)?;
        self.extensions
            .get(extension_index)?
            .provider_streams
            .get(provider_id)
            .cloned()
    }

    fn dispatch_event(
        &self,
        event_name: &str,
        event_payload: &Value,
        ctx_payload: &Value,
    ) -> Value {
        let mut response = Value::Null;
        let Some(extension_indexes) = self.event_hook_extension_indexes.get(event_name) else {
            return response;
        };

        for extension_index in extension_indexes {
            let Some(extension) = self.extensions.get(*extension_index) else {
                continue;
            };

            if event_name == "user_bash" {
                // Only an explicit response takes ownership of shell execution.
                // A later descriptor must not erase a completed result or a
                // malformed execution claim and permit local shell fallback.
                if let Some(explicit) = extension.event_responses.get(event_name)
                    && !explicit.is_null()
                {
                    return explicit.clone();
                }
                continue;
            }

            if let Some(explicit) = extension.event_responses.get(event_name) {
                if super::session_event_response_cancels(event_name, explicit) {
                    return explicit.clone();
                }
                response = explicit.clone();
                continue;
            }

            response = json!({
                "type": event_name,
                "nativeRuntime": true,
                "extensionId": extension.snapshot.id,
                "event": event_payload,
                "ctx": ctx_payload,
            });
        }
        response
    }

    fn reset_transient_state(&mut self) {
        self.streams.clear();
        self.flags.clear();
        self.repair_events.clear();
    }
}

#[derive(Clone)]
pub struct NativeRustExtensionRuntimeHandle {
    state: Arc<RwLock<NativeRustRuntimeState>>,
    closed: Arc<AtomicBool>,
}

// The native runtime handle mirrors the async JS runtime handle so
// `ExtensionRuntimeHandle` can switch implementations without wrapper
// shims. Several methods complete synchronously in this in-process lane.
#[allow(clippy::unused_async)]
impl NativeRustExtensionRuntimeHandle {
    pub async fn start() -> Result<Self> {
        tracing::info!(
            event = "native_extension_runtime.mode",
            mode = "single-fast-path",
            "Native-rust extension runtime started"
        );
        Ok(Self {
            state: Arc::new(RwLock::new(NativeRustRuntimeState::default())),
            closed: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Permanently close admission through every clone and try to retire state.
    /// Native descriptors have no worker to join. Never park the executor on a
    /// contended synchronous lock: return false, remaining closed, so the owner
    /// can retry. Even a zero budget attempts an immediate drain. Destruction
    /// is synchronous; this is not a hard real-time deallocation guarantee.
    pub async fn shutdown(&self, _budget: Duration) -> bool {
        self.closed.store(true, Ordering::Release);
        let mut state = match self.state.try_write() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        let retired = std::mem::take(&mut *state);
        drop(state);
        drop(retired);
        true
    }

    fn ensure_running(&self) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(Error::extension(
                "PI_NATIVE_RUNTIME_CLOSED: native extension runtime is shut down; start a new runtime",
            ));
        }
        Ok(())
    }

    fn read_running(&self) -> Result<std::sync::RwLockReadGuard<'_, NativeRustRuntimeState>> {
        self.ensure_running()?;
        let state = self
            .state
            .read()
            .map_err(|_| Error::extension("native-rust runtime state lock poisoned"))?;
        // Admission may have closed while this caller waited for the lock.
        self.ensure_running()?;
        Ok(state)
    }

    fn write_running(&self) -> Result<std::sync::RwLockWriteGuard<'_, NativeRustRuntimeState>> {
        self.ensure_running()?;
        let state = self
            .state
            .write()
            .map_err(|_| Error::extension("native-rust runtime state lock poisoned"))?;
        self.ensure_running()?;
        Ok(state)
    }

    async fn load_extensions_snapshots(
        &self,
        specs: Vec<NativeRustExtensionLoadSpec>,
    ) -> Result<Vec<JsExtensionSnapshot>> {
        // Check both before filesystem work and at installation. A descriptor
        // read already in flight may finish, but cannot reopen a closed runtime.
        self.ensure_running()?;
        let loaded = load_native_extensions_from_specs(&specs)?;
        let mut state = self.write_running()?;
        Ok(state.load_extensions(loaded))
    }

    pub async fn get_registered_tools(&self) -> Result<Vec<ExtensionToolDef>> {
        let state = self.read_running()?;
        Ok(state.registered_tools.clone())
    }

    pub(crate) async fn get_tool_registrations(&self) -> Result<Vec<ExtensionToolRegistration>> {
        let state = self.read_running()?;
        state
            .registered_tools
            .iter()
            .map(|definition| {
                let extension = state.find_tool_extension(&definition.name).ok_or_else(|| {
                    Error::extension("native-rust tool registration has no executable owner")
                })?;
                Ok(ExtensionToolRegistration {
                    definition: definition.clone(),
                    owner: extension.snapshot.id.clone(),
                    generation: state.tool_generation,
                    revision: 0,
                })
            })
            .collect()
    }

    pub async fn pump_once(&self) -> Result<bool> {
        self.ensure_running()?;
        Ok(false)
    }

    pub async fn dispatch_event(
        &self,
        event_name: String,
        event_payload: Value,
        ctx_payload: Arc<Value>,
        _timeout_ms: u64,
    ) -> Result<Value> {
        let state = self.read_running()?;
        Ok(state.dispatch_event(&event_name, &event_payload, ctx_payload.as_ref()))
    }

    pub async fn dispatch_event_batch(
        &self,
        events: Vec<(String, Value)>,
        ctx_payload: Arc<Value>,
        _timeout_ms: u64,
    ) -> Result<Vec<Result<Value>>> {
        let out = {
            let state = self.read_running()?;
            let mut out = Vec::with_capacity(events.len());
            for (event_name, payload) in events {
                out.push(Ok(state.dispatch_event(
                    &event_name,
                    &payload,
                    ctx_payload.as_ref(),
                )));
            }
            out
        };
        Ok(out)
    }

    #[allow(clippy::option_if_let_else)]
    pub async fn execute_tool(
        &self,
        tool_name: String,
        tool_call_id: String,
        input: Value,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_tool_ref(&tool_name, &tool_call_id, input, timeout_ms)
            .await
    }

    #[allow(clippy::option_if_let_else)]
    pub async fn execute_tool_ref(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        input: Value,
        _timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_registered_tool_ref(tool_name, tool_call_id, input, None)
            .await
    }

    #[allow(clippy::option_if_let_else)]
    async fn execute_registered_tool_ref(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        input: Value,
        registration: Option<&ExtensionToolRegistration>,
    ) -> Result<Value> {
        enum Lookup {
            Output(Value),
            RegisteredWithoutOutput,
            Missing,
        }

        let lookup = {
            let state = self.read_running()?;
            if let Some(registration) = registration {
                let extension = state.find_tool_extension(tool_name);
                if registration.generation != state.tool_generation
                    || registration.revision != 0
                    || extension.is_none_or(|extension| extension.snapshot.id != registration.owner)
                    || state.find_tool_definition(tool_name) != Some(&registration.definition)
                {
                    return Err(registration.stale_error());
                }
            }
            if let Some(extension) = state.find_tool_extension(tool_name) {
                extension
                    .tool_outputs
                    .get(tool_name)
                    .cloned()
                    .map_or(Lookup::RegisteredWithoutOutput, Lookup::Output)
            } else {
                Lookup::Missing
            }
        };

        match lookup {
            Lookup::Output(value) => Ok(value),
            Lookup::RegisteredWithoutOutput => Ok(json!({
                "content": [
                    {
                        "type": "text",
                        "text": format!("native-rust tool `{tool_name}` executed")
                    }
                ],
                "details": {
                    "runtime": "native-rust",
                    "toolName": tool_name,
                    "toolCallId": tool_call_id,
                    "input": input
                }
            })),
            Lookup::Missing => Err(Error::extension(format!(
                "native-rust tool `{tool_name}` is not registered"
            ))),
        }
    }

    pub async fn execute_command(
        &self,
        command_name: String,
        args: String,
        _timeout_ms: u64,
    ) -> Result<Value> {
        enum Lookup {
            Output(Value),
            RegisteredWithoutOutput,
            Missing,
        }

        let lookup = {
            let state = self.read_running()?;
            state
                .find_command_extension(&command_name)
                .map_or(Lookup::Missing, |extension| {
                    extension
                        .command_outputs
                        .get(&command_name)
                        .cloned()
                        .map_or(Lookup::RegisteredWithoutOutput, Lookup::Output)
                })
        };

        match lookup {
            Lookup::Output(value) => Ok(value),
            Lookup::RegisteredWithoutOutput => Ok(json!({
                "runtime": "native-rust",
                "command": command_name,
                "args": args,
            })),
            Lookup::Missing => Err(Error::extension(format!(
                "native-rust command `{command_name}` is not registered"
            ))),
        }
    }

    pub async fn execute_shortcut(&self, key_id: String, _timeout_ms: u64) -> Result<Value> {
        enum Lookup {
            Output(Value),
            RegisteredWithoutOutput,
            Missing,
        }

        let lookup = {
            let state = self.read_running()?;
            state
                .find_shortcut_extension(&key_id)
                .map_or(Lookup::Missing, |extension| {
                    extension
                        .shortcut_outputs
                        .get(&key_id)
                        .cloned()
                        .map_or(Lookup::RegisteredWithoutOutput, Lookup::Output)
                })
        };

        match lookup {
            Lookup::Output(value) => Ok(value),
            Lookup::RegisteredWithoutOutput => Ok(json!({
                "runtime": "native-rust",
                "shortcut": key_id,
            })),
            Lookup::Missing => Err(Error::extension(format!(
                "native-rust shortcut `{key_id}` is not registered"
            ))),
        }
    }

    pub async fn set_flag_value(
        &self,
        extension_id: String,
        flag_name: String,
        value: Value,
    ) -> Result<()> {
        self.write_running()?
            .flags
            .insert((extension_id, flag_name), value);
        Ok(())
    }

    pub async fn drain_repair_events(&self) -> Vec<ExtensionRepairEvent> {
        let Ok(mut state) = self.state.write() else {
            return Vec::new();
        };
        let mut drained = Vec::new();
        std::mem::swap(&mut drained, &mut state.repair_events);
        drained
    }

    /// Native descriptors do not resolve JavaScript modules.
    pub async fn module_resolution_snapshot(&self) -> Result<ModuleResolutionSnapshot> {
        self.ensure_running()?;
        Ok(ModuleResolutionSnapshot::default())
    }

    pub async fn reset_transient_state(&self) -> Result<()> {
        self.write_running()?.reset_transient_state();
        Ok(())
    }

    pub async fn provider_stream_simple_start(
        &self,
        provider_id: String,
        _model: Value,
        _context: Value,
        _options: Value,
        _timeout_ms: u64,
    ) -> Result<String> {
        let (stream_id, chunk_count) = {
            let mut state = self.write_running()?;
            let stream_chunks = state.provider_stream_chunks(&provider_id).ok_or_else(|| {
                Error::extension(format!(
                    "native-rust provider `{provider_id}` has no streamSimple handler"
                ))
            })?;
            let chunk_count = stream_chunks.len();
            let stream_id = state.streams.start(stream_chunks)?;
            drop(state);
            (stream_id, chunk_count)
        };
        tracing::debug!(
            event = "native_extension_runtime.provider_stream.start",
            provider_id = %provider_id,
            stream_id = %stream_id,
            chunk_count,
            "Started native-rust streamSimple stream"
        );
        Ok(stream_id)
    }

    pub async fn provider_stream_simple_next(
        &self,
        stream_id: String,
        _timeout_ms: u64,
    ) -> Result<Option<Value>> {
        // Unknown/retired handles are errors, never ordinary EOF. The provider
        // adapter may complete a raw-text response at EOF, so conflating reset
        // or cancellation with exhaustion would publish truncated text.
        self.write_running()?.streams.next(&stream_id)
    }

    pub async fn provider_stream_simple_cancel(
        &self,
        stream_id: String,
        _timeout_ms: u64,
    ) -> Result<()> {
        self.state
            .write()
            .map_err(|_| Error::extension("native-rust runtime state lock poisoned"))?
            .streams
            .cancel(&stream_id);
        Ok(())
    }

    #[allow(clippy::needless_pass_by_value)]
    pub fn provider_stream_simple_cancel_best_effort(&self, stream_id: String) {
        if let Ok(mut state) = self.state.write() {
            state.streams.cancel(&stream_id);
        }
    }
}

fn load_native_extensions_from_specs(
    specs: &[NativeRustExtensionLoadSpec],
) -> Result<Vec<NativeRustLoadedExtension>> {
    let mut loaded = Vec::with_capacity(specs.len());
    for spec in specs {
        loaded.push(load_native_extension_from_spec(spec)?);
    }
    Ok(loaded)
}

fn load_native_extension_from_spec(
    spec: &NativeRustExtensionLoadSpec,
) -> Result<NativeRustLoadedExtension> {
    let descriptor_bytes = fs::read(&spec.entry_path).map_err(|err| {
        Error::extension(format!(
            "Failed to read native-rust extension descriptor {}: {err}",
            spec.entry_path.display()
        ))
    })?;
    let descriptor: NativeRustExtensionDescriptor = serde_json::from_slice(&descriptor_bytes)
        .map_err(|err| {
            Error::extension(format!(
                "Failed to parse native-rust extension descriptor {}: {err}",
                spec.entry_path.display()
            ))
        })?;

    let extension_id = if descriptor.id.trim().is_empty() {
        spec.extension_id.clone()
    } else {
        descriptor.id.clone()
    };
    let name = if descriptor.name.trim().is_empty() {
        spec.name.clone()
    } else {
        descriptor.name.clone()
    };
    let version = if descriptor.version.trim().is_empty() {
        spec.version.clone()
    } else {
        descriptor.version.clone()
    };
    let api_version = if descriptor.api_version.trim().is_empty() {
        spec.api_version.clone()
    } else {
        descriptor.api_version.clone()
    };
    let provider_streams = descriptor
        .provider_streams
        .into_iter()
        .map(|(provider_id, chunks)| (provider_id, Arc::<[Value]>::from(chunks)))
        .collect::<HashMap<_, _>>();

    Ok(NativeRustLoadedExtension {
        snapshot: JsExtensionSnapshot {
            id: extension_id,
            name,
            version,
            api_version,
            tools: descriptor.tools,
            tool_revisions: HashMap::new(),
            slash_commands: descriptor.slash_commands,
            shortcuts: descriptor.shortcuts,
            message_renderers: descriptor.message_renderers,
            providers: descriptor.providers,
            mcp_servers: descriptor.mcp_servers,
            flags: descriptor.flags,
            event_hooks: descriptor.event_hooks,
            active_tools: descriptor.active_tools,
        },
        event_responses: descriptor.event_responses,
        tool_outputs: descriptor.tool_outputs,
        command_outputs: descriptor.command_outputs,
        shortcut_outputs: descriptor.shortcut_outputs,
        provider_streams,
    })
}

#[derive(Clone)]
pub enum ExtensionRuntimeHandle {
    Js(JsExtensionRuntimeHandle),
    NativeRust(NativeRustExtensionRuntimeHandle),
}

impl From<JsExtensionRuntimeHandle> for ExtensionRuntimeHandle {
    fn from(value: JsExtensionRuntimeHandle) -> Self {
        Self::Js(value)
    }
}

impl From<NativeRustExtensionRuntimeHandle> for ExtensionRuntimeHandle {
    fn from(value: NativeRustExtensionRuntimeHandle) -> Self {
        Self::NativeRust(value)
    }
}

impl ExtensionRuntimeHandle {
    pub const fn runtime_name(&self) -> &'static str {
        match self {
            Self::Js(_) => "quickjs",
            Self::NativeRust(_) => "native-rust",
        }
    }

    pub(super) const fn compat_scan_mode(&self) -> bool {
        match self {
            Self::Js(runtime) => runtime.compat_scan_mode(),
            Self::NativeRust(_) => false,
        }
    }

    pub(super) fn request_shutdown(&self) {
        match self {
            Self::Js(runtime) => runtime.request_shutdown(),
            Self::NativeRust(runtime) => runtime.closed.store(true, Ordering::Release),
        }
    }

    pub(super) fn same_runtime(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Js(left), Self::Js(right)) => Arc::ptr_eq(&left.exit_signal, &right.exit_signal),
            (Self::NativeRust(left), Self::NativeRust(right)) => {
                Arc::ptr_eq(&left.state, &right.state)
            }
            _ => false,
        }
    }

    pub async fn shutdown(&self, budget: Duration) -> bool {
        match self {
            Self::Js(runtime) => runtime.shutdown(budget).await,
            Self::NativeRust(runtime) => runtime.shutdown(budget).await,
        }
    }

    pub(super) async fn load_js_extensions_snapshots(
        &self,
        specs: Vec<JsExtensionLoadSpec>,
        provider_generation: Uuid,
    ) -> Result<Vec<JsExtensionSnapshot>> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .load_extensions_snapshots(specs, provider_generation)
                    .await
            }
            Self::NativeRust(_) => Err(Error::extension(
                "Native-rust runtime does not support JS extension load specs".to_string(),
            )),
        }
    }

    pub(super) async fn load_native_extensions_snapshots(
        &self,
        specs: Vec<NativeRustExtensionLoadSpec>,
    ) -> Result<Vec<JsExtensionSnapshot>> {
        match self {
            Self::Js(_) => Err(Error::extension(
                "QuickJS runtime does not support native-rust extension load specs".to_string(),
            )),
            Self::NativeRust(runtime) => runtime.load_extensions_snapshots(specs).await,
        }
    }

    pub async fn get_registered_tools(&self) -> Result<Vec<ExtensionToolDef>> {
        match self {
            Self::Js(runtime) => runtime.get_registered_tools().await,
            Self::NativeRust(runtime) => runtime.get_registered_tools().await,
        }
    }

    pub(crate) async fn get_tool_registrations(&self) -> Result<Vec<ExtensionToolRegistration>> {
        match self {
            Self::Js(runtime) => runtime.get_tool_registrations().await,
            Self::NativeRust(runtime) => runtime.get_tool_registrations().await,
        }
    }

    pub async fn pump_once(&self) -> Result<bool> {
        match self {
            Self::Js(runtime) => runtime.pump_once().await,
            Self::NativeRust(runtime) => runtime.pump_once().await,
        }
    }

    pub async fn dispatch_event(
        &self,
        event_name: String,
        event_payload: Value,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Value> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .dispatch_event(event_name, event_payload, ctx_payload, timeout_ms)
                    .await
            }
            Self::NativeRust(runtime) => {
                runtime
                    .dispatch_event(event_name, event_payload, ctx_payload, timeout_ms)
                    .await
            }
        }
    }

    pub async fn dispatch_event_batch(
        &self,
        events: Vec<(String, Value)>,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Vec<Result<Value>>> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .dispatch_event_batch(events, ctx_payload, timeout_ms)
                    .await
            }
            Self::NativeRust(runtime) => {
                runtime
                    .dispatch_event_batch(events, ctx_payload, timeout_ms)
                    .await
            }
        }
    }

    pub async fn execute_tool(
        &self,
        tool_name: String,
        tool_call_id: String,
        input: Value,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_tool_ref(&tool_name, &tool_call_id, input, ctx_payload, timeout_ms)
            .await
    }

    pub async fn execute_tool_ref(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        input: Value,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_tool_with_updates_ref(
            tool_name,
            tool_call_id,
            input,
            ctx_payload,
            timeout_ms,
            None,
        )
        .await
    }

    /// Execute a tool while forwarding request-scoped incremental results.
    /// Native descriptors return their existing immediate result and emit no
    /// synthetic progress. JavaScript callbacks run on the awaiting caller.
    pub async fn execute_tool_with_updates_ref(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        input: Value,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
        on_update: Option<Box<dyn Fn(ToolUpdate) + Send + Sync>>,
    ) -> Result<Value> {
        self.execute_tool_with_registration_ref(
            tool_name,
            tool_call_id,
            input,
            ctx_payload,
            timeout_ms,
            on_update,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute_tool_with_registration_ref(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        input: Value,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
        on_update: Option<Box<dyn Fn(ToolUpdate) + Send + Sync>>,
        registration: Option<Arc<ExtensionToolRegistration>>,
    ) -> Result<Value> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .execute_tool_with_registration(
                        tool_name.to_string(),
                        tool_call_id.to_string(),
                        input,
                        ctx_payload,
                        timeout_ms,
                        on_update,
                        registration,
                    )
                    .await
            }
            Self::NativeRust(runtime) => {
                let _ = (ctx_payload, on_update);
                runtime
                    .execute_registered_tool_ref(
                        tool_name,
                        tool_call_id,
                        input,
                        registration.as_deref(),
                    )
                    .await
            }
        }
    }

    pub async fn execute_command(
        &self,
        command_name: String,
        args: String,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_command_with_abort(command_name, args, ctx_payload, timeout_ms, None)
            .await
    }

    pub async fn execute_command_with_abort(
        &self,
        command_name: String,
        args: String,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
        abort: Option<crate::agent::AbortSignal>,
    ) -> Result<Value> {
        self.execute_interaction_with_abort(
            ExtensionInteraction::Command {
                name: command_name,
                args,
            },
            ctx_payload,
            timeout_ms,
            abort,
        )
        .await
    }

    pub(crate) async fn execute_interaction_with_abort(
        &self,
        interaction: ExtensionInteraction,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
        abort: Option<crate::agent::AbortSignal>,
    ) -> Result<Value> {
        if abort
            .as_ref()
            .is_some_and(crate::agent::AbortSignal::is_aborted)
        {
            return Err(Error::Aborted);
        }
        match self {
            Self::Js(runtime) => {
                runtime
                    .execute_interaction_with_abort(interaction, ctx_payload, timeout_ms, abort)
                    .await
            }
            Self::NativeRust(runtime) => {
                let _ = ctx_payload;
                // Native handlers currently read static descriptor output;
                // they have no admitted asynchronous handler to interrupt.
                let result = match interaction {
                    ExtensionInteraction::Command { name, args } => {
                        runtime.execute_command(name, args, timeout_ms).await
                    }
                    ExtensionInteraction::Shortcut { key_id } => {
                        runtime.execute_shortcut(key_id, timeout_ms).await
                    }
                    ExtensionInteraction::MessageRenderer { custom_type, .. } => {
                        Err(Error::extension(format!(
                            "native-rust message renderer `{custom_type}` is not executable"
                        )))
                    }
                };
                if abort
                    .as_ref()
                    .is_some_and(crate::agent::AbortSignal::is_aborted)
                {
                    Err(Error::Aborted)
                } else {
                    result
                }
            }
        }
    }

    pub async fn execute_shortcut(
        &self,
        key_id: String,
        ctx_payload: Arc<Value>,
        timeout_ms: u64,
    ) -> Result<Value> {
        self.execute_interaction_with_abort(
            ExtensionInteraction::Shortcut { key_id },
            ctx_payload,
            timeout_ms,
            None,
        )
        .await
    }

    pub async fn set_flag_value(
        &self,
        extension_id: String,
        flag_name: String,
        value: Value,
    ) -> Result<()> {
        match self {
            Self::Js(runtime) => runtime.set_flag_value(extension_id, flag_name, value).await,
            Self::NativeRust(runtime) => {
                runtime.set_flag_value(extension_id, flag_name, value).await
            }
        }
    }

    pub async fn drain_repair_events(&self) -> Vec<ExtensionRepairEvent> {
        match self {
            Self::Js(runtime) => runtime.drain_repair_events().await,
            Self::NativeRust(runtime) => runtime.drain_repair_events().await,
        }
    }

    pub async fn module_resolution_snapshot(&self) -> Result<ModuleResolutionSnapshot> {
        match self {
            Self::Js(runtime) => runtime.module_resolution_snapshot().await,
            Self::NativeRust(runtime) => runtime.module_resolution_snapshot().await,
        }
    }

    pub async fn reset_transient_state(&self) -> Result<()> {
        match self {
            Self::Js(runtime) => runtime.reset_transient_state().await,
            Self::NativeRust(runtime) => runtime.reset_transient_state().await,
        }
    }

    pub async fn provider_stream_simple_start(
        &self,
        provider_id: String,
        model: Value,
        context: Value,
        options: Value,
        timeout_ms: u64,
    ) -> Result<String> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .provider_stream_simple_start(provider_id, model, context, options, timeout_ms)
                    .await
            }
            Self::NativeRust(runtime) => {
                runtime
                    .provider_stream_simple_start(provider_id, model, context, options, timeout_ms)
                    .await
            }
        }
    }

    pub async fn provider_stream_simple_next(
        &self,
        stream_id: String,
        timeout_ms: u64,
    ) -> Result<Option<Value>> {
        match self {
            Self::Js(runtime) => {
                let mut next = runtime
                    .provider_stream_simple_next(stream_id, timeout_ms)
                    .await?;
                if let Some(value) = next.as_mut() {
                    normalize_js_stream_numbers(value);
                }
                Ok(next)
            }
            Self::NativeRust(runtime) => {
                runtime
                    .provider_stream_simple_next(stream_id, timeout_ms)
                    .await
            }
        }
    }

    pub async fn provider_stream_simple_cancel(
        &self,
        stream_id: String,
        timeout_ms: u64,
    ) -> Result<()> {
        match self {
            Self::Js(runtime) => {
                runtime
                    .provider_stream_simple_cancel(stream_id, timeout_ms)
                    .await
            }
            Self::NativeRust(runtime) => {
                runtime
                    .provider_stream_simple_cancel(stream_id, timeout_ms)
                    .await
            }
        }
    }

    pub fn provider_stream_simple_cancel_best_effort(&self, stream_id: String) {
        match self {
            Self::Js(runtime) => runtime.provider_stream_simple_cancel_best_effort(stream_id),
            Self::NativeRust(runtime) => {
                runtime.provider_stream_simple_cancel_best_effort(stream_id);
            }
        }
    }
}

/// Restore integer-valued JS numbers before typed provider-event decoding.
///
/// QuickJS represents numbers outside i32 as doubles, including `Date.now()`
/// timestamps (gh #238). The JSON bridge preserves that tag, but serde's i64,
/// u64 and usize fields require integer JSON numbers. Normalize safe integers
/// throughout the event, without rounding fractions or guessing lost precision.
/// Existing JSON integers and native descriptor streams are left untouched.
#[allow(clippy::cast_possible_truncation)]
fn normalize_js_stream_numbers(value: &mut Value) {
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
    match value {
        Value::Number(number) if number.is_f64() => {
            if let Some(number) = number.as_f64()
                && number.fract() == 0.0
                && (-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&number)
            {
                // The integral and safe-range checks make this cast exact.
                *value = Value::Number((number as i64).into());
            }
        }
        Value::Array(values) => {
            for value in values {
                normalize_js_stream_numbers(value);
            }
        }
        Value::Object(values) => {
            for value in values.values_mut() {
                normalize_js_stream_numbers(value);
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtensionRuntimeEngineSelection {
    NativeRust,
}

impl ExtensionRuntimeEngineSelection {
    pub const ENV_VAR: &'static str = "PI_EXTENSION_RUNTIME_ENGINE";

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeRust => "native-rust",
        }
    }

    pub const fn from_env_value(_value: &str) -> Self {
        Self::NativeRust
    }

    #[must_use]
    pub fn from_env() -> Self {
        let value = std::env::var(Self::ENV_VAR).unwrap_or_default();
        Self::from_env_value(&value)
    }
}

#[cfg(test)]
mod module_resolution_tests {
    use super::{ExtensionRuntimeHandle, ModuleResolutionSnapshot, NativeRustExtensionRuntimeHandle};
    use futures::executor::block_on;
    use std::time::Duration;

    #[test]
    fn native_resolution_snapshot_preserves_shutdown_errors_through_forwarding() {
        block_on(async {
            let native = NativeRustExtensionRuntimeHandle::start().await.unwrap();
            let handle = ExtensionRuntimeHandle::NativeRust(native.clone());
            let expected = ModuleResolutionSnapshot {
                records: Vec::new(),
                complete: true,
            };
            assert_eq!(native.module_resolution_snapshot().await.unwrap(), expected);
            assert_eq!(handle.module_resolution_snapshot().await.unwrap(), expected);

            assert!(handle.shutdown(Duration::ZERO).await);
            for result in [
                native.module_resolution_snapshot().await,
                handle.module_resolution_snapshot().await,
            ] {
                let error = result.expect_err("a closed runtime cannot provide complete evidence");
                assert!(error.to_string().contains("PI_NATIVE_RUNTIME_CLOSED"));
            }
        });
    }
}

#[cfg(test)]
mod event_ownership_tests {
    use super::{NativeRustLoadedExtension, NativeRustRuntimeState};
    use serde_json::{Value, json};
    use std::collections::HashMap;

    fn extension(id: &str, response: Option<Value>) -> NativeRustLoadedExtension {
        let event_responses = response.map_or_else(HashMap::new, |response| {
            HashMap::from([
                ("user_bash".into(), response.clone()),
                ("turn_start".into(), response),
            ])
        });
        NativeRustLoadedExtension {
            snapshot: serde_json::from_value(json!({
                "id": id,
                "event_hooks": ["user_bash", "turn_start"],
            }))
            .expect("extension snapshot"),
            event_responses,
            tool_outputs: HashMap::new(),
            command_outputs: HashMap::new(),
            shortcut_outputs: HashMap::new(),
            provider_streams: HashMap::new(),
        }
    }

    fn session_extension(
        id: &str,
        event_name: &str,
        response: Option<Value>,
    ) -> NativeRustLoadedExtension {
        let mut extension = extension(id, None);
        extension.snapshot.event_hooks.push(event_name.to_string());
        if let Some(response) = response {
            extension
                .event_responses
                .insert(event_name.to_string(), response);
        }
        extension
    }

    #[test]
    fn native_session_before_events_preserve_first_veto() {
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
                let mut state = NativeRustRuntimeState::default();
                state.load_extensions(vec![
                    session_extension("allow", event_name, Some(json!(true))),
                    session_extension("first-veto", event_name, Some(veto.clone())),
                    session_extension("later-allow", event_name, Some(json!({"cancelled": false}))),
                    session_extension(
                        "later-veto",
                        event_name,
                        Some(json!({"cancel": true, "reason": "later veto"})),
                    ),
                    session_extension("observer", event_name, None),
                ]);
                assert_eq!(
                    state.dispatch_event(event_name, &Value::Null, &Value::Null),
                    veto,
                    "{event_name} must retain the first veto"
                );
            }
        }
    }

    #[test]
    fn native_session_vetoes_require_boolean_flags_and_known_before_events() {
        for event_name in [
            "session_before_switch",
            "session_before_fork",
            "session_before_compact",
            "session_before_tree",
        ] {
            let mut state = NativeRustRuntimeState::default();
            state.load_extensions(vec![
                session_extension(
                    "nonboolean",
                    event_name,
                    Some(json!({"cancel": 1, "cancelled": "true"})),
                ),
                session_extension("allow", event_name, Some(json!({"cancel": false}))),
            ]);
            assert_eq!(
                state.dispatch_event(event_name, &Value::Null, &Value::Null),
                json!({"cancel": false})
            );
        }

        for event_name in ["session_start", "session_before_custom"] {
            let mut state = NativeRustRuntimeState::default();
            state.load_extensions(vec![
                session_extension("first", event_name, Some(json!(false))),
                session_extension("last", event_name, Some(json!({"cancelled": false}))),
            ]);
            assert_eq!(
                state.dispatch_event(event_name, &Value::Null, &Value::Null),
                json!({"cancelled": false}),
                "{event_name} keeps last-response semantics"
            );
        }
    }

    #[test]
    fn user_bash_preserves_first_response_after_unhandled_subscribers() {
        for first_response in [
            json!({"result": {"output": "already executed", "exitCode": 0}}),
            json!({"result": null}),
            json!({"operations": {}}),
            json!({"allow": true}),
        ] {
            let mut state = NativeRustRuntimeState::default();
            state.load_extensions(vec![
                extension("no-response", None),
                extension("null-response", Some(Value::Null)),
                extension("owner", Some(first_response.clone())),
                extension("later-observer", Some(json!({"allow": false}))),
            ]);
            assert_eq!(
                state.dispatch_event("user_bash", &Value::Null, &Value::Null),
                first_response
            );
            assert_eq!(
                state.dispatch_event("turn_start", &Value::Null, &Value::Null),
                json!({"allow": false}),
                "unrelated lifecycle events keep last-response aggregation"
            );
        }
    }

    #[test]
    fn user_bash_without_an_explicit_response_remains_unhandled() {
        let mut state = NativeRustRuntimeState::default();
        state.load_extensions(vec![
            extension("no-response", None),
            extension("null-response", Some(Value::Null)),
        ]);
        assert_eq!(
            state.dispatch_event("user_bash", &Value::Null, &Value::Null),
            Value::Null
        );
    }
}

#[cfg(test)]
mod stream_number_tests {
    use super::normalize_js_stream_numbers;
    use crate::model::{AssistantMessageEvent, StopReason};
    use serde_json::{Value, json};

    fn js_message() -> Value {
        json!({
            "role": "assistant",
            "content": [],
            "api": "router-local-api",
            "provider": "repro",
            "model": "m1",
            "usage": {
                "input": 2_147_483_648.0,
                "output": 1.0,
                "cacheRead": 0.0,
                "cacheWrite": 0.0,
                "totalTokens": 2_147_483_649.0,
                "cost": {
                    "input": 0.125,
                    "output": 0.001,
                    "cacheRead": 0.0,
                    "cacheWrite": 0.0,
                    "total": 0.126
                }
            },
            "stopReason": "error",
            "errorMessage": "intentional repro error",
            "timestamp": 1_789_918_884_239.0
        })
    }

    #[test]
    fn js_safe_integers_survive_i32_tag_boundary() {
        for (input, expected) in [
            (0.0, 0_i64),
            (-0.0, 0),
            (2_147_483_647.0, 2_147_483_647),
            (2_147_483_648.0, 2_147_483_648),
            (-2_147_483_649.0, -2_147_483_649),
            (1_789_918_884_239.0, 1_789_918_884_239),
            (9_007_199_254_740_991.0, 9_007_199_254_740_991),
            (-9_007_199_254_740_991.0, -9_007_199_254_740_991),
        ] {
            let mut value = json!(input);
            assert!(value.is_f64());
            normalize_js_stream_numbers(&mut value);
            assert_eq!(value.as_i64(), Some(expected));
        }
    }

    #[test]
    fn js_normalization_preserves_fractions_unsafe_numbers_and_exact_json_integers() {
        let original = json!([
            0.125,
            -1.25,
            9_007_199_254_740_992.0,
            -9_007_199_254_740_992.0,
            9_223_372_036_854_775_808.0,
            1.0e100,
            i64::MIN,
            u64::MAX,
            "2147483648",
            true,
            null
        ]);
        let mut value = original.clone();
        normalize_js_stream_numbers(&mut value);
        assert_eq!(value, original);
        assert!(value[2].is_f64());
        assert!(value[4].is_f64());
        assert_eq!(value[6].as_i64(), Some(i64::MIN));
        assert_eq!(value[7].as_u64(), Some(u64::MAX));
    }

    #[test]
    fn js_normalization_is_recursive_and_idempotent() {
        let mut value = json!({
            "nested": [{"timestamp": 1_789_918_884_239.0, "cost": 0.125}],
            "empty": [],
            "contentIndex": 0.0
        });
        normalize_js_stream_numbers(&mut value);
        assert_eq!(
            value["nested"][0]["timestamp"].as_i64(),
            Some(1_789_918_884_239)
        );
        assert_eq!(value["nested"][0]["cost"], json!(0.125));
        assert_eq!(value["contentIndex"].as_u64(), Some(0));
        let normalized = value.clone();
        normalize_js_stream_numbers(&mut value);
        assert_eq!(value, normalized);
    }

    #[test]
    fn stream_simple_error_retains_original_error_with_wall_clock_timestamp() {
        let mut value = json!({"type": "error", "reason": "error", "error": js_message()});
        assert!(serde_json::from_value::<AssistantMessageEvent>(value.clone()).is_err());
        normalize_js_stream_numbers(&mut value);
        let event: AssistantMessageEvent = serde_json::from_value(value).expect("valid JS event");
        let AssistantMessageEvent::Error { reason, error } = event else {
            panic!("expected the provider's error event");
        };
        assert_eq!(reason, StopReason::Error);
        assert_eq!(error.timestamp, 1_789_918_884_239);
        assert_eq!(
            error.error_message.as_deref(),
            Some("intentional repro error")
        );
        assert_eq!(error.usage.input, 2_147_483_648);
        assert_eq!(error.usage.total_tokens, 2_147_483_649);
        assert_eq!(
            serde_json::to_value(&error.usage.cost).unwrap()["input"],
            json!(0.125)
        );
    }

    #[test]
    fn stream_simple_start_delta_and_done_accept_js_integer_fields() {
        let mut message = js_message();
        message["stopReason"] = json!("stop");
        message["errorMessage"] = Value::Null;
        message["content"] = json!([{"type": "text", "text": "hello"}]);
        for (mut value, message_key) in [
            (
                json!({"type": "start", "partial": message.clone()}),
                "partial",
            ),
            (
                json!({
                    "type": "text_delta", "contentIndex": 0.0,
                    "delta": "hello", "partial": message.clone()
                }),
                "partial",
            ),
            (
                json!({"type": "done", "reason": "stop", "message": message}),
                "message",
            ),
        ] {
            normalize_js_stream_numbers(&mut value);
            let event: AssistantMessageEvent = serde_json::from_value(value).expect("valid event");
            let encoded = serde_json::to_value(event).unwrap();
            assert_eq!(
                encoded[message_key]["timestamp"].as_i64(),
                Some(1_789_918_884_239)
            );
            assert_eq!(
                encoded[message_key]["usage"]["input"].as_u64(),
                Some(2_147_483_648)
            );
            assert_eq!(encoded[message_key]["usage"]["cost"]["input"], json!(0.125));
            if encoded["type"] == "text_delta" {
                assert_eq!(encoded["contentIndex"].as_u64(), Some(0));
                assert_eq!(encoded["delta"], "hello");
            }
        }
    }

    #[test]
    fn stream_simple_invalid_integer_fields_are_not_rounded_or_saturated() {
        for (pointer, invalid) in [
            ("/timestamp", json!(1.5)),
            ("/timestamp", json!(9_007_199_254_740_992.0)),
            ("/timestamp", json!(9_223_372_036_854_775_808.0)),
            ("/timestamp", Value::Null),
            ("/usage/input", json!(-1.0)),
            ("/usage/output", json!(0.5)),
        ] {
            let mut message = js_message();
            *message.pointer_mut(pointer).unwrap() = invalid;
            let mut value = json!({"type": "error", "reason": "error", "error": message});
            normalize_js_stream_numbers(&mut value);
            assert!(
                serde_json::from_value::<AssistantMessageEvent>(value).is_err(),
                "{pointer}"
            );
        }
    }
}

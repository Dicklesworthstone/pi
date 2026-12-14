//! Registration, model control, session, and message API tests.
#![cfg(test)]

use super::*;

// ========================================================================
// Extension Registration API tests (bd-1yh7)
// ========================================================================

// --- registerCommand tests ---

#[test]
fn register_command_stores_metadata() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerCommand",
            json!({ "name": "deploy", "description": "Deploy the app" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        assert!(manager.has_command("deploy"));

        let commands = manager.list_commands();
        let cmd = commands
            .iter()
            .find(|c| c.get("name").and_then(Value::as_str) == Some("deploy"))
            .expect("deploy command should exist");
        assert_eq!(
            cmd.get("description").and_then(Value::as_str),
            Some("Deploy the app")
        );
    });
}

#[test]
fn register_command_empty_name_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerCommand",
            json!({ "name": "" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("name is required"));
        }
    });
}

#[test]
fn register_command_missing_name_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "registerCommand", json!({}))
                .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

#[test]
fn register_command_no_description_ok() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerCommand",
            json!({ "name": "build" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        assert!(manager.has_command("build"));
    });
}

#[test]
fn register_command_multiple_commands() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        for name in &["deploy", "build", "test"] {
            let outcome = dispatch_hostcall_events(
                "call-1",
                &manager,
                &tools,
                "registerCommand",
                json!({ "name": name }),
            )
            .await;
            assert!(matches!(outcome, HostcallOutcome::Success(_)));
        }

        assert!(manager.has_command("deploy"));
        assert!(manager.has_command("build"));
        assert!(manager.has_command("test"));
        assert_eq!(manager.list_commands().len(), 3);
    });
}

#[test]
fn register_command_via_register_payload() {
    let manager = ExtensionManager::new();
    manager.register(RegisterPayload {
        name: "test-ext".to_string(),
        version: "1.0.0".to_string(),
        api_version: PROTOCOL_VERSION.to_string(),
        capabilities: Vec::new(),
        capability_manifest: None,
        tools: Vec::new(),
        slash_commands: vec![
            json!({ "name": "deploy", "description": "Deploy" }),
            json!({ "name": "rollback", "description": "Rollback" }),
        ],
        shortcuts: Vec::new(),
        flags: Vec::new(),
        event_hooks: Vec::new(),
    });

    assert!(manager.has_command("deploy"));
    assert!(manager.has_command("rollback"));
    assert!(!manager.has_command("nonexistent"));

    let commands = manager.list_commands();
    assert_eq!(commands.len(), 2);
}

// --- registerFlag tests ---

#[test]
fn register_flag_stores_spec() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
                "call-1",
                &manager,
                &tools,
                "registerFlag",
                json!({ "name": "verbose", "type": "bool", "default": false, "description": "Enable verbose output" }),
            )
            .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let flags = manager.list_flags();
        assert_eq!(flags.len(), 1);
        let flag = &flags[0];
        assert_eq!(flag.get("name").and_then(Value::as_str), Some("verbose"));
        assert_eq!(flag.get("type").and_then(Value::as_str), Some("bool"));
        assert_eq!(flag.get("default").and_then(Value::as_bool), Some(false));
    });
}

#[test]
fn register_flag_empty_name_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "", "type": "string" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("name is required"));
        }
    });
}

#[test]
fn register_flag_hostcall_deduplicates_by_name() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "output", "type": "string", "default": "json" }),
        )
        .await;

        dispatch_hostcall_events(
            "call-2",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "output", "type": "string", "default": "yaml" }),
        )
        .await;

        let flags = manager.list_flags();
        assert_eq!(flags.len(), 1);
        assert_eq!(
            flags[0].get("default").and_then(Value::as_str),
            Some("yaml")
        );
    });
}

#[test]
fn register_flag_multiple_types() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        for (name, ty, default) in [
            ("verbose", "bool", json!(false)),
            ("timeout", "number", json!(30)),
            ("format", "string", json!("json")),
        ] {
            dispatch_hostcall_events(
                "call-1",
                &manager,
                &tools,
                "registerFlag",
                json!({ "name": name, "type": ty, "default": default }),
            )
            .await;
        }

        let flags = manager.list_flags();
        assert_eq!(flags.len(), 3);
    });
}

#[test]
fn register_flag_via_register_payload() {
    let manager = ExtensionManager::new();
    manager.register(RegisterPayload {
        name: "test-ext".to_string(),
        version: "1.0.0".to_string(),
        api_version: PROTOCOL_VERSION.to_string(),
        capabilities: Vec::new(),
        capability_manifest: None,
        tools: Vec::new(),
        slash_commands: Vec::new(),
        shortcuts: Vec::new(),
        flags: vec![
            json!({ "name": "verbose", "type": "bool", "default": false }),
            json!({ "name": "format", "type": "string", "default": "json" }),
        ],
        event_hooks: Vec::new(),
    });

    let flags = manager.list_flags();
    assert_eq!(flags.len(), 2);
}

// --- registerProvider tests ---

#[test]
fn register_provider_stores_config() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "my-llm",
                "api": "openai-completions",
                "baseUrl": "https://api.example.com/v1",
                "apiKey": "MY_API_KEY",
                "models": [{ "id": "fast-1", "name": "Fast Model" }]
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let providers = manager.extension_providers();
        assert_eq!(providers.len(), 1);
        assert_eq!(
            providers[0].get("id").and_then(Value::as_str),
            Some("my-llm")
        );
    });
}

#[test]
fn register_provider_missing_id_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({ "api": "openai-completions" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("id is required"));
        }
    });
}

#[test]
fn register_provider_missing_api_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({ "id": "my-llm" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("api is required"));
        }
    });
}

#[test]
fn register_provider_unsupported_api_type_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({ "id": "my-llm", "api": "custom-nonsense" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("unsupported api type"));
        }
    });
}

#[test]
fn register_provider_all_valid_api_types() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        for api in [
            "anthropic-messages",
            "openai-completions",
            "openai-responses",
            "google-generative-ai",
        ] {
            let outcome = dispatch_hostcall_events(
                "call-1",
                &manager,
                &tools,
                "registerProvider",
                json!({ "id": format!("provider-{api}"), "api": api }),
            )
            .await;
            assert!(
                matches!(outcome, HostcallOutcome::Success(_)),
                "api type {api} should be accepted"
            );
        }

        assert_eq!(manager.extension_providers().len(), 4);
    });
}

#[test]
fn register_provider_model_entries() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "my-llm",
                "api": "openai-completions",
                "baseUrl": "https://api.example.com/v1",
                "models": [
                    { "id": "fast-1", "name": "Fast Model" },
                    { "id": "slow-1", "name": "Slow Model", "reasoning": true }
                ]
            }),
        )
        .await;

        let entries = manager.extension_model_entries();
        assert_eq!(entries.len(), 2);
    });
}

#[test]
fn register_provider_oauth_config_extracted() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-oauth",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "oauth-llm",
                "api": "openai-completions",
                "baseUrl": "https://api.oauth-llm.com/v1",
                "oauth": {
                    "authUrl": "https://auth.oauth-llm.com/authorize",
                    "tokenUrl": "https://auth.oauth-llm.com/token",
                    "clientId": "client-abc",
                    "scopes": ["read", "write", "admin"],
                    "redirectUri": "http://localhost:9999/callback"
                },
                "models": [
                    { "id": "oauth-model-1", "name": "OAuth Model" }
                ]
            }),
        )
        .await;

        let entries = manager.extension_model_entries();
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        let oauth = entry
            .oauth_config
            .as_ref()
            .expect("oauth_config should be present");
        assert_eq!(oauth.auth_url, "https://auth.oauth-llm.com/authorize");
        assert_eq!(oauth.token_url, "https://auth.oauth-llm.com/token");
        assert_eq!(oauth.client_id, "client-abc");
        assert_eq!(oauth.scopes, vec!["read", "write", "admin"]);
        assert_eq!(
            oauth.redirect_uri.as_deref(),
            Some("http://localhost:9999/callback")
        );
    });
}

#[test]
fn register_provider_without_oauth_config_has_none() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-no-oauth",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "plain-llm",
                "api": "anthropic-messages",
                "baseUrl": "https://api.plain-llm.com/v1",
                "models": [
                    { "id": "plain-model", "name": "Plain Model" }
                ]
            }),
        )
        .await;

        let entries = manager.extension_model_entries();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].oauth_config.is_none());
    });
}

#[test]
fn register_provider_oauth_missing_required_fields_ignored() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-bad-oauth",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "bad-oauth-llm",
                "api": "openai-completions",
                "baseUrl": "https://api.bad.com/v1",
                "oauth": {
                    "authUrl": "https://auth.bad.com/authorize",
                    "tokenUrl": "https://auth.bad.com/token"
                },
                "models": [
                    { "id": "bad-model", "name": "Bad Model" }
                ]
            }),
        )
        .await;

        let entries = manager.extension_model_entries();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].oauth_config.is_none());
    });
}

#[test]
fn register_provider_oauth_no_redirect_uri() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-no-redirect",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "no-redirect-llm",
                "api": "openai-completions",
                "baseUrl": "https://api.nr.com/v1",
                "oauth": {
                    "authUrl": "https://auth.nr.com/authorize",
                    "tokenUrl": "https://auth.nr.com/token",
                    "clientId": "client-nr"
                },
                "models": [
                    { "id": "nr-model", "name": "NR Model" }
                ]
            }),
        )
        .await;

        let entries = manager.extension_model_entries();
        assert_eq!(entries.len(), 1);
        let oauth = entries[0]
            .oauth_config
            .as_ref()
            .expect("oauth should be present");
        assert_eq!(oauth.client_id, "client-nr");
        assert!(oauth.redirect_uri.is_none());
        assert!(oauth.scopes.is_empty());
    });
}

// --- registerShortcut tests ---

#[test]
fn register_shortcut_via_payload() {
    let manager = ExtensionManager::new();
    manager.register(RegisterPayload {
        name: "test-ext".to_string(),
        version: "1.0.0".to_string(),
        api_version: PROTOCOL_VERSION.to_string(),
        capabilities: Vec::new(),
        capability_manifest: None,
        tools: Vec::new(),
        slash_commands: Vec::new(),
        shortcuts: vec![json!({
            "key": "Ctrl+Shift+D",
            "key_id": "ctrl+shift+d",
            "description": "Deploy shortcut"
        })],
        flags: Vec::new(),
        event_hooks: Vec::new(),
    });

    assert!(manager.has_shortcut("ctrl+shift+d"));
    assert!(!manager.has_shortcut("ctrl+x"));

    let shortcuts = manager.list_shortcuts();
    assert_eq!(shortcuts.len(), 1);
    assert_eq!(
        shortcuts[0].get("description").and_then(Value::as_str),
        Some("Deploy shortcut")
    );
}

#[test]
fn register_shortcut_case_insensitive_lookup() {
    let manager = ExtensionManager::new();
    manager.register(RegisterPayload {
        name: "test-ext".to_string(),
        version: "1.0.0".to_string(),
        api_version: PROTOCOL_VERSION.to_string(),
        capabilities: Vec::new(),
        capability_manifest: None,
        tools: Vec::new(),
        slash_commands: Vec::new(),
        shortcuts: vec![json!({
            "key": "Ctrl+K",
            "key_id": "ctrl+k",
            "description": "Quick action"
        })],
        flags: Vec::new(),
        event_hooks: Vec::new(),
    });

    assert!(manager.has_shortcut("ctrl+k"));
    assert!(manager.has_shortcut("Ctrl+K"));
    assert!(manager.has_shortcut("CTRL+K"));
}

#[test]
fn register_shortcut_multiple() {
    let manager = ExtensionManager::new();
    manager.register(RegisterPayload {
        name: "test-ext".to_string(),
        version: "1.0.0".to_string(),
        api_version: PROTOCOL_VERSION.to_string(),
        capabilities: Vec::new(),
        capability_manifest: None,
        tools: Vec::new(),
        slash_commands: Vec::new(),
        shortcuts: vec![
            json!({ "key": "Ctrl+K", "key_id": "ctrl+k", "description": "Action 1" }),
            json!({ "key": "Alt+D", "key_id": "alt+d", "description": "Action 2" }),
            json!({ "key": "F5", "key_id": "f5", "description": "Action 3" }),
        ],
        flags: Vec::new(),
        event_hooks: Vec::new(),
    });

    assert_eq!(manager.list_shortcuts().len(), 3);
    assert!(manager.has_shortcut("ctrl+k"));
    assert!(manager.has_shortcut("alt+d"));
    assert!(manager.has_shortcut("f5"));
}

// --- Combined registration tests ---

#[test]
fn register_all_apis_on_single_extension() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        // Register extension with commands, shortcuts, flags, and a tool
        manager.register(RegisterPayload {
            name: "full-ext".to_string(),
            version: "2.0.0".to_string(),
            api_version: PROTOCOL_VERSION.to_string(),
            capabilities: Vec::new(),
            capability_manifest: None,
            tools: vec![json!({
                "name": "ext_tool",
                "label": "Extension Tool",
                "description": "A tool",
                "parameters": { "type": "object" }
            })],
            slash_commands: vec![json!({ "name": "deploy", "description": "Deploy" })],
            shortcuts: vec![json!({
                "key": "Ctrl+D",
                "key_id": "ctrl+d",
                "description": "Deploy shortcut"
            })],
            flags: vec![json!({ "name": "verbose", "type": "bool", "default": false })],
            event_hooks: vec!["tool_call".to_string()],
        });

        // Also register a provider via hostcall
        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerProvider",
            json!({
                "id": "my-llm",
                "api": "anthropic-messages",
                "models": [{ "id": "model-1" }]
            }),
        )
        .await;

        // Verify everything is accessible
        assert!(manager.has_command("deploy"));
        assert!(manager.has_shortcut("ctrl+d"));
        assert_eq!(manager.list_commands().len(), 1);
        assert_eq!(manager.list_shortcuts().len(), 1);
        assert_eq!(manager.list_flags().len(), 1);
        assert_eq!(manager.extension_providers().len(), 1);
        assert_eq!(manager.extension_model_entries().len(), 1);
    });
}

// ========================================================================
// Model Control API tests (bd-1rqs / bd-vs72)
// ========================================================================

#[test]
fn events_get_model_returns_null_when_no_session() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "getModel", json!({})).await;

        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert!(value.get("provider").unwrap().is_null());
        assert!(value.get("modelId").unwrap().is_null());
    });
}

#[test]
fn events_set_model_updates_in_memory_state() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        // Set model via hostcall.
        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setModel",
            json!({ "provider": "anthropic", "modelId": "claude-opus-4-5-20251101" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        // In-memory state should reflect the change.
        let (provider, model_id) = manager.current_model();
        assert_eq!(provider.as_deref(), Some("anthropic"));
        assert_eq!(model_id.as_deref(), Some("claude-opus-4-5-20251101"));
    });
}

#[test]
fn events_set_model_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setModel",
            json!({ "provider": "anthropic", "modelId": "claude-opus-4-5-20251101" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn events_get_thinking_level_returns_null_when_not_set() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "getThinkingLevel", json!({}))
                .await;

        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert!(value.get("thinkingLevel").unwrap().is_null());
    });
}

#[test]
fn events_set_thinking_level_updates_and_reflects() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        // Set thinking level.
        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setThinkingLevel",
            json!({ "thinkingLevel": "high" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        // In-memory state should reflect the change.
        assert_eq!(manager.current_thinking_level().as_deref(), Some("high"));

        // Getting via hostcall should also reflect.
        let outcome =
            dispatch_hostcall_events("call-2", &manager, &tools, "getThinkingLevel", json!({}))
                .await;

        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert_eq!(
            value.get("thinkingLevel").and_then(Value::as_str),
            Some("high")
        );
    });
}

#[test]
fn events_set_thinking_level_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setThinkingLevel",
            json!({ "thinkingLevel": "high" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn events_set_model_snake_case_variant() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "set_model",
            json!({ "provider": "openai", "model_id": "gpt-5.2" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let (provider, model_id) = manager.current_model();
        assert_eq!(provider.as_deref(), Some("openai"));
        assert_eq!(model_id.as_deref(), Some("gpt-5.2"));
    });
}

#[test]
fn events_set_thinking_level_empty_becomes_none() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        // Set a level first.
        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setThinkingLevel",
            json!({ "thinkingLevel": "medium" }),
        )
        .await;
        assert_eq!(manager.current_thinking_level().as_deref(), Some("medium"));

        // Set empty string should clear (filter removes empty).
        dispatch_hostcall_events(
            "call-2",
            &manager,
            &tools,
            "setThinkingLevel",
            json!({ "thinkingLevel": "" }),
        )
        .await;
        assert!(manager.current_thinking_level().is_none());
    });
}

// ========================================================================
// Session dispatch tests (bd-1rqs)
// ========================================================================

/// Minimal test session for session dispatch testing.
pub(super) struct MockSession {
    name: std::sync::Mutex<Option<String>>,
    labels: std::sync::Mutex<Vec<(String, Option<String>)>>,
    model: std::sync::Mutex<(Option<String>, Option<String>)>,
    thinking_level: std::sync::Mutex<Option<String>>,
}

impl MockSession {
    pub(super) fn new() -> Self {
        Self {
            name: std::sync::Mutex::new(None),
            labels: std::sync::Mutex::new(Vec::new()),
            model: std::sync::Mutex::new((None, None)),
            thinking_level: std::sync::Mutex::new(None),
        }
    }
}

#[async_trait]
impl ExtensionSession for MockSession {
    async fn get_state(&self) -> Value {
        let name = self
            .name
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        json!({ "sessionName": name })
    }
    async fn get_messages(&self) -> Vec<crate::session::SessionMessage> {
        Vec::new()
    }
    async fn get_entries(&self) -> Vec<Value> {
        Vec::new()
    }
    async fn get_branch(&self) -> Vec<Value> {
        Vec::new()
    }
    async fn set_name(&self, name: String, _origin: Option<SessionActionOrigin>) -> Result<()> {
        *self
            .name
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(name);
        Ok(())
    }
    async fn append_message(
        &self,
        _message: crate::session::SessionMessage,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        Ok(())
    }
    async fn append_custom_entry(
        &self,
        _custom_type: String,
        _data: Option<Value>,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        Ok(())
    }
    async fn set_model(
        &self,
        provider: String,
        model_id: String,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        *self
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = (Some(provider), Some(model_id));
        Ok(())
    }
    async fn get_model(&self) -> (Option<String>, Option<String>) {
        self.model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    async fn set_thinking_level(
        &self,
        level: String,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        *self
            .thinking_level
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(level);
        Ok(())
    }
    async fn get_thinking_level(&self) -> Option<String> {
        self.thinking_level
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    async fn set_label(
        &self,
        target_id: String,
        label: Option<String>,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        self.labels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((target_id, label));
        Ok(())
    }
}

#[test]
fn session_set_name_and_get_name() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        // Set name via session dispatch.
        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "set_name",
            json!({ "name": "My Feature Work" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        // Get name via session dispatch.
        let outcome = dispatch_hostcall_session("call-2", &manager, "get_name", json!({})).await;
        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert_eq!(value.as_str(), Some("My Feature Work"));
    });
}

#[test]
fn session_history_hostcalls_prepare_lazy_history_and_reject_incomplete_reads() {
    run_async(async {
        let directory = tempdir().unwrap();
        let source = directory.path().join("history.jsonl");
        let mut seed =
            crate::session::Session::create_with_dir(Some(directory.path().to_path_buf()));
        seed.path = Some(source.clone());
        for text in ["archive ancestor", "loaded tail"] {
            seed.append_message(SessionMessage::User {
                content: crate::model::UserContent::Text(text.to_string()),
                timestamp: Some(1),
            });
        }
        seed.save().await.unwrap();
        let store = crate::session::create_v2_sidecar_from_jsonl(&source).unwrap();
        let original = std::fs::read(&source).unwrap();
        let manager = extension_manager_no_persisted_permissions();
        for corrupt in [false, true] {
            if corrupt {
                let mut bytes = original.clone();
                bytes.extend_from_slice(b"BROKEN_UNLOADED_ROW\n");
                std::fs::write(&source, bytes).unwrap();
            }
            for fast in [false, true] {
                for op in ["get_messages", "get_entries", "get_branch"] {
                    let (mut partial, _) = crate::session::Session::open_from_v2(
                        &store,
                        seed.header.clone(),
                        crate::session::V2OpenMode::Tail(1),
                    )
                    .unwrap();
                    partial.path = Some(source.clone());
                    assert_eq!(partial.entries.len(), 1);
                    manager.set_session(Arc::new(crate::session::SessionHandle(Arc::new(
                        asupersync::sync::Mutex::new(partial),
                    ))));
                    let params = json!({});
                    let outcome = if fast {
                        dispatch_hostcall_session_fast_ref(&manager, op, &params, None).await
                    } else {
                        dispatch_hostcall_session_ref("history", &manager, op, &params, None).await
                    };
                    match outcome {
                        HostcallOutcome::Success(value) => {
                            assert!(
                                !corrupt,
                                "{op} returned partial history after corruption",
                            );
                            let entries = value.as_array().unwrap();
                            assert_eq!(entries.len(), 2);
                            let first = if op == "get_messages" {
                                &entries[0]
                            } else {
                                &entries[0]["message"]
                            };
                            assert_eq!(first["content"], "archive ancestor");
                        }
                        HostcallOutcome::Error { message, .. } => {
                            assert!(
                                corrupt && message.contains("V2 rehydration failed"),
                                "{op}: {message}",
                            );
                        }
                        HostcallOutcome::StreamChunk { .. } => {
                            panic!("history must not stream partial rows");
                        }
                    }
                }
            }
        }
        assert!(
            std::fs::read(&source)
                .unwrap()
                .ends_with(b"BROKEN_UNLOADED_ROW\n")
        );
    });
}

#[test]
fn session_set_name_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "set_name",
            json!({ "name": "My Feature Work" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn session_fast_lane_mutations_invalidate_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        manager.set_session(Arc::new(MockSession::new()));
        let cases = [
            ("set_name", json!({ "name": "Fast Session" })),
            (
                "set_model",
                json!({ "provider": "anthropic", "modelId": "claude-opus" }),
            ),
            ("set_thinking_level", json!({ "level": "high" })),
            (
                "set_label",
                json!({ "targetId": "entry-42", "label": "important" }),
            ),
        ];

        for (op, params) in cases {
            let generation_before = manager
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .ctx_generation;
            let outcome = dispatch_hostcall_session_fast_ref(&manager, op, &params, None).await;
            assert!(matches!(outcome, HostcallOutcome::Success(_)), "op={op}");
            let generation_after = manager
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .ctx_generation;
            assert_eq!(generation_after, generation_before + 1, "op={op}");
        }
    });
}

#[test]
fn session_set_label_dispatches_to_session() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "set_label",
            json!({ "targetId": "entry-42", "label": "important" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        {
            let labels = session
                .labels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(labels.len(), 1);
            assert_eq!(labels[0].0, "entry-42");
            assert_eq!(labels[0].1.as_deref(), Some("important"));
            drop(labels);
        }
    });
}

#[test]
fn session_append_message_snake_case_alias_succeeds() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_session(
            "call-append-msg",
            &manager,
            "append_message",
            json!({
                "message": {
                    "role": "user",
                    "content": "hello"
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
    });
}

#[test]
fn session_append_message_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-append-msg",
            &manager,
            "append_message",
            json!({
                "message": {
                    "role": "user",
                    "content": "hello"
                }
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn session_set_model_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-set-model",
            &manager,
            "set_model",
            json!({
                "provider": "anthropic",
                "modelId": "claude-opus"
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn session_set_thinking_level_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-set-thinking",
            &manager,
            "setThinkingLevel",
            json!({ "level": "high" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn session_set_label_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-set-label",
            &manager,
            "setLabel",
            json!({
                "targetId": "entry-42",
                "label": "important"
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn session_set_label_requires_target_id() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "set_label",
            json!({ "label": "important" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

#[test]
fn session_set_label_null_label_clears() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "set_label",
            json!({ "targetId": "entry-99" }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        {
            let labels = session
                .labels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(labels.len(), 1);
            assert_eq!(labels[0].0, "entry-99");
            assert!(labels[0].1.is_none());
            drop(labels);
        }
    });
}

#[test]
fn session_dispatch_fails_without_session() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();

        let outcome = dispatch_hostcall_session("call-1", &manager, "get_name", json!({})).await;
        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

#[test]
fn session_model_control_via_session_dispatch() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        // setModel via events should persist to session.
        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setModel",
            json!({ "provider": "anthropic", "modelId": "claude-opus-4-5-20251101" }),
        )
        .await;

        // Verify session was updated.
        let (provider, model_id) = session
            .model
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(provider.as_deref(), Some("anthropic"));
        assert_eq!(model_id.as_deref(), Some("claude-opus-4-5-20251101"));

        // getModel via events should read from session.
        let outcome =
            dispatch_hostcall_events("call-2", &manager, &tools, "getModel", json!({})).await;
        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert_eq!(
            value.get("provider").and_then(Value::as_str),
            Some("anthropic")
        );
        assert_eq!(
            value.get("modelId").and_then(Value::as_str),
            Some("claude-opus-4-5-20251101")
        );
    });
}

#[test]
fn session_thinking_level_via_session_dispatch() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        // setThinkingLevel via events should persist to session.
        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "setThinkingLevel",
            json!({ "thinkingLevel": "low" }),
        )
        .await;

        // Verify session was updated.
        let level = session
            .thinking_level
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(level.as_deref(), Some("low"));

        // getThinkingLevel via events should read from session.
        let outcome =
            dispatch_hostcall_events("call-2", &manager, &tools, "getThinkingLevel", json!({}))
                .await;
        let value = match outcome {
            HostcallOutcome::Success(value) => value,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert_eq!(
            value.get("thinkingLevel").and_then(Value::as_str),
            Some("low")
        );
    });
}

// ========================================================================
// MockHostActions for sendMessage / sendUserMessage tests
// ========================================================================

pub(super) struct MockHostActions {
    pub(super) messages: std::sync::Mutex<Vec<ExtensionSendMessage>>,
    user_messages: std::sync::Mutex<Vec<ExtensionSendUserMessage>>,
    ai_requests: std::sync::Mutex<Vec<ExtensionAiCompletionRequest>>,
    ai_models: std::sync::Mutex<Value>,
    compactions: std::sync::Mutex<Vec<(Value, ExtensionCompactionOptions)>>,
}

impl MockHostActions {
    pub(super) fn new() -> Self {
        Self {
            messages: std::sync::Mutex::new(Vec::new()),
            user_messages: std::sync::Mutex::new(Vec::new()),
            ai_requests: std::sync::Mutex::new(Vec::new()),
            compactions: std::sync::Mutex::new(Vec::new()),
            ai_models: std::sync::Mutex::new(json!([
                {
                    "id": "mock-model",
                    "provider": "mock-provider",
                    "api": "mock-api"
                }
            ])),
        }
    }
}

#[async_trait]
impl ExtensionHostActions for MockHostActions {
    async fn send_message(
        &self,
        message: ExtensionSendMessage,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        self.messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(message);
        Ok(())
    }
    async fn send_user_message(
        &self,
        message: ExtensionSendUserMessage,
        _origin: Option<SessionActionOrigin>,
    ) -> Result<()> {
        self.user_messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(message);
        Ok(())
    }

    async fn complete_ai(&self, request: ExtensionAiCompletionRequest) -> Result<Value> {
        self.ai_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request);
        Ok(json!({
            "text": "mock completion",
            "provider": "mock-provider",
            "model": "mock-model"
        }))
    }

    async fn list_ai_models(&self) -> Result<Value> {
        Ok(self
            .ai_models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone())
    }

    async fn compact_session(
        &self,
        preparation: Value,
        options: ExtensionCompactionOptions,
    ) -> Result<Value> {
        self.compactions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((preparation, options));
        Ok(json!({ "summary": "host summary" }))
    }
}

#[test]
#[allow(clippy::significant_drop_tightening)]
fn events_compact_preserves_public_model_and_summary_options() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());
        let outcome = dispatch_hostcall_events(
            "compact-options",
            &manager,
            &tools,
            "compact",
            json!({
                "preparation": { "firstKeptEntryId": "keep" },
                "options": {
                    "model": { "provider": "summary-provider", "id": "summary-model" },
                    "customInstructions": "Preserve open work and decisions",
                    "thinkingLevel": "medium"
                }
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        let calls = actions.compactions.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0["firstKeptEntryId"], "keep");
        let options = &calls[0].1;
        assert_eq!(options.model.as_ref().unwrap().provider, "summary-provider");
        assert_eq!(options.model.as_ref().unwrap().id, "summary-model");
        assert_eq!(
            options.custom_instructions.as_deref(),
            Some("Preserve open work and decisions")
        );
        assert_eq!(
            options.thinking_level,
            Some(crate::model::ThinkingLevel::Medium)
        );
    });
}

#[test]
fn events_compact_rejects_invalid_or_host_owned_options_before_dispatch() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());
        for options in [
            json!({ "model": {
                "provider": "p", "id": "m", "baseUrl": "https://untrusted.invalid"
            } }),
            json!({ "model": { "provider": "", "id": "m" } }),
            json!({ "model": { "provider": "p", "id": 7 } }),
            json!({ "apiKey": "untrusted" }),
            json!({ "headers": { "authorization": "untrusted" } }),
            json!({ "env": {} }),
            json!({ "customInstructions": 7 }),
            json!({ "thinkingLevel": "unknown" }),
            json!([]),
        ] {
            let outcome = dispatch_hostcall_events(
                "compact-invalid",
                &manager,
                &tools,
                "compact",
                json!({ "preparation": {}, "options": options }),
            )
            .await;
            assert!(
                matches!(outcome, HostcallOutcome::Error { ref code, .. } if code == "invalid_request")
            );
        }
        for payload in [
            json!({ "preparation": {}, "apiKey": "untrusted" }),
            json!({ "preparation": {}, "model": { "provider": "p", "id": "m" } }),
            json!({ "preparation": {}, "request": {} }),
            json!({ "preparation": {}, "strategy": null, "request": {} }),
            json!({
                "preparation": {}, "strategy": "openai-responses-native",
                "request": {}, "options": { "thinkingLevel": "low" }
            }),
        ] {
            let outcome =
                dispatch_hostcall_events("compact-invalid", &manager, &tools, "compact", payload)
                    .await;
            assert!(
                matches!(outcome, HostcallOutcome::Error { ref code, .. } if code == "invalid_request")
            );
        }
        assert!(actions.compactions.lock().unwrap().is_empty());
    });
}

// ========================================================================
// sendMessage tests (bd-1rqs)
// ========================================================================

#[test]
fn events_send_message_dispatches_to_host_actions() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());
        let generation_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "sendMessage",
            json!({
                "message": {
                    "customType": "status-update",
                    "content": "Deployment succeeded",
                    "display": true,
                    "details": { "version": "1.2.3" }
                },
                "options": {
                    "deliverAs": "followUp",
                    "triggerTurn": true
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        let generation_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(generation_after, generation_before + 1);
        {
            let msgs = actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(msgs.len(), 1);
            assert_eq!(msgs[0].custom_type, "status-update");
            assert_eq!(msgs[0].content, "Deployment succeeded");
            assert!(msgs[0].display);
            assert!(msgs[0].trigger_turn);
            assert!(msgs[0].details.is_some());
            drop(msgs);
        }
    });
}

#[test]
fn events_send_message_requires_custom_type() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "sendMessage",
            json!({
                "message": {
                    "content": "No type here"
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        // No message should have been dispatched.
        assert!(
            actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
    });
}

#[test]
fn events_send_message_without_host_actions_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "sendMessage",
            json!({
                "message": {
                    "customType": "test",
                    "content": "hello"
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

// ========================================================================
// sendUserMessage tests (bd-1rqs)
// ========================================================================

#[test]
fn events_send_user_message_dispatches_to_host_actions() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());
        let generation_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "sendUserMessage",
            json!({
                "text": "Please review the PR",
                "options": {
                    "deliverAs": "steer"
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        let generation_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(generation_after, generation_before + 1);
        {
            let msgs = actions
                .user_messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(msgs.len(), 1);
            assert_eq!(msgs[0].text, "Please review the PR");
            drop(msgs);
        }
    });
}

#[test]
fn events_send_user_message_snake_case_alias_dispatches() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "send_user_message",
            json!({
                "text": "Please review the PR",
                "options": {
                    "deliver_as": "steer"
                }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        let msgs = actions
            .user_messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].text, "Please review the PR");
        drop(msgs);
    });
}

#[test]
fn events_send_user_message_empty_text_succeeds_noop() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "sendUserMessage",
            json!({ "text": "  " }),
        )
        .await;

        // Empty text returns Success(null) without dispatching.
        assert!(matches!(outcome, HostcallOutcome::Success(_)));
        assert!(
            actions
                .user_messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
    });
}

#[test]
fn events_complete_ai_dispatches_to_host_actions() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions.clone());

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "completeAi",
            json!({
                "model": { "id": "mock-model" },
                "context": [
                    { "role": "user", "content": "hello" }
                ],
                "options": { "maxTokens": 8 },
                "simple": false
            }),
        )
        .await;

        let HostcallOutcome::Success(value) = outcome else {
            panic!("expected completeAi success");
        };
        assert_eq!(value["text"], json!("mock completion"));

        let (request_len, model_id, content, simple) = {
            let requests = actions
                .ai_requests
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                requests.len(),
                requests.first().map(|request| request.model["id"].clone()),
                requests
                    .first()
                    .map(|request| request.context[0]["content"].clone()),
                requests.first().is_none_or(|request| request.simple),
            )
        };
        assert_eq!(request_len, 1);
        assert_eq!(model_id, Some(json!("mock-model")));
        assert_eq!(content, Some(json!("hello")));
        assert!(!simple);
    });
}

#[test]
fn events_get_models_dispatches_to_host_actions() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let actions = Arc::new(MockHostActions::new());
        manager.set_host_actions(actions);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "getModels", json!({})).await;

        let HostcallOutcome::Success(value) = outcome else {
            panic!("expected getModels success");
        };
        assert_eq!(value[0]["id"], json!("mock-model"));
        assert_eq!(value[0]["provider"], json!("mock-provider"));
    });
}

#[test]
fn events_get_models_without_host_actions_fails_closed() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "getModels", json!({})).await;

        assert!(matches!(
            outcome,
            HostcallOutcome::Error { code, .. } if code == "denied"
        ));
    });
}

// ========================================================================
// appendEntry tests (bd-1rqs)
// ========================================================================

#[test]
fn session_append_entry_dispatches_to_session() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "append_entry",
            json!({
                "customType": "bookmark",
                "data": { "line": 42, "file": "main.rs" }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
    });
}

#[test]
fn session_append_entry_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_session(
            "call-1",
            &manager,
            "append_entry",
            json!({
                "customType": "bookmark",
                "data": { "line": 42, "file": "main.rs" }
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn events_append_entry_dispatches_to_session() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "appendEntry",
            json!({
                "customType": "annotation",
                "data": { "note": "refactor candidate" }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));
    });
}

#[test]
fn events_append_entry_invalidates_ctx_cache_generation() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let gen_before = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "appendEntry",
            json!({
                "customType": "annotation",
                "data": { "note": "ctx bump expected" }
            }),
        )
        .await;
        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let gen_after = manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ctx_generation;
        assert_eq!(gen_after, gen_before + 1);
    });
}

#[test]
fn events_append_entry_without_session_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&["read"], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "appendEntry",
            json!({
                "customType": "annotation",
                "data": { "note": "test" }
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

#[test]
fn session_unknown_op_returns_error() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let session = Arc::new(MockSession::new());
        manager.set_session(session.clone());

        let outcome =
            dispatch_hostcall_session("call-1", &manager, "nonexistent_op", json!({})).await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

// --- registerFlag hostcall tests ---

#[test]
fn register_flag_via_hostcall() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({
                "name": "verbose",
                "description": "Enable verbose output",
                "type": "boolean",
                "default": false
            }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Success(_)));

        let flags = manager.list_flags();
        assert_eq!(flags.len(), 1);
        assert_eq!(
            flags[0].get("name").and_then(Value::as_str),
            Some("verbose")
        );
        assert_eq!(
            flags[0].get("type").and_then(Value::as_str),
            Some("boolean")
        );
    });
}

#[test]
fn register_flag_missing_name_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({ "description": "No name" }),
        )
        .await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
        if let HostcallOutcome::Error { code, message } = outcome {
            assert_eq!(code, "invalid_request");
            assert!(message.contains("name is required"));
        }
    });
}

#[test]
fn register_flag_dedup_last_write_wins() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "flag-a", "type": "string", "default": "v1" }),
        )
        .await;

        dispatch_hostcall_events(
            "call-2",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "flag-a", "type": "string", "default": "v2" }),
        )
        .await;

        let flags = manager.list_flags();
        assert_eq!(flags.len(), 1);
        assert_eq!(flags[0].get("default").and_then(Value::as_str), Some("v2"));
    });
}

#[test]
fn get_flag_returns_registered_flag() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "registerFlag",
            json!({ "name": "output-dir", "type": "string", "default": "/tmp" }),
        )
        .await;

        let outcome = dispatch_hostcall_events(
            "call-2",
            &manager,
            &tools,
            "getFlag",
            json!({ "name": "output-dir" }),
        )
        .await;

        let val = match outcome {
            HostcallOutcome::Success(val) => val,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert_eq!(val.get("name").and_then(Value::as_str), Some("output-dir"));
        assert_eq!(val.get("type").and_then(Value::as_str), Some("string"));
    });
}

#[test]
fn get_flag_missing_name_fails() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome =
            dispatch_hostcall_events("call-1", &manager, &tools, "getFlag", json!({})).await;

        assert!(matches!(outcome, HostcallOutcome::Error { .. }));
    });
}

#[test]
fn get_flag_unknown_returns_null() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        let outcome = dispatch_hostcall_events(
            "call-1",
            &manager,
            &tools,
            "getFlag",
            json!({ "name": "nonexistent" }),
        )
        .await;

        let val = match outcome {
            HostcallOutcome::Success(val) => val,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success with null, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success with null, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        assert!(val.is_null());
    });
}

#[test]
fn list_flags_hostcall_returns_all() {
    asupersync::test_utils::run_test(|| async {
        let manager = ExtensionManager::new();
        let tools = crate::tools::ToolRegistry::new(&[], Path::new("."), None);

        for flag_name in ["alpha", "beta", "gamma"] {
            dispatch_hostcall_events(
                "call-1",
                &manager,
                &tools,
                "registerFlag",
                json!({ "name": flag_name, "type": "string" }),
            )
            .await;
        }

        let outcome =
            dispatch_hostcall_events("call-2", &manager, &tools, "listFlags", json!({})).await;

        let val = match outcome {
            HostcallOutcome::Success(val) => val,
            HostcallOutcome::Error { code, message } => {
                unreachable!("expected success, got error {code}: {message}");
            }
            HostcallOutcome::StreamChunk {
                sequence,
                chunk,
                is_final,
            } => {
                unreachable!(
                    "expected success, got stream chunk seq={sequence} final={is_final}: {chunk}"
                );
            }
        };
        let arr = val.as_array().expect("expected array");
        assert_eq!(arr.len(), 3);
    });
}

// --- provider_has_stream_simple tests ---

#[test]
fn provider_has_stream_simple_detects_flag() {
    let manager = ExtensionManager::new();
    manager.register_provider(json!({
        "id": "custom-provider",
        "api": "openai-completions",
        "hasStreamSimple": true,
    }));

    assert!(manager.provider_has_stream_simple("custom-provider"));
    assert!(!manager.provider_has_stream_simple("nonexistent"));
}

#[test]
fn provider_has_stream_simple_false_when_not_set() {
    let manager = ExtensionManager::new();
    manager.register_provider(json!({
        "id": "standard-provider",
        "api": "openai-completions",
    }));

    assert!(!manager.provider_has_stream_simple("standard-provider"));
}

#[test]
fn provider_has_stream_simple_empty_id_returns_false() {
    let manager = ExtensionManager::new();
    manager.register_provider(json!({
        "id": "custom-provider",
        "api": "openai-completions",
        "hasStreamSimple": true,
    }));

    assert!(!manager.provider_has_stream_simple(""));
    assert!(!manager.provider_has_stream_simple("  "));
}

#[test]
fn issued_provider_stream_ids_require_canonical_in_range_sequence() {
    let shards = JsRuntimeShardSet {
        next_provider_stream_id: 3,
        ..JsRuntimeShardSet::default()
    };

    assert!(shards.provider_stream_id_was_issued("provider-stream-1"));
    assert!(shards.provider_stream_id_was_issued("provider-stream-3"));
    assert!(!shards.provider_stream_id_was_issued("provider-stream-0"));
    assert!(!shards.provider_stream_id_was_issued("provider-stream-01"));
    assert!(!shards.provider_stream_id_was_issued("provider-stream-4"));
    assert!(!shards.provider_stream_id_was_issued("unrelated-stream-1"));
}

// --- streamSimple JS runtime integration tests ---

#[allow(clippy::too_many_lines)]
async fn provider_cancellation_runtime(
    directory: &Path,
) -> (
    ExtensionManager,
    JsExtensionRuntimeHandle,
    Arc<MockHostActions>,
) {
    let manager = ExtensionManager::new();
    let actions = Arc::new(MockHostActions::new());
    manager.set_host_actions(actions.clone());
    let provider_directory = directory.join("provider");
    let peer_directory = directory.join("peer");
    std::fs::create_dir_all(&provider_directory).expect("provider directory");
    std::fs::create_dir_all(&peer_directory).expect("peer directory");
    let provider_entry = provider_directory.join("index.mjs");
    let peer_entry = peer_directory.join("index.mjs");
    std::fs::write(
        &provider_entry,
        r#"
        export default function init(pi) {
            let nextCalls = 0, returnCalls = 0, aborts = 0;
            pi.registerCommand("provider-counts", {
                handler: () => ({ nextCalls, returnCalls, aborts }),
            });
            pi.registerProvider("cancellation-provider", {
                api: "openai-completions",
                baseUrl: "https://not-used.example.com",
                models: [{ id: "cancel-model", name: "Cancel Model" }],
                streamSimple(_model, _context, options) {
                    if (options.mode === "factory-loop") {
                        while (true) {}
                    }
                    if (options.mode === "iterator-getter-loop") {
                        return {
                            next() { return { done: true }; },
                            get [Symbol.asyncIterator]() { while (true) {} },
                        };
                    }
                    if (options.mode === "promise-start") {
                        return Promise.resolve({ next() { return { done: true }; } });
                    }
                    options.signal.addEventListener("abort", () => { aborts++; });
                    const iterator = {
                        next() {
                            nextCalls++;
                            pi.sendMessage({ customType: "provider-next", content: "waiting" });
                            if (options.mode === "readable") {
                                return { done: false, value: {
                                    chunk: nextCalls, aborted: options.signal.aborted,
                                } };
                            }
                            if (options.mode === "rejected-next") {
                                return Promise.reject(new Error("natural next failure"));
                            }
                            return new Promise((_resolve, reject) => {
                                if (options.mode === "cooperative") {
                                    options.signal.addEventListener("abort", () => {
                                        reject(new Error("provider aborted"));
                                    });
                                }
                            });
                        },
                        return() {
                            returnCalls++;
                            pi.sendMessage({ customType: "provider-return", content: "returned" });
                            if (options.mode === "rejected-next") return new Promise(() => {});
                            return { done: true };
                        },
                        [Symbol.asyncIterator]() { return this; },
                    };
                    if (options.mode === "created-start") {
                        pi.sendMessage({ customType: "provider-created", content: "created" });
                    }
                    return iterator;
                },
            });
        }
        "#,
    )
    .expect("provider fixture");
    std::fs::write(
        &peer_entry,
        r#"
        export default function init(pi) {
            pi.registerCommand("healthy-provider-peer", { handler: () => ({ ready: true }) });
        }
        "#,
    )
    .expect("peer fixture");
    let js_runtime = JsExtensionRuntimeHandle::start(
        PiJsRuntimeConfig {
            cwd: directory.display().to_string(),
            limits: crate::extensions_js::PiJsRuntimeLimits {
                interrupt_budget: None,
                ..Default::default()
            },
            ..Default::default()
        },
        Arc::new(ToolRegistry::new(&[], directory, None)),
        manager.clone(),
    )
    .await
    .expect("start runtime");
    manager.set_js_runtime(js_runtime.clone());
    manager
        .load_js_extensions(vec![
            JsExtensionLoadSpec::from_entry_path(&provider_entry).expect("provider spec"),
            JsExtensionLoadSpec::from_entry_path(&peer_entry).expect("peer spec"),
        ])
        .await
        .expect("load provider and independent peer");
    (manager, js_runtime, actions)
}

async fn provider_cancellation_fixture(
    directory: &Path,
    mode: &str,
) -> (
    ExtensionManager,
    JsExtensionRuntimeHandle,
    Arc<MockHostActions>,
    String,
) {
    let (manager, js_runtime, actions) = provider_cancellation_runtime(directory).await;
    let stream_id = js_runtime
        .provider_stream_simple_start(
            "cancellation-provider".to_string(),
            json!({"id": "cancel-model"}),
            json!({"messages": []}),
            json!({"mode": mode}),
            5_000,
        )
        .await
        .expect("start provider");
    (manager, js_runtime, actions, stream_id)
}

async fn wait_for_provider_message(actions: &MockHostActions, custom_type: &str) {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if actions
            .messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .any(|message| message.custom_type == custom_type)
        {
            return;
        }
        assert!(Instant::now() < deadline, "{custom_type} never arrived");
        extension_wait_cooperate(deadline).await;
    }
}

async fn wait_for_provider_next(actions: &MockHostActions) {
    wait_for_provider_message(actions, "provider-next").await;
}

async fn wait_for_provider_start(actor: &JsActorLifecycle) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !actor.provider_start_entered.load(StdOrdering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "provider start was never admitted"
        );
        extension_wait_cooperate(deadline).await;
    }
}

async fn provider_fixture_command(
    runtime: &JsExtensionRuntimeHandle,
    command: &str,
) -> Result<Value> {
    runtime
        .execute_command(
            command.to_string(),
            String::new(),
            Arc::new(json!({})),
            1_000,
        )
        .await
}

async fn assert_provider_start_quarantines_only_its_owner(
    runtime: &JsExtensionRuntimeHandle,
    mode: &str,
) {
    assert_eq!(
        provider_fixture_command(runtime, "healthy-provider-peer")
            .await
            .expect("interrupted provider start must release the actor"),
        json!({"ready": true}),
        "peer after {mode}",
    );
    let error = provider_fixture_command(runtime, "provider-counts")
        .await
        .expect_err("an interrupted factory or iterator getter cannot keep executing");
    assert!(error.to_string().contains("quarantined"), "{mode}: {error}");
}

#[test]
fn dropping_provider_start_interrupts_factory_and_iterator_getter_loops() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        for mode in ["factory-loop", "iterator-getter-loop"] {
            let directory = tempdir().expect("tempdir");
            let (manager, js, _actions) = provider_cancellation_runtime(directory.path()).await;
            let actor = js.actor_lifecycle.upgrade().expect("live actor");
            let mut start = Box::pin(js.provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": mode}),
                30_000,
            ));
            assert!(futures::poll!(start.as_mut()).is_pending());
            wait_for_provider_start(&actor).await;
            drop(start);
            assert_provider_start_quarantines_only_its_owner(&js, mode).await;
            assert!(manager.shutdown(Duration::from_secs(2)).await);
        }
    });
}

#[test]
fn provider_start_deadline_interrupts_factory_and_iterator_getter_loops() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        for mode in ["factory-loop", "iterator-getter-loop"] {
            let directory = tempdir().expect("tempdir");
            let (manager, js, _actions) = provider_cancellation_runtime(directory.path()).await;
            let actor = js.actor_lifecycle.upgrade().expect("live actor");
            let mut start = Box::pin(js.provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": mode}),
                500,
            ));
            assert!(futures::poll!(start.as_mut()).is_pending());
            wait_for_provider_start(&actor).await;
            let error = timeout(wall_now(), Duration::from_secs(2), start)
                .await
                .expect("provider start must obey its own deadline")
                .expect_err("synchronous provider code cannot outlive the start deadline");
            assert!(
                error.to_string().contains("timed out") || error.to_string().contains("deadline"),
                "{mode}: {error}",
            );
            assert_provider_start_quarantines_only_its_owner(&js, mode).await;
            assert!(manager.shutdown(Duration::from_secs(2)).await);
        }
    });
}

#[test]
fn actor_stop_interrupts_provider_factory_and_iterator_getter_loops() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        for mode in ["factory-loop", "iterator-getter-loop"] {
            let directory = tempdir().expect("tempdir");
            let (manager, js, _actions) = provider_cancellation_runtime(directory.path()).await;
            let actor = js.actor_lifecycle.upgrade().expect("live actor");
            let mut start = Box::pin(js.provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": mode}),
                30_000,
            ));
            assert!(futures::poll!(start.as_mut()).is_pending());
            wait_for_provider_start(&actor).await;
            actor.stop();
            assert!(
                js.shutdown(Duration::from_secs(1)).await,
                "actor stop must interrupt active {mode} before the queued shutdown command",
            );
            assert!(
                timeout(wall_now(), Duration::from_secs(1), start)
                    .await
                    .expect("stopped actor must settle the start caller")
                    .is_err(),
                "stopped {mode} cannot publish a successful route",
            );
            assert!(manager.shutdown(Duration::from_secs(1)).await);
        }
    });
}

#[test]
fn provider_start_rejects_promise_factories_and_success_keeps_the_route_readable() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, _actions) = provider_cancellation_runtime(directory.path()).await;
        let error = js
            .provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": "promise-start"}),
                1_000,
            )
            .await
            .expect_err("the factory must return an iterator directly");
        assert!(error.to_string().contains("async iterator"), "{error}");
        let stream_id = js
            .provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": "readable"}),
                1_000,
            )
            .await
            .expect("a rejected factory leaves its owner usable");
        for chunk in [1, 2] {
            assert_eq!(
                js.provider_stream_simple_next(stream_id.clone(), 1_000)
                    .await
                    .expect("successful start guard must not cancel the published route"),
                Some(json!({"chunk": chunk, "aborted": false})),
            );
        }
        assert_eq!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect("readable provider owner"),
            json!({"nextCalls": 2, "returnCalls": 0, "aborts": 0}),
        );
        js.provider_stream_simple_cancel(stream_id, 1_000)
            .await
            .expect("release successful stream");
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn abandoned_provider_start_releases_a_created_iterator_once() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions) = provider_cancellation_runtime(directory.path()).await;
        let actor = js.actor_lifecycle.upgrade().expect("live actor");
        let cancelled = Arc::new(AtomicBool::new(false));
        let invocation = JsEventInvocationGuard(Arc::clone(&cancelled));
        actor.register_provider_start(&cancelled);
        let (reply, receiver) = oneshot::channel();
        let cx = Cx::for_request();
        // Keep the reply unconsumed even if the actor has already returned its
        // ID. Either task recovery or the handoff guard must own the iterator.
        js.sender
            .send(
                &cx,
                JsRuntimeCommand::ProviderStreamSimpleStart {
                    kind: JsProviderStreamKind::Assistant,
                    provider_id: "cancellation-provider".to_string(),
                    model: json!({"id": "cancel-model"}),
                    context: json!({"messages": []}),
                    options: json!({"mode": "created-start"}),
                    origin: None,
                    timeout_ms: 30_000,
                    deadline: js_runtime_request_deadline(30_000),
                    cancelled: Arc::clone(&cancelled),
                    guard: JsProviderStreamStartGuard {
                        runtime: js.clone(),
                        stream_id: None,
                    },
                    reply,
                },
            )
            .await
            .expect("enqueue a start whose result remains unclaimed");
        wait_for_provider_message(&actions, "provider-created").await;
        drop(receiver);
        drop(invocation);
        wait_for_provider_message(&actions, "provider-return").await;
        assert_eq!(
            provider_fixture_command(&js, "healthy-provider-peer")
                .await
                .expect("created-iterator cleanup releases the actor"),
            json!({"ready": true}),
        );
        assert_eq!(
            actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|message| message.custom_type == "provider-return")
                .count(),
            1,
            "recovery and reply abandonment must not both call iterator.return",
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn stream_simple_cancel_interrupts_first_byte_and_returns_once() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "cooperative").await;
        let mut next = Box::pin(js.provider_stream_simple_next(stream_id.clone(), 30_000));
        assert!(futures::poll!(next.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        let duplicate = js
            .provider_stream_simple_next(stream_id.clone(), 1_000)
            .await
            .expect_err("a second next must not replace the admitted cancellation flag");
        assert!(duplicate.to_string().contains("Concurrent"));
        js.provider_stream_simple_cancel(stream_id.clone(), 1_000)
            .await
            .expect("cancel before first byte");
        assert!(
            next.await
                .expect_err("cancelled next")
                .to_string()
                .contains("cancel")
        );
        js.provider_stream_simple_cancel(stream_id.clone(), 1_000)
            .await
            .expect("repeated cancellation is idempotent");
        assert_eq!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect("provider remains healthy"),
            json!({"nextCalls": 1, "returnCalls": 1, "aborts": 1}),
        );
        assert_eq!(
            js.provider_stream_simple_next(stream_id, 1_000)
                .await
                .expect("retired stream"),
            None,
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn dropping_provider_next_releases_actor_and_cleans_the_iterator() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "cooperative").await;
        let mut next = Box::pin(js.provider_stream_simple_next(stream_id.clone(), 30_000));
        assert!(futures::poll!(next.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        drop(next);
        assert_eq!(
            provider_fixture_command(&js, "healthy-provider-peer")
                .await
                .expect("actor released promptly"),
            json!({"ready": true}),
        );
        assert_eq!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect("cooperative cleanup"),
            json!({"nextCalls": 1, "returnCalls": 1, "aborts": 1}),
        );
        assert_eq!(
            js.provider_stream_simple_next(stream_id, 1_000)
                .await
                .expect("retired route"),
            None,
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn dropping_queued_provider_next_does_not_enter_the_iterator() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions, first_id) =
            provider_cancellation_fixture(directory.path(), "cooperative").await;
        let second_id = js
            .provider_stream_simple_start(
                "cancellation-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({"mode": "cooperative"}),
                5_000,
            )
            .await
            .expect("second route");
        let mut first = Box::pin(js.provider_stream_simple_next(first_id.clone(), 30_000));
        assert!(futures::poll!(first.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        let mut queued = Box::pin(js.provider_stream_simple_next(second_id.clone(), 30_000));
        assert!(futures::poll!(queued.as_mut()).is_pending());
        drop(queued);
        js.provider_stream_simple_cancel(first_id, 1_000)
            .await
            .expect("release active next");
        assert!(first.await.is_err());
        assert_eq!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect("queued cancellation drained"),
            json!({"nextCalls": 1, "returnCalls": 2, "aborts": 2}),
        );
        assert_eq!(
            js.provider_stream_simple_next(second_id, 1_000)
                .await
                .expect("queued route retired"),
            None,
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn provider_next_timeout_uses_a_fresh_cooperative_cleanup_budget() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "cooperative").await;
        let mut next = Box::pin(js.provider_stream_simple_next(stream_id, 200));
        assert!(futures::poll!(next.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        let error = next.await.expect_err("first-byte deadline");
        assert!(error.to_string().contains("timed out") || error.to_string().contains("deadline"));
        assert_eq!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect("expired read still cleans up"),
            json!({"nextCalls": 1, "returnCalls": 1, "aborts": 1}),
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn provider_cancel_requires_next_settlement_and_quarantines_only_its_shard() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "uncooperative").await;
        let mut next = Box::pin(js.provider_stream_simple_next(stream_id.clone(), 30_000));
        assert!(futures::poll!(next.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        let error = js
            .provider_stream_simple_cancel(stream_id.clone(), 1_000)
            .await
            .expect_err("return alone cannot settle an uncooperative next");
        assert!(error.to_string().contains("quarantined"));
        assert!(next.await.is_err());
        let retry = js
            .provider_stream_simple_cancel(stream_id, 1_000)
            .await
            .expect_err("failed cleanup must retain its pending-next proof");
        assert!(retry.to_string().contains("quarantined"));
        assert_eq!(
            provider_fixture_command(&js, "healthy-provider-peer")
                .await
                .expect("independent shard remains usable"),
            json!({"ready": true}),
        );
        assert!(
            provider_fixture_command(&js, "provider-counts")
                .await
                .expect_err("provider shard quarantined")
                .to_string()
                .contains("quarantined")
        );
        assert_eq!(
            actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|message| message.custom_type == "provider-return")
                .count(),
            1,
            "cleanup retries must not call iterator.return twice",
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn natural_provider_next_error_cannot_hide_behind_a_hanging_return() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (manager, js, _actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "rejected-next").await;
        let error = timeout(
            wall_now(),
            Duration::from_secs(1),
            js.provider_stream_simple_next(stream_id.clone(), 30_000),
        )
        .await
        .expect("next rejection must promptly enter bounded cleanup")
        .expect_err("hanging return quarantines its shard");
        assert!(error.to_string().contains("natural next failure"));
        assert!(error.to_string().contains("quarantined"));
        assert!(
            js.provider_stream_simple_cancel(stream_id, 1_000)
                .await
                .is_err()
        );
        assert_eq!(
            provider_fixture_command(&js, "healthy-provider-peer")
                .await
                .expect("peer after hanging return"),
            json!({"ready": true}),
        );
        assert!(manager.shutdown(Duration::from_secs(2)).await);
    });
}

#[test]
fn actor_shutdown_interrupts_pending_provider_next() {
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let directory = tempdir().expect("tempdir");
        let (_manager, js, actions, stream_id) =
            provider_cancellation_fixture(directory.path(), "cooperative").await;
        let mut next = Box::pin(js.provider_stream_simple_next(stream_id, 30_000));
        assert!(futures::poll!(next.as_mut()).is_pending());
        wait_for_provider_next(&actions).await;
        assert!(
            js.shutdown(Duration::from_secs(1)).await,
            "stop must reach the active next outside the command queue"
        );
        assert!(next.await.is_err());
        assert_eq!(
            actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|message| message.custom_type == "provider-return")
                .count(),
            1,
        );
    });
}

#[test]
fn stream_simple_yields_chunks_in_order() {
    let manager = ExtensionManager::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let entry_path = dir.path().join("ext.mjs");
        std::fs::write(
            &entry_path,
            r#"
                export default function init(pi) {
                    pi.registerProvider("stream-test", {
                        api: "openai-completions",
                        baseUrl: "https://not-used.example.com",
                        models: [{ id: "test-model", name: "Test Model" }],
                        streamSimple: async function*(model, context, options) {
                            yield "Hello";
                            yield " ";
                            yield "World";
                        }
                    });
                }
                "#,
        )
        .expect("write extension entry");

        let tools = Arc::new(crate::tools::ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime.clone());

        let spec = JsExtensionLoadSpec::from_entry_path(&entry_path).expect("load spec");
        manager
            .load_js_extensions(vec![spec])
            .await
            .expect("load extension");

        assert!(manager.provider_has_stream_simple("stream-test"));

        let stream_id = js_runtime
            .provider_stream_simple_start(
                "stream-test".to_string(),
                json!({"id": "test-model"}),
                json!({"messages": []}),
                json!({}),
                30_000,
            )
            .await
            .expect("start stream");

        let mut chunks = Vec::new();
        while let Some(val) = js_runtime
            .provider_stream_simple_next(stream_id.clone(), 30_000)
            .await
            .expect("next")
        {
            chunks.push(val.as_str().unwrap_or_default().to_string());
        }

        assert_eq!(chunks, vec!["Hello", " ", "World"]);
    });
}

#[test]
fn stream_simple_error_in_js_propagates() {
    let manager = ExtensionManager::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let entry_path = dir.path().join("ext.mjs");
        std::fs::write(
            &entry_path,
            r#"
                export default function init(pi) {
                    pi.registerProvider("error-provider", {
                        api: "openai-completions",
                        baseUrl: "https://not-used.example.com",
                        models: [{ id: "err-model", name: "Error Model" }],
                        streamSimple: async function*(model, context, options) {
                            yield "partial";
                            throw new Error("stream explosion");
                        }
                    });
                }
                "#,
        )
        .expect("write extension entry");

        let tools = Arc::new(crate::tools::ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime.clone());

        let spec = JsExtensionLoadSpec::from_entry_path(&entry_path).expect("load spec");
        manager
            .load_js_extensions(vec![spec])
            .await
            .expect("load extension");

        let stream_id = js_runtime
            .provider_stream_simple_start(
                "error-provider".to_string(),
                json!({"id": "err-model"}),
                json!({"messages": []}),
                json!({}),
                30_000,
            )
            .await
            .expect("start stream");

        // First chunk should succeed.
        let first = js_runtime
            .provider_stream_simple_next(stream_id.clone(), 30_000)
            .await
            .expect("first next");
        assert!(first.is_some());
        assert_eq!(first.unwrap().as_str().unwrap_or_default(), "partial");

        // Second call should fail with the JS error.
        let result = js_runtime
            .provider_stream_simple_next(stream_id.clone(), 30_000)
            .await;
        assert!(result.is_err(), "expected error from JS throw");
    });
}

#[test]
fn provider_stream_cleanup_retains_route_until_inner_cleanup_succeeds() {
    let stream_id = "provider-stream-1";
    let mut shards = JsRuntimeShardSet::default();
    shards.provider_stream_routes.insert(
        stream_id.to_string(),
        JsProviderStreamRoute {
            shard_index: 0,
            inner_stream_id: "inner-stream-1".to_string(),
            origin: None,
            control: Arc::new(JsProviderStreamControl::default()),
        },
    );

    let cleanup_error = shards
        .finish_provider_stream_cleanup(
            stream_id,
            Err(Error::extension("injected cleanup failure")),
        )
        .expect_err("failed cleanup must remain visible to the caller");
    assert!(
        cleanup_error
            .to_string()
            .contains("injected cleanup failure")
    );
    assert!(
        shards.provider_stream_routes.contains_key(stream_id),
        "failed cleanup must retain the only route available for retry"
    );

    shards
        .finish_provider_stream_cleanup(stream_id, Ok(()))
        .expect("successful retry");
    assert!(
        !shards.provider_stream_routes.contains_key(stream_id),
        "the route should retire only after confirmed inner cleanup"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn stream_simple_cancel_stops_iteration() {
    let manager = ExtensionManager::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let entry_path = dir.path().join("ext.mjs");
        std::fs::write(
            &entry_path,
            r#"
                export default function init(pi) {
                    pi.registerProvider("cancel-provider", {
                        api: "openai-completions",
                        baseUrl: "https://not-used.example.com",
                        models: [{ id: "cancel-model", name: "Cancel Model" }],
                        streamSimple: async function*(model, context, options) {
                            yield "chunk-1";
                            yield "chunk-2";
                            yield "chunk-3";
                            yield "chunk-4";
                        }
                    });
                }
                "#,
        )
        .expect("write extension entry");

        let tools = Arc::new(crate::tools::ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime.clone());

        let spec = JsExtensionLoadSpec::from_entry_path(&entry_path).expect("load spec");
        manager
            .load_js_extensions(vec![spec])
            .await
            .expect("load extension");

        let stream_id = js_runtime
            .provider_stream_simple_start(
                "cancel-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({}),
                30_000,
            )
            .await
            .expect("start stream");

        // Read first chunk.
        let first = js_runtime
            .provider_stream_simple_next(stream_id.clone(), 30_000)
            .await
            .expect("first next");
        assert!(first.is_some());

        // Cancel the stream.
        js_runtime
            .provider_stream_simple_cancel(stream_id.clone(), 30_000)
            .await
            .expect("cancel");

        // After cancel, next should return done.
        let after_cancel = js_runtime
            .provider_stream_simple_next(stream_id, 30_000)
            .await
            .expect("next after cancel");
        assert!(after_cancel.is_none(), "expected None after cancellation");

        // Cancellation remains resource cleanup even when the request/reply
        // caller disappears before the actor handles the command.
        let abandoned_stream_id = js_runtime
            .provider_stream_simple_start(
                "cancel-provider".to_string(),
                json!({"id": "cancel-model"}),
                json!({"messages": []}),
                json!({}),
                30_000,
            )
            .await
            .expect("start stream for abandoned cancel");
        let first = js_runtime
            .provider_stream_simple_next(abandoned_stream_id.clone(), 30_000)
            .await
            .expect("first next before abandoned cancel");
        assert!(first.is_some());

        let cx = Cx::for_request();
        let (abandoned_reply, abandoned_receiver) = oneshot::channel();
        drop(abandoned_receiver);
        js_runtime
            .sender
            .send(
                &cx,
                JsRuntimeCommand::ProviderStreamSimpleCancel {
                    stream_id: abandoned_stream_id.clone(),
                    timeout_ms: 30_000,
                    deadline: js_runtime_request_deadline(30_000),
                    reply: Some(abandoned_reply),
                },
            )
            .await
            .expect("enqueue abandoned cancel");
        let _ = js_runtime
            .get_registered_tools()
            .await
            .expect("actor ordering barrier");

        let after_abandoned_cancel = js_runtime
            .provider_stream_simple_next(abandoned_stream_id, 30_000)
            .await
            .expect("next after abandoned cancel");
        assert!(
            after_abandoned_cancel.is_none(),
            "abandoned cancel must still retire the provider route"
        );

        let unknown = js_runtime
            .provider_stream_simple_next("provider-stream-999".to_string(), 30_000)
            .await
            .expect_err("never-issued stream id should remain an error");
        assert!(
            unknown
                .to_string()
                .contains("Unknown extension provider stream: provider-stream-999"),
            "unexpected unknown-stream error: {unknown}"
        );
    });
}

#[test]
fn isolated_runtime_cold_reload_calls_return_on_active_provider_iterators() {
    let manager = ExtensionManager::new();
    let actions = Arc::new(MockHostActions::new());
    manager.set_host_actions(actions.clone());
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
            let dir = tempdir().expect("tempdir");
            let old_dir = dir.path().join("old-provider");
            let new_dir = dir.path().join("replacement");
            std::fs::create_dir_all(&old_dir).expect("mkdir old provider");
            std::fs::create_dir_all(&new_dir).expect("mkdir replacement");
            let old_entry = old_dir.join("index.mjs");
            std::fs::write(
                &old_entry,
                r#"
                    export default function init(pi) {
                      pi.registerProvider("reload-cleanup-provider", {
                        api: "openai-completions",
                        baseUrl: "https://not-used.example.com",
                        models: [{ id: "cleanup-model", name: "Cleanup Model" }],
                        streamSimple: async function*() {
                          try {
                            yield "first";
                            yield "second";
                          } finally {
                            pi.sendMessage({ customType: "provider-return", content: "return-called" });
                          }
                        },
                      });
                    }
                    "#
            )
            .expect("write old provider extension");
            let new_entry = new_dir.join("index.mjs");
            std::fs::write(&new_entry, "export default function init(_pi) {}")
                .expect("write replacement extension");

            let tools = Arc::new(ToolRegistry::new(&[], dir.path(), None));
            let js_runtime = JsExtensionRuntimeHandle::start(
                PiJsRuntimeConfig {
                    cwd: dir.path().display().to_string(),
                    ..Default::default()
                },
                Arc::clone(&tools),
                manager.clone(),
            )
            .await
            .expect("start js runtime");
            manager.set_js_runtime(js_runtime.clone());

            let old_spec = JsExtensionLoadSpec::from_entry_path(&old_entry).expect("old spec");
            manager
                .load_js_extensions(vec![old_spec])
                .await
                .expect("load old provider");
            let stream_id = js_runtime
                .provider_stream_simple_start(
                    "reload-cleanup-provider".to_string(),
                    json!({"id": "cleanup-model"}),
                    json!({"messages": []}),
                    json!({}),
                    30_000,
                )
                .await
                .expect("start active provider stream");
            assert_eq!(
                js_runtime
                    .provider_stream_simple_next(stream_id, 30_000)
                    .await
                    .expect("first provider chunk"),
                Some(Value::String("first".to_string()))
            );
            assert!(
                actions
                    .messages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty(),
                "iterator must remain active before reload"
            );

            let new_spec = JsExtensionLoadSpec::from_entry_path(&new_entry).expect("new spec");
            manager
                .load_js_extensions(vec![new_spec])
                .await
                .expect("cold replacement load");
            {
                let messages = actions
                    .messages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert_eq!(messages.len(), 1, "reload must invoke iterator.return()");
                assert_eq!(messages[0].custom_type, "provider-return");
                assert_eq!(messages[0].content, "return-called");
            }

            assert!(manager.shutdown(Duration::from_secs(3)).await);
        });
}

#[test]
fn isolated_runtime_provider_collision_cancels_inner_and_quarantines_shard() {
    let manager = ExtensionManager::new();
    let actions = Arc::new(MockHostActions::new());
    manager.set_host_actions(actions.clone());
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let (provider_entry, command_entry) = create_provider_collision_fixture(dir.path());

        let tools = Arc::new(ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime.clone());
        let provider_spec =
            JsExtensionLoadSpec::from_entry_path(&provider_entry).expect("provider extension spec");
        let command_spec =
            JsExtensionLoadSpec::from_entry_path(&command_entry).expect("command extension spec");
        manager
            .load_js_extensions(vec![provider_spec, command_spec])
            .await
            .expect("load collision scenario");

        let err = js_runtime
            .provider_stream_simple_start(
                "collision-provider".to_string(),
                json!({"id": "collision-model"}),
                json!({"messages": []}),
                json!({}),
                5_000,
            )
            .await
            .expect_err("dynamic cross-shard route collision must reject start");
        assert!(
            err.to_string().contains("quarantined")
                && err.to_string().contains("command name collision"),
            "unexpected collision error: {err}"
        );
        {
            let messages = actions
                .messages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(messages.len(), 1, "collision must invoke iterator.return()");
            assert_eq!(messages[0].custom_type, "provider-return");
            assert_eq!(messages[0].content, "return-called");
        }

        let retry = js_runtime
            .provider_stream_simple_start(
                "collision-provider".to_string(),
                json!({"id": "collision-model"}),
                json!({"messages": []}),
                json!({}),
                5_000,
            )
            .await
            .expect_err("quarantined provider shard must reject before invocation");
        assert!(retry.to_string().contains("quarantined"));

        assert!(manager.shutdown(Duration::from_secs(3)).await);
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn runtime_command_publication_fences_stale_actors_preserves_host_overrides_and_ignores_compat_stubs()
 {
    let manager = ExtensionManager::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let ext_a_dir = dir.path().join("ext-a");
        let ext_b_dir = dir.path().join("ext-b");
        std::fs::create_dir_all(&ext_a_dir).expect("mkdir ext-a");
        std::fs::create_dir_all(&ext_b_dir).expect("mkdir ext-b");
        let ext_a_path = ext_a_dir.join("index.mjs");
        let ext_b_path = ext_b_dir.join("index.mjs");
        std::fs::write(
            &ext_a_path,
            r#"
            export default function init(pi) {
                pi.registerCommand("runtime-cmd", {
                    description: "v1 runtime command",
                    handler: async () => "v1",
                });
            }
            "#,
        )
        .expect("write ext-a");
        std::fs::write(
            &ext_b_path,
            r#"
            export default function init(pi) {
                pi.registerCommand("peer-cmd", {
                    description: "peer command",
                    handler: async () => "peer",
                });
            }
            "#,
        )
        .expect("write ext-b");

        let tools = Arc::new(ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime.clone());
        let spec_a = JsExtensionLoadSpec::from_entry_path(&ext_a_path).expect("spec a");
        let spec_b = JsExtensionLoadSpec::from_entry_path(&ext_b_path).expect("spec b");
        manager
            .load_js_extensions(vec![spec_a, spec_b])
            .await
            .expect("load extensions");

        let actor = js_runtime.actor_lifecycle.clone();
        let (generation, owner_a, owner_b, published_a) = {
            let guard = manager
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                guard.js_provider_generation,
                guard.extension_ids[0].clone(),
                guard.extension_ids[1].clone(),
                guard.extensions[0].slash_commands.clone(),
            )
        };
        let command_names = |mgr: &ExtensionManager| -> Vec<String> {
            let mut names = mgr
                .list_commands()
                .into_iter()
                .filter_map(|cmd| cmd.get("name").and_then(Value::as_str).map(str::to_string))
                .collect::<Vec<_>>();
            names.sort();
            names
        };

        assert_eq!(command_names(&manager), ["peer-cmd", "runtime-cmd"]);

        // 1. Stale actor, wrong/missing generation, and unknown owner must no-op cleanly.
        let candidate = json!({ "name": "late-cmd", "description": "late" });
        for (candidate_actor, candidate_gen, candidate_owner) in [
            (std::sync::Weak::new(), generation, owner_a.as_str()),
            (actor.clone(), Some(uuid::Uuid::new_v4()), owner_a.as_str()),
            (actor.clone(), None, owner_a.as_str()),
            (actor.clone(), generation, "unknown-owner"),
        ] {
            assert!(
                !manager
                    .replace_runtime_command_specs(
                        candidate_owner,
                        &candidate_actor,
                        candidate_gen,
                        &published_a,
                        std::slice::from_ref(&candidate),
                    )
                    .expect("stale authority must return Ok(false)")
            );
            assert_eq!(command_names(&manager), ["peer-cmd", "runtime-cmd"]);
        }

        // 2. Unready catalog must reject without mutation.
        manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .js_provider_catalog_ready = false;
        let unready = manager
            .replace_runtime_command_specs(
                &owner_a,
                &actor,
                generation,
                &published_a,
                std::slice::from_ref(&candidate),
            )
            .expect("unready catalog returns Ok(false)");
        manager
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .js_provider_catalog_ready = true;
        assert!(!unready);
        assert_eq!(command_names(&manager), ["peer-cmd", "runtime-cmd"]);

        // 3. Invalid empty name, duplicate in batch, and cross-extension callable collision fail closed.
        let empty_err = manager
            .replace_runtime_command_specs(
                &owner_a,
                &actor,
                generation,
                &published_a,
                &[json!({ "name": "  /  ", "description": "empty" })],
            )
            .expect_err("empty command name must fail");
        assert!(
            empty_err.to_string().contains("name is required"),
            "{empty_err}"
        );
        let dup_err = manager
            .replace_runtime_command_specs(
                &owner_a,
                &actor,
                generation,
                &published_a,
                &[
                    json!({ "name": "dup", "description": "one" }),
                    json!({ "name": "/dup", "description": "two" }),
                ],
            )
            .expect_err("duplicate command in batch must fail");
        assert!(
            dup_err.to_string().contains("command name collision"),
            "{dup_err}"
        );
        let peer_collision = manager
            .replace_runtime_command_specs(
                &owner_a,
                &actor,
                generation,
                &published_a,
                &[json!({ "name": "/peer-cmd", "description": "hijack" })],
            )
            .expect_err("collision with peer callable command must fail");
        assert!(
            peer_collision
                .to_string()
                .contains("command name collision: peer-cmd"),
            "{peer_collision}"
        );
        assert_eq!(command_names(&manager), ["peer-cmd", "runtime-cmd"]);

        // 4. Non-callable compat-inferred stubs on a peer OR on self must NOT block live registration.
        {
            let mut guard = manager
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.extensions[0].slash_commands.push(json!({
                "name": "self-stub",
                "description": "compat stub",
                "compatInferred": true,
                "callable": false,
            }));
            guard.extensions[1].slash_commands.push(json!({
                "name": "peer-stub",
                "description": "compat stub",
                "compatInferred": true,
                "callable": false,
            }));
        }
        let v2_specs = vec![
            json!({ "name": "runtime-cmd", "description": "v2 runtime command" }),
            json!({ "name": "self-stub", "description": "real self command" }),
            json!({ "name": "peer-stub", "description": "real command ignoring peer stub" }),
        ];
        assert!(
            manager
                .replace_runtime_command_specs(
                    &owner_a,
                    &actor,
                    generation,
                    &published_a,
                    &v2_specs,
                )
                .expect("v2 update + compat stub upgrade must succeed")
        );
        assert_eq!(
            command_names(&manager),
            ["peer-cmd", "peer-stub", "runtime-cmd", "self-stub"]
        );
        // Same non-callable compat stub check holds for register_command_for_extension.
        manager
            .register_command_for_extension(&owner_b, "peer-only-host", Some("host registered"))
            .expect("register_command_for_extension must succeed");

        // 5. A newer host-authored callable override on the same owner must NOT be clobbered.
        manager
            .register_command_for_extension(&owner_a, "runtime-cmd", Some("host override"))
            .expect("host override on owner_a");
        let clobber_err = manager
            .replace_runtime_command_specs(&owner_a, &actor, generation, &v2_specs, &v2_specs)
            .expect_err("runtime cannot overwrite a newer host-authored command");
        assert!(
            clobber_err
                .to_string()
                .contains("command name collision: runtime-cmd"),
            "{clobber_err}"
        );
        let runtime_cmd_desc = manager
            .list_commands()
            .into_iter()
            .find(|cmd| cmd.get("name").and_then(Value::as_str) == Some("runtime-cmd"))
            .and_then(|cmd| {
                cmd.get("description")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            });
        assert_eq!(runtime_cmd_desc.as_deref(), Some("host override"));

        // 6. Exact retirement removes only owner_a's published definitions, preserving host override and peer commands.
        assert!(
            manager
                .replace_runtime_command_specs(&owner_a, &actor, generation, &v2_specs, &[])
                .expect("exact retirement must succeed")
        );
        assert_eq!(
            command_names(&manager),
            ["peer-cmd", "peer-only-host", "runtime-cmd"]
        );

        assert!(manager.shutdown(Duration::from_secs(3)).await);
    });
}

#[test]
fn runtime_dynamic_register_command_publishes_to_manager_and_retires_on_shutdown() {
    let manager = ExtensionManager::new();
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime build");

    runtime.block_on(async move {
        let dir = tempdir().expect("tempdir");
        let ext_path = dir.path().join("dynamic-cmd.mjs");
        std::fs::write(
            &ext_path,
            r#"
            export default function init(pi) {
                pi.registerCommand("bootstrap", {
                    description: "Registers a second command dynamically",
                    handler: async () => {
                        pi.registerCommand("dynamic-late", {
                            description: "Added at runtime",
                            handler: async (args) => `late:${args}`,
                        });
                        return "bootstrapped";
                    },
                });
            }
            "#,
        )
        .expect("write dynamic-cmd");

        let tools = Arc::new(ToolRegistry::new(&[], dir.path(), None));
        let js_runtime = JsExtensionRuntimeHandle::start(
            PiJsRuntimeConfig {
                cwd: dir.path().display().to_string(),
                ..Default::default()
            },
            Arc::clone(&tools),
            manager.clone(),
        )
        .await
        .expect("start js runtime");
        manager.set_js_runtime(js_runtime);
        let spec = JsExtensionLoadSpec::from_entry_path(&ext_path).expect("spec");
        manager
            .load_js_extensions(vec![spec])
            .await
            .expect("load dynamic-cmd");

        assert!(manager.has_callable_command("bootstrap"));
        assert!(!manager.has_command("dynamic-late"));

        manager
            .execute_command("bootstrap", "", 5_000)
            .await
            .expect("execute bootstrap command");

        assert!(manager.has_callable_command("dynamic-late"));
        let late_meta = manager
            .list_commands()
            .into_iter()
            .find(|cmd| cmd.get("name").and_then(Value::as_str) == Some("dynamic-late"))
            .expect("dynamic-late must be published to ExtensionManager");
        assert_eq!(
            late_meta.get("description").and_then(Value::as_str),
            Some("Added at runtime")
        );

        let late_out = manager
            .execute_command("dynamic-late", "hello", 5_000)
            .await
            .expect("execute dynamic-late command");
        assert_eq!(late_out, json!("late:hello"));

        assert!(manager.shutdown(Duration::from_secs(3)).await);
        assert!(
            !manager.has_command("bootstrap") && !manager.has_command("dynamic-late"),
            "shutdown must retire both startup and dynamically published commands"
        );
    });
}

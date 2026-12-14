//! Regression for #297 through a focused TypeScript fixture and the default policy.
mod common;

use pi::extensions::{
    ExtensionEventName, ExtensionManager, JsExtensionLoadSpec, JsExtensionRuntimeHandle,
};
use pi::extensions_js::PiJsRuntimeConfig;
use pi::model::UserContent;
use pi::session::{Session, SessionHandle, SessionMessage};
use pi::tools::ToolRegistry;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn context_paging_awaits_settings_before_later_hooks_and_commands() {
    let temp = tempfile::tempdir().unwrap();
    let base = pi::extensions::safe_canonicalize(temp.path());
    let cwd = base.join("workspace");
    let settings = cwd.join(".pi/settings.json");
    std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
    std::fs::write(&settings, r#"{"contextPaging":{"enabled":false}}"#).unwrap();

    let agent_dir = base.join("home/.pi/agent");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{"contextPaging":{"enabled":true,"tokenBudget":12345},"private":"not shared"}"#,
    )
    .unwrap();
    let package = base.join("npm/node_modules/@rochecompaan/pi-context-paging");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(
        package.join("package.json"),
        json!({
            "name": "@rochecompaan/pi-context-paging", "version": "0.3.12",
            "type": "module", "pi": { "extensions": ["./src/index.ts"] }
        })
        .to_string(),
    )
    .unwrap();
    let entry = package.join("src/index.ts");
    std::fs::write(
        &entry,
        include_str!("ext_conformance/artifacts/base_fixtures/pi_context_paging/index.ts"),
    )
    .unwrap();
    let spec = JsExtensionLoadSpec::from_entry_path(&entry).unwrap();

    let mut session = Session::create();
    session.append_message(SessionMessage::User {
        content: UserContent::Text("remember this".to_string()),
        timestamp: Some(42),
    });
    session.append_thinking_level_change("high".to_string());
    let manager = ExtensionManager::new();
    let store = Arc::new(asupersync::sync::Mutex::new(session));
    manager.set_session(Arc::new(SessionHandle(Arc::clone(&store))));
    manager.set_cwd(cwd.display().to_string());
    let config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        env: std::collections::HashMap::from([
            ("HOME".to_string(), base.join("home").display().to_string()),
            (
                "PI_CODING_AGENT_DIR".to_string(),
                agent_dir.display().to_string(),
            ),
        ]),
        disk_cache_dir: None,
        ..Default::default()
    };
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    common::run_async(async move {
        let runtime = JsExtensionRuntimeHandle::start(config, tools, manager.clone())
            .await
            .unwrap();
        manager.set_js_runtime(runtime);
        manager
            .load_js_extensions(vec![spec])
            .await
            .expect("load alias imports");

        // The untrusted workspace cannot override the enabled default. A new
        // trust decision must invalidate the cached extension context.
        for trusted in [false, true] {
            if trusted {
                manager.set_project_trusted(true);
            }
            let response = manager
                .dispatch_event_with_response(ExtensionEventName::SessionStart, None, 5000)
                .await
                .unwrap();
            assert!(
                response
                    .as_ref()
                    .and_then(|v| v.get("__pi_hook_errors"))
                    .is_none(),
                "session_start failed open: {response:?}",
            );
            let status = manager
                .execute_command("context-paging", "status", 5000)
                .await
                .unwrap();
            let state: Value = serde_json::from_str(status["display"].as_str().unwrap()).unwrap();
            assert_eq!(
                state,
                json!({
                    "enabled": !trusted, "trusted": trusted, "ready": true,
                    "saved": ["remember this"], "projected": ["remember this"],
                    "budget": 12345, "counted": true, "description": "Search saved history", "queryType": "string"
                })
            );
        }

        // A wrapper built before a new turn must recover the latest branch.
        let wrappers =
            pi::extension_tools::collect_extension_tool_wrappers(&manager, json!({"cwd": cwd}))
                .await
                .unwrap();
        let search = wrappers
            .iter()
            .find(|t| t.name() == "history_search")
            .unwrap();
        store
            .try_lock()
            .unwrap()
            .append_message(SessionMessage::User {
                content: UserContent::Text("new turn".to_string()),
                timestamp: Some(43),
            });
        let result = search
            .execute("recover", json!({"query":"new"}), None)
            .await
            .unwrap();
        assert_eq!(result.details, Some(json!(["remember this", "new turn"])));
        let response = manager
            .dispatch_event_with_response(
                ExtensionEventName::Context,
                Some(json!({"messages":[]})),
                5000,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response["messages"][1]["content"], "new turn");

        // Preserve fail-open diagnostics for genuine rejections after await.
        std::fs::write(settings, "{").unwrap();
        let rejected = manager
            .dispatch_event_with_response(ExtensionEventName::SessionStart, None, 5000)
            .await
            .unwrap()
            .expect("failed hook response");
        assert!(
            rejected["__pi_hook_errors"][0]
                .as_str()
                .is_some_and(|msg| msg.contains("session_start")),
            "{rejected}"
        );
        assert!(manager.shutdown(Duration::from_secs(5)).await);
    });
}

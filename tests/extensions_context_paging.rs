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

async fn observed_history(manager: &ExtensionManager) -> Value {
    let response = manager
        .execute_command("paging-history-observed", "", 5000)
        .await
        .unwrap();
    serde_json::from_str(response["display"].as_str().unwrap()).unwrap()
}

async fn read_paging_archive(manager: &ExtensionManager, route: u8) -> pi::error::Result<Value> {
    match route {
        0 => manager.execute_command("archive", "", 5000).await,
        1 => manager
            .dispatch_event_with_response(
                ExtensionEventName::Context,
                Some(json!({"messages": []})),
                5000,
            )
            .await
            .map(|response| {
                let response = response.expect("context response");
                json!(
                    response["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|message| message["content"].clone())
                        .collect::<Vec<_>>()
                )
            }),
        _ => {
            let tools = pi::extension_tools::collect_extension_tool_wrappers(manager, json!({}))
                .await?;
            tools
                .iter()
                .find(|tool| tool.name() == "archive_read")
                .unwrap()
                .execute("archive-call", json!({}), None)
                .await
                .map(|output| output.details.expect("archive entries"))
        }
    }
}

#[test]
fn context_paging_recovers_lazy_history_and_propagates_source_errors() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = pi::extensions::safe_canonicalize(temp.path());
    let entry = cwd.join("archive.mjs");
    std::fs::write(
        &entry,
        r#"
        export default function(pi) {
            const archive = ctx => ctx.sessionManager.getBranch().map(entry => entry.message.content);
            pi.registerCommand("archive", { handler: (_args, ctx) => archive(ctx) });
            pi.registerTool({ name: "archive_read", description: "Read saved history",
                parameters: { type: "object", properties: {} },
                execute: async (_id, _input, _signal, _update, ctx) => ({ content: [], details: archive(ctx) }) });
            pi.on("context", (_event, ctx) => ({ messages: ctx.sessionManager.buildSessionProjection().messages }));
        }
    "#,
    )
    .unwrap();
    let spec = JsExtensionLoadSpec::from_entry_path(&entry).unwrap();
    let source = cwd.join("resume.jsonl");
    let mut seed = Session::create_with_dir(Some(cwd.clone()));
    seed.path = Some(source.clone());
    let ancestor = seed.append_message(SessionMessage::User {
        content: UserContent::Text("old recoverable request".into()),
        timestamp: Some(1),
    });
    seed.append_message(SessionMessage::User {
        content: UserContent::Text("unselected sibling".into()),
        timestamp: Some(2),
    });
    assert!(seed.navigate_to(&ancestor));
    seed.append_message(SessionMessage::User {
        content: UserContent::Text("recent selected request".into()),
        timestamp: Some(3),
    });
    let manager = ExtensionManager::new();
    manager.set_cwd(cwd.display().to_string());
    let config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        disk_cache_dir: None,
        ..Default::default()
    };
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    common::run_async(async move {
        seed.save().await.unwrap();
        let store = pi::session::create_v2_sidecar_from_jsonl(&source).unwrap();
        let source_before = std::fs::read(&source).unwrap();
        let runtime = JsExtensionRuntimeHandle::start(config, tools, manager.clone())
            .await
            .unwrap();
        manager.set_js_runtime(runtime);
        manager.load_js_extensions(vec![spec]).await.unwrap();
        for corrupt in [false, true] {
            if corrupt {
                let mut bytes = source_before.clone();
                bytes.extend_from_slice(b"BROKEN_UNLOADED_ROW\n");
                std::fs::write(&source, bytes).unwrap();
            }
            for route in 0..3 {
                let (mut partial, _) = Session::open_from_v2(
                    &store,
                    seed.header.clone(),
                    pi::session::V2OpenMode::Tail(1),
                )
                .unwrap();
                partial.path = Some(source.clone());
                assert_eq!(partial.entries.len(), 1, "fixture must use lazy resume");
                manager.set_session(Arc::new(SessionHandle(Arc::new(
                    asupersync::sync::Mutex::new(partial),
                ))));
                let result = read_paging_archive(&manager, route).await;
                if corrupt {
                    let error =
                        result.expect_err("history read must not succeed with a partial archive");
                    assert!(
                        error.to_string().contains("V2 rehydration failed"),
                        "route {route}: {error}",
                    );
                } else {
                    assert_eq!(
                        result.unwrap(),
                        json!(["old recoverable request", "recent selected request"]),
                        "route {route}",
                    );
                    assert_eq!(std::fs::read(&source).unwrap(), source_before);
                }
            }
        }
        assert!(
            std::fs::read(&source)
                .unwrap()
                .ends_with(b"BROKEN_UNLOADED_ROW\n")
        );
        assert!(manager.shutdown(Duration::from_secs(5)).await);
    });
}

#[test]
fn context_paging_lifecycle_observes_appends_and_selected_branch() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = pi::extensions::safe_canonicalize(temp.path());
    let entry = cwd.join("history.ts");
    std::fs::write(
        &entry,
        r#"export default function (pi) {
            let observed;
            for (const event of ["session_start", "turn_end", "session_tree",
                                  "session_switch", "session_fork", "message_update"]) {
                pi.on(event, (event, ctx) => {
                    observed = {
                        event: event.type,
                        branch: ctx.sessionManager.getBranch().map(entry => entry.id),
                        messages: ctx.sessionManager.buildSessionProjection().messages.map(message => message.content),
                        leaf: ctx.sessionManager.getLeafEntry()?.id ?? null,
                    };
                });
            }
            pi.registerCommand("paging-history-observed", {
                handler: async () => ({ display: JSON.stringify(observed) }),
            });
        }"#,
    )
    .unwrap();
    let spec = JsExtensionLoadSpec::from_entry_path(&entry).unwrap();
    let mut session = Session::create();
    let root = session.append_message(SessionMessage::User {
        content: UserContent::Text("root".into()),
        timestamp: Some(1),
    });
    let left = session.append_message(SessionMessage::User {
        content: UserContent::Text("left".into()),
        timestamp: Some(2),
    });
    assert!(session.navigate_to(&root));
    let right = session.append_message(SessionMessage::User {
        content: UserContent::Text("right".into()),
        timestamp: Some(3),
    });
    let store = Arc::new(asupersync::sync::Mutex::new(session));
    let manager = ExtensionManager::new();
    manager.set_session(Arc::new(SessionHandle(Arc::clone(&store))));
    manager.set_cwd(cwd.display().to_string());
    let config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        disk_cache_dir: None,
        ..Default::default()
    };
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    common::run_async(async move {
        let runtime = JsExtensionRuntimeHandle::start(config, tools, manager.clone())
            .await
            .unwrap();
        manager.set_js_runtime(runtime);
        manager.load_js_extensions(vec![spec]).await.unwrap();
        manager
            .dispatch_event(ExtensionEventName::SessionStart, None)
            .await
            .unwrap();
        assert_eq!(
            observed_history(&manager).await,
            json!({"event":"session_start", "branch":[root, right],
                   "messages":["root", "right"], "leaf":right}),
        );

        // Ordinary native appends never touch the extension registry. A
        // completed-turn hook must still see the new persistent entry.
        let latest = store
            .try_lock()
            .unwrap()
            .append_message(SessionMessage::User {
                content: UserContent::Text("latest".into()),
                timestamp: Some(4),
            });
        manager
            .dispatch_event(ExtensionEventName::TurnEnd, None)
            .await
            .unwrap();
        assert_eq!(
            observed_history(&manager).await,
            json!({"event":"turn_end", "branch":[root, right, latest],
                   "messages":["root", "right", "latest"], "leaf":latest}),
        );

        // The selected leaf is on an older sibling. Paging uses this event
        // to classify saved incomplete exchanges before the next request.
        assert!(store.try_lock().unwrap().navigate_to(&left));
        for event in [
            ExtensionEventName::SessionTree,
            ExtensionEventName::MessageUpdate,
        ] {
            manager.dispatch_event(event, None).await.unwrap();
            assert_eq!(
                observed_history(&manager).await,
                json!({"event":event.as_str(), "branch":[root, left],
                       "messages":["root", "left"], "leaf":left}),
            );
        }

        // Root navigation keeps the saved tree but has no active branch or
        // leaf. The last appended sibling must not appear as the leaf.
        store.try_lock().unwrap().reset_leaf();
        manager
            .dispatch_event(ExtensionEventName::SessionSwitch, None)
            .await
            .unwrap();
        assert_eq!(
            observed_history(&manager).await,
            json!({"event":"session_switch", "branch":[], "messages":[], "leaf":null}),
        );

        // The batched lifecycle route shares the same freshness rule, while
        // ordinary streaming updates can reuse its cached boundary snapshot.
        assert!(store.try_lock().unwrap().navigate_to(&right));
        manager
            .dispatch_event_batch(vec![(ExtensionEventName::SessionFork, None)])
            .await
            .unwrap();
        assert_eq!(
            observed_history(&manager).await,
            json!({"event":"session_fork", "branch":[root, right],
                   "messages":["root", "right"], "leaf":right}),
        );
        assert!(manager.shutdown(Duration::from_secs(5)).await);
    });
}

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

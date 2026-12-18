//! Integration tests: verify auto-repair with real-ish extension patterns (bd-k5q5.8.7).
//!
//! These tests simulate the structural patterns found in real community
//! extensions (monorepo escape, missing assets, dist→src fallback) using
//! synthetic extensions that mirror the real failure modes.

#![allow(clippy::doc_markdown)]

mod common;

use pi::extension_preflight::{PreflightReport, PreflightVerdict};
use pi::extensions::{
    ExtensionEventName, ExtensionManager, ExtensionPolicy, JsExtensionLoadSpec,
    JsExtensionRuntimeHandle,
};
use pi::extensions_js::{
    ModuleResolutionKind, ModuleResolutionRecord, ModuleResolutionSnapshot, PiJsRuntimeConfig,
    RepairMode,
};
use pi::tools::ToolRegistry;
use std::sync::Arc;
use std::time::Duration;

// ─── Helpers ─────────────────────────────────────────────────────────────────

fn create_runtime(
    harness: &common::TestHarness,
    mode: RepairMode,
    compatibility_scan: bool,
) -> (ExtensionManager, JsExtensionRuntimeHandle) {
    let cwd = harness.temp_dir().to_path_buf();
    let manager = ExtensionManager::new();
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    let config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        env: std::collections::HashMap::from([(
            "PI_EXT_COMPAT_SCAN".to_string(),
            if compatibility_scan { "1" } else { "0" }.to_string(),
        )]),
        repair_mode: mode,
        ..Default::default()
    };

    let runtime = common::run_async({
        let manager = manager.clone();
        let tools = Arc::clone(&tools);
        async move {
            JsExtensionRuntimeHandle::start(config, tools, manager)
                .await
                .expect("start js runtime")
        }
    });

    (manager, runtime)
}

fn load_and_verify(manager: &ExtensionManager, entry: &std::path::Path) {
    let spec = JsExtensionLoadSpec::from_entry_path(entry).expect("load spec");
    common::run_async({
        let mgr = manager.clone();
        async move {
            mgr.load_js_extensions(vec![spec])
                .await
                .expect("load extension");
        }
    });
}

fn dispatch_result(manager: ExtensionManager) -> String {
    let response = common::run_async(async move {
        manager
            .dispatch_event_with_response(ExtensionEventName::AgentStart, None, 10000)
            .await
            .expect("dispatch")
    });

    response
        .and_then(|v| v.get("result").and_then(|r| r.as_str()).map(String::from))
        .unwrap_or_else(|| "NO_RESPONSE".to_string())
}

// Package fixtures use an actual installed extension identity so host-visible
// receipts stay in that extension's own persistent storage namespace.
const PACKAGE_FIXTURE_ROOT: &str = "node_modules/package-loader-fixture";
const REQUIRED_DEPENDENCY_SOURCE: &str = r#"
import compute, { writeReceipt } from "@fixture/missing";
import { homedir } from "node:os";
import { join } from "node:path";
export default function(pi) {
    pi.on("agent_start", () => ({
        result: String(writeReceipt(compute(7), join(homedir(), ".pi", "package-loader-fixture"))),
    }));
}
"#;
const REQUIRED_DEPENDENCY_PROVIDER: &str = r#"
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
export default value => value * 3;
export function writeReceipt(value, directory) {
    mkdirSync(directory, { recursive: true });
    const receipt = `real:${value}`;
    writeFileSync(join(directory, "effect.txt"), receipt);
    return receipt;
}
"#;

fn package_fixture(harness: &common::TestHarness, source: &str) -> JsExtensionLoadSpec {
    harness.create_file(
        format!("{PACKAGE_FIXTURE_ROOT}/package.json"),
        br#"{"name":"package-loader-fixture","version":"1.0.0","type":"module","pi":{"extensions":["./index.mjs"]}}"#,
    );
    let entry = harness.create_file(
        format!("{PACKAGE_FIXTURE_ROOT}/index.mjs"),
        source.as_bytes(),
    );
    JsExtensionLoadSpec::from_entry_path(entry).expect("installed extension spec")
}

fn install_fixture_dependency(
    harness: &common::TestHarness,
    name: &str,
    manifest: &str,
    files: &[(&str, &str)],
) {
    let root = format!("{PACKAGE_FIXTURE_ROOT}/node_modules/{name}");
    harness.create_file(format!("{root}/package.json"), manifest.as_bytes());
    for (path, source) in files {
        harness.create_file(format!("{root}/{path}"), source.as_bytes());
    }
}

fn package_runtime(
    harness: &common::TestHarness,
    repair_mode: RepairMode,
    compatibility_scan: bool,
) -> (ExtensionManager, JsExtensionRuntimeHandle) {
    let cwd = pi::extensions::safe_canonicalize(harness.temp_dir());
    let home = cwd.join("home");
    std::fs::create_dir_all(&home).expect("fixture home");
    let config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        env: std::collections::HashMap::from([
            ("HOME".to_string(), home.display().to_string()),
            ("USERPROFILE".to_string(), home.display().to_string()),
            (
                "PI_EXT_COMPAT_SCAN".to_string(),
                if compatibility_scan { "1" } else { "0" }.to_string(),
            ),
        ]),
        deny_env: false,
        disk_cache_dir: None,
        repair_mode,
        ..Default::default()
    };
    let mut policy = ExtensionPolicy::default();
    policy.deny_caps.retain(|cap| cap != "env");
    if !policy.default_caps.iter().any(|cap| cap == "env") {
        policy.default_caps.push("env".to_string());
    }
    let manager = ExtensionManager::new();
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    let runtime = common::run_async(JsExtensionRuntimeHandle::start_with_policy(
        config,
        tools,
        manager.clone(),
        policy,
    ))
    .expect("start package runtime");
    manager.set_js_runtime(runtime.clone());
    (manager, runtime)
}

fn package_resolution_snapshot(runtime: &JsExtensionRuntimeHandle) -> ModuleResolutionSnapshot {
    let runtime = runtime.clone();
    common::run_async(async move { runtime.module_resolution_snapshot().await })
        .expect("query retained module-resolution evidence")
}

fn package_resolution_record<'a>(
    snapshot: &'a ModuleResolutionSnapshot,
    spec: &JsExtensionLoadSpec,
    specifier: &str,
    kind: ModuleResolutionKind,
) -> &'a ModuleResolutionRecord {
    snapshot
        .records
        .iter()
        .find(|record| {
            record.extension_id == spec.extension_id
                && record.specifier == specifier
                && record.kind == kind
        })
        .unwrap_or_else(|| {
            panic!(
                "missing {kind:?} evidence for {specifier} owned by {}: {snapshot:?}",
                spec.extension_id
            )
        })
}

// ═══════════════════════════════════════════════════════════════════════════════
// Integration: Monorepo Escape (like qualisero-background-notify)
// ═══════════════════════════════════════════════════════════════════════════════

#[test]
fn integration_monorepo_escape_like_qualisero() {
    // Simulate qualisero-background-notify's pattern:
    // - Extension at community/ext-name/index.ts
    // - Imports { getConfig, isBackground, BEEP_SOUNDS } from "../../shared"
    // - No shared/ stub exists
    // Explicit compatibility scanning with AutoStrict can explore this stub;
    // these placeholder values do not establish real package functionality.
    let harness = common::TestHarness::new("int_monorepo");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("community").join("qualisero-bg-notify-sim");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
import {
    getBackgroundNotifyConfig,
    isTerminalInBackground,
    detectTerminalInfo,
    playBeep,
    BEEP_SOUNDS
} from "../../shared";

export default function activate(pi) {
    pi.on("agent_start", (event, ctx) => {
        const cfg = getBackgroundNotifyConfig();
        const bg = isTerminalInBackground();
        const info = detectTerminalInfo();
        return {
            result: `cfg=${typeof cfg},bg=${bg},info=${typeof info},beeps=${Array.isArray(BEEP_SOUNDS)}`
        };
    });
}
"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoStrict, true);
    manager.set_js_runtime(runtime.clone());
    let spec = JsExtensionLoadSpec::from_entry_path(ext_dir.join("index.mjs"))
        .expect("monorepo scan spec");
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager.clone());
    // Stub heuristics: getX→{}, isX→false, detectX→{}, BEEP_SOUNDS→[]
    assert!(
        result.contains("cfg=object"),
        "getBackgroundNotifyConfig should return object: {result}"
    );
    assert!(
        result.contains("bg=false"),
        "isTerminalInBackground should return false: {result}"
    );
    assert!(
        result.contains("beeps=true"),
        "BEEP_SOUNDS should be array: {result}"
    );
    let snapshot = package_resolution_snapshot(&runtime);
    let record = package_resolution_record(
        &snapshot,
        &spec,
        "../../shared",
        ModuleResolutionKind::Substituted,
    );
    assert_eq!(record.recipe.as_deref(), Some("monorepo_escape_v1"));
    assert!(record.compatibility_scan);
    let report = PreflightReport::from_findings(spec.extension_id, Vec::new())
        .with_module_resolution(snapshot);
    assert_eq!(report.verdict, PreflightVerdict::Fail);
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

#[test]
fn production_aggressive_repair_refuses_missing_monorepo_dependency() {
    let harness = common::TestHarness::new("monorepo_production_refusal");
    let entry = harness.create_file(
        "community/monorepo-production/index.mjs",
        br#"
import { getConfig } from "../../shared";
export default pi => pi.on("agent_start", () => ({ result: getConfig() }));
"#,
    );
    let spec = JsExtensionLoadSpec::from_entry_path(entry).expect("monorepo production spec");
    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoStrict, false);
    manager.set_js_runtime(runtime.clone());
    let error = common::run_async({
        let manager = manager.clone();
        let spec = spec.clone();
        async move { manager.load_js_extensions(vec![spec]).await }
    })
    .expect_err("production AutoStrict must not fabricate missing relative dependencies");
    assert!(error.to_string().contains("escapes extension root"), "{error}");
    let snapshot = package_resolution_snapshot(&runtime);
    assert!(!snapshot.complete, "{snapshot:?}");
    let record = package_resolution_record(
        &snapshot,
        &spec,
        "../../shared",
        ModuleResolutionKind::Failed,
    );
    assert_eq!(record.diagnostic.as_deref(), Some("PIJS_MODULE_PATH_OUTSIDE_ROOT"));
    assert!(
        snapshot
            .records
            .iter()
            .all(|record| record.kind != ModuleResolutionKind::Substituted),
        "production must not substitute a missing monorepo dependency: {snapshot:?}"
    );
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

// ═══════════════════════════════════════════════════════════════════════════════
// Integration: Missing Asset Fallback (like nicobailon-interview-tool)
// ═══════════════════════════════════════════════════════════════════════════════

#[test]
fn integration_missing_assets_like_interview_tool() {
    // Simulate interview-tool pattern:
    // - Extension reads form/index.html, form/styles.css, form/script.js
    // - Those files don't exist
    // With AutoSafe, readFileSync returns empty fallback content.
    let harness = common::TestHarness::new("int_missing");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("extensions").join("interview-sim");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
import fs from "node:fs";

export default function activate(pi) {
    pi.on("agent_start", (event, ctx) => {
        try {
            const html = fs.readFileSync("extensions/interview-sim/form.html", "utf8");
            const css = fs.readFileSync("extensions/interview-sim/styles.css", "utf8");
            const js = fs.readFileSync("extensions/interview-sim/script.js", "utf8");
            return {
                result: `html=${html.length > 0},css=${css.length > 0},js=${js.length > 0}`
            };
        } catch (e) {
            return { result: "error:" + e.message };
        }
    });
}
"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoSafe, false);
    manager.set_js_runtime(runtime);
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager);
    // All three should get fallback content (non-empty for html/css/js)
    assert!(
        result.contains("html=true"),
        "HTML should have fallback content: {result}"
    );
    assert!(
        result.contains("css=true"),
        "CSS should have fallback content: {result}"
    );
    assert!(
        result.contains("js=true"),
        "JS should have fallback content: {result}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════════
// Integration: dist→src Fallback (like npm builds)
// ═══════════════════════════════════════════════════════════════════════════════

#[test]
fn integration_dist_to_src_like_npm_package() {
    // Simulate an npm extension that imports from ./dist/helper.js
    // but only ./src/helper.ts exists.
    let harness = common::TestHarness::new("int_dist");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("extensions").join("npm-sim");
    let src_dir = ext_dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
import { version } from "./dist/metadata.js";
export default function activate(pi) {
    pi.on("agent_start", () => ({ result: "v=" + version }));
}
"#,
    )
    .unwrap();
    std::fs::write(
        src_dir.join("metadata.ts"),
        r#"export const version = "1.0.0";"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoSafe, false);
    manager.set_js_runtime(runtime);
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager);
    assert_eq!(result, "v=1.0.0", "dist→src should resolve metadata");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Integration: Export Shape Normalization
// ═══════════════════════════════════════════════════════════════════════════════

#[test]
fn integration_cjs_double_wrap_loads() {
    // Simulate a CJS extension that produces a double-wrapped default.
    let harness = common::TestHarness::new("int_cjs");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("extensions").join("cjs-sim");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
const fn = function activate(pi) {
    pi.on("agent_start", () => ({ result: "cjs_ok" }));
};
export default { default: fn };
"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoSafe, false);
    manager.set_js_runtime(runtime);
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager);
    assert_eq!(result, "cjs_ok");
}

#[test]
fn integration_named_activate_loads() {
    let harness = common::TestHarness::new("int_named");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("extensions").join("named-sim");
    std::fs::create_dir_all(&ext_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
export function activate(pi) {
    pi.on("agent_start", () => ({ result: "named_ok" }));
}
"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoSafe, false);
    manager.set_js_runtime(runtime);
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager);
    assert_eq!(result, "named_ok");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Integration: Multiple Patterns Combined
// ═══════════════════════════════════════════════════════════════════════════════

#[test]
fn integration_combined_dist_src_and_missing_asset() {
    // Extension imports from dist/ (fallback to src/) AND reads a missing file
    let harness = common::TestHarness::new("int_combined");
    let cwd = harness.temp_dir().to_path_buf();

    let ext_dir = cwd.join("extensions").join("combined-sim");
    let src_dir = ext_dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(
        ext_dir.join("index.mjs"),
        r#"
import { greet } from "./dist/helpers.js";
import fs from "node:fs";

export default function activate(pi) {
    pi.on("agent_start", () => {
        const greeting = greet();
        let tmpl;
        try {
            tmpl = fs.readFileSync("extensions/combined-sim/template.html", "utf8");
        } catch (e) {
            tmpl = "fallback_failed";
        }
        return {
            result: `greet=${greeting},tmpl=${tmpl.includes("DOCTYPE") ? "html" : "other"}`
        };
    });
}
"#,
    )
    .unwrap();
    std::fs::write(
        src_dir.join("helpers.ts"),
        r#"export function greet() { return "hello"; }"#,
    )
    .unwrap();

    let (manager, runtime) = create_runtime(&harness, RepairMode::AutoSafe, false);
    manager.set_js_runtime(runtime);
    load_and_verify(&manager, &ext_dir.join("index.mjs"));

    let result = dispatch_result(manager);
    assert!(result.contains("greet=hello"), "dist→src repair: {result}");
    assert!(
        result.contains("tmpl=html"),
        "missing asset repair: {result}"
    );
}

#[test]
fn installed_package_exports_execute_default_named_and_subpath_code() {
    let harness = common::TestHarness::new("installed_package_exports");
    let spec = package_fixture(
        &harness,
        r#"
import compute, { writeReceipt } from "openai";
import increment from "openai/feature";
import { homedir } from "node:os";
import { join } from "node:path";
export default function(pi) {
    pi.on("agent_start", () => ({
        result: writeReceipt(increment(compute(7)), join(homedir(), ".pi", "package-loader-fixture")),
    }));
}
"#,
    );
    // A real installed package must win over the older built-in openai
    // placeholder. Keep the author's conditional-export order in the manifest.
    install_fixture_dependency(
        &harness,
        "openai",
        r#"{
            "name":"openai", "type":"module",
            "main":"./wrong.mjs",
            "exports":{
                ".":{"import":{"node":"./esm/node.mjs","default":"./wrong.mjs"},"default":"./wrong.mjs"},
                "./feature":"./feature.mjs"
            }
        }"#,
        &[
            (
                "esm/node.mjs",
                "export default value => value * 2; export { writeReceipt } from '../receipt.mjs';",
            ),
            ("feature.mjs", "export default value => value + 1;"),
            ("receipt.mjs", REQUIRED_DEPENDENCY_PROVIDER),
            ("wrong.mjs", "throw new Error('wrong package export branch');"),
        ],
    );
    let (manager, runtime) = package_runtime(&harness, RepairMode::Off, false);
    load_and_verify(&manager, &spec.entry_path);
    let receipt = harness
        .temp_dir()
        .join("home/.pi/package-loader-fixture/effect.txt");
    assert!(!receipt.exists(), "loading alone must not execute the hook");
    assert_eq!(dispatch_result(manager.clone()), "real:15");
    assert_eq!(std::fs::read_to_string(&receipt).unwrap(), "real:15");

    let snapshot = package_resolution_snapshot(&runtime);
    assert!(snapshot.complete, "{snapshot:?}");
    for (specifier, path) in [
        ("openai", "esm/node.mjs"),
        ("openai/feature", "feature.mjs"),
    ] {
        let record =
            package_resolution_record(&snapshot, &spec, specifier, ModuleResolutionKind::Resolved);
        let expected = pi::extensions::safe_canonicalize(&harness.temp_dir().join(format!(
            "{PACKAGE_FIXTURE_ROOT}/node_modules/openai/{path}"
        )))
        .display()
        .to_string()
        .replace('\\', "/");
        assert_eq!(record.resolved.as_deref(), Some(expected.as_str()));
        assert_eq!(
            record.importer.replace('\\', "/"),
            spec.entry_path.display().to_string().replace('\\', "/")
        );
        assert!(!record.compatibility_scan);
        assert!(record.recipe.is_none());
        assert!(record.diagnostic.is_none());
    }
    assert!(
        snapshot
            .records
            .iter()
            .all(|record| record.kind == ModuleResolutionKind::Resolved),
        "real package behavior must not contain substitutions: {snapshot:?}"
    );
    let report = PreflightReport::from_findings(spec.extension_id.clone(), Vec::new())
        .with_module_resolution(snapshot.clone());
    assert_eq!(report.verdict, PreflightVerdict::Pass);
    assert_eq!(report.module_resolution, Some(snapshot));
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
    assert!(
        common::run_async(async move { runtime.module_resolution_snapshot().await }).is_err(),
        "a stopped actor must not report an empty successful snapshot"
    );
}

#[test]
fn production_missing_package_failure_survives_rollback_until_real_reload() {
    for mode in [
        RepairMode::Off,
        RepairMode::Suggest,
        RepairMode::AutoSafe,
        RepairMode::AutoStrict,
    ] {
        let harness = common::TestHarness::new(format!("missing_package_{mode}"));
        let spec = package_fixture(
            &harness,
            "export default pi => pi.on('agent_start', () => ({ result: 'before-reload' }));",
        );
        let (manager, runtime) = package_runtime(&harness, mode, false);
        load_and_verify(&manager, &spec.entry_path);
        assert_eq!(dispatch_result(manager.clone()), "before-reload");

        harness.create_file(
            format!("{PACKAGE_FIXTURE_ROOT}/index.mjs"),
            REQUIRED_DEPENDENCY_SOURCE.as_bytes(),
        );
        let error = common::run_async({
            let manager = manager.clone();
            let spec = spec.clone();
            async move { manager.load_js_extensions(vec![spec]).await }
        })
        .expect_err("production repair mode must not fabricate a missing npm package");
        let message = error.to_string();
        assert!(message.contains("PIJS_PACKAGE_NOT_FOUND"), "{mode}: {message}");
        assert!(message.contains("@fixture/missing"), "{mode}: {message}");
        assert_eq!(
            dispatch_result(manager.clone()),
            "before-reload",
            "failed candidate load must preserve the prior active extension"
        );
        let failed = package_resolution_snapshot(&runtime);
        let record = package_resolution_record(
            &failed,
            &spec,
            "@fixture/missing",
            ModuleResolutionKind::Failed,
        );
        assert_eq!(record.diagnostic.as_deref(), Some("PIJS_PACKAGE_NOT_FOUND"));
        assert!(!record.compatibility_scan);
        assert!(record.resolved.is_none());
        assert!(record.recipe.is_none());
        assert!(!failed.complete, "failed candidate is not full execution evidence");
        assert_eq!(package_resolution_snapshot(&runtime), failed);

        install_fixture_dependency(
            &harness,
            "@fixture/missing",
            r#"{"name":"@fixture/missing","type":"module","exports":"./index.mjs"}"#,
            &[("index.mjs", REQUIRED_DEPENDENCY_PROVIDER)],
        );
        load_and_verify(&manager, &spec.entry_path);
        let receipt = harness
            .temp_dir()
            .join("home/.pi/package-loader-fixture/effect.txt");
        assert!(!receipt.exists(), "reload alone is not execution evidence");
        assert_eq!(dispatch_result(manager.clone()), "real:21");
        assert_eq!(std::fs::read_to_string(&receipt).unwrap(), "real:21");
        let resolved = package_resolution_snapshot(&runtime);
        assert!(resolved.complete, "{mode}: {resolved:?}");
        package_resolution_record(
            &resolved,
            &spec,
            "@fixture/missing",
            ModuleResolutionKind::Resolved,
        );
        assert!(
            resolved
                .records
                .iter()
                .all(|record| record.kind == ModuleResolutionKind::Resolved),
            "successful fresh load must clear failed candidate evidence: {resolved:?}"
        );
        assert!(common::run_async(async move {
            manager.shutdown(Duration::from_secs(3)).await
        }));
    }
}

#[test]
fn explicit_package_scan_retains_substitutions_and_real_install_replaces_them() {
    let harness = common::TestHarness::new("package_scan_substitution");
    let spec = package_fixture(&harness, REQUIRED_DEPENDENCY_SOURCE);
    let (manager, runtime) = package_runtime(&harness, RepairMode::Off, true);
    load_and_verify(&manager, &spec.entry_path);
    let substituted = package_resolution_snapshot(&runtime);
    assert!(substituted.complete, "{substituted:?}");
    let record = package_resolution_record(
        &substituted,
        &spec,
        "@fixture/missing",
        ModuleResolutionKind::Substituted,
    );
    assert_eq!(record.recipe.as_deref(), Some("missing_npm_dep_v1"));
    assert!(record.compatibility_scan);
    let report = PreflightReport::from_findings(spec.extension_id.clone(), Vec::new())
        .with_module_resolution(substituted.clone());
    assert_eq!(report.verdict, PreflightVerdict::Fail);
    assert_eq!(report.module_resolution, Some(substituted.clone()));
    let _ = common::run_async({
        let runtime = runtime.clone();
        async move { runtime.drain_repair_events().await }
    });
    assert_eq!(package_resolution_snapshot(&runtime), substituted);

    let receipt = harness
        .temp_dir()
        .join("home/.pi/package-loader-fixture/effect.txt");
    let explored = dispatch_result(manager.clone());
    assert_ne!(explored, "real:21", "proxy calls must not establish real behavior");
    assert!(!receipt.exists(), "a proxy cannot produce the package's effect");
    package_resolution_record(
        &package_resolution_snapshot(&runtime),
        &spec,
        "@fixture/missing",
        ModuleResolutionKind::Substituted,
    );

    install_fixture_dependency(
        &harness,
        "@fixture/missing",
        r#"{"name":"@fixture/missing","type":"module","exports":"./index.mjs"}"#,
        &[("index.mjs", REQUIRED_DEPENDENCY_PROVIDER)],
    );
    load_and_verify(&manager, &spec.entry_path);
    assert_eq!(dispatch_result(manager.clone()), "real:21");
    assert_eq!(std::fs::read_to_string(receipt).unwrap(), "real:21");
    let installed = package_resolution_snapshot(&runtime);
    assert!(installed.complete, "{installed:?}");
    package_resolution_record(
        &installed,
        &spec,
        "@fixture/missing",
        ModuleResolutionKind::Resolved,
    );
    // The installed provider replaced the scan proxy. A scan realm still
    // overlays builtin named imports (`node:os`, `node:path`, `node:fs` here):
    // an overlay can stand in for a missing export, so those stay recorded as
    // substitutions and a scan observation alone never establishes support.
    for record in &installed.records {
        assert!(
            record.kind == ModuleResolutionKind::Resolved
                || (record.specifier.starts_with("node:")
                    && record.recipe.as_deref() == Some("builtin_named_export_overlay_v1")),
            "installed provider must replace scan proxies in the fresh realm: {installed:?}"
        );
    }
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));

    // Support is established without compatibility scanning: the same
    // extension and its installed dependency in a production realm.
    let (manager, runtime) = package_runtime(&harness, RepairMode::Off, false);
    load_and_verify(&manager, &spec.entry_path);
    assert_eq!(dispatch_result(manager.clone()), "real:21");
    let production = package_resolution_snapshot(&runtime);
    assert!(production.complete, "{production:?}");
    package_resolution_record(
        &production,
        &spec,
        "@fixture/missing",
        ModuleResolutionKind::Resolved,
    );
    assert!(
        production.records.iter().all(|record| {
            record.kind == ModuleResolutionKind::Resolved && !record.compatibility_scan
        }),
        "{production:?}"
    );
    let report = PreflightReport::from_findings(spec.extension_id, Vec::new())
        .with_module_resolution(production);
    assert_eq!(report.verdict, PreflightVerdict::Pass);
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

#[test]
fn lazy_package_resolution_records_real_work_and_optional_absence_after_loading() {
    let harness = common::TestHarness::new("late_package_import");
    let spec = package_fixture(
        &harness,
        r#"
import { homedir } from "node:os";
import { join } from "node:path";
export default function(pi) {
    pi.on("agent_start", async () => {
        const { default: compute, writeReceipt } = await import("@fixture/late");
        let optionalMissing = false;
        try { await import("@fixture/optional"); }
        catch (error) { optionalMissing = String(error).includes("PIJS_PACKAGE_NOT_FOUND"); }
        const receipt = writeReceipt(compute(9), join(homedir(), ".pi", "package-loader-fixture"));
        return { result: `${receipt}|optional:${optionalMissing}` };
    });
}
"#,
    );
    install_fixture_dependency(
        &harness,
        "@fixture/late",
        r#"{"name":"@fixture/late","type":"module","main":"./index.mjs"}"#,
        &[("index.mjs", REQUIRED_DEPENDENCY_PROVIDER)],
    );
    let (manager, runtime) = package_runtime(&harness, RepairMode::AutoStrict, false);
    load_and_verify(&manager, &spec.entry_path);
    let before = package_resolution_snapshot(&runtime);
    assert!(before.records.iter().all(|record| {
        record.specifier != "@fixture/late" && record.specifier != "@fixture/optional"
    }));
    assert_eq!(dispatch_result(manager.clone()), "real:27|optional:true");
    assert_eq!(
        std::fs::read_to_string(
            harness
                .temp_dir()
                .join("home/.pi/package-loader-fixture/effect.txt")
        )
        .unwrap(),
        "real:27"
    );
    let after = package_resolution_snapshot(&runtime);
    assert!(after.complete, "{after:?}");
    package_resolution_record(&after, &spec, "@fixture/late", ModuleResolutionKind::Resolved);
    let optional = package_resolution_record(
        &after,
        &spec,
        "@fixture/optional",
        ModuleResolutionKind::Failed,
    );
    assert_eq!(optional.diagnostic.as_deref(), Some("PIJS_PACKAGE_NOT_FOUND"));
    assert!(after.records.iter().all(|record| {
        record.kind != ModuleResolutionKind::Substituted && !record.compatibility_scan
    }));
    assert_eq!(package_resolution_snapshot(&runtime), after);
    let report = PreflightReport::from_findings(spec.extension_id, Vec::new())
        .with_module_resolution(after);
    assert_eq!(
        report.verdict,
        PreflightVerdict::Warn,
        "optional absence is retained without inventing a failed required action"
    );
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

#[test]
fn package_scan_preserves_exports_and_official_and_system_restrictions() {
    for (case, specifier, expected_code) in [
        (
            "private_export",
            "@fixture/hidden/secret",
            "ERR_PACKAGE_PATH_NOT_EXPORTED",
        ),
        (
            "official",
            "@unlisted/required",
            "PIJS_PROXY_SOURCE_RESTRICTED",
        ),
        ("system", "node:dgram", "PIJS_SYSTEM_MODULE_UNAVAILABLE"),
    ] {
        let harness = common::TestHarness::new(format!("package_refusal_{case}"));
        let source = format!(
            "import dependency from {specifier:?}; export default function() {{ dependency(); }}"
        );
        let spec = if case == "official" {
            let entry = harness.create_file("official/fixture/index.mjs", source.as_bytes());
            JsExtensionLoadSpec::from_entry_path(entry).expect("official fixture spec")
        } else {
            package_fixture(&harness, &source)
        };
        if case == "private_export" {
            install_fixture_dependency(
                &harness,
                "@fixture/hidden",
                r#"{
                    "name":"@fixture/hidden", "type":"module", "main":"./secret.mjs",
                    "exports":{".":"./index.mjs","./secret":null}
                }"#,
                &[
                    ("index.mjs", "export default () => 'public';"),
                    ("secret.mjs", "export default () => 'must remain private';"),
                ],
            );
        }
        let (manager, runtime) = package_runtime(&harness, RepairMode::AutoStrict, true);
        let error = common::run_async({
            let manager = manager.clone();
            let spec = spec.clone();
            async move { manager.load_js_extensions(vec![spec]).await }
        })
        .expect_err("scan must not replace restricted or broken dependencies with a proxy");
        assert!(error.to_string().contains(expected_code), "{case}: {error}");
        let snapshot = package_resolution_snapshot(&runtime);
        let record =
            package_resolution_record(&snapshot, &spec, specifier, ModuleResolutionKind::Failed);
        assert_eq!(record.diagnostic.as_deref(), Some(expected_code));
        assert!(record.compatibility_scan);
        assert!(record.recipe.is_none());
        assert!(
            snapshot
                .records
                .iter()
                .all(|record| record.kind != ModuleResolutionKind::Substituted),
            "restriction must never be repaired by substitution: {snapshot:?}"
        );
        assert!(common::run_async(async move {
            manager.shutdown(Duration::from_secs(3)).await
        }));
    }
}

#[test]
fn installed_commonjs_and_json_use_real_require_condition_and_resolve_paths() {
    let harness = common::TestHarness::new("installed_cjs_condition");
    let spec = package_fixture(
        &harness,
        r#"
import legacy from "fixture-cjs";
import compute from "@fixture/conditions";
import { createRequire } from "node:module";
export default function(pi) {
    pi.on("agent_start", () => {
        const require = createRequire(import.meta.url);
        const resolved = require.resolve("@fixture/conditions");
        let requireRefused = false;
        try { require("@fixture/conditions"); }
        catch (error) {
            requireRefused = error.code === "PIJS_REQUIRE_UNSUPPORTED" && String(error).includes("import()");
        }
        return { result: JSON.stringify({ legacy: legacy(), direct: compute(6), resolved, requireRefused }) };
    });
}
"#,
    );
    install_fixture_dependency(
        &harness,
        "fixture-cjs",
        r#"{"name":"fixture-cjs","main":"./index.cjs"}"#,
        &[
            (
                "index.cjs",
                "const value = require('./values.json'); const compute = require('@fixture/conditions'); module.exports = () => compute(value.number);",
            ),
            ("values.json", r#"{"number":6}"#),
        ],
    );
    install_fixture_dependency(
        &harness,
        "@fixture/conditions",
        r#"{
            "name":"@fixture/conditions", "type":"module",
            "exports":{"import":"./import.mjs","require":"./require.cjs","default":"./wrong.mjs"}
        }"#,
        &[
            ("import.mjs", "export default value => value + 5;"),
            ("require.cjs", "module.exports = value => value + 17;"),
            ("wrong.mjs", "throw new Error('wrong package export branch');"),
        ],
    );
    let (manager, runtime) = package_runtime(&harness, RepairMode::Off, false);
    load_and_verify(&manager, &spec.entry_path);
    let observed = dispatch_result(manager.clone());
    let observed: serde_json::Value = serde_json::from_str(&observed)
        .unwrap_or_else(|error| panic!("invalid executed package result {observed:?}: {error}"));
    assert_eq!(observed["legacy"], 23);
    assert_eq!(observed["direct"], 11);
    assert_eq!(observed["requireRefused"], true);
    let package_root = harness
        .temp_dir()
        .join(format!("{PACKAGE_FIXTURE_ROOT}/node_modules/@fixture/conditions"));
    let require_path = pi::extensions::safe_canonicalize(&package_root.join("require.cjs"))
        .display()
        .to_string()
        .replace('\\', "/");
    let import_path = pi::extensions::safe_canonicalize(&package_root.join("import.mjs"))
        .display()
        .to_string()
        .replace('\\', "/");
    assert_eq!(observed["resolved"], require_path);
    let snapshot = package_resolution_snapshot(&runtime);
    assert!(snapshot.complete, "{snapshot:?}");
    for path in [&require_path, &import_path] {
        assert!(
            snapshot.records.iter().any(|record| {
                record.extension_id == spec.extension_id
                    && record.specifier == "@fixture/conditions"
                    && record.kind == ModuleResolutionKind::Resolved
                    && record.resolved.as_deref() == Some(path.as_str())
            }),
            "both real condition choices must retain original specifiers: {snapshot:?}"
        );
    }
    assert!(snapshot.records.iter().all(|record| {
        record.kind != ModuleResolutionKind::Substituted
            && !record.specifier.starts_with("pijs-require:")
    }));
    let refused = package_resolution_record(
        &snapshot,
        &spec,
        "@fixture/conditions",
        ModuleResolutionKind::Failed,
    );
    assert_eq!(refused.diagnostic.as_deref(), Some("PIJS_REQUIRE_UNSUPPORTED"));
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

#[test]
fn absent_static_npm_placeholder_is_restricted_to_tainted_scan() {
    for scan in [false, true] {
        let harness = common::TestHarness::new(format!("static_npm_scan_{scan}"));
        let spec = package_fixture(
            &harness,
            "import OpenAI from 'openai'; export default pi => pi.on('agent_start', () => ({ result: typeof OpenAI }));",
        );
        let (manager, runtime) = package_runtime(&harness, RepairMode::Off, scan);
        let result = common::run_async({
            let manager = manager.clone();
            let spec = spec.clone();
            async move { manager.load_js_extensions(vec![spec]).await }
        });
        if scan {
            result.expect("explicit exploration can load the static placeholder");
            let snapshot = package_resolution_snapshot(&runtime);
            let record = package_resolution_record(
                &snapshot,
                &spec,
                "openai",
                ModuleResolutionKind::Substituted,
            );
            assert_eq!(record.recipe.as_deref(), Some("static_npm_stub_v1"));
            assert!(record.compatibility_scan);
            let report = PreflightReport::from_findings(spec.extension_id, Vec::new())
                .with_module_resolution(snapshot);
            assert_eq!(report.verdict, PreflightVerdict::Fail);
        } else {
            let error = result.expect_err("production must not expose a fake installed package");
            assert!(error.to_string().contains("PIJS_PACKAGE_NOT_FOUND"));
            let snapshot = package_resolution_snapshot(&runtime);
            let record = package_resolution_record(
                &snapshot,
                &spec,
                "openai",
                ModuleResolutionKind::Failed,
            );
            assert_eq!(record.diagnostic.as_deref(), Some("PIJS_PACKAGE_NOT_FOUND"));
            assert!(record.recipe.is_none());
        }
        assert!(common::run_async(async move {
            manager.shutdown(Duration::from_secs(3)).await
        }));
    }
}

#[test]
fn explicit_runtime_reset_clears_failed_candidate_resolution_evidence() {
    let harness = common::TestHarness::new("reset_failed_package_candidate");
    let spec = package_fixture(&harness, REQUIRED_DEPENDENCY_SOURCE);
    let (manager, runtime) = package_runtime(&harness, RepairMode::Off, false);
    common::run_async({
        let manager = manager.clone();
        let spec = spec.clone();
        async move { manager.load_js_extensions(vec![spec]).await }
    })
    .expect_err("missing required package");
    let failed = package_resolution_snapshot(&runtime);
    assert!(!failed.complete, "{failed:?}");
    package_resolution_record(&failed, &spec, "@fixture/missing", ModuleResolutionKind::Failed);
    common::run_async({
        let runtime = runtime.clone();
        async move { runtime.reset_transient_state().await }
    })
    .expect("reset failed candidate evidence");
    let reset = package_resolution_snapshot(&runtime);
    assert!(reset.complete, "{reset:?}");
    assert!(reset.records.is_empty(), "{reset:?}");
    assert!(common::run_async(async move {
        manager.shutdown(Duration::from_secs(3)).await
    }));
}

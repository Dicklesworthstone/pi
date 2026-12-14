//! Integration tests for extension preflight analysis.
//!
//! This suite validates end-to-end behavior across:
//! - `CompatibilityScanner` extraction
//! - `PreflightAnalyzer` policy + compatibility evaluation
//! - structured report categories and verdicts

use pi::extension_preflight::{
    FindingCategory, FindingSeverity, PreflightAnalyzer, PreflightReport, PreflightVerdict,
};
use pi::extensions::{
    CompatCapabilityEvidence, CompatEvidence, CompatIssueEvidence, CompatLedger,
    CompatRewriteEvidence, CompatibilityScanner, ExtensionPolicy,
};
use std::fs;

fn analyze_source(source: &str) -> PreflightReport {
    let policy = ExtensionPolicy::default();
    let analyzer = PreflightAnalyzer::new(&policy, Some("test-ext"));
    analyzer.analyze_source("test-ext", source)
}

fn analyze_path_source(source: &str) -> PreflightReport {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("extension.ts");
    fs::write(&entry, source).expect("write extension file");

    let policy = ExtensionPolicy::default();
    let analyzer = PreflightAnalyzer::new(&policy, Some("test-ext"));
    analyzer.analyze(&entry)
}

#[test]
fn compatibility_contracts_keep_their_public_type_identity() {
    assert_eq!(
        std::any::type_name::<CompatEvidence>(),
        "pi::extensions::CompatEvidence"
    );
    assert_eq!(
        std::any::type_name::<CompatCapabilityEvidence>(),
        "pi::extensions::CompatCapabilityEvidence"
    );
    assert_eq!(
        std::any::type_name::<CompatRewriteEvidence>(),
        "pi::extensions::CompatRewriteEvidence"
    );
    assert_eq!(
        std::any::type_name::<CompatIssueEvidence>(),
        "pi::extensions::CompatIssueEvidence"
    );
    assert_eq!(
        std::any::type_name::<CompatLedger>(),
        "pi::extensions::CompatLedger"
    );
    assert_eq!(
        std::any::type_name::<CompatibilityScanner>(),
        "pi::extensions::CompatibilityScanner"
    );
}

#[test]
fn decomposed_extension_contracts_keep_their_public_type_identity() {
    macro_rules! assert_extension_type_identity {
        ($($name:ident),+ $(,)?) => {
            $(
                assert_eq!(
                    std::any::type_name::<pi::extensions::$name>(),
                    concat!("pi::extensions::", stringify!($name)),
                );
            )+
        };
    }

    assert_extension_type_identity!(
        FsOp,
        FsScopes,
        FsConnector,
        ExtensionPermissionTrust,
        ExtensionPermissionSnapshot,
        ExtensionPermissionDriftClass,
        ExtensionPermissionRiskLevel,
        ExtensionPermissionProvenanceStatus,
        ExtensionPermissionDriftVerdict,
        ExtensionPermissionDriftReport,
        DangerousCommandClass,
        ExecRiskTier,
        ExecMediationPolicy,
        ExecMediationResult,
        SecretBrokerPolicy,
        ExecMediationLedgerEntry,
        SecretBrokerLedgerEntry,
        ExecMediationArtifact,
        SecretBrokerArtifact,
        ExtensionMessage,
        ExtensionBody,
        RegisterPayload,
        CapabilityManifest,
        CapabilityRequirement,
        CapabilityScope,
        CapabilityProvenance,
        CapabilityIntegrityAttestation,
        CapabilityPublisherAttestation,
        ToolCallPayload,
        ToolResultPayload,
        HostCallPayload,
        HostCallErrorCode,
        HostCallError,
        HostStreamChunk,
        HostStreamBackpressure,
        HostResultPayload,
        CommonHostcallOpcode,
        HostcallReactorConfig,
        HostcallReactorRequest,
        HostcallReactorCompletion,
        HostcallReactorBackpressure,
        HostcallReactorTelemetry,
        HostcallReactorMesh,
        SlashCommandPayload,
        SlashResultPayload,
        EventHookPayload,
        LogPayload,
        LogCorrelation,
        LogSource,
        LogComponent,
        LogLevel,
        ErrorPayload,
        ExtensionUiRequest,
        ExtensionUiResponse,
        ExtensionDeliverAs,
        ExtensionSendMessage,
        ExtensionSendUserMessage,
        ExtensionAiCompletionRequest,
    );

    assert_eq!(
        std::any::type_name::<pi::extensions::HostCallContext<'static>>(),
        "pi::extensions::HostCallContext<'_>",
    );
    assert_eq!(
        std::any::type_name::<&dyn pi::extensions::ExtensionSession>(),
        "&dyn pi::extensions::ExtensionSession",
    );
    assert_eq!(
        std::any::type_name::<&dyn pi::extensions::ExtensionHostActions>(),
        "&dyn pi::extensions::ExtensionHostActions",
    );
}

#[test]
fn empty_extension_reports_pass() {
    let report = analyze_source("// empty extension\n");
    assert_eq!(report.verdict, PreflightVerdict::Pass);
    assert_eq!(report.summary.errors, 0);
    assert_eq!(report.summary.warnings, 0);
    assert!(report.findings.is_empty());
}

#[test]
fn forbidden_builtin_import_reports_error_and_fail() {
    let report = analyze_path_source(
        r#"
import { createContext } from "vm";
const ctx = createContext({});
"#,
    );

    assert_eq!(report.verdict, PreflightVerdict::Fail);
    assert!(report.findings.iter().any(|finding| {
        finding.category == FindingCategory::ForbiddenPattern
            && finding.severity == FindingSeverity::Error
            && finding.message.contains("forbidden")
    }));
}

#[test]
fn flagged_eval_reports_warning() {
    let report = analyze_path_source(
        r#"
const v = eval("1 + 1");
"#,
    );

    assert_eq!(report.verdict, PreflightVerdict::Warn);
    assert!(report.findings.iter().any(|finding| {
        finding.category == FindingCategory::FlaggedPattern
            && finding.severity == FindingSeverity::Warning
            && finding.message.contains("eval")
    }));
}

#[test]
fn denied_exec_capability_is_reported() {
    let report = analyze_source(
        r#"
import { spawn } from "node:child_process";
spawn("echo", ["hello"]);
"#,
    );

    assert_eq!(report.verdict, PreflightVerdict::Fail);
    assert!(report.findings.iter().any(|finding| {
        finding.category == FindingCategory::CapabilityPolicy
            && finding.severity == FindingSeverity::Error
            && finding.message.contains("exec")
    }));
}

#[test]
fn commented_patterns_do_not_create_false_findings() {
    let report = analyze_path_source(
        r#"
// import { createContext } from "vm";
/*
process.binding("fs");
const bad = eval("2 + 2");
*/
import fs from "fs";
const data = fs.readFileSync("/tmp/demo", "utf8");
"#,
    );

    // No forbidden/flagged findings should be produced from commented patterns.
    assert!(
        !report
            .findings
            .iter()
            .any(|finding| finding.message.contains("process.binding"))
    );
    assert!(
        !report
            .findings
            .iter()
            .any(|finding| finding.message.contains("eval("))
    );

    // Live fs import is fully supported, so this should remain PASS.
    assert_eq!(report.verdict, PreflightVerdict::Pass);
}

#[test]
fn scanner_and_preflight_category_counts_align() {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("sample.ts");
    fs::write(
        &entry,
        r#"
import { createContext } from "vm";
const a = eval("1");
const b = new Function("return 2");
"#,
    )
    .expect("write sample file");

    let scanner = CompatibilityScanner::new(dir.path().to_path_buf());
    let ledger = scanner.scan_path(&entry).expect("scan");

    let policy = ExtensionPolicy::default();
    let analyzer = PreflightAnalyzer::new(&policy, Some("test-ext"));
    let report = analyzer.analyze(&entry);

    let forbidden_count = report
        .findings
        .iter()
        .filter(|finding| finding.category == FindingCategory::ForbiddenPattern)
        .count();
    let flagged_count = report
        .findings
        .iter()
        .filter(|finding| finding.category == FindingCategory::FlaggedPattern)
        .count();

    assert_eq!(forbidden_count, ledger.forbidden.len());
    assert_eq!(flagged_count, ledger.flagged.len());
}

#[test]
fn report_json_contains_core_fields() {
    let report = analyze_source(
        r#"
import { spawn } from "node:child_process";
const x = eval("1");
"#,
    );

    let json = report.to_json().expect("serialize report");
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse report json");

    assert!(value.get("schema").is_some());
    assert!(value.get("verdict").is_some());
    assert!(value.get("summary").is_some());
    assert!(value.get("findings").is_some());
}

#[test]
fn path_preflight_observes_installed_packages_and_respects_exports() {
    let directory = tempfile::tempdir().expect("extension directory");
    fs::create_dir(directory.path().join("src")).expect("create nested entry directory");
    fs::write(
        directory.path().join("package.json"),
        r#"{"name":"package-preflight","pi":{"extensions":["./src/extension.mjs"]}}"#,
    )
    .expect("declare ownership of nested extension entry");
    let entry = directory.path().join("src/extension.mjs");
    fs::write(&entry, "import probe from 'preflight-package';\n")
        .expect("write extension import");
    let policy = ExtensionPolicy::default();
    let analyzer = PreflightAnalyzer::new(&policy, Some("package-preflight"));

    let missing = analyzer.analyze(&entry);
    assert_eq!(missing.verdict, PreflightVerdict::Warn);
    assert!(missing.module_resolution.is_none(), "static analysis is not execution evidence");
    assert!(missing.findings.iter().any(|finding| {
        finding.message.contains("preflight-package") && finding.message.contains("not installed")
    }));

    let package = directory.path().join("node_modules/preflight-package");
    fs::create_dir_all(&package).expect("create installed package");
    fs::write(
        package.join("package.json"),
        r#"{"name":"preflight-package","main":"./forbidden.mjs","exports":{".":"./entry.mjs","./private":null}}"#,
    )
    .expect("write package exports");
    fs::write(package.join("entry.mjs"), "export default () => 42;\n")
        .expect("write real entry");
    fs::write(package.join("forbidden.mjs"), "throw new Error('main must not win');\n")
        .expect("write deliberately different main entry");

    let installed = analyzer.analyze(&entry);
    assert_eq!(installed.verdict, PreflightVerdict::Pass);
    assert!(installed.module_resolution.is_none());
    assert!(installed.findings.iter().any(|finding| {
        finding.severity == FindingSeverity::Info
            && finding.message.contains("entry.mjs")
            && finding.message.contains("has not been executed")
    }));

    fs::write(&entry, "import hidden from 'preflight-package/private';\n")
        .expect("write denied subpath import");
    let denied = analyzer.analyze(&entry);
    assert_eq!(denied.verdict, PreflightVerdict::Warn);
    assert!(denied.findings.iter().any(|finding| {
        finding.message.contains("ERR_PACKAGE_PATH_NOT_EXPORTED")
            && finding.message.contains("preflight-package/private")
    }));
    assert!(!denied.findings.iter().any(|finding| finding.message.contains("resolves to")));
}

#[test]
fn source_only_preflight_cannot_certify_external_dependency_installation() {
    for specifier in ["uninstalled-probe", "jsdom"] {
        let report = analyze_source(&format!("import dependency from '{specifier}';\n"));
        assert_eq!(report.verdict, PreflightVerdict::Warn, "{specifier}");
        assert!(report.module_resolution.is_none());
        assert!(report.findings.iter().any(|finding| {
            finding.message.contains(specifier)
                && finding.message.contains("has not checked its installation or behavior")
        }));
    }
}

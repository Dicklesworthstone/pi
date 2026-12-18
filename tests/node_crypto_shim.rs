//! Unit tests for the node:crypto shim (bd-1av0.3).
//!
//! Tests verify that `createHash`, `createHmac`, `randomUUID`, `randomBytes`,
//! `randomInt`, `timingSafeEqual`, `getHashes`, the key-derivation callbacks,
//! and encoded Ed25519 key generation produce output matching Node.js semantics.
//! Crypto operations delegate to real Rust crates via hostcalls registered on
//! the production extension runtime.

mod common;

use pi::extensions::{
    ExtensionEventName, ExtensionManager, JsExtensionLoadSpec, JsExtensionRuntimeHandle,
};
use pi::extensions_js::PiJsRuntimeConfig;
use pi::tools::ToolRegistry;
use std::sync::{Arc, Mutex, OnceLock};
use tracing_subscriber::layer::SubscriberExt;

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Load a JS extension and return the manager.
fn load_ext(harness: &common::TestHarness, source: &str) -> ExtensionManager {
    let cwd = harness.temp_dir().to_path_buf();
    let ext_entry_path = harness.create_file("extensions/crypto_test.mjs", source.as_bytes());
    let spec = JsExtensionLoadSpec::from_entry_path(&ext_entry_path).expect("load spec");

    let manager = ExtensionManager::new();
    let tools = Arc::new(ToolRegistry::new(&[], &cwd, None));
    let js_config = PiJsRuntimeConfig {
        cwd: cwd.display().to_string(),
        ..Default::default()
    };

    let runtime = common::run_async({
        let manager = manager.clone();
        let tools = Arc::clone(&tools);
        async move {
            JsExtensionRuntimeHandle::start(js_config, tools, manager)
                .await
                .expect("start js runtime")
        }
    });
    manager.set_js_runtime(runtime);

    common::run_async({
        let manager = manager.clone();
        async move {
            manager
                .load_js_extensions(vec![spec])
                .await
                .expect("load extension");
        }
    });

    manager
}

/// Build an extension that computes a crypto expression and returns it via
/// the `agent_start` event handler.
fn crypto_ext_source(js_expr: &str) -> String {
    format!(
        r#"
import crypto, {{
  generateKeyPairSync as namedGenerateKeyPairSync,
  getCryptoCapabilities as namedGetCryptoCapabilities,
}} from "node:crypto";
import {{ Buffer as NodeBuffer }} from "node:buffer";
const {{
  createHash,
  createHmac,
  randomUUID,
  randomBytes,
  randomInt,
  timingSafeEqual,
  getHashes,
  pbkdf2Sync,
  pbkdf2,
  scryptSync,
  scrypt,
  createCipheriv,
  createDecipheriv,
  sign,
  verify,
  generateKeyPairSync,
  getCryptoCapabilities,
  publicEncrypt,
  privateDecrypt,
}} = crypto;

export default function activate(pi) {{
  pi.on("agent_start", async (event, ctx) => {{
    let result;
    try {{
      result = String(await ({js_expr}));
    }} catch (e) {{
      result = "ERROR:" + e.message;
    }}
    return {{ result }};
  }});
}}
"#
    )
}

/// Evaluate a crypto JS expression: loads extension, fires `agent_start`, returns result.
fn eval_crypto(js_expr: &str) -> String {
    let harness = common::TestHarness::new("crypto_shim");
    let source = crypto_ext_source(js_expr);
    let mgr = load_ext(&harness, &source);

    let response = common::run_async(async move {
        mgr.dispatch_event_with_response(ExtensionEventName::AgentStart, None, 10000)
            .await
            .expect("dispatch agent_start")
    });

    response
        .and_then(|v| v.get("result").and_then(|r| r.as_str()).map(String::from))
        .unwrap_or_else(|| "NO_RESPONSE".to_string())
}

/// Capture the native error reporter across the production actor thread.
/// A thread-local subscriber would only see the test caller, not that actor.
/// Unique sentinels keep parallel crypto tests from sharing observations.
fn crypto_callback_errors() -> &'static Arc<Mutex<Vec<String>>> {
    static ERRORS: OnceLock<Arc<Mutex<Vec<String>>>> = OnceLock::new();
    ERRORS.get_or_init(|| {
        struct Capture(Arc<Mutex<Vec<String>>>);

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                if event.metadata().target() != "pijs.console"
                    || *event.metadata().level() != tracing::Level::ERROR
                {
                    return;
                }
                struct Message(String);
                impl tracing::field::Visit for Message {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.0 = format!("{value:?}");
                        }
                    }
                }
                let mut message = Message(String::new());
                event.record(&mut message);
                if message.0.contains("pi-crypto-callback-") {
                    self.0
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(message.0);
                }
            }
        }

        let errors = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(Capture(Arc::clone(&errors)));
        tracing::subscriber::set_global_default(subscriber)
            .expect("install the crypto test binary's native callback error collector");
        errors
    })
}

/// Exercise a real asynchronous derivation, including a user callback that throws.
fn assert_async_crypto_callback_once(name: &str, operation: &str, expected_key: Option<&str>) {
    let errors = crypto_callback_errors();
    let sentinel = format!("pi-crypto-callback-{name}-{}", uuid::Uuid::new_v4());
    let sentinel_json = serde_json::to_string(&sentinel).expect("callback sentinel JSON");
    let result = eval_crypto(&format!(
        r#"(async () => {{
        const events = ["before"];
        const deliveries = [];
        let returned = false;
        let intercepted = 0;
        console.error = () => {{ intercepted++; }};
        let finish;
        const completed = new Promise(resolve => {{ finish = resolve; }});
        const callback = (error, value) => {{
            events.push("callback");
            deliveries.push({{
                error: error == null ? null : String(error),
                key: value === undefined ? null : value.toString("hex"),
                afterReturn: returned,
            }});
            finish();
            if (deliveries.length === 1) throw new Error({sentinel_json});
        }};
        const returnValue = {operation};
        returned = true;
        events.push("returned");
        await completed;
        const followup = await new Promise((resolve, reject) => {{
            pbkdf2("password", "salt", 1, 16, "sha256", (error, value) => {{
                if (error) reject(error);
                else resolve(value.toString("hex"));
            }});
        }});
        return JSON.stringify({{
            events, deliveries, followup, intercepted,
            returnedUndefined: returnValue === undefined,
        }});
    }})()"#,
    ));
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("{name}: invalid callback result {result:?}: {error}"));
    assert_eq!(
        result["events"],
        serde_json::json!(["before", "returned", "callback"]),
        "{name}: {result}"
    );
    let deliveries = result["deliveries"].as_array().expect("callback deliveries");
    assert_eq!(deliveries.len(), 1, "{name}: {result}");
    assert_eq!(deliveries[0]["afterReturn"], true, "{name}: {result}");
    if let Some(key) = expected_key {
        assert!(deliveries[0]["error"].is_null(), "{name}: {result}");
        assert_eq!(deliveries[0]["key"], key, "{name}: {result}");
    } else {
        assert!(
            deliveries[0]["error"]
                .as_str()
                .is_some_and(|error| !error.is_empty()),
            "{name}: {result}"
        );
        assert!(deliveries[0]["key"].is_null(), "{name}: {result}");
    }
    assert_eq!(result["returnedUndefined"], true, "{name}: {result}");
    assert_eq!(result["intercepted"], 0, "{name}: {result}");
    assert_eq!(
        result["followup"], "120fb6cffcf8b32c43e7225256c4f837",
        "a throwing {name} callback must not stall later work: {result}"
    );
    let errors = errors
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let observed: Vec<&String> = errors
        .iter()
        .filter(|message| message.contains(&sentinel))
        .collect();
    assert_eq!(observed.len(), 1, "{name}: host callback errors: {observed:?}");
    assert!(
        observed[0].contains("Crypto callback error:"),
        "{name}: user exception must reach the native callback reporter: {observed:?}"
    );
}

/// Evaluate the production `node:crypto` module in a bare `QuickJS` context.
///
/// The full extension runtime intentionally installs non-configurable native
/// crypto bridges, so tests must not mutate those production capabilities to
/// simulate an initialization failure. A bare context provides the honest
/// missing-hostcall state while exercising the exact shipped module source.
fn eval_crypto_without_hostcalls(js_expr: &str) -> String {
    let runtime = rquickjs::Runtime::new().expect("create bare QuickJS runtime");
    let context = rquickjs::Context::full(&runtime).expect("create bare QuickJS context");

    context
        .with(|ctx| -> rquickjs::Result<String> {
            let (_, buffer_evaluation) = rquickjs::Module::declare(
                ctx.clone(),
                "node:buffer",
                pi::buffer_shim::NODE_BUFFER_JS,
            )?
            .eval()?;
            buffer_evaluation.finish::<()>()?;

            let (module, evaluation) = rquickjs::Module::declare(
                ctx.clone(),
                "node:crypto",
                pi::crypto_shim::NODE_CRYPTO_JS,
            )?
            .eval()?;
            evaluation.finish::<()>()?;

            let namespace = module.namespace()?;
            let globals = ctx.globals();
            for name in [
                "createHash",
                "randomBytes",
                "randomUUID",
                "randomInt",
                "generateKeyPairSync",
                "getCryptoCapabilities",
                "publicEncrypt",
                "privateDecrypt",
            ] {
                let function: rquickjs::Function<'_> = namespace.get(name)?;
                globals.set(name, function)?;
            }
            let default_export: rquickjs::Object<'_> = namespace.get("default")?;
            globals.set("crypto", default_export)?;

            ctx.eval::<(), _>(format!(
                "globalThis.__crypto_missing_hostcall_result = String({js_expr});"
            ))?;
            globals.get("__crypto_missing_hostcall_result")
        })
        .expect("evaluate node:crypto without native hostcalls")
}

// ─── SHA-256 Tests ──────────────────────────────────────────────────────────

#[test]
fn sha256_hello_hex() {
    let result = eval_crypto(r#"createHash("sha256").update("hello").digest("hex")"#);
    assert_eq!(
        result, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        "SHA-256 of 'hello' must match Node.js"
    );
}

#[test]
fn sha256_empty_hex() {
    let result = eval_crypto(r#"createHash("sha256").update("").digest("hex")"#);
    assert_eq!(
        result,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn sha256_base64() {
    let result = eval_crypto(r#"createHash("sha256").update("hello").digest("base64")"#);
    assert_eq!(result, "LPJNul+wow4m6DsqxbninhsWHlwfp0JecwQzYpOLmCQ=");
}

#[test]
fn sha256_chained_update() {
    let result =
        eval_crypto(r#"createHash("sha256").update("hello").update(" world").digest("hex")"#);
    assert_eq!(
        result,
        "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    );
}

// ─── SHA-1 Tests ────────────────────────────────────────────────────────────

#[test]
fn sha1_hello_hex() {
    let result = eval_crypto(r#"createHash("sha1").update("hello").digest("hex")"#);
    assert_eq!(result, "aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d");
}

// ─── MD5 Tests ──────────────────────────────────────────────────────────────

#[test]
fn md5_hello_hex() {
    let result = eval_crypto(r#"createHash("md5").update("hello").digest("hex")"#);
    assert_eq!(result, "5d41402abc4b2a76b9719d911017c592");
}

// ─── SHA-384/SHA-512 Tests ─────────────────────────────────────────────────

#[test]
fn sha384_hello_hex() {
    let result = eval_crypto(r#"createHash("sha384").update("hello").digest("hex")"#);
    assert_eq!(
        result,
        "59e1748777448c69de6b800d7a33bbfb9ff1b463e44354c3553bcdb9c666fa90125a3c79f90397bdf5f6a13de828684f"
    );
}

#[test]
fn sha512_hello_hex() {
    let result = eval_crypto(r#"createHash("sha512").update("hello").digest("hex")"#);
    assert_eq!(
        result,
        "9b71d224bd62f3785d96d46ad3ea3d73319bfbc2890caadae2dff72519673ca72323c3d99ba5c11d7c7acc6e14b8c5da0c4663475c2e5c3adef46f73bcdec043"
    );
}

// ─── HMAC Tests ─────────────────────────────────────────────────────────────

#[test]
fn hmac_sha256_hex() {
    let result = eval_crypto(r#"createHmac("sha256", "secret").update("hello").digest("hex")"#);
    assert_eq!(
        result,
        "88aab3ede8d3adf94d26ab90d3bafd4a2083070c3bcce9c014ee04a443847c0b"
    );
}

#[test]
fn hmac_sha384_hex() {
    let result = eval_crypto(r#"createHmac("sha384", "secret").update("hello").digest("hex")"#);
    assert_eq!(
        result,
        "7e1e620ca0068fd1fce00c1ad3f5c6dbb12874dd2fb9c26502d09d0d804f2c0ba1d921b9458416cba480417571001e18"
    );
}

#[test]
fn hmac_sha1_hex() {
    let result = eval_crypto(r#"createHmac("sha1", "key").update("data").digest("hex")"#);
    assert_eq!(result, "104152c5bfdca07bc633eebd46199f0255c9f49d");
}

// ─── randomUUID Tests ───────────────────────────────────────────────────────

#[test]
fn random_uuid_format() {
    let result = eval_crypto("randomUUID()");
    let re =
        regex::Regex::new(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
            .unwrap();
    assert!(
        re.is_match(&result),
        "UUID should be valid v4 format, got: {result}"
    );
}

#[test]
fn random_uuid_uniqueness() {
    let result = eval_crypto("randomUUID() + '|' + randomUUID()");
    let parts: Vec<&str> = result.split('|').collect();
    assert_eq!(parts.len(), 2);
    assert_ne!(parts[0], parts[1], "Two UUIDs should differ");
}

// ─── randomBytes Tests ──────────────────────────────────────────────────────

#[test]
fn random_bytes_length() {
    let result = eval_crypto("randomBytes(16).length");
    assert_eq!(result, "16");
}

#[test]
fn random_bytes_hex_encoding() {
    let result = eval_crypto("randomBytes(4).toString('hex').length");
    assert_eq!(result, "8");
}

#[test]
fn random_bytes_hex_valid() {
    let result = eval_crypto("randomBytes(16).toString('hex')");
    let re = regex::Regex::new(r"^[0-9a-f]{32}$").unwrap();
    assert!(
        re.is_match(&result),
        "randomBytes hex should be 32 hex chars, got: {result}"
    );
}

#[test]
fn random_bytes_rejects_non_integer() {
    let result = eval_crypto(
        r#"(() => {
        try {
            randomBytes(3.5);
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("non-negative integer"),
        "Expected randomBytes to reject non-integer size, got: {result}"
    );
}

// ─── randomInt Tests ────────────────────────────────────────────────────────

#[test]
fn random_int_range() {
    let result = eval_crypto(
        r#"(() => {
        const vals = [];
        for (let i = 0; i < 100; i++) vals.push(randomInt(10, 20));
        return vals.every(v => v >= 10 && v < 20) ? "ok" : "fail:" + JSON.stringify(vals);
    })()"#,
    );
    assert_eq!(result, "ok");
}

#[test]
fn random_int_single_arg() {
    let result = eval_crypto(
        r#"(() => {
        const vals = [];
        for (let i = 0; i < 100; i++) vals.push(randomInt(5));
        return vals.every(v => v >= 0 && v < 5) ? "ok" : "fail:" + JSON.stringify(vals);
    })()"#,
    );
    assert_eq!(result, "ok");
}

#[test]
fn random_int_rejects_min_ge_max() {
    let result = eval_crypto(
        r#"(() => {
        try {
            randomInt(5, 5);
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("min must be less than max"),
        "Expected min>=max to throw, got: {result}"
    );
}

// ─── timingSafeEqual Tests ──────────────────────────────────────────────────

#[test]
fn timing_safe_equal_same() {
    let result = eval_crypto(
        r"(() => {
        const a = new Uint8Array([1, 2, 3, 4]);
        const b = new Uint8Array([1, 2, 3, 4]);
        return timingSafeEqual(a, b);
    })()",
    );
    assert_eq!(result, "true");
}

#[test]
fn timing_safe_equal_different() {
    let result = eval_crypto(
        r"(() => {
        const a = new Uint8Array([1, 2, 3, 4]);
        const b = new Uint8Array([1, 2, 3, 5]);
        return timingSafeEqual(a, b);
    })()",
    );
    assert_eq!(result, "false");
}

#[test]
fn timing_safe_equal_length_mismatch() {
    let result = eval_crypto(
        r#"(() => {
        const a = new Uint8Array([1, 2, 3]);
        const b = new Uint8Array([1, 2, 3, 4]);
        try { timingSafeEqual(a, b); return "no-throw"; } catch(e) { return "threw:" + e.message; }
    })()"#,
    );
    assert!(
        result.contains("threw:"),
        "Should throw on length mismatch, got: {result}"
    );
}

// ─── getHashes Tests ────────────────────────────────────────────────────────

#[test]
fn get_hashes_includes_standard() {
    let result = eval_crypto("JSON.stringify(getHashes().sort())");
    let hashes: Vec<String> = serde_json::from_str(&result).expect("parse JSON");
    assert!(hashes.contains(&"sha256".to_string()));
    assert!(hashes.contains(&"sha384".to_string()));
    assert!(hashes.contains(&"sha1".to_string()));
    assert!(hashes.contains(&"md5".to_string()));
    assert!(hashes.contains(&"sha512".to_string()));
}

// ─── Import style tests ────────────────────────────────────────────────────

#[test]
fn named_import_works() {
    let harness = common::TestHarness::new("crypto_named_import");
    let source = r#"
import { createHash } from "node:crypto";

export default function activate(pi) {
  pi.on("agent_start", (event, ctx) => {
    return { result: createHash("sha256").update("test").digest("hex") };
  });
}
"#;
    let mgr = load_ext(&harness, source);
    let response = common::run_async(async move {
        mgr.dispatch_event_with_response(ExtensionEventName::AgentStart, None, 10000)
            .await
            .expect("dispatch")
    });
    let result = response
        .and_then(|v| v.get("result").and_then(|r| r.as_str()).map(String::from))
        .unwrap_or_default();
    assert_eq!(
        result, "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "SHA-256 of 'test'"
    );
}

#[test]
fn bare_crypto_import_works() {
    let harness = common::TestHarness::new("crypto_bare_import");
    let source = r#"
import crypto from "crypto";

export default function activate(pi) {
  pi.on("agent_start", (event, ctx) => {
    return { result: crypto.createHash("md5").update("abc").digest("hex") };
  });
}
"#;
    let mgr = load_ext(&harness, source);
    let response = common::run_async(async move {
        mgr.dispatch_event_with_response(ExtensionEventName::AgentStart, None, 10000)
            .await
            .expect("dispatch")
    });
    let result = response
        .and_then(|v| v.get("result").and_then(|r| r.as_str()).map(String::from))
        .unwrap_or_default();
    assert_eq!(result, "900150983cd24fb0d6963f7d28e17f72");
}

// ─── Digest returns Buffer-like object ──────────────────────────────────────

#[test]
fn digest_no_encoding_returns_buffer() {
    let result = eval_crypto(
        r#"(() => {
        const buf = createHash("sha256").update("hello").digest();
        return typeof buf.toString === "function" ? buf.toString("hex") : "no-toString";
    })()"#,
    );
    assert_eq!(
        result,
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    );
}

#[test]
fn create_hash_unsupported_encoding_throws() {
    let result = eval_crypto(
        r#"(() => {
        try {
            createHash("sha256").update("hello").digest("utf16le");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("unsupported encoding"),
        "Expected unsupported-encoding error, got: {result}"
    );
}

#[test]
fn create_hmac_unsupported_encoding_throws() {
    let result = eval_crypto(
        r#"(() => {
        try {
            createHmac("sha256", "secret").update("hello").digest("utf16le");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("unsupported encoding"),
        "Expected unsupported-encoding error, got: {result}"
    );
}

#[test]
fn create_hash_second_digest_throws() {
    let result = eval_crypto(
        r#"(() => {
        const hash = createHash("sha256").update("hello");
        hash.digest("hex");
        try {
            hash.digest("hex");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("digest() already called"),
        "Expected repeated digest() to throw, got: {result}"
    );
}

#[test]
fn create_hash_update_after_digest_throws() {
    let result = eval_crypto(
        r#"(() => {
        const hash = createHash("sha256").update("hello");
        hash.digest("hex");
        try {
            hash.update("world");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("digest() already called"),
        "Expected update() after digest() to throw, got: {result}"
    );
}

#[test]
fn hash_update_latin1_input_encoding_uses_single_byte_string() {
    let result = eval_crypto(r#"createHash("sha256").update("\u00ffA", "latin1").digest("hex")"#);
    assert_eq!(
        result, "be611a063fe2322ed4671804fd2e68027756b32e14ec8d64f2e790344eb93261",
        "Hash.update latin1 input encoding should match Node Buffer single-byte semantics"
    );
}

#[test]
fn create_hmac_second_digest_throws() {
    let result = eval_crypto(
        r#"(() => {
        const hmac = createHmac("sha256", "secret").update("hello");
        hmac.digest("hex");
        try {
            hmac.digest("hex");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("digest() already called"),
        "Expected repeated HMAC digest() to throw, got: {result}"
    );
}

#[test]
fn create_hmac_update_after_digest_throws() {
    let result = eval_crypto(
        r#"(() => {
        const hmac = createHmac("sha256", "secret").update("hello");
        hmac.digest("hex");
        try {
            hmac.update("world");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("digest() already called"),
        "Expected HMAC update() after digest() to throw, got: {result}"
    );
}

#[test]
fn hmac_update_latin1_binary_ascii_use_single_byte_strings() {
    let result = eval_crypto(
        r#"(() => {
        return ["latin1", "binary", "ascii"]
            .map((enc) => createHmac("sha256", "secret")
                .update("\u00ffA", enc)
                .digest("hex"))
            .join("|");
    })()"#,
    );
    assert_eq!(
        result,
        concat!(
            "bbd41c1d309f223632dd368957de328977b73705b7001c50d270fe61ff1b9015|",
            "bbd41c1d309f223632dd368957de328977b73705b7001c50d270fe61ff1b9015|",
            "bbd41c1d309f223632dd368957de328977b73705b7001c50d270fe61ff1b9015"
        ),
        "latin1/binary/ascii input encodings should match Node Buffer single-byte semantics"
    );
}

#[test]
fn create_hmac_key_encoding_option_matches_node_vectors() {
    let result = eval_crypto(
        r#"(() => {
        return [
            createHmac("sha256", "\u00ffA").update("data").digest("hex"),
            createHmac("sha256", "\u00ffA", { encoding: "utf8" }).update("data").digest("hex"),
            createHmac("sha256", "\u00ffA", { encoding: "latin1" }).update("data").digest("hex"),
            createHmac("sha256", "\u00ffA", { encoding: "binary" }).update("data").digest("hex"),
        ].join("|");
    })()"#,
    );
    assert_eq!(
        result,
        concat!(
            "3919b4895e983e4f4a93c7dac6d603ccc8d15a166f2fc6193637d66800f925fc|",
            "3919b4895e983e4f4a93c7dac6d603ccc8d15a166f2fc6193637d66800f925fc|",
            "cd94c8465ef9705cd72ea90cb12e9cfb8196f355277b69195c2b38ab88b4989b|",
            "cd94c8465ef9705cd72ea90cb12e9cfb8196f355277b69195c2b38ab88b4989b"
        ),
        "createHmac key encoding option should match Node vectors"
    );
}

#[test]
fn create_hmac_rejects_unsupported_key_encoding_option() {
    let result = eval_crypto(
        r#"(() => {
        try {
            createHmac("sha256", "secret", { encoding: "utf16le" });
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("unsupported input encoding"),
        "Expected unsupported key encoding to throw, got: {result}"
    );
}

#[test]
fn pbkdf2_sync_derives_expected_key() {
    let result =
        eval_crypto(r#"pbkdf2Sync("password", "salt", 1000, 16, "sha256").toString("hex")"#);
    assert_eq!(
        result, "632c2812e46d4604102ba7618e9d6d7d",
        "pbkdf2Sync derived key mismatch"
    );
}

#[test]
fn pbkdf2_sync_accepts_digest_variants() {
    let result =
        eval_crypto(r#"pbkdf2Sync("password", "salt", 1000, 16, "SHA-256").toString("hex")"#);
    assert_eq!(
        result, "632c2812e46d4604102ba7618e9d6d7d",
        "pbkdf2Sync should accept digest variants"
    );
}

#[test]
fn pbkdf2_async_derives_expected_key() {
    let result = eval_crypto(
        r#"new Promise((resolve, reject) => {
        pbkdf2("password", "salt", 1000, 16, "sha256", (err, value) => {
            if (err) reject(err);
            else resolve(value.toString("hex"));
        });
    })"#,
    );
    assert_eq!(
        result, "632c2812e46d4604102ba7618e9d6d7d",
        "pbkdf2 async derived key mismatch"
    );
}

#[test]
fn kdf_callbacks_are_deferred_once_and_report_user_exceptions() {
    for (name, operation, key) in [
        (
            "pbkdf2",
            r#"pbkdf2("password", "salt", 1, 16, "sha256", callback)"#,
            "120fb6cffcf8b32c43e7225256c4f837",
        ),
        (
            "scrypt-options",
            r#"scrypt("password", "salt", 16, { N: 16 }, callback)"#,
            "f876178f94837d8721ec9d794a5e6232",
        ),
        (
            "scrypt-default",
            r#"scrypt("password", "salt", 16, callback)"#,
            "745731af4484f323968969eda289aeee",
        ),
    ] {
        assert_async_crypto_callback_once(name, operation, Some(key));
    }
}

#[test]
fn pbkdf2_computation_failure_is_delivered_once_asynchronously() {
    // Node accepts shake128 as a digest name, then reports its unsupported
    // PBKDF2 computation asynchronously. Pi's native engine also cannot derive
    // it; the specific engine error text is deliberately not part of this test.
    assert_async_crypto_callback_once(
        "pbkdf2-failure",
        r#"pbkdf2("password", "salt", 1, 16, "shake128", callback)"#,
        None,
    );
}

#[test]
fn callback_kdf_outlives_a_successfully_returned_event_handler() {
    for (name, operation, key) in [
        (
            "pbkdf2",
            r#"pbkdf2("password", "salt", 1000, 16, "sha256", callback)"#,
            "632c2812e46d4604102ba7618e9d6d7d",
        ),
        (
            "scrypt-options",
            r#"scrypt("password", "salt", 16, { N: 16 }, callback)"#,
            "f876178f94837d8721ec9d794a5e6232",
        ),
        (
            "scrypt-default",
            r#"scrypt("password", "salt", 16, callback)"#,
            "745731af4484f323968969eda289aeee",
        ),
    ] {
        let harness = common::TestHarness::new("crypto_callback_after_event");
        let source = format!(
            r#"
import {{ pbkdf2, scrypt }} from "node:crypto";
export default function activate(pi) {{
    let calls = 0;
    let returned = false;
    let finish;
    const completed = new Promise(resolve => {{ finish = resolve; }});
    pi.on("agent_start", () => {{
        const callback = (error, value) => {{
            calls++;
            finish({{
                error: error == null ? null : String(error),
                key: value === undefined ? null : value.toString("hex"),
                afterReturn: returned,
            }});
        }};
        const returnValue = {operation};
        returned = true;
        return {{ submitted: returnValue === undefined }};
    }});
    pi.registerCommand("crypto-completion", {{
        handler: async () => ({{ delivery: await completed, calls }}),
    }});
}}
"#
        );
        let manager = load_ext(&harness, &source);
        let submitted = common::run_async({
            let manager = manager.clone();
            async move {
                manager
                    .dispatch_event_with_response(ExtensionEventName::AgentStart, None, 10_000)
                    .await
                    .expect("submit callback KDF from synchronous handler")
            }
        })
        .expect("synchronous submission response");
        assert_eq!(submitted["submitted"], true, "{name}: {submitted}");
        // The first handler has returned to Rust. A fresh command must still be
        // able to await its extension-owned request; normal return is not abort.
        let result = common::run_async({
            let manager = manager.clone();
            async move {
                manager
                    .execute_command("crypto-completion", "", 10_000)
                    .await
                    .expect("observe callback from a later command")
            }
        });
        assert_eq!(result["calls"], 1, "{name}: {result}");
        assert!(result["delivery"]["error"].is_null(), "{name}: {result}");
        assert_eq!(result["delivery"]["key"], key, "{name}: {result}");
        assert_eq!(result["delivery"]["afterReturn"], true, "{name}: {result}");
        common::run_async(async move {
            assert!(manager.shutdown(std::time::Duration::from_secs(2)).await);
        });
    }
}

/// A reload retires the realm while its KDF requests are outstanding (#302).
/// The new realm numbers its requests from 1 again, so its first request has
/// the same identifier as the retired realm's first. It must get exactly its
/// own result, without waiting on the retired work, and no callback of the
/// retired realm may ever run.
#[test]
fn reload_with_outstanding_kdf_requests_delivers_only_to_the_new_realm() {
    let errors = crypto_callback_errors();
    let sentinel = format!("pi-crypto-callback-retired-{}", uuid::Uuid::new_v4());
    let sentinel_json = serde_json::to_string(&sentinel).expect("callback sentinel JSON");
    let harness = common::TestHarness::new("crypto_reload_outstanding");
    let retired = format!(
        r#"
import {{ pbkdf2 }} from "node:crypto";
export default function activate(pi) {{
    pi.registerCommand("crypto-start-outstanding", {{
        handler: async () => {{
            let submitted = 0;
            for (let i = 0; i < 8; i++) {{
                pbkdf2("password", "salt-" + i, 200000, 32, "sha256", () => {{
                    throw new Error({sentinel_json});
                }});
                submitted++;
            }}
            return {{ submitted }};
        }},
    }});
}}
"#
    );
    let manager = load_ext(&harness, &retired);
    let submitted = common::run_async({
        let manager = manager.clone();
        async move {
            manager
                .execute_command("crypto-start-outstanding", "", 10_000)
                .await
                .expect("submit outstanding requests")
        }
    });
    // Two workers per realm: most of the eight are still queued here.
    assert_eq!(submitted["submitted"], 8, "{submitted}");

    let replacement = harness.create_file(
        "extensions/crypto_replacement.mjs",
        br#"
import { pbkdf2 } from "node:crypto";
export default function activate(pi) {
    let calls = 0;
    pi.registerCommand("crypto-after-reload", {
        handler: async () => {
            const key = await new Promise((resolve, reject) => {
                pbkdf2("password", "salt", 1, 16, "sha256", (error, value) => {
                    calls++;
                    if (error) reject(error);
                    else resolve(value.toString("hex"));
                });
            });
            return { key, calls };
        },
    });
}
"#,
    );
    let spec = JsExtensionLoadSpec::from_entry_path(&replacement).expect("replacement spec");
    common::run_async({
        let manager = manager.clone();
        async move {
            manager
                .load_js_extensions(vec![spec])
                .await
                .expect("reload with requests outstanding");
        }
    });

    let after_reload = |label: &str| {
        let manager = manager.clone();
        let result = common::run_async(async move {
            manager
                .execute_command("crypto-after-reload", "", 10_000)
                .await
        })
        .unwrap_or_else(|error| panic!("{label}: the new realm's request failed: {error}"));
        assert_eq!(
            result["key"], "120fb6cffcf8b32c43e7225256c4f837",
            "{label}: the new realm must receive its own result: {result}"
        );
        result
    };
    let first = after_reload("immediately after reload");
    assert_eq!(first["calls"], 1, "{first}");

    // Long enough for the retired realm's running derivations to finish, then
    // pump the runtime again so any stray completion would be delivered now.
    std::thread::sleep(std::time::Duration::from_millis(1500));
    let second = after_reload("after the retired work finished");
    assert_eq!(second["calls"], 2, "{second}");

    let observed: Vec<String> = errors
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|message| message.contains(&sentinel))
        .cloned()
        .collect();
    assert!(
        observed.is_empty(),
        "a callback of the retired realm ran: {observed:?}"
    );
    common::run_async(async move {
        assert!(manager.shutdown(std::time::Duration::from_secs(2)).await);
    });
}

#[test]
fn async_kdf_validation_errors_throw_without_callback_delivery() {
    let result = eval_crypto(
        r#"(async () => {
        const callbacks = [];
        const checks = [];
        for (const [name, operation] of [
            ["pbkdf2 iterations", cb => pbkdf2("password", "salt", 0, 16, "sha256", cb)],
            ["pbkdf2 keylen", cb => pbkdf2("password", "salt", 1, -1, "sha256", cb)],
            ["scrypt keylen", cb => scrypt("password", "salt", -1, cb)],
            ["scrypt N", cb => scrypt("password", "salt", 16, { N: 3 }, cb)],
            ["scrypt r", cb => scrypt("password", "salt", 16, { N: 16, r: -1 }, cb)],
            ["pbkdf2 callback", () => pbkdf2("password", "salt", 1, 16, "sha256")],
            ["scrypt callback", () => scrypt("password", "salt", 16, { N: 16 })],
        ]) {
            const order = ["before"];
            let failure = null;
            try {
                operation(() => callbacks.push(name));
                order.push("returned");
            } catch (error) {
                order.push("throw");
                failure = String(error);
            }
            checks.push({ name, order, failure });
        }
        const followup = await new Promise((resolve, reject) => {
            pbkdf2("password", "salt", 1, 16, "sha256", (error, key) => {
                if (error) reject(error);
                else resolve(key.toString("hex"));
            });
        });
        return JSON.stringify({ checks, callbacks, followup });
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid validation result {result:?}: {error}"));
    let checks = result["checks"].as_array().expect("validation cases");
    assert_eq!(checks.len(), 7, "{result}");
    for check in checks {
        assert_eq!(check["order"], serde_json::json!(["before", "throw"]));
        assert!(
            check["failure"]
                .as_str()
                .is_some_and(|error| !error.is_empty()),
            "validation must synchronously throw: {check}"
        );
    }
    assert_eq!(result["callbacks"], serde_json::json!([]), "{result}");
    assert_eq!(result["followup"], "120fb6cffcf8b32c43e7225256c4f837");
}

#[test]
fn async_kdf_requests_snapshot_buffer_views_and_options() {
    let result = eval_crypto(
        r#"(async () => {
        const results = [];
        for (const name of ["pbkdf2", "scrypt-options", "scrypt-default"]) {
            const passwordStorage = Buffer.from("!password?");
            const saltStorage = new Uint8Array(Buffer.from("!salt?"));
            const password = passwordStorage.subarray(1, 9);
            const salt = saltStorage.subarray(1, 5);
            const options = { N: 16, r: 8, p: 1 };
            let returnValue;
            const completed = new Promise((resolve, reject) => {
                const callback = (error, key) => {
                    if (error) reject(error);
                    else resolve(key.toString("hex"));
                };
                if (name === "pbkdf2") {
                    returnValue = pbkdf2(password, salt, 1, 16, "sha256", callback);
                } else if (name === "scrypt-options") {
                    returnValue = scrypt(password, salt, 16, options, callback);
                } else {
                    returnValue = scrypt(password, salt, 16, callback);
                }
            });
            passwordStorage.fill(0);
            saltStorage.fill(0);
            options.N = 3;
            options.r = 0;
            options.p = 0;
            results.push({ name, key: await completed, returnedUndefined: returnValue === undefined });
        }
        return JSON.stringify(results);
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid input snapshot result {result:?}: {error}"));
    assert_eq!(
        result,
        serde_json::json!([
            {
                "name": "pbkdf2",
                "key": "120fb6cffcf8b32c43e7225256c4f837",
                "returnedUndefined": true,
            },
            {
                "name": "scrypt-options",
                "key": "f876178f94837d8721ec9d794a5e6232",
                "returnedUndefined": true,
            },
            {
                "name": "scrypt-default",
                "key": "745731af4484f323968969eda289aeee",
                "returnedUndefined": true,
            },
        ])
    );
}

#[test]
fn pbkdf2_sync_rejects_large_iterations() {
    let result = eval_crypto(
        r#"(() => {
        try {
            pbkdf2Sync("password", "salt", 1000001, 16, "sha256");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("iterations must be <= 1000000"),
        "Expected pbkdf2Sync to reject large iterations, got: {result}"
    );
}

#[test]
fn scrypt_sync_derives_expected_key() {
    let result = eval_crypto(r#"scryptSync("password", "salt", 16).toString("hex")"#);
    assert_eq!(
        result, "745731af4484f323968969eda289aeee",
        "scryptSync derived key mismatch"
    );
}

#[test]
fn scrypt_sync_accepts_encoding_string() {
    let result = eval_crypto(r#"scryptSync("password", "salt", 16, "hex")"#);
    assert_eq!(
        result, "745731af4484f323968969eda289aeee",
        "scryptSync hex encoding mismatch"
    );
}

#[test]
fn scrypt_sync_accepts_options_encoding() {
    let direct = eval_crypto(r#"scryptSync("password", "salt", 16, "hex")"#);
    let result = eval_crypto(r#"scryptSync("password", "salt", 16, { encoding: "hex" })"#);
    assert_eq!(
        result, direct,
        "scryptSync options encoding should match direct encoding string"
    );
}

#[test]
fn scrypt_sync_rejects_large_n() {
    let result = eval_crypto(
        r#"(() => {
        try {
            scryptSync("password", "salt", 16, { N: 2097152 });
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("N must be <= 2^20"),
        "Expected scryptSync to reject large N, got: {result}"
    );
}

#[test]
fn scrypt_sync_rejects_excessive_memory() {
    let result = eval_crypto(
        r#"(() => {
        try {
            scryptSync("password", "salt", 16, { N: 262144, r: 16, p: 1 });
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("memory limit"),
        "Expected scryptSync to reject excessive memory, got: {result}"
    );
}

#[test]
fn scrypt_sync_rejects_non_positive_rp() {
    let result = eval_crypto(
        r#"(() => {
        try {
            scryptSync("password", "salt", 16, { r: 0 });
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("r/p must be positive"),
        "Expected scryptSync to reject r/p <= 0, got: {result}"
    );
}

#[test]
fn aes_128_gcm_matches_known_vector() {
    let result = eval_crypto(
        r#"(() => {
        const key = new Uint8Array(16);
        const iv = new Uint8Array(12);
        const plaintext = new Uint8Array(16);
        const cipher = createCipheriv("aes-128-gcm", key, iv);
        const ciphertext = cipher.update(plaintext).toString("hex") + cipher.final("hex");
        return ciphertext + "|" + cipher.getAuthTag().toString("hex");
    })()"#,
    );
    assert_eq!(
        result,
        "0388dace60b6a392f328c2b971b2fe78|ab6e47d42cec13bdf53a67b21257bddf"
    );
}

#[test]
fn aes_gcm_latin1_input_and_output_preserve_single_byte_plaintext() {
    let result = eval_crypto(
        r#"(() => {
        const key = new Uint8Array(16);
        const iv = new Uint8Array(12);
        const cipher = createCipheriv("aes-128-gcm", key, iv);
        const ciphertext = cipher.update("\u00ffA", "latin1", "hex") + cipher.final("hex");
        const tag = cipher.getAuthTag();

        const latin1Decipher = createDecipheriv("aes-128-gcm", key, iv);
        latin1Decipher.setAuthTag(tag);
        const latin1Text =
            latin1Decipher.update(ciphertext, "hex", "latin1") + latin1Decipher.final("latin1");

        const asciiDecipher = createDecipheriv("aes-128-gcm", key, iv);
        asciiDecipher.setAuthTag(tag);
        const asciiText =
            asciiDecipher.update(ciphertext, "hex", "ascii") + asciiDecipher.final("ascii");

        const latin1Codes = Array.from(latin1Text).map((ch) => ch.charCodeAt(0).toString(16)).join(",");
        const asciiCodes = Array.from(asciiText).map((ch) => ch.charCodeAt(0).toString(16)).join(",");
        return ciphertext + "|" + tag.toString("hex") + "|" + latin1Codes + "|" + asciiCodes;
    })()"#,
    );
    assert_eq!(result, "fcc9|01f639cf1075df70a828d0cba61c1992|ff,41|7f,41");
}

#[test]
fn aes_256_gcm_roundtrips_with_aad() {
    let result = eval_crypto(
        r#"(() => {
        const key = new Uint8Array(32);
        for (let i = 0; i < key.length; i++) key[i] = i;
        const iv = new Uint8Array(12);
        for (let i = 0; i < iv.length; i++) iv[i] = i + 1;
        const cipher = createCipheriv("aes-256-gcm", key, iv);
        cipher.setAAD("header");
        const ciphertext = cipher.update("hello ", "utf8", "hex") + cipher.final("hex");
        const tag = cipher.getAuthTag();

        const decipher = createDecipheriv("aes-256-gcm", key, iv);
        decipher.setAAD("header");
        decipher.setAuthTag(tag);
        return decipher.update(ciphertext, "hex").toString("utf8") + decipher.final("utf8");
    })()"#,
    );
    assert_eq!(result, "hello ");
}

#[test]
fn aes_gcm_rejects_bad_key_iv_tag_and_algorithm() {
    let result = eval_crypto(
        r#"(() => {
        const errors = [];
        try { createCipheriv("aes-256-gcm", new Uint8Array(16), new Uint8Array(12)); }
        catch (e) { errors.push(e.message); }
        try { createCipheriv("aes-256-gcm", new Uint8Array(32), new Uint8Array(16)); }
        catch (e) { errors.push(e.message); }
        try { createCipheriv("aes-192-gcm", new Uint8Array(24), new Uint8Array(12)); }
        catch (e) { errors.push(e.message); }
        try {
            const d = createDecipheriv("aes-128-gcm", new Uint8Array(16), new Uint8Array(12));
            d.setAuthTag(new Uint8Array(8));
        } catch (e) { errors.push(e.message); }
        return errors.join("|");
    })()"#,
    );
    assert!(
        result.contains("aes-256-gcm key must be exactly 32 bytes"),
        "missing bad key error: {result}"
    );
    assert!(
        result.contains("AES-GCM IV must be exactly 12 bytes"),
        "missing bad IV error: {result}"
    );
    assert!(
        result.contains("unsupported cipher algorithm 'aes-192-gcm'"),
        "missing unsupported algorithm error: {result}"
    );
    assert!(
        result.contains("requires a 16-byte tag"),
        "missing bad tag error: {result}"
    );
}

#[test]
fn aes_gcm_authentication_failure_throws() {
    let result = eval_crypto(
        r#"(() => {
        const key = new Uint8Array(16);
        const iv = new Uint8Array(12);
        const cipher = createCipheriv("aes-128-gcm", key, iv);
        const ciphertext = cipher.update("secret", "utf8", "hex") + cipher.final("hex");
        const tag = cipher.getAuthTag();
        tag[0] ^= 1;
        const decipher = createDecipheriv("aes-128-gcm", key, iv);
        decipher.setAuthTag(tag);
        try {
          decipher.update(ciphertext, "hex");
          decipher.final("utf8");
          return "no-throw";
        } catch (e) {
          return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("AES-GCM authentication failed"),
        "Expected auth failure, got: {result}"
    );
}

#[test]
fn aes_gcm_rejects_double_final_and_missing_auth_tag() {
    let result = eval_crypto(
        r#"(() => {
        const key = new Uint8Array(16);
        const iv = new Uint8Array(12);
        const errors = [];
        const cipher = createCipheriv("aes-128-gcm", key, iv);
        cipher.final("hex");
        try { cipher.final("hex"); } catch (e) { errors.push(e.message); }
        const decipher = createDecipheriv("aes-128-gcm", key, iv);
        try { decipher.final("utf8"); } catch (e) { errors.push(e.message); }
        return errors.join("|");
    })()"#,
    );
    assert!(
        result.contains("Cipher.final() already called"),
        "missing double-final error: {result}"
    );
    assert!(
        result.contains("requires setAuthTag() first"),
        "missing auth-tag-required error: {result}"
    );
}

#[test]
fn crypto_capabilities_describe_actual_provider_and_are_deeply_immutable() {
    let result = eval_crypto(
        r#"(() => {
        const capabilities = namedGetCryptoCapabilities();
        const before = JSON.stringify(capabilities);
        const deeplyFrozen = value => value === null || typeof value !== "object" || (
            Object.isFrozen(value) && Reflect.ownKeys(value).every(key => deeplyFrozen(value[key]))
        );
        const keygen = capabilities.operations.generateKeyPairSync;
        try { keygen.supported = false; } catch (_) {}
        try { keygen.keyTypes.push("rsa"); } catch (_) {}
        try { keygen.publicKeyEncoding.formats.push("jwk"); } catch (_) {}
        try { keygen.privateKeyEncoding.encrypted = true; } catch (_) {}
        try { keygen.permissions.push("exec"); } catch (_) {}
        try { keygen.limits.publicKeyDerBytes = 0; } catch (_) {}
        try { capabilities.operations.publicEncrypt.supported = true; } catch (_) {}
        return JSON.stringify({
            capabilities,
            deeplyFrozen: deeplyFrozen(capabilities),
            unchanged: before === JSON.stringify(capabilities),
            sameFunction: namedGetCryptoCapabilities === getCryptoCapabilities,
            sameObject: capabilities === getCryptoCapabilities() &&
                capabilities === crypto.getCryptoCapabilities(),
        });
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid crypto capabilities {result:?}: {error}"));
    for field in ["deeplyFrozen", "unchanged", "sameFunction", "sameObject"] {
        assert_eq!(result[field], true, "{field}: {result}");
    }
    assert_eq!(
        result["capabilities"],
        serde_json::json!({
            "schemaVersion": 1,
            "module": "node:crypto",
            "operations": {
                "generateKeyPairSync": {
                    "supported": true,
                    "keyTypes": ["ed25519"],
                    "publicKeyEncoding": { "type": "spki", "formats": ["pem", "der"] },
                    "privateKeyEncoding": {
                        "type": "pkcs8", "formats": ["pem", "der"], "encrypted": false,
                    },
                    "requiresExplicitEncodings": true,
                    "keyObjects": false,
                    "permissions": [],
                    "limits": { "publicKeyDerBytes": 44, "privateKeyDerBytes": 48 },
                    "code": null,
                    "reason": null,
                },
                "publicEncrypt": {
                    "supported": false,
                    "keyTypes": [],
                    "code": "ERR_PI_SHIM_UNSUPPORTED_OPERATION",
                    "reason": "unsupported_operation",
                },
                "privateDecrypt": {
                    "supported": false,
                    "keyTypes": [],
                    "code": "ERR_PI_SHIM_UNSUPPORTED_OPERATION",
                    "reason": "unsupported_operation",
                },
            },
        })
    );
}

/// Claimed support is checked against behavior, not against a snapshot (#303).
/// Every operation `getCryptoCapabilities()` declares needs a probe here. One
/// declared supported must work; one declared unsupported must throw the code
/// it declares. A callable stub that claims support fails this, even though it
/// imports and has the right type. `NodeBuffer`, `sign` and `verify` are
/// reached only after key generation succeeds, so the same probe also runs in
/// the bare context that has no native provider.
const CAPABILITY_BEHAVIOR_PROBE: &str = r#"(() => {
    const probes = {
        generateKeyPairSync: () => {
            const pair = crypto.generateKeyPairSync("ed25519", {
                publicKeyEncoding: { type: "spki", format: "pem" },
                privateKeyEncoding: { type: "pkcs8", format: "pem" },
            });
            const data = NodeBuffer.from("pi-capability-probe");
            const signature = crypto.sign(null, data, pair.privateKey);
            return crypto.verify(null, data, pair.publicKey, signature)
                && !crypto.verify(null, NodeBuffer.from("other"), pair.publicKey, signature);
        },
        publicEncrypt: () => crypto.publicEncrypt("unused", "probe") !== undefined,
        privateDecrypt: () => crypto.privateDecrypt("unused", "probe") !== undefined,
    };
    const operations = crypto.getCryptoCapabilities().operations;
    return JSON.stringify(Object.keys(operations).map(name => {
        const declared = operations[name];
        const row = {
            name, supported: declared.supported, declaredCode: declared.code,
            probed: typeof probes[name] === "function",
        };
        if (!row.probed) return row;
        try {
            row.works = probes[name]() === true;
        } catch (error) {
            row.works = false;
            row.code = error.code ?? null;
        }
        return row;
    }));
})()"#;

/// Check the probe's rows; returns whether key generation was declared supported.
fn assert_declared_capabilities_match_behavior(label: &str, result: &str) -> bool {
    let rows: serde_json::Value = serde_json::from_str(result)
        .unwrap_or_else(|error| panic!("{label}: invalid probe result {result:?}: {error}"));
    let rows = rows.as_array().expect("capability rows");
    assert!(!rows.is_empty(), "{label}: {result}");
    for row in rows {
        assert_eq!(
            row["probed"], true,
            "{label}: every declared operation needs a behavior probe: {row}"
        );
        if row["supported"] == true {
            assert_eq!(
                row["works"], true,
                "{label}: declared supported, does not work: {row}"
            );
        } else {
            assert_eq!(row["works"], false, "{label}: {row}");
            assert!(row["code"].is_string(), "{label}: {row}");
            assert_eq!(
                row["code"], row["declaredCode"],
                "{label}: an unsupported operation must throw its declared code: {row}"
            );
        }
    }
    rows.iter()
        .find(|row| row["name"] == "generateKeyPairSync")
        .is_some_and(|row| row["supported"] == true)
}

#[test]
fn every_declared_crypto_capability_matches_behavior() {
    let with_provider = eval_crypto(CAPABILITY_BEHAVIOR_PROBE);
    let without_provider = eval_crypto_without_hostcalls(CAPABILITY_BEHAVIOR_PROBE);
    // The two runs must differ on key generation, or the second proves nothing.
    assert!(assert_declared_capabilities_match_behavior(
        "with the native provider",
        &with_provider
    ));
    assert!(!assert_declared_capabilities_match_behavior(
        "without native hostcalls",
        &without_provider
    ));
}

#[test]
fn key_generation_rejects_unsupported_inputs_without_disclosing_them() {
    let result = eval_crypto(
        r#"(() => {
        const valid = () => ({
            publicKeyEncoding: { type: "spki", format: "pem" },
            privateKeyEncoding: { type: "pkcs8", format: "pem" },
        });
        const secret = generateKeyPairSync("ed25519", valid()).privateKey;
        const sensitive = [secret, secret.split("\n")[1]];
        let accessorReads = 0;
        const accessorOptions = valid();
        Object.defineProperty(accessorOptions, "publicKeyEncoding", {
            get() { accessorReads++; throw new Error(secret); },
        });
        const accessorEncoding = valid();
        Object.defineProperty(accessorEncoding.privateKeyEncoding, "format", {
            get() { accessorReads++; throw new Error(secret); },
        });
        const cases = [
            ["rsa", "unsupported_key_type", () => generateKeyPairSync("rsa", valid())],
            ["unknown_type", "unsupported_key_type", () => generateKeyPairSync(secret, valid())],
            ["numeric_type", "unsupported_key_type", () => generateKeyPairSync(42, valid())],
            ["no_options", "unsupported_options", () => generateKeyPairSync("ed25519")],
            ["null_options", "unsupported_options", () => generateKeyPairSync("ed25519", null)],
            ["array_options", "unsupported_options", () => generateKeyPairSync("ed25519", [])],
            ["nonplain_options", "unsupported_options", () => generateKeyPairSync("ed25519", new Date(0))],
            ["unknown_option", "unsupported_options", () => generateKeyPairSync("ed25519", {
                ...valid(), passphrase: secret,
            })],
            ["implicit_key_object", "unsupported_options", () => generateKeyPairSync("ed25519", {
                publicKeyEncoding: { type: "spki", format: "pem" },
            })],
            ["public_type", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", {
                ...valid(), publicKeyEncoding: { type: "pkcs1", format: "pem" },
            })],
            ["private_type", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", {
                ...valid(), privateKeyEncoding: { type: "sec1", format: "pem" },
            })],
            ["jwk", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", {
                ...valid(), publicKeyEncoding: { type: "spki", format: "jwk" },
            })],
            ["missing_format", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", {
                ...valid(), privateKeyEncoding: { type: "pkcs8" },
            })],
            ["encrypted_private_key", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", {
                ...valid(), privateKeyEncoding: {
                    type: "pkcs8", format: "pem", cipher: "aes-256-cbc", passphrase: secret,
                },
            })],
            ["options_accessor", "unsupported_options", () => generateKeyPairSync("ed25519", accessorOptions)],
            ["encoding_accessor", "unsupported_key_encoding", () => generateKeyPairSync("ed25519", accessorEncoding)],
        ];
        const errors = cases.map(([name, expectedReason, invoke]) => {
            try {
                invoke();
                return { name, expectedReason, threw: false };
            } catch (error) {
                return {
                    name, expectedReason, threw: true,
                    code: error.code, module: error.module,
                    operation: error.operation, reason: error.reason,
                    hasMessage: typeof error.message === "string" && error.message.length > 0,
                    leaked: [String(error), String(error.stack), JSON.stringify(error)]
                        .some(text => sensitive.some(part => text.includes(part))),
                };
            }
        });
        return JSON.stringify({ accessorReads, errors });
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid key-generation failures {result:?}: {error}"));
    assert_eq!(result["accessorReads"], 0, "{result}");
    let errors = result["errors"].as_array().expect("key-generation errors");
    assert_eq!(errors.len(), 16);
    for error in errors {
        assert_eq!(error["threw"], true, "{error}");
        assert_eq!(error["code"], "ERR_PI_SHIM_UNSUPPORTED_OPERATION", "{error}");
        assert_eq!(error["module"], "node:crypto", "{error}");
        assert_eq!(error["operation"], "generateKeyPairSync", "{error}");
        assert_eq!(error["reason"], error["expectedReason"], "{error}");
        assert_eq!(error["hasMessage"], true, "{error}");
        assert_eq!(error["leaked"], false, "{error}");
    }
}

#[test]
fn rsa_operations_refuse_without_reading_or_disclosing_key_arguments() {
    let result = eval_crypto(
        r#"(() => {
        const secret = "pi-rsa-private-key-must-not-be-read";
        let argumentReads = 0;
        const hostile = new Proxy({}, {
            get() { argumentReads++; throw new Error(secret); },
            ownKeys() { argumentReads++; throw new Error(secret); },
            getOwnPropertyDescriptor() { argumentReads++; throw new Error(secret); },
        });
        const errors = ["publicEncrypt", "privateDecrypt"].map(operation => {
            try {
                crypto[operation](hostile, hostile);
                return { operation, threw: false };
            } catch (error) {
                return {
                    operation, reportedOperation: error.operation, threw: true,
                    code: error.code, module: error.module, reason: error.reason,
                    hasMessage: typeof error.message === "string" && error.message.length > 0,
                    leaked: [String(error), String(error.stack), JSON.stringify(error)]
                        .some(text => text.includes(secret)),
                };
            }
        });
        return JSON.stringify({ argumentReads, errors });
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid RSA refusal result {result:?}: {error}"));
    assert_eq!(result["argumentReads"], 0, "{result}");
    let errors = result["errors"].as_array().expect("RSA refusals");
    assert_eq!(errors.len(), 2);
    for (error, operation) in errors.iter().zip(["publicEncrypt", "privateDecrypt"]) {
        assert_eq!(error["operation"], operation, "{error}");
        assert_eq!(error["reportedOperation"], operation, "{error}");
        assert_eq!(error["threw"], true, "{error}");
        assert_eq!(error["code"], "ERR_PI_SHIM_UNSUPPORTED_OPERATION", "{error}");
        assert_eq!(error["module"], "node:crypto", "{error}");
        assert_eq!(error["reason"], "unsupported_operation", "{error}");
        assert_eq!(error["hasMessage"], true, "{error}");
        assert_eq!(error["leaked"], false, "{error}");
    }
}

#[test]
fn generated_ed25519_pem_and_der_pairs_round_trip_in_production_runtime() {
    // Node v24.24.0 reference: PEM outputs are strings, DER outputs are Buffers,
    // SPKI keys contain 44 bytes, PKCS#8 keys contain 48 bytes, and signatures
    // contain 64 bytes. Exercise fresh pairs and negative verification controls.
    let result = eval_crypto(
        r#"(() => {
        const rows = [];
        for (const [publicFormat, privateFormat] of [
            ["pem", "pem"], ["der", "der"], ["pem", "der"], ["der", "pem"],
        ]) {
            const options = {
                publicKeyEncoding: { type: "spki", format: publicFormat },
                privateKeyEncoding: { type: "pkcs8", format: privateFormat },
            };
            const pair = generateKeyPairSync("ed25519", options);
            const other = namedGenerateKeyPairSync("ed25519", options);
            const privateKey = privateFormat === "pem" ? pair.privateKey : {
                key: pair.privateKey, type: "pkcs8", format: privateFormat,
            };
            const publicKey = publicFormat === "pem" ? pair.publicKey : {
                key: pair.publicKey, type: "spki", format: publicFormat,
            };
            const wrongPublicKey = publicFormat === "pem" ? other.publicKey : {
                key: other.publicKey, type: "spki", format: publicFormat,
            };
            const toDer = (value, format) => format === "der" ? value : NodeBuffer.from(
                value.split("\n").filter(line => line && !line.startsWith("-----")).join(""),
                "base64",
            );
            const data = NodeBuffer.from("pi-generated-ed25519-message");
            const signature = sign(null, data, privateKey);
            const modified = NodeBuffer.from(signature);
            modified[0] ^= 1;
            rows.push({
                publicFormat, privateFormat,
                publicType: typeof pair.publicKey,
                privateType: typeof pair.privateKey,
                publicBuffer: NodeBuffer.isBuffer(pair.publicKey),
                privateBuffer: NodeBuffer.isBuffer(pair.privateKey),
                publicInstance: pair.publicKey instanceof NodeBuffer,
                privateInstance: pair.privateKey instanceof NodeBuffer,
                publicDerLength: toDer(pair.publicKey, publicFormat).length,
                privateDerLength: toDer(pair.privateKey, privateFormat).length,
                publicPem: publicFormat !== "pem" || (
                    pair.publicKey.startsWith("-----BEGIN PUBLIC KEY-----\n") &&
                    pair.publicKey.endsWith("\n-----END PUBLIC KEY-----\n")
                ),
                privatePem: privateFormat !== "pem" || (
                    pair.privateKey.startsWith("-----BEGIN PRIVATE KEY-----\n") &&
                    pair.privateKey.endsWith("\n-----END PRIVATE KEY-----\n")
                ),
                signatureBytes: signature instanceof Uint8Array,
                signatureLength: signature.length,
                verified: verify(null, data, publicKey, signature),
                rejectsMessage: !verify(null, NodeBuffer.from("different"), publicKey, signature),
                rejectsSignature: !verify(null, data, publicKey, modified),
                rejectsWrongKey: !verify(null, data, wrongPublicKey, signature),
                distinctPublic: toDer(pair.publicKey, publicFormat).toString("hex") !==
                    toDer(other.publicKey, publicFormat).toString("hex"),
                distinctPrivate: toDer(pair.privateKey, privateFormat).toString("hex") !==
                    toDer(other.privateKey, privateFormat).toString("hex"),
            });
        }
        return JSON.stringify(rows);
    })()"#,
    );
    let rows: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid generated-key result {result:?}: {error}"));
    let rows = rows.as_array().expect("generated-key results");
    assert_eq!(rows.len(), 4);
    for (row, (public_format, private_format)) in rows.iter().zip([
        ("pem", "pem"),
        ("der", "der"),
        ("pem", "der"),
        ("der", "pem"),
    ]) {
        assert_eq!(row["publicFormat"], public_format, "{row}");
        assert_eq!(row["privateFormat"], private_format, "{row}");
        let public_der = public_format == "der";
        let private_der = private_format == "der";
        assert_eq!(
            row["publicType"],
            if public_der { "object" } else { "string" },
            "{row}"
        );
        assert_eq!(
            row["privateType"],
            if private_der { "object" } else { "string" },
            "{row}"
        );
        assert_eq!(row["publicBuffer"], public_der, "{row}");
        assert_eq!(row["privateBuffer"], private_der, "{row}");
        assert_eq!(row["publicInstance"], public_der, "{row}");
        assert_eq!(row["privateInstance"], private_der, "{row}");
        assert_eq!(row["publicDerLength"], 44, "{row}");
        assert_eq!(row["privateDerLength"], 48, "{row}");
        assert_eq!(row["signatureLength"], 64, "{row}");
        for field in [
            "publicPem",
            "privatePem",
            "signatureBytes",
            "verified",
            "rejectsMessage",
            "rejectsSignature",
            "rejectsWrongKey",
            "distinctPublic",
            "distinctPrivate",
        ] {
            assert_eq!(row[field], true, "{field}: {row}");
        }
    }
}

#[test]
fn sign_ed25519_pkcs8_matches_node_vector() {
    let result = eval_crypto(
        r#"(() => {
        const privateKey = `-----BEGIN PRIVATE KEY-----
MC4CAQAwBQYDK2VwBCIEIKdNGarTy3x3BLKmHN/4JHUxgXyGLoYEwCQk5lMDT0Wc
-----END PRIVATE KEY-----`;
        return sign(null, "hello", privateKey).toString("hex");
    })()"#,
    );
    assert_eq!(
        result,
        "eb5553cfbe1b7a3acf1c13577e7c1685dddb4193dd089d62123261ba4d1adf7086762ed6b53c4708ee984f6e4b6cd7788fb066d552a97ca5c25fb00efd6d3f05",
        "Ed25519 signature must match Node.js for the fixed PKCS#8 key"
    );
}

#[test]
fn verify_ed25519_spki_accepts_node_vector() {
    let result = eval_crypto(
        r#"(() => {
        const publicKey = `-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAnXpFnYYkKVmCrFuByPcsUZW6Wno7zMOjk9xlzkYRpoo=
-----END PUBLIC KEY-----`;
        const signature = Uint8Array.from("eb5553cfbe1b7a3acf1c13577e7c1685dddb4193dd089d62123261ba4d1adf7086762ed6b53c4708ee984f6e4b6cd7788fb066d552a97ca5c25fb00efd6d3f05".match(/../g).map((byte) => parseInt(byte, 16)));
        return verify(null, "hello", publicKey, signature);
    })()"#,
    );
    assert_eq!(
        result, "true",
        "Ed25519 verify must accept the Node.js vector"
    );
}

#[test]
fn verify_ed25519_spki_rejects_bad_signature() {
    let result = eval_crypto(
        r#"(() => {
        const publicKey = `-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAnXpFnYYkKVmCrFuByPcsUZW6Wno7zMOjk9xlzkYRpoo=
-----END PUBLIC KEY-----`;
        const signature = Uint8Array.from("eb5553cfbe1b7a3acf1c13577e7c1685dddb4193dd089d62123261ba4d1adf7086762ed6b53c4708ee984f6e4b6cd7788fb066d552a97ca5c25fb00efd6d3f05".match(/../g).map((byte) => parseInt(byte, 16)));
        signature[0] ^= 1;
        return verify(null, "hello", publicKey, signature);
    })()"#,
    );
    assert_eq!(
        result, "false",
        "Ed25519 verify must reject modified signatures"
    );
}

#[test]
fn sign_rejects_digest_algorithms_for_ed25519_subset() {
    let result = eval_crypto(
        r#"(() => {
        const privateKey = `-----BEGIN PRIVATE KEY-----
MC4CAQAwBQYDK2VwBCIEIKdNGarTy3x3BLKmHN/4JHUxgXyGLoYEwCQk5lMDT0Wc
-----END PRIVATE KEY-----`;
        try {
            sign("sha256", "hello", privateKey);
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("only Ed25519"),
        "Expected sign() to fail closed for digest algorithms, got: {result}"
    );
}

#[test]
fn native_crypto_bridges_cannot_be_replaced_by_extension_code() {
    let result = eval_crypto(
        r#"(() => {
        const names = [
          "__pi_crypto_aes_gcm_decrypt_native",
          "__pi_crypto_aes_gcm_encrypt_native",
          "__pi_crypto_ed25519_generate_keypair_native",
          "__pi_crypto_ed25519_sign_native",
          "__pi_crypto_ed25519_verify_native",
          "__pi_crypto_hash_native",
          "__pi_crypto_hmac_native",
          "__pi_crypto_pbkdf2_native",
          "__pi_crypto_random_bytes_native",
          "__pi_crypto_random_uuid_native",
          "__pi_crypto_random_int_native",
          "__pi_crypto_scrypt_native",
          "__pi_crypto_timing_safe_equal_native",
        ];
        const originals = names.map((name) => globalThis[name]);
        for (const name of names) {
          try { globalThis[name] = undefined; } catch (_) {}
          try { Object.defineProperty(globalThis, name, { value: undefined }); } catch (_) {}
          try { delete globalThis[name]; } catch (_) {}
        }
        const intact = names.every(
          (name, index) => typeof globalThis[name] === "function" && globalThis[name] === originals[index],
        );
        const hash = createHash("sha256").update("hello").digest("hex");
        const bytes = randomBytes(8);
        const uuid = randomUUID();
        const integer = randomInt(1, 3);
        return [
          intact,
          hash === "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
          bytes.length === 8,
          /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(uuid),
          integer >= 1 && integer < 3,
        ].join(":");
    })()"#,
    );
    assert_eq!(
        result, "true:true:true:true:true",
        "native crypto bridges must remain immutable and operational"
    );
}

#[test]
fn absent_key_generation_provider_is_reported_without_simulating_hostcalls() {
    let result = eval_crypto_without_hostcalls(
        r#"(() => {
        const capabilities = getCryptoCapabilities();
        const keygen = capabilities.operations.generateKeyPairSync;
        const deeplyFrozen = value => value === null || typeof value !== "object" || (
            Object.isFrozen(value) && Reflect.ownKeys(value).every(key => deeplyFrozen(value[key]))
        );
        let failure;
        try {
            generateKeyPairSync("ed25519", {
                publicKeyEncoding: { type: "spki", format: "pem" },
                privateKeyEncoding: { type: "pkcs8", format: "pem" },
            });
            failure = { threw: false };
        } catch (error) {
            failure = {
                threw: true, code: error.code, module: error.module,
                operation: error.operation, reason: error.reason,
            };
        }
        return JSON.stringify({
            keygen,
            rsaSupported: capabilities.operations.publicEncrypt.supported ||
                capabilities.operations.privateDecrypt.supported,
            callableExport: typeof generateKeyPairSync === "function",
            sameFunction: generateKeyPairSync === crypto.generateKeyPairSync,
            sameObject: capabilities === crypto.getCryptoCapabilities(),
            deeplyFrozen: deeplyFrozen(capabilities),
            failure,
        });
    })()"#,
    );
    let result: serde_json::Value = serde_json::from_str(&result)
        .unwrap_or_else(|error| panic!("invalid absent-provider result {result:?}: {error}"));
    assert_eq!(result["keygen"]["supported"], false, "{result}");
    assert_eq!(result["keygen"]["keyTypes"], serde_json::json!([]), "{result}");
    assert_eq!(
        result["keygen"]["code"], "ERR_PI_SHIM_UNSUPPORTED_OPERATION",
        "{result}"
    );
    assert_eq!(result["keygen"]["reason"], "provider_unavailable", "{result}");
    assert_eq!(result["rsaSupported"], false, "{result}");
    for field in ["callableExport", "sameFunction", "sameObject", "deeplyFrozen"] {
        assert_eq!(result[field], true, "{field}: {result}");
    }
    assert_eq!(
        result["failure"],
        serde_json::json!({
            "threw": true,
            "code": "ERR_PI_SHIM_UNSUPPORTED_OPERATION",
            "module": "node:crypto",
            "operation": "generateKeyPairSync",
            "reason": "provider_unavailable",
        })
    );
}

#[test]
fn create_hash_without_hostcall_throws() {
    let result = eval_crypto_without_hostcalls(
        r#"(() => {
        try {
            createHash("sha256").digest("hex");
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("createHash not available"),
        "Expected clear missing-hostcall error, got: {result}"
    );
}

#[test]
fn random_bytes_without_hostcall_throws() {
    let result = eval_crypto_without_hostcalls(
        r#"(() => {
        try {
            randomBytes(8);
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("randomBytes not available"),
        "Expected clear missing-hostcall error, got: {result}"
    );
}

#[test]
fn random_uuid_without_hostcall_throws() {
    let result = eval_crypto_without_hostcalls(
        r#"(() => {
        try {
            randomUUID();
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("randomUUID not available"),
        "Expected clear missing-hostcall error, got: {result}"
    );
}

#[test]
fn random_int_without_hostcall_throws() {
    let result = eval_crypto_without_hostcalls(
        r#"(() => {
        try {
            randomInt(1, 3);
            return "no-throw";
        } catch (e) {
            return "threw:" + e.message;
        }
    })()"#,
    );
    assert!(
        result.contains("randomInt not available"),
        "Expected clear missing-hostcall error, got: {result}"
    );
}

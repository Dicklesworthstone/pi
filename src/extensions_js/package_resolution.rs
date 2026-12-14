//! Local package resolution and retained dependency provenance for one realm.
//!
//! Package lookup is confined to the importing extension's source root. This
//! supports installed package entry points without global lookup, installation,
//! native addons, or guessing around an exports restriction.

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

const MAX_PACKAGE_JSON_BYTES: u64 = 64 * 1024;
const MAX_EXPORT_DEPTH: usize = 32;
const MAX_RECORDS: usize = 1024;
const MAX_RECORD_FIELD_BYTES: usize = 2048;

/// What the loader actually did with a dependency specifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModuleResolutionKind {
    Resolved,
    Substituted,
    Failed,
}

/// Retained resolution evidence, independent of drainable repair log events.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ModuleResolutionRecord {
    pub extension_id: String,
    pub importer: String,
    pub specifier: String,
    pub kind: ModuleResolutionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Stable diagnostic code; the thrown error supplies actionable detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
    pub compatibility_scan: bool,
}

/// A non-draining snapshot. Incomplete provenance cannot prove full support.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleResolutionSnapshot {
    pub records: Vec<ModuleResolutionRecord>,
    pub complete: bool,
}

impl Default for ModuleResolutionSnapshot {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            complete: true,
        }
    }
}

impl ModuleResolutionSnapshot {
    /// Merge realm or failed-attempt evidence without dropping provenance caps.
    pub fn merge(&mut self, other: Self) {
        let mut log = ResolutionLog {
            complete: self.complete && other.complete,
            ..ResolutionLog::default()
        };
        for record in self.records.drain(..).chain(other.records) {
            log.record(record);
        }
        self.records = log.records.into_iter().collect();
        self.complete = log.complete;
    }
}

#[derive(Debug)]
pub(super) struct ResolutionLog {
    records: BTreeSet<ModuleResolutionRecord>,
    complete: bool,
}

impl Default for ResolutionLog {
    fn default() -> Self {
        Self {
            records: BTreeSet::new(),
            complete: true,
        }
    }
}

impl ResolutionLog {
    pub(super) fn record(&mut self, mut record: ModuleResolutionRecord) {
        for field in [
            &mut record.extension_id,
            &mut record.importer,
            &mut record.specifier,
        ] {
            self.complete &= clip_field(field);
        }
        for field in [
            &mut record.resolved,
            &mut record.recipe,
            &mut record.diagnostic,
        ]
        .into_iter()
        .flatten()
        {
            self.complete &= clip_field(field);
        }
        if self.records.contains(&record) {
            return;
        }
        if self.records.len() == MAX_RECORDS {
            self.complete = false;
            return;
        }
        self.records.insert(record);
    }

    pub(super) fn snapshot(&self) -> ModuleResolutionSnapshot {
        ModuleResolutionSnapshot {
            records: self.records.iter().cloned().collect(),
            complete: self.complete,
        }
    }
}

fn clip_field(field: &mut String) -> bool {
    if field.len() <= MAX_RECORD_FIELD_BYTES {
        return true;
    }
    let mut end = MAX_RECORD_FIELD_BYTES;
    while !field.is_char_boundary(end) {
        end -= 1;
    }
    field.truncate(end);
    false
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PackageMode {
    Import,
    Require,
}

impl PackageMode {
    fn matches(self, condition: &str) -> bool {
        matches!(condition, "node" | "default")
            || matches!(
                (self, condition),
                (Self::Import, "import") | (Self::Require, "require")
            )
    }
}

#[derive(Debug)]
pub(super) struct PackageError {
    pub(super) code: &'static str,
    message: String,
}

impl PackageError {
    pub(super) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for PackageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

#[derive(Debug, Default, Deserialize)]
struct PackageManifest {
    #[serde(default)]
    main: Option<String>,
    #[serde(default)]
    exports: ExportsField,
}

// A wrapper distinguishes an absent exports field from an explicit null.
#[derive(Debug, Default)]
struct ExportsField(Option<ExportTarget>);

impl<'de> Deserialize<'de> for ExportsField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        ExportTarget::deserialize(deserializer).map(|target| Self(Some(target)))
    }
}

#[derive(Debug)]
enum ExportTarget {
    Path(String),
    Object(Vec<(String, Self)>),
    Null,
    Unsupported,
}

// serde_json::Value uses sorted maps without preserve_order. Conditional
// exports require the author's key order, including nested objects.
impl<'de> Deserialize<'de> for ExportTarget {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TargetVisitor;

        impl<'de> Visitor<'de> for TargetVisitor {
            type Value = ExportTarget;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a package export target")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(ExportTarget::Path(value.to_string()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(ExportTarget::Path(value))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(ExportTarget::Null)
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ExportTarget::Unsupported)
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ExportTarget::Unsupported)
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ExportTarget::Unsupported)
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ExportTarget::Unsupported)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<de::IgnoredAny>()?.is_some() {}
                Ok(ExportTarget::Unsupported)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                let mut keys = BTreeSet::new();
                while let Some((key, value)) = map.next_entry::<String, ExportTarget>()? {
                    if !keys.insert(key.clone()) {
                        return Err(de::Error::custom("duplicate package export key"));
                    }
                    entries.push((key, value));
                }
                Ok(ExportTarget::Object(entries))
            }
        }

        deserializer.deserialize_any(TargetVisitor)
    }
}

fn package_parts(specifier: &str) -> Result<(&str, &str), PackageError> {
    if specifier.starts_with('#') {
        return Err(PackageError::new(
            "PIJS_PACKAGE_IMPORTS_UNSUPPORTED",
            "package imports aliases are unsupported; use an exported package entry or a relative path",
        ));
    }
    if specifier.is_empty()
        || specifier.len() > MAX_RECORD_FIELD_BYTES
        || specifier.starts_with('.')
        || specifier.contains(['\\', '\0', '%', '?', '#', ':'])
    {
        return Err(PackageError::new(
            "PIJS_PACKAGE_INVALID_SPECIFIER",
            "use a package name or an exported package subpath",
        ));
    }
    let end = if specifier.starts_with('@') {
        let Some(scope_end) = specifier.find('/') else {
            return Err(PackageError::new(
                "PIJS_PACKAGE_INVALID_SPECIFIER",
                "a scoped package requires both @scope and package name",
            ));
        };
        if scope_end <= 1 {
            return Err(PackageError::new(
                "PIJS_PACKAGE_INVALID_SPECIFIER",
                "the package scope must not be empty",
            ));
        }
        specifier[scope_end + 1..]
            .find('/')
            .map_or(specifier.len(), |end| scope_end + 1 + end)
    } else {
        specifier.find('/').unwrap_or(specifier.len())
    };
    let package = &specifier[..end];
    let subpath = specifier.get(end + 1..).unwrap_or("");
    if package
        .split('/')
        .any(|part| matches!(part, "" | "." | ".." | "node_modules"))
        || specifier.ends_with('/')
        || (!subpath.is_empty()
            && subpath
                .split('/')
                .any(|part| matches!(part, "" | "." | ".." | "node_modules")))
    {
        return Err(PackageError::new(
            "PIJS_PACKAGE_INVALID_SPECIFIER",
            "package names and subpaths must not contain empty or traversal segments",
        ));
    }
    Ok((package, subpath))
}

fn checked_path(
    path: &Path,
    root: &Path,
    allowed: &dyn Fn(&Path) -> bool,
) -> Result<PathBuf, PackageError> {
    let path = crate::extensions::safe_canonicalize(path);
    if !path.starts_with(root) || !allowed(&path) {
        return Err(PackageError::new(
            "PIJS_PACKAGE_PATH_DENIED",
            "the dependency path escapes its owned source or package root; install the package inside the extension source root",
        ));
    }
    Ok(path)
}

fn path_metadata(path: &Path) -> Result<Option<std::fs::Metadata>, PackageError> {
    match std::fs::metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(PackageError::new(
            "PIJS_PACKAGE_ACCESS_FAILED",
            format!("cannot inspect {}: {error}", path.display()),
        )),
    }
}

fn read_manifest(
    package: &Path,
    allowed: &dyn Fn(&Path) -> bool,
) -> Result<PackageManifest, PackageError> {
    let manifest = checked_path(&package.join("package.json"), package, allowed)?;
    let Some(metadata) = path_metadata(&manifest)? else {
        return Ok(PackageManifest::default());
    };
    if !metadata.is_file() || metadata.len() > MAX_PACKAGE_JSON_BYTES {
        return Err(PackageError::new(
            "PIJS_PACKAGE_MANIFEST_LIMIT",
            "package.json must be a regular file of at most 64 KiB",
        ));
    }
    let mut source = String::new();
    std::fs::File::open(&manifest)
        .and_then(|file| file.take(MAX_PACKAGE_JSON_BYTES + 1).read_to_string(&mut source))
        .map_err(|error| {
            PackageError::new(
                "PIJS_PACKAGE_MANIFEST_INVALID",
                format!("cannot read {} as UTF-8: {error}", manifest.display()),
            )
        })?;
    if source.len() as u64 > MAX_PACKAGE_JSON_BYTES {
        return Err(PackageError::new(
            "PIJS_PACKAGE_MANIFEST_LIMIT",
            "package.json exceeds 64 KiB",
        ));
    }
    serde_json::from_str(&source).map_err(|error| {
        PackageError::new(
            "PIJS_PACKAGE_MANIFEST_INVALID",
            format!("invalid {}: {error}", manifest.display()),
        )
    })
}

fn not_exported() -> PackageError {
    PackageError::new(
        "ERR_PACKAGE_PATH_NOT_EXPORTED",
        "the package does not export this entry for the requested module mode; use a public entry point",
    )
}

fn select_condition(
    target: &ExportTarget,
    mode: PackageMode,
    depth: usize,
) -> Result<Option<&str>, PackageError> {
    if depth > MAX_EXPORT_DEPTH {
        return Err(PackageError::new(
            "PIJS_PACKAGE_EXPORTS_LIMIT",
            "conditional exports exceed the supported nesting limit",
        ));
    }
    match target {
        ExportTarget::Path(path) => Ok(Some(path)),
        ExportTarget::Null => Err(not_exported()),
        ExportTarget::Unsupported => Err(PackageError::new(
            "PIJS_PACKAGE_EXPORTS_UNSUPPORTED",
            "use exact string or conditional package exports; export arrays and non-string targets are unsupported",
        )),
        ExportTarget::Object(entries) => {
            if entries
                .iter()
                .any(|(condition, _)| condition.starts_with('.') || condition.parse::<u32>().is_ok())
            {
                return Err(PackageError::new(
                    "PIJS_PACKAGE_EXPORTS_INVALID",
                    "conditional export keys must be named conditions",
                ));
            }
            for (condition, target) in entries {
                if mode.matches(condition)
                    && let Some(path) = select_condition(target, mode, depth + 1)?
                {
                    return Ok(Some(path));
                }
            }
            Ok(None)
        }
    }
}

fn select_export<'a>(
    exports: &'a ExportTarget,
    subpath: &str,
    mode: PackageMode,
) -> Result<&'a str, PackageError> {
    let key = if subpath.is_empty() {
        ".".to_string()
    } else {
        format!("./{subpath}")
    };
    if let ExportTarget::Object(entries) = exports
        && entries.iter().any(|(key, _)| key.starts_with('.'))
    {
        if entries.iter().any(|(key, _)| !key.starts_with('.')) {
            return Err(PackageError::new(
                "PIJS_PACKAGE_EXPORTS_INVALID",
                "package exports must not mix subpath keys and condition keys",
            ));
        }
        if let Some((_, target)) = entries.iter().find(|(entry, _)| entry == &key) {
            return select_condition(target, mode, 0)?.ok_or_else(not_exported);
        }
        if entries.iter().any(|(key, _)| key.contains('*')) {
            return Err(PackageError::new(
                "PIJS_PACKAGE_EXPORTS_UNSUPPORTED",
                "pattern exports are unsupported; expose this dependency through an exact exported subpath",
            ));
        }
        return Err(not_exported());
    }
    if !subpath.is_empty() {
        return Err(not_exported());
    }
    select_condition(exports, mode, 0)?.ok_or_else(not_exported)
}

fn validate_target(target: &str, exported: bool) -> Result<(), PackageError> {
    let relative = target.strip_prefix("./").unwrap_or(target);
    if target.is_empty()
        || (exported && !target.starts_with("./"))
        || target.contains(['\\', '\0', '%', '?', '#', '*'])
        || relative
            .split('/')
            .any(|part| matches!(part, "" | "." | ".." | "node_modules"))
        || Path::new(relative)
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(PackageError::new(
            "ERR_INVALID_PACKAGE_TARGET",
            "package entry targets must stay inside the package; exports targets must begin with ./",
        ));
    }
    Ok(())
}

fn supported_file(path: PathBuf) -> Result<Option<PathBuf>, PackageError> {
    let Some(metadata) = path_metadata(&path)? else {
        return Ok(None);
    };
    if !metadata.is_file() {
        return Ok(None);
    }
    match path.extension().and_then(std::ffi::OsStr::to_str) {
        Some("js" | "mjs" | "cjs" | "json" | "ts" | "mts" | "cts" | "tsx" | "jsx") => {
            Ok(Some(path))
        }
        Some("node") => Err(PackageError::new(
            "PIJS_NATIVE_ADDON_UNSUPPORTED",
            "native Node addons cannot run in this runtime; install a compatible JavaScript implementation",
        )),
        _ => Err(PackageError::new(
            "PIJS_PACKAGE_FORMAT_UNSUPPORTED",
            "the package entry is not a supported JavaScript, TypeScript, or JSON module",
        )),
    }
}

fn legacy_entry(
    path: &Path,
    package: &Path,
    allowed: &dyn Fn(&Path) -> bool,
) -> Result<Option<PathBuf>, PackageError> {
    const EXTENSIONS: &[&str] = &["js", "json", "mjs", "cjs", "ts", "mts", "cts", "tsx", "jsx"];
    let path = checked_path(path, package, allowed)?;
    if let Some(file) = supported_file(path.clone())? {
        return Ok(Some(file));
    }
    if path.extension().is_none() {
        for extension in EXTENSIONS {
            let candidate = checked_path(&path.with_extension(extension), package, allowed)?;
            if let Some(file) = supported_file(candidate)? {
                return Ok(Some(file));
            }
        }
    }
    if path_metadata(&path)?.is_some_and(|metadata| metadata.is_dir()) {
        for extension in EXTENSIONS {
            let candidate = checked_path(&path.join(format!("index.{extension}")), package, allowed)?;
            if let Some(file) = supported_file(candidate)? {
                return Ok(Some(file));
            }
        }
    }
    Ok(None)
}

/// `None` means that no installed package exists. Every present-but-unusable
/// package produces an error and must never be replaced by a scan proxy.
pub(super) fn resolve(
    importer: &Path,
    specifier: &str,
    roots: &[PathBuf],
    mode: PackageMode,
    allowed: &dyn Fn(&Path) -> bool,
) -> Result<Option<PathBuf>, PackageError> {
    let (name, subpath) = package_parts(specifier)?;
    let importer = crate::extensions::safe_canonicalize(importer);
    // A package entry may register both pkg/src and pkg. Traverse only as far
    // as the outermost root still granted to this owner; the callback rejects
    // peer boundaries again before each metadata read.
    let root = roots
        .iter()
        .filter(|root| importer.starts_with(root) && allowed(root))
        .min_by_key(|root| root.components().count())
        .ok_or_else(|| {
            PackageError::new(
                "PIJS_PACKAGE_SOURCE_ROOT_REQUIRED",
                "resolve installed dependencies from a file inside a registered extension source root",
            )
        })?;
    checked_path(&importer, root, allowed)?;
    let mut directory = importer.parent();
    while let Some(current) = directory.filter(|path| path.starts_with(root)) {
        if current.file_name().is_none_or(|name| name != "node_modules") {
            let package = checked_path(&current.join("node_modules").join(name), root, allowed)?;
            if let Some(metadata) = path_metadata(&package)? {
                if !metadata.is_dir() {
                    return Err(PackageError::new(
                        "PIJS_PACKAGE_NOT_DIRECTORY",
                        "the installed dependency is not a package directory; reinstall it inside the extension source root",
                    ));
                }
                let manifest = read_manifest(&package, allowed)?;
                let resolved = if let Some(exports) = &manifest.exports.0 {
                    let target = select_export(exports, subpath, mode)?;
                    validate_target(target, true)?;
                    supported_file(checked_path(&package.join(target), &package, allowed)?)?
                } else {
                    let target = if subpath.is_empty() {
                        manifest.main.as_deref().unwrap_or("index")
                    } else {
                        subpath
                    };
                    validate_target(target, false)?;
                    legacy_entry(&package.join(target), &package, allowed)?
                };
                return resolved.map(Some).ok_or_else(|| {
                    PackageError::new(
                        "PIJS_PACKAGE_ENTRY_NOT_FOUND",
                        "the installed package's declared entry is missing; build or reinstall the dependency",
                    )
                });
            }
        }
        if current == root {
            break;
        }
        directory = current.parent();
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install(root: &Path, name: &str, manifest: &str, files: &[&str]) -> PathBuf {
        let package = root.join("node_modules").join(name);
        std::fs::create_dir_all(&package).expect("package directory");
        std::fs::write(package.join("package.json"), manifest).expect("package manifest");
        for file in files {
            let path = package.join(file);
            std::fs::create_dir_all(path.parent().expect("file parent")).expect("entry directory");
            std::fs::write(path, "export default 17;").expect("package entry");
        }
        package
    }

    fn lookup(
        root: &Path,
        importer: &Path,
        spec: &str,
        mode: PackageMode,
    ) -> Result<Option<PathBuf>, PackageError> {
        resolve(importer, spec, &[root.to_path_buf()], mode, &|path| {
            path.starts_with(root)
        })
    }

    #[test]
    fn installed_exports_preserve_author_order_and_require_conditions() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = crate::extensions::safe_canonicalize(temp.path());
        let importer = root.join("entry.mjs");
        let package = install(
            &root,
            "@fixture/ordered",
            r#"{"main":"ignored.js","exports":{".":{"default":"./first.js","import":"./second.js"},"./mode":{"import":"./import.mjs","require":"./require.cjs"}}}"#,
            &[
                "ignored.js",
                "first.js",
                "second.js",
                "import.mjs",
                "require.cjs",
            ],
        );
        assert_eq!(
            lookup(&root, &importer, "@fixture/ordered", PackageMode::Import)
                .expect("default first"),
            Some(package.join("first.js"))
        );
        assert_eq!(
            lookup(&root, &importer, "@fixture/ordered/mode", PackageMode::Import)
                .expect("import branch"),
            Some(package.join("import.mjs"))
        );
        assert_eq!(
            lookup(&root, &importer, "@fixture/ordered/mode", PackageMode::Require)
                .expect("require branch"),
            Some(package.join("require.cjs"))
        );
    }

    #[test]
    fn absent_nested_conditions_continue_but_explicit_null_blocks_fallback() {
        let nested: PackageManifest = serde_json::from_str(
            r#"{"exports":{"node":{"browser":"./browser.js"},"default":"./fallback.js"}}"#,
        )
        .expect("manifest");
        assert_eq!(
            select_export(
                nested.exports.0.as_ref().expect("exports"),
                "",
                PackageMode::Import,
            )
            .expect("fallback"),
            "./fallback.js"
        );
        let denied: PackageManifest = serde_json::from_str(
            r#"{"main":"fallback.js","exports":{"node":null,"default":"./fallback.js"}}"#,
        )
        .expect("manifest");
        assert_eq!(
            select_export(
                denied.exports.0.as_ref().expect("exports"),
                "",
                PackageMode::Import,
            )
            .expect_err("null blocks default")
            .code,
            "ERR_PACKAGE_PATH_NOT_EXPORTED"
        );
    }

    #[test]
    fn present_broken_packages_are_not_missing_dependencies() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = crate::extensions::safe_canonicalize(temp.path());
        let importer = root.join("entry.mjs");
        assert!(
            lookup(&root, &importer, "absent", PackageMode::Import)
                .expect("absent lookup")
                .is_none()
        );
        for (name, manifest, code) in [
            (
                "null-entry",
                r#"{"exports":null,"main":"index.js"}"#,
                "ERR_PACKAGE_PATH_NOT_EXPORTED",
            ),
            (
                "array-entry",
                r#"{"exports":["./index.js"]}"#,
                "PIJS_PACKAGE_EXPORTS_UNSUPPORTED",
            ),
            (
                "missing-entry",
                r#"{"exports":"./missing.js"}"#,
                "PIJS_PACKAGE_ENTRY_NOT_FOUND",
            ),
            (
                "escaped-entry",
                r#"{"exports":"./../index.js"}"#,
                "ERR_INVALID_PACKAGE_TARGET",
            ),
            ("bad-json", "{", "PIJS_PACKAGE_MANIFEST_INVALID"),
        ] {
            install(&root, name, manifest, &["index.js"]);
            assert_eq!(
                lookup(&root, &importer, name, PackageMode::Import)
                    .expect_err(name)
                    .code,
                code
            );
        }
    }

    #[test]
    fn selected_condition_does_not_hide_later_invalid_condition_keys() {
        for source in [
            r#"{"exports":{"default":"./index.js","1":"./invalid.js"}}"#,
            r#"{"exports":{"node":{"import":"./index.js","1":"./invalid.js"}}}"#,
        ] {
            let manifest: PackageManifest = serde_json::from_str(source).expect("manifest");
            let error = select_export(
                manifest.exports.0.as_ref().expect("exports"),
                "",
                PackageMode::Import,
            )
            .expect_err("numeric condition invalidates the selected object");
            assert_eq!(error.code, "PIJS_PACKAGE_EXPORTS_INVALID");
        }
    }

    #[test]
    fn nearest_owned_package_wins_without_global_lookup() {
        let temp = tempfile::tempdir().expect("tempdir");
        let outer = crate::extensions::safe_canonicalize(temp.path());
        let root = outer.join("extension");
        let nested = root.join("feature");
        std::fs::create_dir_all(&nested).expect("source directory");
        install(&outer, "outside", "{}", &["index.js"]);
        let parent = install(&root, "utility", "{}", &["index.js"]);
        let nearest = install(&nested, "utility", "{}", &["index.js"]);
        assert_eq!(
            lookup(&root, &nested.join("entry.mjs"), "utility", PackageMode::Import)
                .expect("nested lookup"),
            Some(nearest.join("index.js"))
        );
        assert_eq!(
            lookup(&root, &root.join("entry.mjs"), "utility", PackageMode::Import)
                .expect("parent lookup"),
            Some(parent.join("index.js"))
        );
        assert!(
            lookup(&root, &root.join("entry.mjs"), "outside", PackageMode::Import)
                .expect("no global lookup")
                .is_none()
        );
    }

    #[test]
    fn ownership_is_checked_before_package_metadata_is_read() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = crate::extensions::safe_canonicalize(temp.path());
        let package = install(&root, "foreign", "{invalid manifest", &["index.js"]);
        let error = resolve(
            &root.join("entry.mjs"),
            "foreign",
            std::slice::from_ref(&root),
            PackageMode::Import,
            &|path| path.starts_with(&root) && !path.starts_with(&package),
        )
        .expect_err("foreign owner denied");
        assert_eq!(error.code, "PIJS_PACKAGE_PATH_DENIED");
    }

    #[test]
    fn source_leaf_and_package_root_registration_find_package_dependencies() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = crate::extensions::safe_canonicalize(temp.path());
        let leaf = root.join("src");
        std::fs::create_dir_all(&leaf).expect("source leaf");
        let package = install(&root, "dependency", "{}", &["index.js"]);
        let resolved = resolve(
            &leaf.join("index.mjs"),
            "dependency",
            &[leaf, root.clone()],
            PackageMode::Import,
            &|path| path.starts_with(&root),
        )
        .expect("package root lookup");
        assert_eq!(resolved, Some(package.join("index.js")));
    }

    #[cfg(unix)]
    #[test]
    fn package_symlink_cannot_escape_the_source_root() {
        let temp = tempfile::tempdir().expect("tempdir");
        let outer = crate::extensions::safe_canonicalize(temp.path());
        let root = outer.join("extension");
        let outside = install(&outer, "outside", "{}", &["index.js"]);
        std::fs::create_dir_all(root.join("node_modules")).expect("owned modules");
        std::os::unix::fs::symlink(outside, root.join("node_modules/escape")).expect("package symlink");
        assert_eq!(
            lookup(&root, &root.join("entry.mjs"), "escape", PackageMode::Import)
                .expect_err("symlink escape denied")
                .code,
            "PIJS_PACKAGE_PATH_DENIED"
        );
    }

    #[test]
    fn export_encapsulation_and_manifest_bounds_refuse_without_fallback() {
        let temp = tempfile::tempdir().expect("tempdir");
        let root = crate::extensions::safe_canonicalize(temp.path());
        let importer = root.join("entry.mjs");
        install(
            &root,
            "encapsulated",
            r#"{"exports":{".":"./index.js","./*":"./*.js"}}"#,
            &["index.js", "private.js"],
        );
        assert_eq!(
            lookup(&root, &importer, "encapsulated/private", PackageMode::Import)
                .expect_err("pattern unsupported")
                .code,
            "PIJS_PACKAGE_EXPORTS_UNSUPPORTED"
        );
        install(
            &root,
            "exact-only",
            r#"{"exports":{".":"./index.js"}}"#,
            &["index.js", "private.js"],
        );
        assert_eq!(
            lookup(&root, &importer, "exact-only/private.js", PackageMode::Import)
                .expect_err("private file not exported")
                .code,
            "ERR_PACKAGE_PATH_NOT_EXPORTED"
        );
        install(&root, "oversized", &" ".repeat(65 * 1024), &["index.js"]);
        assert_eq!(
            lookup(&root, &importer, "oversized", PackageMode::Import)
                .expect_err("manifest bounded")
                .code,
            "PIJS_PACKAGE_MANIFEST_LIMIT"
        );
    }

    fn record(specifier: String, kind: ModuleResolutionKind) -> ModuleResolutionRecord {
        ModuleResolutionRecord {
            extension_id: "fixture".to_string(),
            importer: "/fixture/entry.mjs".to_string(),
            specifier,
            kind,
            resolved: None,
            recipe: None,
            diagnostic: None,
            compatibility_scan: true,
        }
    }

    #[test]
    fn snapshots_deduplicate_without_erasing_substitutions_or_hiding_truncation() {
        let mut log = ResolutionLog::default();
        let substituted = record("dep".to_string(), ModuleResolutionKind::Substituted);
        log.record(substituted.clone());
        log.record(substituted);
        log.record(record("dep".to_string(), ModuleResolutionKind::Resolved));
        let first = log.snapshot();
        assert_eq!(first.records.len(), 2);
        assert!(first.complete);
        assert_eq!(log.snapshot(), first, "snapshots do not drain evidence");
        log.record(record("🦀".repeat(600), ModuleResolutionKind::Failed));
        let bounded = log.snapshot();
        assert!(!bounded.complete);
        assert_eq!(bounded.records.len(), 3);
        assert!(
            bounded
                .records
                .iter()
                .all(|record| record.specifier.len() <= 2048)
        );
    }

    #[test]
    fn snapshot_merge_reapplies_caps_and_retains_incomplete_status() {
        let mut snapshot = ModuleResolutionSnapshot::default();
        let records = (0..1025)
            .map(|index| record(format!("dep-{index:04}"), ModuleResolutionKind::Resolved))
            .collect();
        snapshot.merge(ModuleResolutionSnapshot {
            records,
            complete: true,
        });
        assert_eq!(snapshot.records.len(), 1024);
        assert!(!snapshot.complete);
        let previous = snapshot.clone();
        snapshot.merge(ModuleResolutionSnapshot::default());
        assert_eq!(snapshot, previous);
        let mut incomplete = ModuleResolutionSnapshot::default();
        incomplete.merge(ModuleResolutionSnapshot {
            records: Vec::new(),
            complete: false,
        });
        assert!(
            !incomplete.complete,
            "query gaps cannot become a clean empty snapshot"
        );
    }
}

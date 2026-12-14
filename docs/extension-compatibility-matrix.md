# Extension Runtime Compatibility Matrix

This document provides a comprehensive compatibility matrix for the Pi
extension runtime. It covers Node.js built-in module shims, Bun API surface,
npm package resolution, scan-only placeholders, and the Pi SDK -- the interfaces an extension author needs to
know about what works in the QuickJS-based runtime.

## Node.js Built-in Module Shims

The extension runtime provides shims for standard Node.js built-in modules.
Each shim runs inside the QuickJS sandbox and routes I/O through the
capability-gated hostcall interface.

### Coverage Summary

| Module | Coverage | Key APIs |
|--------|----------|----------|
| `node:path` | Full | `join`, `dirname`, `resolve`, `basename`, `relative`, `isAbsolute`, `extname`, `normalize`, `parse`, `format`, `toNamespacedPath`, `sep`, `delimiter`, `posix`, `win32`; native platform default |
| `node:os` | Full | `homedir`, `tmpdir`, `hostname`, `platform`, `arch`, `type`, `release`, `cpus`, `totalmem`, `freemem`, `uptime`, `loadavg`, `networkInterfaces`, `userInfo`, `endianness`, `EOL`, `devNull`, `constants` |
| `node:fs` | Partial | `readFileSync`, `writeFileSync`, `existsSync`, `readdirSync`, `statSync`, `mkdirSync`, `rmdirSync`, `unlinkSync`, `renameSync`, `symlinkSync`, `readlinkSync`, `realpathSync`, `copyFileSync`, `appendFileSync`, `chmodSync`/`chownSync` path checks, `accessSync`, `lstatSync`, `openSync`, `closeSync`, `readSync`, `writeSync`, `fstatSync`, `createReadStream`, `createWriteStream`, `promises.*`, callback variants |
| `node:buffer` | Full | `Buffer.from`, `Buffer.alloc`, `Buffer.allocUnsafe`, `Buffer.concat`, `Buffer.isBuffer`, `Buffer.byteLength`, `toString(encoding)` (utf8, hex, base64, latin1, ascii) |
| `node:events` | Full | `EventEmitter` class with `on`, `once`, `off`, `emit`, `removeListener`, `removeAllListeners`, `listenerCount`, `listeners`, `prependListener` |
| `node:util` | Full | `inspect`, `promisify`, `callbackify`, `format`, `deprecate`, `inherits`, `debuglog`, `stripVTControlCharacters`, `types.*`, `TextEncoder`, `TextDecoder` |
| `node:child_process` | Full | `spawn`, `spawnSync`, `execSync`, `exec`, `execFile`, `execFileSync`, `fork` (stub) |
| `node:crypto` | Partial | `randomBytes`, `randomUUID`, `createHash` (SHA-256/SHA-384/SHA-512, SHA-1, MD5), `createHmac`, `timingSafeEqual`, `getHashes`, `pbkdf2`/`scrypt`, AES-128-GCM/AES-256-GCM `createCipheriv`/`createDecipheriv`, Ed25519 `sign`/`verify` and explicitly encoded `generateKeyPairSync`; `getCryptoCapabilities()` covers the provider and supported options for `generateKeyPairSync`, plus explicit unsupported results for `publicEncrypt` and `privateDecrypt` |
| `node:http` | Partial | `request`, `get`, `STATUS_CODES`, `METHODS`, `IncomingMessage`, `ClientRequest`; outbound calls use `pi.http()`, explicit loopback `createServer` listeners are private in-memory routes |
| `node:url` | Partial | `URL` (globalThis), `URLSearchParams`, `parse`, `format`, `resolve`, `fileURLToPath`, `pathToFileURL` |
| `node:stream` | Partial | `Readable`, `Writable`, `Transform`, `PassThrough`, `Duplex`, `pipeline`, `finished` |
| `node:stream/web` | Partial | `ReadableStream`, `WritableStream`, `TransformStream`, `TextEncoderStream`, `TextDecoderStream`, `ByteLengthQueuingStrategy`, `CountQueuingStrategy` |
| `node:net` | Stub | `createConnection` (stub), `Socket` (stub); `createServer` throws -- network APIs outside sandbox |
| `node:readline` | Partial | `createInterface`, `promises.createInterface` -- questions use `pi.ui('input')` when available and resolve to empty strings otherwise |

The promise-based Node `pipeline` accepts an `AbortSignal` for stream and
iterable sources. A cancelled pipeline destroys its stages and waits for their
cleanup. The `finished` callback and promise APIs also accept a signal. Aborting
one of those observers leaves the stream available to its other consumers.

### Web Streams

The global Web Streams constructors and `node:stream/web` exports support
`pipeTo`/`pipeThrough`, ordered asynchronous sink writes, transform/flush
callbacks, reader/writer locks and completion promises, backpressure, and
abort/error propagation. Cancellation waits for owned writes to settle before
releasing pipe locks, including when `preventAbort` is selected.

Text streams preserve UTF-8 characters across chunk boundaries; decoding
supports fatal errors and BOM handling. Other decoder encodings and byte/BYOB
streams are explicitly unsupported. These are JavaScript sandbox streams;
underlying I/O continues to use the existing authorized host interfaces.

### `node:fs` Detail

The filesystem shim uses a virtual filesystem (VFS) backed by an in-memory
`Map`. Host filesystem access is available through a fallback mechanism that
routes `readFileSync` and `statSync` calls through the hostcall boundary
(capability-gated by the `read` capability).

| API | Implementation | Notes |
|-----|---------------|-------|
| `readFileSync` | Real | VFS first, host fallback for real files |
| `writeFileSync` | Real | VFS-only (sandboxed) |
| `existsSync` | Real | VFS + host fallback |
| `statSync`/`lstatSync`/`fstatSync` | Real | Current host metadata and VFS timestamps/entry identity; same-size virtual writes change modification time. Stats include numeric millisecond timestamps and corresponding Dates. |
| `readdirSync` | Real | VFS-only |
| `mkdirSync` | Real | VFS-only, supports `recursive` |
| `promises.readFile` | Real | Async wrapper around sync |
| `promises.writeFile` | Real | Async wrapper around sync |
| `promises.stat` | Real | Async wrapper around sync |
| `promises.mkdir` | Real | Async wrapper around sync |
| `promises.readdir` | Real | Async wrapper around sync |
| `promises.access` | Real | Async wrapper around sync |
| `promises.rm` | Real | Async wrapper around sync |
| `promises.rename` | Real | Async wrapper around sync |
| `promises.chmod`/`promises.chown` | Partial | Path-checking no-ops; missing paths fail with `ENOENT` |
| `utimesSync`/`futimesSync`/`promises.utimes`/`FileHandle.utimes` | Partial | Updates VFS access/modification timestamps; validates both times before changing either. Host timestamp writes explicitly fail with `ERR_PI_SHIM_UNSUPPORTED_OPERATION`. |
| `openSync`/`closeSync`/`readSync`/`writeSync` | Real | File descriptor API |
| `readlink`/`readlinkSync` | Real | VFS symlink target lookup |
| `chmodSync`/`chownSync` | Partial | Path-checking no-ops; missing paths fail with `ENOENT` |
| `createReadStream` | Real | Returns Readable stream |
| `createWriteStream` | Real | Returns Writable stream |
| `watchFile`/`unwatchFile` | Partial | Real authorized stat polling, default 5007 ms; current/previous metadata, missing-file and recreation events, selective listener removal, close/stop/ref/unref. Bounded to 128 watchers and 32 listeners per watcher; `bigint: true` is explicitly unsupported. |
| `watch` | Partial | Authorized polling of files and shallow directories, every 250 ms by default (`interval` may be set to 50 ms or longer). Emits `change` for metadata changes and `rename` for child additions/removals/replacements; deleting or replacing the watched root emits `rename` and closes it. Supports filename encodings, close/ref/unref/hasRef and owner-scoped cleanup; an `AbortSignal` is checked at each poll. Shares the 128-handle limit with `watchFile`; each directory permits 4,096 visible children and all watch snapshots share an 8,192-entry limit. Polling may coalesce or miss changes between scans; `recursive: true` explicitly fails. |
| Callback variants (`readFile`, `writeFile`, etc.) | Real | 9 callback-style functions |

### `node:crypto` Detail

| API | Implementation | Notes |
|-----|---------------|-------|
| `randomBytes(n)` | Real | Uses QuickJS random source |
| `randomUUID()` | Real | v4 UUID generation |
| `createHash(algo)` | Real | SHA-256, SHA-384, SHA-512, SHA-1, MD5 via native hostcall |
| `createHmac(algo, key)` | Real | HMAC-SHA256, HMAC-SHA384, HMAC-SHA512, HMAC-SHA1, HMAC-MD5 |
| `timingSafeEqual(a, b)` | Real | Constant-time comparison |
| `getHashes()` | Real | Returns supported algorithm list |
| `pbkdf2`/`scrypt` | Real | Key derivation via native hostcall |
| `sign`/`verify` | Partial | Ed25519 with PKCS#8 private and SPKI public keys; RSA/ECDSA fail closed |
| `createCipheriv`/`createDecipheriv` | Partial | Buffered AES-128-GCM and AES-256-GCM with 12-byte IVs, 16-byte auth tags, optional AAD, and fail-closed unsupported algorithms |
| `createCipher`/`createDecipher` | Missing | Deprecated password-derived cipher APIs are not implemented |

### `node:child_process` Detail

All subprocess APIs route through the `pi.exec()` hostcall, which requires
the `exec` capability. The `exec` capability is denied by default in
`Standard` and `Safe` policy profiles.

| API | Implementation | Notes |
|-----|---------------|-------|
| `spawn(cmd, args, opts)` | Real | Returns ChildProcess with stdout/stderr streams |
| `spawnSync(cmd, args, opts)` | Real | Synchronous via `__pi_exec_sync_native` |
| `execSync(cmd, opts)` | Real | Shell execution, returns stdout |
| `exec(cmd, opts, cb)` | Real | Async shell execution |
| `execFile(file, args, opts, cb)` | Real | Async file execution |
| `execFileSync(file, args, opts)` | Real | Synchronous file execution |
| `fork(modulePath)` | Stub | Not supported in sandbox |

## Bun API Surface

The runtime provides a `Bun` global object for compatibility with extensions
that target the Bun runtime.

| API | Status | Notes |
|-----|--------|-------|
| `Bun.argv` | Supported | Process arguments array |
| `Bun.file(path)` | Supported | Returns object with `exists()`, `text()`, `arrayBuffer()`, `json()` |
| `Bun.write(dest, data)` | Supported | Write file via `node:fs` shim |
| `Bun.which(cmd)` | Supported | Locate command via `which` exec |
| `Bun.spawn(cmd, opts)` | Supported | Via `node:child_process` shim |
| `Bun.connect(...)` | Unsupported | Network connections outside sandbox |
| `Bun.listen(...)` | Unsupported | Server listeners outside sandbox |

## npm Packages and Scan-Only Placeholders

Installed packages resolve within the extension's owned source roots, including
scoped packages, exact exports, ordered import/require conditions, and legacy
main/index entries. Missing required dependencies fail in production, including
repair modes. No-op package placeholders are available only during explicit
`PI_EXT_COMPAT_SCAN=1` exploration and are recorded as substitutions. They do
not establish functional compatibility or count as passing conformance.

The functional providers below keep their implemented behavior. Real installed
packages take priority over scan-only placeholders. See the
[package resolution contract](ext-compat.md#4-installed-npm-packages-and-compatibility-scans)
for supported formats, refusals, retained evidence, and the distinction between
registration checks and observed tool behavior.

### Functional Stubs

| Package | Coverage | Key APIs |
|---------|----------|----------|
| `uuid` | Functional | `v4()`, `v7()`, `v1()`, `v3()`, `v5()`, `validate()`, `version()` |
| `shell-quote` | Functional | `parse(cmd)`, `quote(args)` |
| `diff` | Functional | `createTwoFilesPatch`, `createPatch`, `diffLines`, `diffChars`, `diffWords` |
| `dotenv` | Functional | `config(opts)`, `parse(src)` |
| `ms` | Functional | Duration parsing (`ms("2h")` -> `7200000`) |
| `glob` | Partial | `globSync`, `glob`, `Glob` class (basic `*`, `?`, `**` over VFS-known files) |
| `chokidar` | Partial | Authorized recursive polling of literal paths, ignored predicates/regexes, write stability, atomic-save coalescing, and owned cleanup; [limits](ext-compat.md#recursive-file-watching-with-chokidar) |
| `jsonwebtoken` | Partial | `decode()`, HS256/HS384/HS512 `sign()`/`verify()`; asymmetric algorithms fail closed |
| `undici` | Partial | Capability-gated `fetch`, `Headers`, `Response`; importing `Agent` works, constructing a custom dispatcher fails explicitly |

PiJS leaves `process.versions.undici` unset so pi-freeflow 1.39.0 selects its
global-fetch dispatcher fallback. Its local proxy runs as an extension-owned
in-memory HTTP route, and its registered provider reaches that route through a
scoped native transport. No OS listener or arbitrary npm resolution is added.
See [the Freeflow compatibility contract](ext-compat.md#pi-freeflow-1390-and-optional-undici-dispatchers)
for ownership, cancellation, resource limits, and regression-test details.

### No-op Stubs (Extension Loads, Feature Unavailable)

| Package | Stubbed APIs | Reason |
|---------|-------------|--------|
| `chalk` | Passthrough (no color) | Terminal colors not applicable in QuickJS |
| `jsdom` | `JSDOM` class (empty) | DOM not available |
| `turndown` | `TurndownService` (passthrough) | HTML-to-markdown not available |
| `node-pty` | `spawn()` returns no-op | PTY not available in sandbox |
| `@opentelemetry/*` | No-op spans/metrics | Telemetry not collected |
| `@xterm/*` | No-op terminal | Terminal emulation not available |
| `vscode-languageserver-protocol` | Type constants only | LSP types for compatibility |
| `@sinclair/typebox` | `Type` schema builder | JSON Schema construction |
| `@modelcontextprotocol/sdk` | `Client`, transport classes | MCP client stubs |
| `c12` (config loader) | `define()`, `loadConfig()` | Config loading stub |
| `execa` | `bash()` returns empty | Process execution via hostcall instead |
| `@anthropic-ai/sdk` | `Anthropic` class | API client stub |
| `@anthropic-ai/bedrock-sdk` | `SandboxManager` | Sandbox manager stub |
| `openai` | `OpenAI` class | API client stub |
| `adm-zip` | `AdmZip` class | Zip handling stub |
| `linkedom` | `parseHTML()` | DOM parser stub |
| `@sourcegraph/scip-typescript` | `scip.Index` class | Indexer stub |

## Pi SDK (`@mariozechner/pi-coding-agent`)

The Pi SDK virtual module provides the primary extension API surface.

| Export | Type | Description |
|--------|------|-------------|
| `keyHint(action, fallback)` | Function | Keyboard hint display helper |
| `compact(prep, model, key, instr, signal)` | Function | Context compaction |
| `completeSimple(model, prompt, opts)` | Function | Simple LLM completion |
| `fuzzyMatch(query, text, opts)` | Function | Fuzzy string matching (returns `{score, positions}`) |
| `fuzzyFilter(query, items, opts)` | Function | Filter items by fuzzy match score |
| `Text`, `Container`, `Markdown`, `Spacer` | Classes | TUI rendering components |
| `Editor`, `Box`, `SelectList`, `Input` | Classes | TUI input components |
| `Image`, `DynamicBorder`, `CancellableLoader` | Classes | TUI display components |
| `Key` | Object | Key binding constants |
| `CURSOR_MARKER` | String | Cursor position marker |
| `truncateToWidth`, `visibleWidth`, `wrapTextWithAnsi` | Functions | Text rendering utilities |
| `getEditorKeybindings` | Function | Editor key binding configuration |
| `VERSION`, `DEFAULT_MAX_LINES`, `DEFAULT_MAX_BYTES` | Constants | Runtime constants |
| `truncateHead`, `truncateTail` | Functions | Content truncation |
| `parseSessionEntries`, `convertToLlm`, `serializeConversation` | Functions | Session data utilities |
| `createBashTool`, `createReadTool`, `createWriteTool`, `createEditTool`, `createGrepTool`, `createFindTool`, `createLsTool` | Functions | Execute the enabled native tools; retain original implementations when an extension overrides the same name |
| `createReadOnlyTools` | Function | Creates read, grep, find, and ls tools; accepts `{ read: { autoResizeImages } }` |
| `getAgentDir`, `copyToClipboard` | Functions | System utilities |
| `highlightCode`, `getLanguageFromPath` | Functions | Code display helpers |
| `AssistantMessageComponent`, `ToolExecutionComponent`, `UserMessageComponent` | Classes | Message rendering |
| `SessionManager` | Class | Session state management |

Tool factories accept `execute(toolCallId, input, signal?, onUpdate?)` and return
the native result, including content, details, and error status. Host errors
reject the promise. `signal` cancels the pending host request; progress callbacks
receive ordered native snapshots and stop after cancellation or completion.
The host assigns a unique internal call ID so delegated file mutations keep
their normal undo history.

File-tool paths resolve relative to the factory's `cwd` within the host's
admitted workspace. The original workspace policy remains active, including
later removal of additional roots. Bash factory directories must be within the
host's original working tree. Bash factories stay in the foreground and retain
the configured shell, command prefix, and mediation rules.

Supported factory options are `read.autoResizeImages` and `bash.commandPrefix`.
Custom `operations`, Bash `spawnHook`, and other unsupported options fail
explicitly before execution. Factories do not enable tools excluded by host
configuration or bypass extension capability policy.

### Pi AI SDK (`@mariozechner/pi-ai`)

| Export | Type | Description |
|--------|------|-------------|
| `StringEnum(values)` | Function | Enum type builder |
| `calculateCost()` | Function | Token cost calculation (uses `model.cost` × usage tokens) |
| `getEnvApiKey(provider)` | Function | Capability-filtered environment key lookup |
| `getOAuthApiKey(provider)` | Function | Unsupported in PiJS; fails closed |
| `complete(model, messages, opts)` | Function | Runs through a registered API provider when `model.api` matches; otherwise uses the provider host bridge and fails closed if unavailable |
| `completeSimple(model, prompt, opts)` | Function | Runs through a registered API provider when `model.api` matches; otherwise uses the provider host bridge and fails closed if unavailable |
| `stream(model, context, opts)` | Function | Returns a registered API provider's assistant-message event stream, or a host-bridge stream for models without an API ID |
| `streamSimple(model, context, opts)` | Function | Returns a registered API provider's simple assistant-message event stream, or a host-bridge stream for models without an API ID |
| `createAssistantMessageEventStream()` | Function | Async-iterable assistant event stream factory for extension providers |
| `streamSimpleAnthropic()` | Function | Unsupported in PiJS without a provider host bridge; fails closed |
| `streamSimpleOpenAIResponses()` | Function | Unsupported in PiJS without a provider host bridge; fails closed |
| `streamSimpleOpenAICompletions()` | Function | Unsupported in PiJS without a provider host bridge; fails closed |
| `getProviders()`, `getModel(provider, modelId)`, `getModels(provider)` | Functions | Synchronous built-in registry lookup for bundled provider metadata; currently includes OpenAI Codex models needed by extension provider mirrors |
| `registerApiProvider(provider, sourceId)` | Function | Registers an extension-owned `{api, stream, streamSimple}` provider for compatibility-model routing |
| `unregisterApiProviders(sourceId)` | Function | Removes only API providers registered by the calling extension with that source ID |
| `getApiProvider(api)`, `getApiProviders()` | Function | Returns registered API providers; known built-in API IDs retain their synchronous host bridge fallback |
| `getModel()`, `getApiProvider()`, `getModels()` with no lookup arguments | Functions | Session/model host-context helpers; fail closed when no host bridge is configured |

## Conformance Status

Tested against a corpus of 223 real-world extensions:

| Source Tier | Pass | Fail | N/A | Total | Pass Rate |
|-------------|------|------|-----|-------|-----------|
| Official (pi-mono) | 56 | 4 | 6 | 66 | 93.3% |
| Community | 58 | 0 | 0 | 58 | 100%* |
| npm Registry | 63 | 12 | 0 | 75 | 84.0%* |
| Third-party GitHub | 20 | 3 | 0 | 23 | 87.0%* |
| Agents | 1 | 0 | 0 | 1 | 100%* |

*Community/npm/third-party extensions are tested via the compatibility
validation pack, which uses a broader load-and-register test rather than
the full differential oracle.

### Remaining Failure Categories

| Category | Count | Root Cause |
|----------|-------|------------|
| Multi-file dependency resolution | 4 | Relative specifiers across files not yet supported |
| Missing npm package specifiers | 5 | Extensions import real npm packages not stubbed |
| Host-read policy denial | 4 | Extension reads files outside allowed root |
| Runtime shape/load errors | 4 | Miscellaneous load-time errors |
| Test fixture (not a real extension) | 1 | `base_fixtures` is test infrastructure |

### Runtime API Matrix

| Surface | Pass | Fail | Total |
|---------|------|------|-------|
| Node.js APIs | 13 | 0 | 13 |
| Bun APIs | 5 | 2 | 7 |

Failing Bun APIs: `Bun.connect` and `Bun.listen` (network server/client
APIs outside the extension sandbox).

## Unsupported Features

These features are intentionally not supported in the extension sandbox:

| Feature | Reason | Alternative |
|---------|--------|-------------|
| Native Node addons (`.node`) | Binary modules cannot run in QuickJS | Use hostcalls or WASM |
| Direct network sockets | Security boundary enforcement | Use `pi.http()` hostcall |
| Direct filesystem access | Capability-gated for safety | Use `pi.tool("Read", ...)` or `node:fs` shim |
| Server listeners (`net.createServer`) | Extensions are clients, not servers | Not applicable |
| Worker threads | QuickJS is single-threaded | Not applicable |
| `node:cluster` | Process clustering not available | Not applicable |
| `node:dgram` | UDP sockets outside sandbox | Not applicable |
| `node:tls` | TLS handled by host HTTP client | Use `pi.http()` with HTTPS |

## Version Information

- QuickJS runtime: embedded via `rquickjs` crate
- Node.js API target: Node 18+ compatibility subset
- Bun API target: Bun 1.x compatibility subset
- Extension API version: `1.0`

//! Session-owned background shell jobs and native tasks (bd-cv653.3.10).
//!
//! `bash {background: true}` returns immediately with a job id; the process
//! runs detached under the same timeout/tree-kill discipline as the
//! foreground path (longer default ceiling). Output streams to a rolling
//! artifact file plus a bounded in-memory tail; when the job settles the
//! monitor thread pushes a completion notice into the follow-up queue so
//! the agent sees it at the next turn boundary.
//!
//! Management surface: the `jobs` tool (list/wait/cancel). The future hub
//! tool's jobs action group (bd-cv653.5.4) wraps this same registry, so
//! the consolidation costs zero rework.
//!
//! Session scoping: the registry lives for the process, but every descriptor,
//! management operation, and completion notice carries its originating
//! session id. Cross-session ids fail exactly like unknown ids. `shutdown_all`
//! permanently closes admission before the final process-shutdown cleanup.
//! Native tasks share the same admission, cancellation and retention fences;
//! their complete privacy-protected tool results are available in `result`.
//! Model-facing controls and notices also require the live parent hub,
//! separating independently loaded handles of the same saved session. Explicit
//! unscoped host observation and durable-owner teardown retain owner-wide access.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use asupersync::sync::Notify;
use asupersync::types::Time;
use futures::FutureExt;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::file_identity::FileIdentity;
use crate::model::{Message, UserContent, UserMessage};

mod host_task;
#[cfg(test)]
pub(crate) use host_task::spawn_owned_task;
pub(crate) use host_task::{
    NativeTaskOwner, admit_owned_task, clear_owned_task_progress, current_native_task,
    publish_owned_task_progress, spawn_owned_task_async, with_owned_task_progress,
};

/// Future returned by the live session-identity resolver shared by the jobs
/// tools and their completion-notice fetcher.
pub type JobSessionIdFuture = futures::future::BoxFuture<'static, Option<String>>;

/// Resolves the session that owns a job operation at the instant it runs.
///
/// Reading the live session rather than caching its startup id keeps RPC and
/// interactive new/switch/fork transitions scoped without special-case
/// rebinding at every transition site.
pub type JobSessionIdResolver = Arc<dyn Fn() -> JobSessionIdFuture + Send + Sync>;

/// Shared, dynamically resolved job ownership scope for one tool registry.
#[derive(Clone)]
pub struct JobSessionScope {
    resolver: Arc<Mutex<JobSessionIdResolver>>,
    /// Replacement candidates may load the same persisted session before its
    /// old registry retires. Clones retain this separate live identity.
    instance_id: String,
    /// Child control, transcripts and parent inboxes belong to this live tool
    /// registry and the durable session selected within it. Clones share the
    /// same hubs; another loaded instance of the same session does not.
    agent_hubs: Arc<Mutex<HashMap<String, crate::agent_hub::SharedHub>>>,
    lifecycle: Arc<JobScopeLifecycle>,
}

/// One live registry's admission fence. Hubs and already admitted jobs retain
/// it independently of the SDK handle, so retiring the handle cannot reopen
/// its authority through a retained tool, queued worker, or old hub context.
pub(crate) struct JobScopeLifecycle {
    instance_id: String,
    closed: AtomicBool,
    closed_notify: Notify,
    active_invocations: AtomicUsize,
    foreground_unconfirmed: AtomicBool,
}

impl JobScopeLifecycle {
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    pub(crate) fn ensure_open(&self) -> Result<()> {
        if self.is_closed() {
            Err(Error::tool(
                "jobs",
                "PI_JOBS_SCOPE_CLOSED: this live session registry has retired",
            ))
        } else {
            Ok(())
        }
    }

    fn ensure_cleanup_confirmed(&self) -> Result<()> {
        if self.foreground_unconfirmed.load(Ordering::Acquire) {
            Err(Error::tool(
                "jobs",
                "PI_JOBS_SCOPE_FOREGROUND_UNCONFIRMED: foreground command cleanup was not confirmed",
            ))
        } else {
            Ok(())
        }
    }
}

/// Cleanup ownership for one admitted foreground invocation. Cloning retains
/// the same admission until its last resource owner has finished, including
/// a native process reaper or an editor terminal awaiting release.
#[derive(Clone)]
pub struct JobScopeInvocation {
    inner: Arc<JobScopeInvocationInner>,
}

impl JobScopeInvocation {
    /// Retain uncertainty when a process reaper or terminal connection loses
    /// its cleanup acknowledgement. Dropping the last owner cannot then
    /// certify that the resource was released. This evidence is permanent.
    pub fn mark_unconfirmed(&self) {
        self.inner
            .lifecycle
            .foreground_unconfirmed
            .store(true, Ordering::Release);
    }
}

impl std::fmt::Debug for JobScopeInvocation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("JobScopeInvocation")
            .finish_non_exhaustive()
    }
}

struct JobScopeInvocationInner {
    lifecycle: Arc<JobScopeLifecycle>,
}

impl Drop for JobScopeInvocationInner {
    fn drop(&mut self) {
        // A zero snapshot also observes any earlier mark_unconfirmed on the
        // final owner's thread, so lost release evidence cannot disappear.
        self.lifecycle
            .active_invocations
            .fetch_sub(1, Ordering::SeqCst);
    }
}

impl JobSessionScope {
    /// Create a fixed scope, primarily for standalone tool embeddings and
    /// focused tests that do not have a live [`crate::session::Session`].
    #[must_use]
    pub fn fixed(session_id: impl Into<String>) -> Self {
        let session_id = session_id.into();
        let resolver: JobSessionIdResolver = Arc::new(move || {
            let session_id = session_id.clone();
            Box::pin(async move { Some(session_id) })
        });
        let instance_id = uuid::Uuid::new_v4().to_string();
        Self {
            resolver: Arc::new(Mutex::new(resolver)),
            lifecycle: Arc::new(JobScopeLifecycle {
                instance_id: instance_id.clone(),
                closed: AtomicBool::new(false),
                closed_notify: Notify::new(),
                active_invocations: AtomicUsize::new(0),
                foreground_unconfirmed: AtomicBool::new(false),
            }),
            instance_id,
            agent_hubs: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Retain child authority for a durable session already captured by the
    /// host at admission. Cloned scopes share authority; another live scope
    /// loading the same saved session receives an independent child hub.
    pub fn agent_hub_for_session(&self, session_id: &str) -> Result<crate::agent_hub::SharedHub> {
        self.lifecycle.ensure_open()?;
        if session_id.trim().is_empty() {
            return Err(Error::tool(
                "hub",
                "PI_HUB_SESSION_UNAVAILABLE: current session identity is unavailable",
            ));
        }
        let mut hubs = self.agent_hubs.lock().map_err(|_| {
            Error::tool(
                "hub",
                "PI_HUB_SESSION_UNAVAILABLE: session hub registry is poisoned",
            )
        })?;
        // Retirement snapshots this map after closing admission. A caller
        // that waited for the map must not create a hub outside that snapshot.
        self.lifecycle.ensure_open()?;
        Ok(Arc::clone(
            hubs.entry(session_id.to_string()).or_insert_with(|| {
                Arc::new(Mutex::new(
                    crate::agent_hub::AgentHubRegistry::for_job_scope(
                        session_id,
                        Arc::clone(&self.lifecycle),
                    ),
                ))
            }),
        ))
    }

    /// Resolve and retain child authority for this host's selected session.
    pub async fn agent_hub(&self) -> Result<crate::agent_hub::SharedHub> {
        let session_id = self.session_id().await?;
        self.agent_hub_for_session(&session_id)
    }

    /// Preserve the durable owner selected when an invocation entered its
    /// retained hub. Admission rechecks still use `session_id` to observe a
    /// live session switch; initial native-task ownership uses this capture.
    pub(crate) async fn invocation_session_id(&self) -> Result<String> {
        self.lifecycle.ensure_open()?;
        let current = crate::agent_hub::current_registry();
        let captured = self
            .agent_hubs
            .lock()
            .map_err(|_| {
                Error::tool(
                    "hub",
                    "PI_HUB_SESSION_UNAVAILABLE: session hub registry is poisoned",
                )
            })?
            .iter()
            .find(|(_, hub)| Arc::ptr_eq(hub, &current))
            .map(|(session_id, _)| session_id.clone());
        match captured {
            Some(session_id) => Ok(session_id),
            None => self.session_id().await,
        }
    }

    /// An Agent has already captured its selected durable session. Reuse that
    /// authority without resolving a replacement session while its tool runs.
    /// Direct SDK calls with a bound scope resolve their own session instead.
    pub(crate) async fn invocation_agent_hub(&self) -> Result<crate::agent_hub::SharedHub> {
        if let Some(hub) = self.captured_agent_hub()? {
            Ok(hub)
        } else {
            self.agent_hub().await
        }
    }

    pub(crate) fn captured_agent_hub(&self) -> Result<Option<crate::agent_hub::SharedHub>> {
        self.lifecycle.ensure_open()?;
        let current = crate::agent_hub::current_registry();
        let owns_current = self
            .agent_hubs
            .lock()
            .map_err(|_| {
                Error::tool(
                    "hub",
                    "PI_HUB_SESSION_UNAVAILABLE: session hub registry is poisoned",
                )
            })?
            .values()
            .any(|hub| Arc::ptr_eq(hub, &current));
        Ok(owns_current.then_some(current))
    }

    /// Bind services to this live registry and its selected durable session.
    /// Explicit unscoped host teardown retains durable-session semantics.
    #[must_use]
    pub fn service_owner(&self, session_id: impl Into<String>) -> crate::hub::ServiceOwner {
        crate::hub::ServiceOwner::new(session_id.into(), self.instance_id.clone())
    }

    pub(crate) fn instance_id(&self) -> &str {
        &self.instance_id
    }

    /// Retain foreground cleanup before resolving its owner or creating any
    /// resource. Closure racing the increment rejects admission and releases
    /// the temporary count; once returned, every reaper must retain a clone
    /// until its resource has actually retired.
    pub(crate) fn begin_invocation(&self) -> Result<JobScopeInvocation> {
        self.lifecycle.ensure_open()?;
        self.lifecycle
            .active_invocations
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |active| {
                active.checked_add(1)
            })
            .map_err(|_| {
                Error::tool(
                    "jobs",
                    "PI_JOBS_SCOPE_INVOCATION_LIMIT: too many retained foreground invocations",
                )
            })?;
        let invocation = JobScopeInvocation {
            inner: Arc::new(JobScopeInvocationInner {
                lifecycle: Arc::clone(&self.lifecycle),
            }),
        };
        // The close flag and count share a sequentially consistent order with
        // shutdown's zero snapshot. Both sides cannot observe the old value:
        // an admitted invocation is counted, or this recheck rejects it before
        // effects and drops the temporary count.
        self.lifecycle.ensure_open()?;
        Ok(invocation)
    }

    /// Wait for this exact live registry to retire. The permanent flag makes
    /// late subscribers ready too; unrelated request cancellation does not
    /// satisfy this signal or consume another subscriber's notification.
    pub async fn wait_for_shutdown(&self) {
        self.lifecycle
            .closed_notify
            .wait_until(|| self.lifecycle.is_closed())
            .await;
    }

    /// Rebind this shared scope to a live session resolver.
    pub fn bind(&self, resolver: JobSessionIdResolver) {
        *self
            .resolver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = resolver;
    }

    /// Resolve a non-empty owner id, failing closed when the live session is
    /// unavailable instead of falling back to a process-global namespace.
    pub async fn session_id(&self) -> Result<String> {
        self.lifecycle.ensure_open()?;
        let resolver = self
            .resolver
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let session_id = {
            let resolved = resolver().fuse();
            let retired = self.wait_for_shutdown().fuse();
            futures::pin_mut!(resolved, retired);
            // A retired handle cannot keep a bound invocation suspended in an
            // arbitrary host resolver. Closing wins a simultaneous Ready, and
            // dropping the resolver preserves its ordinary cancellation path.
            futures::select_biased! {
                () = retired => None,
                session_id = resolved => session_id,
            }
        };
        self.lifecycle.ensure_open()?;
        let session_id = session_id
            .filter(|session_id| !session_id.trim().is_empty())
            .ok_or_else(|| {
                Error::tool(
                    "jobs",
                    "PI_JOBS_SESSION_UNAVAILABLE: current agent session identity is unavailable"
                        .to_string(),
                )
            })?;
        self.lifecycle.ensure_open()?;
        Ok(session_id)
    }

    /// Retire this live tool registry before any asynchronous teardown work.
    /// Cloned scopes retire together; another handle that loaded the same
    /// saved session remains independent. The fence covers every durable
    /// session previously selected by this registry and cannot be reopened.
    /// Dropping the returned token leaves admissions closed and cancellation
    /// requested; call [`JobScopeShutdown::finish`] to confirm bounded cleanup.
    pub fn begin_shutdown(&self) -> Result<JobScopeShutdown> {
        self.lifecycle.closed.store(true, Ordering::SeqCst);
        self.lifecycle.closed_notify.notify_waiters();
        let locked = registry().lock();
        let mut poisoned = locked.is_err();
        // Cleanup authority survives a poisoned observer or publisher. Report
        // the fault, but still close admission and request every cancellation.
        let mut reg = locked.unwrap_or_else(std::sync::PoisonError::into_inner);
        for job in reg.jobs.values_mut().filter(|job| {
            job.scope_lifecycle
                .as_ref()
                .is_some_and(|scope| Arc::ptr_eq(scope, &self.lifecycle))
                && !job.status.settled()
                && job.process_live
        }) {
            job.cancel_requested = true;
        }
        drop(reg);
        // Never hold the jobs or hub-map lock while taking a child hub lock.
        // Native admission can inspect jobs while owning its hub, so reversing
        // that order here would deadlock process cancellation and reap.
        let locked = self.agent_hubs.lock();
        poisoned |= locked.is_err();
        let hubs = locked
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for hub in &hubs {
            match hub.try_lock() {
                Ok(mut hub) => hub.retire_scope_children(),
                // The atomic scope fence already revokes native checkpoints.
                // Reap and transcript I/O can hold this mutex: leave bounded
                // observation to the token instead of blocking first poll.
                Err(std::sync::TryLockError::WouldBlock) => {}
                Err(std::sync::TryLockError::Poisoned(error)) => {
                    poisoned = true;
                    error.into_inner().retire_scope_children();
                }
            }
        }
        if poisoned {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_SCOPE_SHUTDOWN_POISONED: registry poisoned during scope shutdown; admissions remain closed and cancellation requested",
            ));
        }
        Ok(JobScopeShutdown {
            lifecycle: Arc::clone(&self.lifecycle),
            hubs,
        })
    }
}

impl Default for JobSessionScope {
    fn default() -> Self {
        Self::fixed(format!("standalone-{}", uuid::Uuid::new_v4().simple()))
    }
}

/// Tool-result schema tag for job descriptors (stable audit contract).
pub const JOB_SCHEMA: &str = "pi.bash_job.v1";

/// Maximum concurrently running jobs; the next spawn is rejected with a
/// named capacity error.
const MAX_CONCURRENT_JOBS: usize = 8;

/// Default per-job ceiling when the caller passes no timeout (30 minutes).
const DEFAULT_JOB_TIMEOUT_SECS: u64 = 1800;

/// Grace window between TERM and KILL on timeout/cancel, mirroring the
/// foreground bash escalation.
const TERMINATE_GRACE: Duration = Duration::from_secs(3);

/// Bounded in-memory output tail kept per job for notices and `wait`.
const OUTPUT_TAIL_BYTES: usize = 64 * 1024;

/// Hard cap for one job's on-disk artifact. The in-memory tail continues to
/// update after this point, while the snapshot reports truncation explicitly.
const MAX_ARTIFACT_BYTES: usize = 16 * 1024 * 1024;

/// The dedicated directory never exceeds this aggregate budget. By default the
/// oldest unlocked artifacts rotate out to admit a new job;
/// `PI_JOBS_ARTIFACT_RETENTION=preserve` keeps every artifact and refuses the
/// job instead.
const MAX_TOTAL_ARTIFACT_BYTES: u64 = 256 * 1024 * 1024;

/// Bound inode consumption independently from bytes (for example, jobs that
/// produce no output still create an artifact).
const MAX_ARTIFACT_FILES: usize = 4096;

/// Rotation always preserves this many newest settled artifacts in
/// addition to every active artifact whose exclusive file lock is held.
const MIN_RETAINED_ARTIFACT_FILES: usize = 8;

/// Pipes normally reach EOF immediately after the process tree is reaped. A
/// bounded drain prevents an escaped descendant that retained a descriptor
/// from blocking terminal publication forever.
const OUTPUT_DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Job pipes are nonblocking on Unix and Windows so a sealed pump observes cancellation
/// within this interval even when an escaped process retains the write end.
const OUTPUT_PUMP_POLL_INTERVAL: Duration = Duration::from_millis(25);

#[cfg(all(test, unix))]
static JOB_STREAM_PREPARE_CALLS: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(test, unix))]
static JOB_PUMP_THREADS_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Very large async waits are represented as repeated bounded timer sleeps so
/// `Instant` overflow never turns a valid request into a panic.
const MAX_ASYNC_WAIT_SLICE: Duration = Duration::from_hours(1);

/// Maximum completion notices retained per session in each storage tier: the
/// registry and the Agent's one staged batch. A transition can therefore
/// temporarily hold two batches; restoring the older staged batch reapplies
/// this newest-wins cap and emits telemetry for any eviction.
pub(crate) const MAX_COMPLETION_NOTICES_PER_SESSION: usize = 64;

/// Process-wide backstop across many session identities in a long-lived RPC
/// host. The per-session cap above preserves fairness; this bound prevents a
/// client that continually creates sessions from retaining notices forever.
const MAX_TOTAL_COMPLETION_NOTICES: usize = 512;

/// Bound retained model-visible command metadata independently from the
/// command passed to the shell. The suffix makes truncation explicit.
const MAX_RETAINED_COMMAND_BYTES: usize = 64 * 1024;

/// Bound arbitrary host-produced notice text, including `/tan` task text.
const MAX_COMPLETION_NOTICE_BYTES: usize = 32 * 1024;

/// Settled descriptors remain queryable for recent history, but the process
/// must not retain every command/tail forever during a long-lived RPC session.
const MAX_RETAINED_SETTLED_JOBS_PER_SESSION: usize = 128;

/// Process-wide backstop for settled descriptors across many short-lived
/// session identities. Per-session pruning runs first so one busy session
/// cannot evict another session's recent descriptor under ordinary load.
const MAX_TOTAL_RETAINED_SETTLED_JOBS: usize = 512;

/// Bounds both owner-shutdown fence acquisition and job settlement.
const SESSION_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(10);

/// Bound dedicated shutdown snapshots even when callers repeatedly abandon
/// them behind a stalled launch. There is no unbounded worker queue.
const MAX_SESSION_SHUTDOWN_WORKERS: usize = MAX_CONCURRENT_JOBS;

/// An unrelated Pi process may stall while holding the shared artifact-budget
/// lock. Admission must not wait forever while owning the lifecycle lane.
const ARTIFACT_LOCK_WAIT_TIMEOUT: Duration = Duration::from_secs(10);

/// How a background job settled (or is settling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum JobStatus {
    Running,
    Exited,
    Killed,
    TimedOut,
    Failed,
}

impl JobStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Exited => "exited",
            Self::Killed => "killed",
            Self::TimedOut => "timedOut",
            Self::Failed => "failed",
        }
    }

    const fn settled(self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// Live registry entry. The output tail is shared with the pump threads.
struct JobEntry {
    schema: &'static str,
    result: Option<crate::tools::ToolOutput>,
    result_bytes: usize,
    owner_session_id: String,
    hub_registry: Option<crate::agent_hub::SharedHub>,
    scope_lifecycle: Option<Arc<JobScopeLifecycle>>,
    delivery: JobDelivery,
    id: String,
    command: String,
    started_at_ms: i64,
    sequence: u64,
    settled_sequence: Option<u64>,
    status: JobStatus,
    exit_code: Option<i32>,
    pid: Option<u32>,
    artifact_path: PathBuf,
    artifact_cleanup: ArtifactCleanupOutcome,
    tail: Arc<Mutex<TailBuffer>>,
    artifact: Arc<Mutex<ArtifactSink>>,
    output_complete: bool,
    cancel_requested: bool,
    process_live: bool,
    settled_snapshot: Arc<Mutex<Option<JobSnapshot>>>,
    settled_notify: Arc<Notify>,
    cancel_deadline: Arc<CancelDeadline>,
}

/// A managed command remains an ordinary foreground call until its owner
/// transfers it to background delivery. Dropping that owner cancels the
/// command and suppresses a late completion notice.
#[derive(Clone, Copy, PartialEq, Eq)]
enum JobDelivery {
    Foreground,
    Background,
    Abandoned,
}

/// Serializable snapshot handed to tool results and notices.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JobSnapshot {
    pub schema: String,
    pub id: String,
    pub command: String,
    pub started_at_ms: i64,
    pub status: String,
    pub exit_code: Option<i32>,
    pub pid: Option<u32>,
    pub artifact_path: String,
    pub artifact_cleanup: ArtifactCleanupOutcome,
    pub output_tail: String,
    pub output_bytes: usize,
    pub output_lines: usize,
    pub tail_truncated: bool,
    pub artifact_truncated: bool,
    pub artifact_error: Option<String>,
    pub output_complete: bool,
    /// Protected native result of a host task; shell jobs omit this field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<crate::tools::ToolOutput>,
}

/// Cleanup performed before this job reserved its artifact file.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactCleanupOutcome {
    pub policy: String,
    pub removed_files: usize,
    pub reclaimed_bytes: u64,
}

impl ArtifactCleanupOutcome {
    fn retention_error(&self, error: Error, operation: &str) -> Error {
        self.with_partial_cleanup(match error {
            Error::Io(source) => Error::tool("bash", format!("{operation}: {source}")),
            admission_error => admission_error,
        })
    }

    fn with_partial_cleanup(&self, mut error: Error) -> Error {
        if self.removed_files > 0
            && let Error::Tool { message, .. } = &mut error
        {
            message.push_str(&self.setup_failure_context());
        }
        error
    }

    fn setup_failure_context(&self) -> String {
        format!(
            "; artifact cleanup before setup failure: policy={}, removedFiles={}, reclaimedBytes={}",
            self.policy, self.removed_files, self.reclaimed_bytes
        )
    }
}

impl JobSnapshot {
    fn limit_output_tail(&mut self, max_bytes: usize) {
        if self.output_tail.len() > max_bytes {
            let mut start = self.output_tail.len() - max_bytes;
            while !self.output_tail.is_char_boundary(start) {
                start += 1;
            }
            self.output_tail.drain(..start);
            self.tail_truncated = true;
        }
    }

    fn from_source_best_effort(source: &JobSnapshotSource) -> Self {
        let (output_tail, output_bytes, output_lines, tail_truncated) = {
            let tail = source
                .tail
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                tail.text(),
                tail.total_bytes,
                tail.line_count(),
                tail.total_bytes > tail.buf.len(),
            )
        };
        let (artifact_truncated, artifact_error) = source.artifact.try_lock().map_or_else(
            |_| {
                (
                    true,
                    Some("artifact state unavailable while snapshotting".to_string()),
                )
            },
            |artifact| (artifact.truncated, artifact.write_error.clone()),
        );
        let mut snapshot =
            Self::from_source_fields(source, output_tail, artifact_truncated, artifact_error);
        snapshot.output_bytes = output_bytes;
        snapshot.output_lines = output_lines;
        snapshot.tail_truncated = tail_truncated;
        if source.delivery == JobDelivery::Background {
            snapshot.limit_output_tail(OUTPUT_TAIL_BYTES);
        }
        snapshot
    }

    fn from_source_fields(
        source: &JobSnapshotSource,
        output_tail: String,
        artifact_truncated: bool,
        artifact_error: Option<String>,
    ) -> Self {
        Self {
            schema: source.schema.to_string(),
            id: source.id.clone(),
            command: source.command.clone(),
            started_at_ms: source.started_at_ms,
            status: source.status.as_str().to_string(),
            exit_code: source.exit_code,
            pid: source.pid,
            artifact_path: source.artifact_path.display().to_string(),
            artifact_cleanup: source.artifact_cleanup.clone(),
            output_tail,
            output_bytes: 0,
            output_lines: 0,
            tail_truncated: false,
            artifact_truncated,
            artifact_error,
            output_complete: source.output_complete,
            result: source.result.clone(),
        }
    }
}

#[derive(Clone)]
struct JobSnapshotSource {
    schema: &'static str,
    result: Option<crate::tools::ToolOutput>,
    delivery: JobDelivery,
    id: String,
    command: String,
    started_at_ms: i64,
    status: JobStatus,
    exit_code: Option<i32>,
    pid: Option<u32>,
    artifact_path: PathBuf,
    artifact_cleanup: ArtifactCleanupOutcome,
    tail: Arc<Mutex<TailBuffer>>,
    artifact: Arc<Mutex<ArtifactSink>>,
    output_complete: bool,
}

impl JobSnapshotSource {
    fn from_entry(entry: &JobEntry) -> Self {
        Self {
            schema: entry.schema,
            result: entry.result.clone(),
            delivery: entry.delivery,
            id: entry.id.clone(),
            command: entry.command.clone(),
            started_at_ms: entry.started_at_ms,
            status: entry.status,
            exit_code: entry.exit_code,
            pid: entry.pid,
            artifact_path: entry.artifact_path.clone(),
            artifact_cleanup: entry.artifact_cleanup.clone(),
            tail: Arc::clone(&entry.tail),
            artifact: Arc::clone(&entry.artifact),
            output_complete: entry.output_complete,
        }
    }
}

#[derive(Clone)]
struct JobWaitHandle {
    owner_session_id: String,
    hub_registry: Option<crate::agent_hub::SharedHub>,
    scope_lifecycle: Option<Arc<JobScopeLifecycle>>,
    id: String,
    settled_snapshot: Arc<Mutex<Option<JobSnapshot>>>,
    settled_notify: Arc<Notify>,
    cancel_deadline: Arc<CancelDeadline>,
}

struct CancelDeadline {
    started: Mutex<bool>,
    expired: AtomicBool,
    settlement: Arc<(Mutex<bool>, Condvar)>,
    notify: Notify,
}

impl CancelDeadline {
    fn new() -> Self {
        Self {
            started: Mutex::new(false),
            expired: AtomicBool::new(false),
            settlement: Arc::new((Mutex::new(false), Condvar::new())),
            notify: Notify::new(),
        }
    }

    fn start(self: &Arc<Self>, timeout: Duration) -> Result<bool> {
        self.start_with(timeout, |deadline, timeout| {
            std::thread::Builder::new()
                .name("pi-job-cancel-deadline".to_string())
                .spawn(move || deadline.run(timeout))
                .map(|_| ())
        })
    }

    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn start_with<F>(self: &Arc<Self>, timeout: Duration, spawn: F) -> Result<bool>
    where
        F: FnOnce(Arc<Self>, Duration) -> std::io::Result<()>,
    {
        // Serialize the state transition through successful thread creation.
        // A duplicate caller must never observe `started=true` while the first
        // caller can still fail to create the only deadline monitor.
        let mut started = self
            .started
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *started {
            return Ok(false);
        }
        let deadline = Arc::clone(self);
        spawn(deadline, timeout).map_err(|err| {
            Error::tool(
                "jobs",
                format!("Failed to start cancellation deadline monitor: {err}"),
            )
        })?;
        *started = true;
        Ok(true)
    }

    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn run(&self, timeout: Duration) {
        let (lock, wake) = &*self.settlement;
        let settled = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (settled, _) = wake
            .wait_timeout_while(settled, timeout, |settled| !*settled)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let expired = !*settled;
        drop(settled);
        if expired {
            self.expired.store(true, Ordering::Release);
            self.notify.notify_waiters();
        }
    }

    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn finish(&self) {
        let (lock, wake) = &*self.settlement;
        let mut settled = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *settled = true;
        wake.notify_one();
    }
}

struct ArtifactSink {
    file: Option<std::fs::File>,
    bytes_written: usize,
    cap: usize,
    truncated: bool,
    write_error: Option<String>,
}

impl ArtifactSink {
    const fn new(file: std::fs::File, cap: usize) -> Self {
        Self {
            file: Some(file),
            bytes_written: 0,
            cap,
            truncated: false,
            write_error: None,
        }
    }

    fn write(&mut self, data: &[u8]) {
        if self.write_error.is_some() || self.file.is_none() {
            return;
        }
        let remaining = self.cap.saturating_sub(self.bytes_written);
        let to_write = data.len().min(remaining);
        if to_write < data.len() {
            self.truncated = true;
        }
        if to_write == 0 {
            return;
        }
        let Some(file) = self.file.as_mut() else {
            return;
        };
        if let Err(err) = file.write_all(&data[..to_write]) {
            self.write_error = Some(err.to_string());
            return;
        }
        self.bytes_written = self.bytes_written.saturating_add(to_write);
    }

    fn seal(&mut self) {
        // Explicitly unlock before closing so a concurrent sibling `fork()`
        // that momentarily duplicated this open file description before
        // `execve()` cannot keep the `flock(2)` live-budget reservation alive
        // after `close(fd)`. Do not put an unbounded filesystem flush on the
        // process-reap and terminal-publication critical path.
        if let Some(file) = self.file.take() {
            let _ = fs4::FileExt::unlock(&file);
        }
    }
}

impl Drop for ArtifactSink {
    fn drop(&mut self) {
        self.seal();
    }
}

/// Bounded tail: retains the LAST `cap` bytes of job output.
struct TailBuffer {
    buf: std::collections::VecDeque<u8>,
    cap: usize,
    sealed: bool,
    total_bytes: usize,
    newlines: usize,
    last_byte_was_newline: bool,
}

impl TailBuffer {
    fn new(cap: usize) -> Self {
        Self {
            buf: std::collections::VecDeque::with_capacity(cap.min(8192)),
            cap,
            sealed: false,
            total_bytes: 0,
            newlines: 0,
            last_byte_was_newline: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        if self.sealed {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        self.newlines = self
            .newlines
            .saturating_add(memchr::memchr_iter(b'\n', chunk).count());
        if let Some(last) = chunk.last() {
            self.last_byte_was_newline = *last == b'\n';
        }
        if chunk.len() >= self.cap {
            self.buf.clear();
            self.buf.extend(&chunk[chunk.len() - self.cap..]);
            return;
        }
        let overflow = (self.buf.len() + chunk.len()).saturating_sub(self.cap);
        if overflow > 0 {
            self.buf.drain(..overflow.min(self.buf.len()));
        }
        self.buf.extend(chunk);
    }

    fn text(&self) -> String {
        let (first, second) = self.buf.as_slices();
        let mut bytes = Vec::with_capacity(first.len() + second.len());
        bytes.extend_from_slice(first);
        bytes.extend_from_slice(second);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    const fn seal(&mut self) {
        self.sealed = true;
    }

    fn line_count(&self) -> usize {
        if self.total_bytes == 0 {
            0
        } else {
            self.newlines
                .saturating_add(usize::from(!self.last_byte_was_newline))
        }
    }
}

#[derive(Default)]
struct JobRegistry {
    jobs: HashMap<String, JobEntry>,
    shutting_down: bool,
    shutdown_workers: usize,
    closing_owners: HashMap<String, OwnerShutdownState>,
    owner_shutdown_generations: HashMap<String, u64>,
    owner_spawns_in_flight: HashMap<String, usize>,
    scoped_spawns_in_flight: HashMap<(String, String), usize>,
    starting_jobs: usize,
    next_job_sequence: u64,
    next_settled_sequence: u64,
    notices: VecDeque<CompletionNotice>,
}

#[derive(Default)]
struct OwnerShutdownState {
    active_attempts: usize,
}

pub(crate) type OwnedJobNotice<T> = (String, Option<crate::agent_hub::SharedHub>, T);

struct CompletionNotice {
    owner_session_id: String,
    hub_registry: Option<crate::agent_hub::SharedHub>,
    text: String,
}

fn registry() -> &'static Mutex<JobRegistry> {
    static REGISTRY: std::sync::LazyLock<Mutex<JobRegistry>> =
        std::sync::LazyLock::new(|| Mutex::new(JobRegistry::default()));
    &REGISTRY
}

fn lifecycle_lock() -> &'static Mutex<()> {
    static LIFECYCLE: Mutex<()> = Mutex::new(());
    &LIFECYCLE
}

#[cfg(test)]
#[derive(Clone, Default)]
#[allow(clippy::type_complexity)]
struct SpawnBackgroundTestHooks {
    owner_session_id: Option<String>,
    after_initial_owner_check: Option<Arc<dyn Fn() + Send + Sync>>,
    before_os_spawn: Option<Arc<dyn Fn() + Send + Sync>>,
    before_registry_publication: Option<Arc<dyn Fn(u32) + Send + Sync>>,
    before_native_registry_publication: Option<Arc<dyn Fn() + Send + Sync>>,
    after_registry_publication: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    fail_monitor_spawn: bool,
    panic_monitor_after_start: bool,
}

#[cfg(test)]
fn spawn_background_test_hooks() -> &'static Mutex<SpawnBackgroundTestHooks> {
    static HOOKS: std::sync::LazyLock<Mutex<SpawnBackgroundTestHooks>> =
        std::sync::LazyLock::new(|| Mutex::new(SpawnBackgroundTestHooks::default()));
    &HOOKS
}

#[cfg(test)]
fn invoke_after_initial_owner_check_hook(owner_session_id: &str) {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hook = if hooks.owner_session_id.as_deref() == Some(owner_session_id) {
        hooks.after_initial_owner_check.clone()
    } else {
        None
    };
    drop(hooks);
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
fn invoke_before_os_spawn_hook(owner_session_id: &str) {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hook = if hooks.owner_session_id.as_deref() == Some(owner_session_id) {
        hooks.before_os_spawn.clone()
    } else {
        None
    };
    drop(hooks);
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
fn invoke_before_registry_publication_hook(owner_session_id: &str, pid: u32) {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hook = if hooks.owner_session_id.as_deref() == Some(owner_session_id) {
        hooks.before_registry_publication.clone()
    } else {
        None
    };
    drop(hooks);
    if let Some(hook) = hook {
        hook(pid);
    }
}

#[cfg(test)]
fn invoke_before_native_registry_publication_hook(owner_session_id: &str) {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hook = if hooks.owner_session_id.as_deref() == Some(owner_session_id) {
        hooks.before_native_registry_publication.clone()
    } else {
        None
    };
    drop(hooks);
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
fn invoke_after_registry_publication_hook(owner_session_id: &str, id: &str) {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hook = if hooks.owner_session_id.as_deref() == Some(owner_session_id) {
        hooks.after_registry_publication.clone()
    } else {
        None
    };
    drop(hooks);
    if let Some(hook) = hook {
        hook(id);
    }
}

#[cfg(test)]
fn monitor_spawn_failure_requested(owner_session_id: &str) -> bool {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    hooks.owner_session_id.as_deref() == Some(owner_session_id) && hooks.fail_monitor_spawn
}

#[cfg(test)]
fn monitor_panic_requested(owner_session_id: &str) -> bool {
    let hooks = spawn_background_test_hooks()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    hooks.owner_session_id.as_deref() == Some(owner_session_id) && hooks.panic_monitor_after_start
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn running_count(reg: &JobRegistry) -> usize {
    reg.jobs
        .values()
        .filter(|job| job.status == JobStatus::Running)
        .count()
}

fn session_closing_error(owner_session_id: &str) -> Error {
    Error::tool(
        "jobs",
        format!(
            "PI_JOBS_SESSION_CLOSING: agent session {owner_session_id:?} is shutting down and cannot start background jobs"
        ),
    )
}

fn ensure_process_accepting_jobs(reg: &JobRegistry) -> Result<()> {
    if reg.shutting_down {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SHUTTING_DOWN: process shutdown has closed background job admission",
        ));
    }
    Ok(())
}

/// Check admission while holding the registry lock shared with shutdown.
fn ensure_background_publication(reg: &JobRegistry, owner_session_id: &str) -> Result<()> {
    ensure_process_accepting_jobs(reg)?;
    if reg.closing_owners.contains_key(owner_session_id) {
        return Err(session_closing_error(owner_session_id));
    }
    Ok(())
}

fn remove_quiescent_owner_generation(reg: &mut JobRegistry, owner_session_id: &str) {
    if !reg.closing_owners.contains_key(owner_session_id)
        && reg
            .owner_spawns_in_flight
            .get(owner_session_id)
            .is_none_or(|count| *count == 0)
    {
        reg.owner_shutdown_generations.remove(owner_session_id);
    }
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn ensure_session_accepting_jobs(owner_session_id: &str) -> Result<()> {
    {
        let reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
        ensure_process_accepting_jobs(&reg)?;
        let Some(state) = reg.closing_owners.get(owner_session_id) else {
            return Ok(());
        };
        if state.active_attempts > 0 {
            return Err(session_closing_error(owner_session_id));
        }
    }

    // A failed shutdown keeps a fail-closed owner fence. Reconcile it on the
    // next spawn only when no earlier spawn owns the lifecycle seam and every
    // owner job has settled. Older attempts that are still waiting to enter
    // the seam remain generation-tracked and therefore cannot publish. If
    // this call already owns the lifecycle lock, `try_lock` deliberately fails
    // and preserves the fence.
    let _lifecycle = match lifecycle_lock().try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => {
            return Err(session_closing_error(owner_session_id));
        }
        Err(std::sync::TryLockError::Poisoned(_)) => {
            return Err(Error::tool(
                "jobs",
                "jobs lifecycle lock poisoned".to_string(),
            ));
        }
    };
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    ensure_process_accepting_jobs(&reg)?;
    let Some(state) = reg.closing_owners.get(owner_session_id) else {
        // Another spawn may have reconciled the same stale fence while this
        // caller waited for the lifecycle lane. The owner is already open.
        return Ok(());
    };
    let can_reopen = state.active_attempts == 0
        && !reg
            .jobs
            .values()
            .any(|job| job.owner_session_id == owner_session_id && !job.status.settled());
    if can_reopen {
        reg.closing_owners.remove(owner_session_id);
        remove_quiescent_owner_generation(&mut reg, owner_session_id);
        Ok(())
    } else {
        Err(session_closing_error(owner_session_id))
    }
}

struct SessionSpawnAttempt {
    owner_session_id: String,
    generation: u64,
    hub_registry: Option<crate::agent_hub::SharedHub>,
    scope_lifecycle: Option<Arc<JobScopeLifecycle>>,
}

impl SessionSpawnAttempt {
    const fn generation(&self) -> u64 {
        self.generation
    }

    fn check(&self) -> Result<()> {
        if let Some(scope) = &self.scope_lifecycle {
            scope.ensure_open()?;
        }
        ensure_session_spawn_generation(&self.owner_session_id, self.generation)
    }

    fn check_publication(&self, reg: &JobRegistry) -> Result<()> {
        if let Some(scope) = &self.scope_lifecycle {
            scope.ensure_open()?;
        }
        ensure_background_publication(reg, &self.owner_session_id)?;
        let current = reg
            .owner_shutdown_generations
            .get(&self.owner_session_id)
            .copied()
            .unwrap_or_default();
        if current != self.generation {
            return Err(session_closing_error(&self.owner_session_id));
        }
        Ok(())
    }
}

impl Drop for SessionSpawnAttempt {
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn drop(&mut self) {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let remove_counter = reg
            .owner_spawns_in_flight
            .get_mut(&self.owner_session_id)
            .is_some_and(|count| {
                *count = count.saturating_sub(1);
                *count == 0
            });
        if remove_counter {
            reg.owner_spawns_in_flight.remove(&self.owner_session_id);
        }
        if let Some(scope) = &self.scope_lifecycle {
            let key = (scope.instance_id.clone(), self.owner_session_id.clone());
            if let Some(count) = reg.scoped_spawns_in_flight.get_mut(&key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    reg.scoped_spawns_in_flight.remove(&key);
                }
            }
        }
        remove_quiescent_owner_generation(&mut reg, &self.owner_session_id);
    }
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn capture_session_spawn_generation(owner_session_id: &str) -> Result<SessionSpawnAttempt> {
    let hub_registry = crate::agent_hub::invocation_registry();
    let scope_lifecycle = if let Some(hub) = &hub_registry {
        let hub = hub.lock().map_err(|_| {
            Error::tool("jobs", "PI_HUB_SESSION_UNAVAILABLE: parent hub is poisoned")
        })?;
        if !hub.admits_native_owner(owner_session_id) {
            return Err(Error::tool(
                "jobs",
                "PI_HUB_SESSION_CHANGED: job owner differs from the captured parent session",
            ));
        }
        hub.job_scope()
    } else {
        None
    };
    if let Some(scope) = &scope_lifecycle {
        scope.ensure_open()?;
    }
    ensure_session_accepting_jobs(owner_session_id)?;
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    ensure_background_publication(&reg, owner_session_id)?;
    let generation = reg
        .owner_shutdown_generations
        .get(owner_session_id)
        .copied()
        .unwrap_or_default();
    let count = reg
        .owner_spawns_in_flight
        .get(owner_session_id)
        .copied()
        .unwrap_or_default()
        .checked_add(1)
        .ok_or_else(|| {
            Error::tool(
                "jobs",
                format!(
                    "PI_JOBS_SESSION_SPAWN_OVERFLOW: too many concurrent background spawns for session {owner_session_id:?}"
                ),
            )
        })?;
    if let Some(scope) = &scope_lifecycle {
        scope.ensure_open()?;
        let key = (scope.instance_id.clone(), owner_session_id.to_string());
        let scoped_count = reg
            .scoped_spawns_in_flight
            .get(&key)
            .copied()
            .unwrap_or_default()
            .checked_add(1)
            .ok_or_else(|| {
                Error::tool(
                    "jobs",
                    "PI_JOBS_SESSION_SPAWN_OVERFLOW: live registry spawn count exhausted",
                )
            })?;
        reg.scoped_spawns_in_flight.insert(key, scoped_count);
    }
    reg.owner_spawns_in_flight
        .insert(owner_session_id.to_string(), count);
    Ok(SessionSpawnAttempt {
        owner_session_id: owner_session_id.to_string(),
        generation,
        hub_registry,
        scope_lifecycle,
    })
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn ensure_session_spawn_generation(owner_session_id: &str, expected: u64) -> Result<()> {
    ensure_session_accepting_jobs(owner_session_id)?;
    let reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    ensure_process_accepting_jobs(&reg)?;
    let current = reg
        .owner_shutdown_generations
        .get(owner_session_id)
        .copied()
        .unwrap_or_default();
    if reg.closing_owners.contains_key(owner_session_id) || current != expected {
        return Err(session_closing_error(owner_session_id));
    }
    Ok(())
}

struct StartingJobSlot {
    active: bool,
}

impl StartingJobSlot {
    fn commit(mut self, reg: &mut JobRegistry) {
        reg.starting_jobs = reg.starting_jobs.saturating_sub(1);
        self.active = false;
    }
}

impl Drop for StartingJobSlot {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.starting_jobs = reg.starting_jobs.saturating_sub(1);
    }
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn reserve_job_slot() -> Result<(String, u64, StartingJobSlot)> {
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    ensure_process_accepting_jobs(&reg)?;
    if running_count(&reg).saturating_add(reg.starting_jobs) >= MAX_CONCURRENT_JOBS {
        return Err(Error::tool(
            "bash",
            format!(
                "PI_JOBS_AT_CAPACITY: {MAX_CONCURRENT_JOBS} background jobs already running; \
                 cancel one with the jobs tool or wait for a completion before starting more."
            ),
        ));
    }
    reg.starting_jobs = reg.starting_jobs.saturating_add(1);
    let sequence = reg.next_job_sequence;
    reg.next_job_sequence = reg.next_job_sequence.saturating_add(1);
    let id = format!("job-{}", uuid::Uuid::new_v4().simple());
    Ok((id, sequence, StartingJobSlot { active: true }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArtifactRetentionPolicy {
    Preserve,
    Rotate,
}

impl ArtifactRetentionPolicy {
    fn from_value(value: Option<&OsStr>) -> Result<Self> {
        // Rotate by default: preserve eventually refuses every background job
        // once the budget fills, and nothing but a manual cleanup recovers it.
        // Rotation removes only the oldest unlocked logs, and only as many as
        // the next job needs (bd-y84fr).
        let Some(value) = value else {
            return Ok(Self::Rotate);
        };
        let value = value.to_str().ok_or_else(|| {
            Error::tool(
                "bash",
                "PI_JOBS_ARTIFACT_RETENTION must be valid UTF-8: preserve or rotate".to_string(),
            )
        })?;
        match value.trim().to_ascii_lowercase().as_str() {
            "preserve" => Ok(Self::Preserve),
            "" | "rotate" => Ok(Self::Rotate),
            _ => Err(Error::tool(
                "bash",
                format!(
                    "PI_JOBS_ARTIFACT_RETENTION has unsupported value {value:?}; expected preserve or rotate"
                ),
            )),
        }
    }

    fn from_environment() -> Result<Self> {
        Self::from_value(std::env::var_os("PI_JOBS_ARTIFACT_RETENTION").as_deref())
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Preserve => "preserve",
            Self::Rotate => "rotate",
        }
    }
}

#[derive(Debug)]
struct ArtifactCleanupCandidate {
    path: PathBuf,
    modified: std::time::SystemTime,
    identity: FileIdentity,
}

fn is_managed_job_artifact_name(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    let Some(id) = name
        .strip_prefix("job-")
        .and_then(|name| name.strip_suffix(".log"))
    else {
        return false;
    };
    id.len() == 32
        && id
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn artifact_cleanup_candidates(
    jobs_dir: &Path,
    checkpoint: &dyn Fn() -> Result<()>,
) -> Result<Vec<ArtifactCleanupCandidate>> {
    checkpoint()?;
    let mut candidates = Vec::new();
    for entry in std::fs::read_dir(jobs_dir)? {
        checkpoint()?;
        let entry = entry?;
        if !is_managed_job_artifact_name(&entry.file_name()) {
            continue;
        }
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)?;
        if !metadata.file_type().is_file() {
            continue;
        }
        let scanned_identity = FileIdentity::of_path_nofollow(&path)?;
        let artifact = match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(artifact) => artifact,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        };
        match fs4::FileExt::try_lock(&artifact) {
            Ok(()) => {}
            Err(fs4::TryLockError::WouldBlock) => continue,
            Err(fs4::TryLockError::Error(err)) => return Err(err.into()),
        }
        let opened = artifact.metadata()?;
        let opened_identity = FileIdentity::of_open_file(&artifact)?;
        let current = match std::fs::symlink_metadata(&path) {
            Ok(current) => current,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs4::FileExt::unlock(&artifact)?;
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        let current_identity = match FileIdentity::of_path_nofollow(&path) {
            Ok(identity) => identity,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs4::FileExt::unlock(&artifact)?;
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        if !current.file_type().is_file()
            || opened_identity != current_identity
            || scanned_identity != current_identity
        {
            fs4::FileExt::unlock(&artifact)?;
            continue;
        }
        fs4::FileExt::unlock(&artifact)?;
        let modified = opened.modified()?;
        candidates.push(ArtifactCleanupCandidate {
            path,
            modified,
            identity: opened_identity,
        });
    }
    checkpoint()?;
    candidates.sort_by(|left, right| {
        left.modified
            .cmp(&right.modified)
            .then_with(|| left.path.cmp(&right.path))
    });
    Ok(candidates)
}

fn remove_unlocked_artifact(
    candidate: &ArtifactCleanupCandidate,
    checkpoint: &dyn Fn() -> Result<()>,
) -> Result<Option<u64>> {
    checkpoint()?;
    match std::fs::symlink_metadata(&candidate.path) {
        Ok(metadata) if metadata.file_type().is_file() => {}
        Ok(_) => return Ok(None),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    }
    let before_identity = match FileIdentity::of_path_nofollow(&candidate.path) {
        Ok(identity) => identity,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if candidate.identity != before_identity {
        return Ok(None);
    }
    let artifact = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&candidate.path)
    {
        Ok(artifact) => artifact,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    match fs4::FileExt::try_lock(&artifact) {
        Ok(()) => {}
        Err(fs4::TryLockError::WouldBlock) => return Ok(None),
        Err(fs4::TryLockError::Error(err)) => return Err(err.into()),
    }
    let opened = artifact.metadata()?;
    let opened_identity = FileIdentity::of_open_file(&artifact)?;
    let current = match std::fs::symlink_metadata(&candidate.path) {
        Ok(current) => current,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs4::FileExt::unlock(&artifact)?;
            return Ok(None);
        }
        Err(err) => return Err(err.into()),
    };
    // Admission may block. Recheck the pathname identity after cancellation
    // is checked and before unlink, while still holding the original file.
    checkpoint()?;
    let current_identity = match FileIdentity::of_path_nofollow(&candidate.path) {
        Ok(identity) => identity,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs4::FileExt::unlock(&artifact)?;
            return Ok(None);
        }
        Err(err) => return Err(err.into()),
    };
    if !current.file_type().is_file()
        || before_identity != current_identity
        || opened_identity != current_identity
    {
        fs4::FileExt::unlock(&artifact)?;
        return Ok(None);
    }
    let removed_bytes = opened.len();
    std::fs::remove_file(&candidate.path)?;
    drop(artifact);
    Ok(Some(removed_bytes))
}

/// Managed writers hold their artifact lock until all output has been written.
/// A directory scan can observe an earlier length just before that lock is
/// released, so settled logs must be measured again under the acquired lock.
fn artifact_file_reserved_bytes(
    path: &Path,
    scanned_metadata: &std::fs::Metadata,
) -> std::io::Result<u64> {
    if path.extension().is_none_or(|extension| extension != "log") {
        return Ok(scanned_metadata.len());
    }
    let scanned_identity = FileIdentity::of_path_nofollow(path)?;
    let artifact = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)?;
    let opened_identity = FileIdentity::of_open_file(&artifact)?;
    let current = std::fs::symlink_metadata(path)?;
    let current_identity = FileIdentity::of_path_nofollow(path)?;
    if !current.file_type().is_file()
        || scanned_identity != current_identity
        || opened_identity != current_identity
    {
        return Err(std::io::Error::other(format!(
            "artifact identity changed while inspecting {}",
            path.display()
        )));
    }
    match fs4::FileExt::try_lock(&artifact) {
        Ok(()) => {
            let bytes = artifact.metadata().map(|metadata| metadata.len());
            // Release the acquired lock even when querying the final size
            // failed; propagate either error without admitting a new job.
            fs4::FileExt::unlock(&artifact)?;
            bytes
        }
        Err(fs4::TryLockError::WouldBlock) => Ok(artifact
            .metadata()?
            .len()
            .max(u64::try_from(MAX_ARTIFACT_BYTES).unwrap_or(u64::MAX))),
        Err(fs4::TryLockError::Error(err)) => Err(err),
    }
}

fn artifact_directory_usage(
    jobs_dir: &Path,
    checkpoint: &dyn Fn() -> Result<()>,
) -> Result<(u64, usize)> {
    checkpoint()?;
    let mut bytes = 0u64;
    let mut entries = 0usize;
    for entry in std::fs::read_dir(jobs_dir)? {
        checkpoint()?;
        let entry = entry?;
        if entry.file_name() == ".artifact-budget.lock" {
            continue;
        }
        entries = entries.saturating_add(1);
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.file_type().is_file() {
            bytes = bytes.saturating_add(artifact_file_reserved_bytes(&path, &metadata)?);
        }
    }
    Ok((bytes, entries))
}

fn artifact_capacity_available(
    stored_bytes: u64,
    stored_entries: usize,
    max_bytes: u64,
    max_entries: usize,
) -> bool {
    let reserved_bytes = u64::try_from(MAX_ARTIFACT_BYTES).unwrap_or(u64::MAX);
    stored_entries < max_entries && stored_bytes.saturating_add(reserved_bytes) <= max_bytes
}

fn enforce_artifact_retention(
    jobs_dir: &Path,
    policy: ArtifactRetentionPolicy,
    max_bytes: u64,
    max_entries: usize,
    min_retained: usize,
    checkpoint: &dyn Fn() -> Result<()>,
) -> Result<ArtifactCleanupOutcome> {
    let mut outcome = ArtifactCleanupOutcome {
        policy: policy.as_str().to_string(),
        removed_files: 0,
        reclaimed_bytes: 0,
    };
    let (mut stored_bytes, mut stored_entries) = artifact_directory_usage(jobs_dir, checkpoint)
        .map_err(|err| outcome.retention_error(err, "Failed to inspect jobs artifact dir"))?;
    if artifact_capacity_available(stored_bytes, stored_entries, max_bytes, max_entries) {
        checkpoint()?;
        return Ok(outcome);
    }

    if policy == ArtifactRetentionPolicy::Rotate {
        let candidates = artifact_cleanup_candidates(jobs_dir, checkpoint).map_err(|err| {
            outcome.retention_error(err, "Failed to inspect jobs artifact retention candidates")
        })?;
        let removable = candidates.len().saturating_sub(min_retained);
        for candidate in candidates.into_iter().take(removable) {
            if artifact_capacity_available(stored_bytes, stored_entries, max_bytes, max_entries) {
                break;
            }
            let removed_bytes =
                remove_unlocked_artifact(&candidate, checkpoint).map_err(|err| {
                    outcome.retention_error(
                        err,
                        &format!(
                            "Failed to rotate jobs artifact {}",
                            candidate.path.display()
                        ),
                    )
                })?;
            if let Some(removed_bytes) = removed_bytes {
                stored_bytes = stored_bytes.saturating_sub(removed_bytes);
                stored_entries = stored_entries.saturating_sub(1);
                outcome.removed_files = outcome.removed_files.saturating_add(1);
                outcome.reclaimed_bytes = outcome.reclaimed_bytes.saturating_add(removed_bytes);
            }
        }
    }

    (stored_bytes, stored_entries) = artifact_directory_usage(jobs_dir, checkpoint)
        .map_err(|err| outcome.retention_error(err, "Failed to verify jobs artifact dir"))?;
    checkpoint().map_err(|err| outcome.retention_error(err, "Failed to reserve job artifact"))?;
    if !artifact_capacity_available(stored_bytes, stored_entries, max_bytes, max_entries) {
        return Err(Error::tool(
            "bash",
            format!(
                "PI_JOBS_ARTIFACT_CAPACITY: refusing a new background job because {} accounts for {stored_entries} entries and {stored_bytes} bytes (limits: {max_entries} entries, {max_bytes} bytes including live-job reservations; retention policy: {}; cleanup removed {} files and reclaimed {} bytes)",
                jobs_dir.display(),
                policy.as_str(),
                outcome.removed_files,
                outcome.reclaimed_bytes
            ),
        ));
    }
    Ok(outcome)
}

#[cfg(test)]
fn ensure_artifact_budget(jobs_dir: &Path, max_bytes: u64, max_entries: usize) -> Result<()> {
    enforce_artifact_retention(
        jobs_dir,
        ArtifactRetentionPolicy::Preserve,
        max_bytes,
        max_entries,
        MIN_RETAINED_ARTIFACT_FILES,
        &|| Ok(()),
    )
    .map(|_| ())
}

#[derive(Debug)]
struct ArtifactBudgetLock(std::fs::File);

impl Drop for ArtifactBudgetLock {
    fn drop(&mut self) {
        // Explicitly unlock before closing so a concurrent sibling `fork()`
        // that momentarily duplicated this open file description before
        // `execve()` cannot hold `.artifact-budget.lock` past `drop()`.
        let _ = fs4::FileExt::unlock(&self.0);
    }
}

fn wait_for_artifact_budget_lock(
    lock: std::fs::File,
    checkpoint: impl Fn() -> Result<()>,
    timeout: Duration,
) -> Result<ArtifactBudgetLock> {
    let started = Instant::now();
    loop {
        checkpoint()?;
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_ARTIFACT_LOCK_TIMEOUT: another process is holding the jobs artifact budget lock; retry after it finishes",
            ));
        }
        match fs4::FileExt::try_lock(&lock) {
            Ok(()) => {
                // Wrap immediately so an error from `checkpoint()?` explicitly
                // unlocks the open file description before closing.
                let lock = ArtifactBudgetLock(lock);
                checkpoint()?;
                return Ok(lock);
            }
            Err(fs4::TryLockError::WouldBlock) => {
                std::thread::sleep(remaining.min(OUTPUT_PUMP_POLL_INTERVAL));
            }
            Err(fs4::TryLockError::Error(err)) if err.kind() == std::io::ErrorKind::Interrupted => {
            }
            Err(fs4::TryLockError::Error(err)) => {
                return Err(Error::tool(
                    "bash",
                    format!("Failed to acquire jobs artifact budget lock: {err}"),
                ));
            }
        }
    }
}

#[cfg(unix)]
fn acquire_artifact_budget_lock(
    jobs_dir: &Path,
    checkpoint: impl Fn() -> Result<()>,
) -> Result<ArtifactBudgetLock> {
    checkpoint()?;
    let lock_path = jobs_dir.join(".artifact-budget.lock");
    let lock = rustix::fs::open(
        &lock_path,
        rustix::fs::OFlags::RDWR
            | rustix::fs::OFlags::CREATE
            | rustix::fs::OFlags::CLOEXEC
            | rustix::fs::OFlags::NOFOLLOW,
        rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
    )
    .map(std::fs::File::from)
    .map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to open jobs artifact budget lock: {err}"),
        )
    })?;
    let metadata = lock.metadata().map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to inspect jobs artifact budget lock: {err}"),
        )
    })?;
    if !metadata.file_type().is_file() {
        return Err(Error::tool(
            "bash",
            "Failed to open jobs artifact budget lock: path is not a regular file".to_string(),
        ));
    }
    let lock = wait_for_artifact_budget_lock(lock, checkpoint, ARTIFACT_LOCK_WAIT_TIMEOUT)?;
    let locked_identity = FileIdentity::of_open_file(&lock.0).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-inspect jobs artifact budget lock: {err}"),
        )
    })?;
    let current = std::fs::symlink_metadata(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-verify jobs artifact budget lock: {err}"),
        )
    })?;
    let current_identity = FileIdentity::of_path_nofollow(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-verify jobs artifact budget lock: {err}"),
        )
    })?;
    if !current.file_type().is_file() || locked_identity != current_identity {
        return Err(Error::tool(
            "bash",
            "Failed to acquire jobs artifact budget lock: path identity changed while locking"
                .to_string(),
        ));
    }
    Ok(lock)
}

#[cfg(not(unix))]
fn acquire_artifact_budget_lock(
    jobs_dir: &Path,
    checkpoint: impl Fn() -> Result<()>,
) -> Result<ArtifactBudgetLock> {
    checkpoint()?;
    let lock_path = jobs_dir.join(".artifact-budget.lock");
    let before = std::fs::symlink_metadata(&lock_path).ok();
    if before
        .as_ref()
        .is_some_and(|metadata| !metadata.file_type().is_file())
    {
        return Err(Error::tool(
            "bash",
            "Failed to open jobs artifact budget lock: path is not a regular file".to_string(),
        ));
    }
    // `None` when the lock file did not exist yet: this open is then expected
    // to create it, and there is no prior identity to hold it to.
    let before_identity = match FileIdentity::of_path_nofollow(&lock_path) {
        Ok(identity) => Some(identity),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(Error::tool(
                "bash",
                format!("Failed to identify jobs artifact budget lock: {err}"),
            ));
        }
    };
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|err| {
            Error::tool(
                "bash",
                format!("Failed to open jobs artifact budget lock: {err}"),
            )
        })?;
    let opened_identity = FileIdentity::of_open_file(&lock).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to inspect jobs artifact budget lock: {err}"),
        )
    })?;
    let current = std::fs::symlink_metadata(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to verify jobs artifact budget lock: {err}"),
        )
    })?;
    let current_identity = FileIdentity::of_path_nofollow(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to verify jobs artifact budget lock: {err}"),
        )
    })?;
    if !current.file_type().is_file()
        || opened_identity != current_identity
        || before_identity.is_some_and(|before| before != current_identity)
    {
        return Err(Error::tool(
            "bash",
            "Failed to open jobs artifact budget lock: path identity changed".to_string(),
        ));
    }
    let lock = wait_for_artifact_budget_lock(lock, checkpoint, ARTIFACT_LOCK_WAIT_TIMEOUT)?;
    let locked_identity = FileIdentity::of_open_file(&lock.0).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-inspect jobs artifact budget lock: {err}"),
        )
    })?;
    let current = std::fs::symlink_metadata(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-verify jobs artifact budget lock: {err}"),
        )
    })?;
    let current_identity = FileIdentity::of_path_nofollow(&lock_path).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to re-verify jobs artifact budget lock: {err}"),
        )
    })?;
    if !current.file_type().is_file() || locked_identity != current_identity {
        return Err(Error::tool(
            "bash",
            "Failed to acquire jobs artifact budget lock: path identity changed while locking"
                .to_string(),
        ));
    }
    Ok(lock)
}

fn create_job_artifact(jobs_dir: &Path, id: &str) -> std::io::Result<(PathBuf, std::fs::File)> {
    let artifact_path = jobs_dir.join(format!("{id}.log"));
    let artifact = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&artifact_path)?;
    fs4::FileExt::lock(&artifact)?;
    Ok((artifact_path, artifact))
}

struct BackgroundChild {
    child: Option<std::process::Child>,
    termination_tree: Option<crate::tools::ProcessTreeCleanup>,
}

impl BackgroundChild {
    const fn new(child: std::process::Child) -> Self {
        Self {
            child: Some(child),
            termination_tree: None,
        }
    }

    fn id(&self) -> Option<u32> {
        self.child.as_ref().map(std::process::Child::id)
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child
            .as_mut()
            .map_or(Ok(None), std::process::Child::try_wait)
    }

    fn terminate(&mut self) {
        let pid = self.id();
        if self.termination_tree.is_none() {
            // Retain identities before TERM can orphan an escaped child. The
            // guard remains armed even if the root exits during the grace.
            self.termination_tree = Some(crate::tools::ProcessTreeCleanup::capture(pid));
        }
        crate::tools::terminate_process_group_tree(pid);
    }

    fn kill_and_wait(&mut self) -> Option<i32> {
        let child = self.child.as_mut()?;
        let pid = child.id();
        match child.try_wait() {
            Ok(Some(status)) => {
                // An exited root may already have released its numeric PID.
                // Retire only its owned process group/Job, never a fresh tree
                // discovered through that potentially recycled identity.
                crate::tools::terminate_reaped_child_discipline(pid);
                self.disarm();
                return status.code();
            }
            Ok(None) => {
                // Snapshot the live tree before signalling its root. Killing
                // the group first can reparent a setsid descendant before the
                // tree walk finds it; on Windows it also discards the Job.
                crate::tools::kill_process_group_tree(Some(pid));
                let _ = child.kill();
            }
            Err(_) => {
                // An ambiguous wait error does not prove this PID is live.
                // The retained Windows Job still identifies owned children.
                #[cfg(windows)]
                crate::tools::terminate_reaped_child_discipline(pid);
            }
        }
        // Keep the handle armed if waiting fails so a later cleanup attempt
        // can still reap it rather than silently abandoning ownership.
        let status = child.wait().ok()?;
        crate::tools::terminate_reaped_child_discipline(pid);
        self.disarm();
        status.code()
    }

    fn disarm(&mut self) {
        // Retiring the captured tree precedes pipe draining and publication:
        // a reaped root does not imply its TERM-ignoring children have exited.
        drop(self.termination_tree.take());
        let _ = self.child.take();
    }
}

impl Drop for BackgroundChild {
    fn drop(&mut self) {
        let _ = self.kill_and_wait();
    }
}

/// Spawn a command as a background job. The mediation gate in the bash tool
/// has already classified the command by the time we get here.
///
/// # Errors
/// Named `PI_JOBS_AT_CAPACITY` when 8 jobs are already running,
/// `PI_JOBS_SESSION_CLOSING` when owner teardown has started,
/// `PI_JOBS_SHUTTING_DOWN` after final process shutdown begins, or tool errors
/// for spawn/artifact failures.
pub fn spawn_background(
    owner_session_id: &str,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    command: &str,
    timeout_secs: Option<u64>,
    artifact_root: Option<&Path>,
) -> Result<JobSnapshot> {
    spawn_managed(
        ShellJobAdmission::new(owner_session_id)?,
        cwd,
        shell_path,
        command_prefix,
        command,
        timeout_secs,
        artifact_root,
        JobDelivery::Background,
        None,
    )
    .map(|(snapshot, _)| snapshot)
}

/// Start an explicit background job without blocking an async executor during
/// filesystem setup or another launch's lifecycle fence. The job remains
/// owned by this future until its descriptor is handed back to the caller.
///
/// # Errors
/// The same admission errors as [`spawn_background`], plus
/// `PI_JOBS_CANCELLED` if the launching future's owner is cancelled.
#[allow(clippy::too_many_arguments)]
pub async fn spawn_background_async(
    owner_session_id: &str,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    command: &str,
    timeout_secs: Option<u64>,
    artifact_root: Option<&Path>,
) -> Result<JobSnapshot> {
    let (job, attempt) = spawn_managed_async(
        owner_session_id,
        cwd,
        shell_path,
        command_prefix,
        command,
        timeout_secs,
        artifact_root,
        None,
    )
    .await?;
    job.publish_background(attempt.generation())
}

/// Own a command while the bash tool waits in the foreground. A dropped tool
/// future requests cancellation; only explicit promotion lets the job outlive
/// that future. The process monitor remains the sole owner through reap.
pub(crate) struct ForegroundJob {
    handle: JobWaitHandle,
    armed: bool,
}

pub(crate) enum ForegroundPromotion {
    Completed(JobSnapshot),
    Background(JobSnapshot),
}

impl ForegroundJob {
    pub(crate) fn snapshot(&self) -> Result<JobSnapshot> {
        snapshot_now_best_effort(&self.handle)
    }

    pub(crate) async fn wait(&self, timeout: Duration) -> Result<JobSnapshot> {
        wait_async_with_handle(&self.handle, timeout, MAX_ASYNC_WAIT_SLICE).await
    }

    pub(crate) async fn cancel(&self) -> Result<JobSnapshot> {
        if let Some(snapshot) = settled_snapshot(&self.handle) {
            return Ok(snapshot);
        }
        let cancelled = {
            // An admitted foreground owner retains cleanup authority even if
            // its caller switched sessions or dropped the invocation context.
            let _hub = self
                .handle
                .hub_registry
                .as_ref()
                .map(|hub| crate::agent_hub::enter_registry(Arc::clone(hub)));
            request_cancel(&self.handle.owner_session_id, &self.handle.id)
        };
        if let Err(error) = cancelled {
            if let Some(snapshot) = settled_snapshot(&self.handle) {
                return Ok(snapshot);
            }
            if !matches!(&error, Error::Tool { message, .. }
                if message.starts_with("PI_JOBS_NOT_RUNNING:"))
            {
                return Err(error);
            }
            // The child may have exited while its output is still draining.
            // Await that real terminal result instead of relabelling it as
            // cancellation or returning an unconfirmed cleanup result.
        }
        let snapshot = wait_for_settlement_wall(&self.handle, Duration::from_secs(10)).await?;
        if snapshot.status == JobStatus::Running.as_str() {
            return Err(Error::tool(
                "bash",
                "PI_JOBS_CANCEL_TIMEOUT: foreground command did not settle after cancellation",
            ));
        }
        Ok(snapshot)
    }

    /// Decide under the same registry lock used for terminal publication.
    /// Completion that won the race stays inline and cannot emit a duplicate
    /// follow-up; promotion that won receives the monitor's one later notice.
    #[allow(clippy::significant_drop_tightening)]
    pub(crate) fn promote(mut self) -> Result<ForegroundPromotion> {
        let mut reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned"))?;
        // A completed command can still be delivered inline during shutdown.
        // Only the transition to a new background owner requires admission.
        let publication = self
            .handle
            .scope_lifecycle
            .as_ref()
            .map_or(Ok(()), |scope| scope.ensure_open())
            .and_then(|()| ensure_background_publication(&reg, &self.handle.owner_session_id));
        let job = reg
            .jobs
            .get_mut(&self.handle.id)
            .filter(|job| {
                job.owner_session_id == self.handle.owner_session_id
                    && job.delivery == JobDelivery::Foreground
            })
            .ok_or_else(|| unknown_job_error(&self.handle.id))?;
        if job.status.settled() {
            let snapshot = settled_snapshot(&self.handle)
                .ok_or_else(|| Error::tool("jobs", "foreground settlement snapshot missing"))?;
            reg.jobs.remove(&self.handle.id);
            self.armed = false;
            return Ok(ForegroundPromotion::Completed(snapshot));
        }
        publication?;
        job.delivery = JobDelivery::Background;
        // Tail mutation is memory-only. The pumps release artifact I/O
        // before acquiring this mutex and never acquire the registry with
        // the tail held, so promotion cannot inherit a filesystem stall.
        {
            let mut tail = job
                .tail
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tail.cap = OUTPUT_TAIL_BYTES;
            let overflow = tail.buf.len().saturating_sub(OUTPUT_TAIL_BYTES);
            tail.buf.drain(..overflow);
            tail.buf.shrink_to(OUTPUT_TAIL_BYTES);
        }
        let source = JobSnapshotSource::from_entry(job);
        self.armed = false;
        drop(reg);
        let mut snapshot = JobSnapshot::from_source_best_effort(&source);
        snapshot.limit_output_tail(OUTPUT_TAIL_BYTES);
        Ok(ForegroundPromotion::Background(snapshot))
    }

    /// Explicit background admission retains even a command that completed
    /// before its launching future resumed. Publication and terminal delivery
    /// share the registry lock, so exactly one completion notice is emitted.
    #[allow(clippy::significant_drop_tightening)]
    fn publish_background(mut self, generation: u64) -> Result<JobSnapshot> {
        let mut reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned"))?;
        ensure_background_publication(&reg, &self.handle.owner_session_id)?;
        if let Some(scope) = &self.handle.scope_lifecycle {
            scope.ensure_open()?;
        }
        if reg
            .owner_shutdown_generations
            .get(&self.handle.owner_session_id)
            .copied()
            .unwrap_or_default()
            != generation
        {
            return Err(session_closing_error(&self.handle.owner_session_id));
        }
        let job = reg
            .jobs
            .get_mut(&self.handle.id)
            .filter(|job| {
                job.owner_session_id == self.handle.owner_session_id
                    && job.delivery == JobDelivery::Foreground
            })
            .ok_or_else(|| unknown_job_error(&self.handle.id))?;
        let completed = job.status.settled();
        let completed_snapshot = if completed {
            Some(
                settled_snapshot(&self.handle)
                    .ok_or_else(|| Error::tool("jobs", "background settlement snapshot missing"))?,
            )
        } else {
            None
        };
        job.delivery = JobDelivery::Background;
        {
            let mut tail = job
                .tail
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tail.cap = OUTPUT_TAIL_BYTES;
            let overflow = tail.buf.len().saturating_sub(OUTPUT_TAIL_BYTES);
            tail.buf.drain(..overflow);
            tail.buf.shrink_to(OUTPUT_TAIL_BYTES);
        }
        let mut snapshot = completed_snapshot.unwrap_or_else(|| {
            JobSnapshot::from_source_best_effort(&JobSnapshotSource::from_entry(job))
        });
        snapshot.limit_output_tail(OUTPUT_TAIL_BYTES);
        if completed {
            *job.settled_snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot.clone());
            enqueue_owned_completion_notice(
                &mut reg,
                &self.handle.owner_session_id,
                &job_completion_notice(&snapshot),
                self.handle.hub_registry.clone(),
            );
        }
        self.armed = false;
        prune_settled_jobs(&mut reg);
        Ok(snapshot)
    }
}

impl Drop for ForegroundJob {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(job) = reg.jobs.get_mut(&self.handle.id).filter(|job| {
            job.owner_session_id == self.handle.owner_session_id
                && job.delivery == JobDelivery::Foreground
        }) else {
            return;
        };
        if job.status.settled() {
            reg.jobs.remove(&self.handle.id);
            drop(reg);
        } else {
            job.delivery = JobDelivery::Abandoned;
            job.cancel_requested = true;
        }
    }
}

// The optional state transaction travels with the same execution description
// used by explicit jobs, without changing their public spawn contract.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn spawn_foreground(
    owner_session_id: &str,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    command: &str,
    timeout_secs: Option<u64>,
    artifact_root: Option<&Path>,
    shell_state: Option<&crate::tools::bash_session::ShellTransaction>,
) -> Result<ForegroundJob> {
    spawn_managed_async(
        owner_session_id,
        cwd,
        shell_path,
        command_prefix,
        command,
        // Automatic backgrounding never silently extends the foreground
        // command's deadline to the explicit-background default.
        Some(timeout_secs.unwrap_or(crate::tools::DEFAULT_BASH_TIMEOUT_SECS)),
        artifact_root,
        shell_state,
    )
    .await
    .map(|(job, _)| job)
}

/// Reserve both the owner generation and capacity before dispatch. Waiting
/// workers count toward the ordinary eight-job limit, rather than creating an
/// unbounded thread queue behind a blocked filesystem operation.
struct ShellJobAdmission {
    owner: crate::agent_cx::AgentCx,
    attempt: Arc<SessionSpawnAttempt>,
    reservation: (String, u64, StartingJobSlot),
    cancelled: Arc<AtomicBool>,
}

impl ShellJobAdmission {
    fn new(owner_session_id: &str) -> Result<Self> {
        if owner_session_id.trim().is_empty() {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_SESSION_UNAVAILABLE: current agent session identity is unavailable",
            ));
        }
        let owner = crate::agent_cx::AgentCx::for_current_or_request();
        check_shell_job_owner(&owner)?;
        let attempt = Arc::new(capture_session_spawn_generation(owner_session_id)?);
        let reservation = reserve_job_slot()?;
        Ok(Self {
            owner,
            attempt,
            reservation,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }
}

struct CancelShellAdmission(Arc<AtomicBool>);

impl Drop for CancelShellAdmission {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
async fn spawn_managed_async(
    owner_session_id: &str,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    command: &str,
    timeout_secs: Option<u64>,
    artifact_root: Option<&Path>,
    shell_state: Option<&crate::tools::bash_session::ShellTransaction>,
) -> Result<(ForegroundJob, Arc<SessionSpawnAttempt>)> {
    let admission = ShellJobAdmission::new(owner_session_id)?;
    let owner = admission.owner.clone();
    let attempt = Arc::clone(&admission.attempt);
    let _cancel_on_drop = CancelShellAdmission(Arc::clone(&admission.cancelled));
    let cwd = cwd.to_path_buf();
    let shell_path = shell_path.map(str::to_owned);
    let command_prefix = command_prefix.map(str::to_owned);
    let command = command.to_owned();
    let artifact_root = artifact_root.map(Path::to_path_buf);
    let shell_state = shell_state.cloned();
    let (sender, mut receiver) = asupersync::channel::oneshot::channel();
    // spawn_blocking may execute inline in an owner without a blocking pool.
    // Admission requires a real worker: neither a filesystem lock nor the
    // lifecycle lane may pin a current-thread runtime's abort/session loop.
    std::thread::Builder::new()
        .name(format!("pi-job-{}-admission", admission.reservation.0))
        .spawn(move || {
            let _current = admission.owner.cx().clone().set_current_restricted();
            let result = spawn_managed(
                admission,
                &cwd,
                shell_path.as_deref(),
                command_prefix.as_deref(),
                &command,
                timeout_secs,
                artifact_root.as_deref(),
                JobDelivery::Foreground,
                shell_state.as_ref(),
            )
            .map(|(_, handle)| ForegroundJob {
                handle,
                armed: true,
            });
            // A dropped receiver destroys the guard, whether cancellation
            // won before send or while the completed value was queued. Its
            // monitor then cancels/reaps without publishing an unowned notice.
            let _ = sender.send_blocking(result);
        })
        .map_err(|error| {
            Error::tool(
                "jobs",
                format!("PI_JOBS_ADMISSION_WORKER: failed to start launch worker: {error}"),
            )
        })?;
    let job = receiver.recv(owner.cx()).await.map_err(|error| {
        if error == asupersync::channel::oneshot::RecvError::Cancelled {
            shell_job_cancelled_error()
        } else {
            Error::tool(
                "jobs",
                format!("PI_JOBS_ADMISSION_WORKER: launch worker stopped: {error}"),
            )
        }
    })??;
    check_shell_job_owner(&owner)?;
    attempt.check()?;
    Ok((job, attempt))
}

fn check_shell_job_owner(owner: &crate::agent_cx::AgentCx) -> Result<()> {
    crate::tools::check_bash_spawn_authority(owner)?;
    owner.checkpoint().map_err(|_| shell_job_cancelled_error())
}

fn check_shell_job_admission(
    owner: &crate::agent_cx::AgentCx,
    cancelled: &AtomicBool,
) -> Result<()> {
    if cancelled.load(Ordering::Acquire) {
        return Err(shell_job_cancelled_error());
    }
    check_shell_job_owner(owner)
}

fn shell_job_cancelled_error() -> Error {
    Error::tool("jobs", "PI_JOBS_CANCELLED: job launch cancelled")
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::significant_drop_tightening
)]
fn spawn_managed(
    admission: ShellJobAdmission,
    cwd: &Path,
    shell_path: Option<&str>,
    command_prefix: Option<&str>,
    command: &str,
    timeout_secs: Option<u64>,
    artifact_root: Option<&Path>,
    delivery: JobDelivery,
    shell_state: Option<&crate::tools::bash_session::ShellTransaction>,
) -> Result<(JobSnapshot, JobWaitHandle)> {
    let ShellJobAdmission {
        owner,
        attempt: spawn_attempt,
        reservation: (id, sequence, slot),
        cancelled,
    } = admission;
    let owner_session_id = spawn_attempt.owner_session_id.as_str();
    // This path uses raw process and artifact I/O, so it cannot rely on the
    // ambient async runtime to enforce the invoking tool's capabilities.
    check_shell_job_admission(&owner, &cancelled)?;
    // Fail promptly when teardown is already visible. The check under the
    // lifecycle lock below closes the race with a newly published fence.
    #[cfg(test)]
    invoke_after_initial_owner_check_hook(owner_session_id);
    // Serialize the fallible spawn-to-monitor ownership transfer with the
    // process-wide and owner-scoped shutdown snapshots, so neither can miss
    // a child between OS spawn and registry publication.
    let _lifecycle = loop {
        check_shell_job_admission(&owner, &cancelled)?;
        spawn_attempt.check()?;
        match lifecycle_lock().try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL);
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(Error::tool("jobs", "jobs lifecycle lock poisoned"));
            }
        }
    };
    check_shell_job_admission(&owner, &cancelled)?;
    spawn_attempt.check()?;
    if !cwd.exists() {
        return Err(Error::tool(
            "bash",
            format!(
                "Working directory does not exist: {}\nCannot execute bash commands.",
                cwd.display()
            ),
        ));
    }

    let timeout_secs = match timeout_secs {
        None => Some(DEFAULT_JOB_TIMEOUT_SECS),
        Some(0) => None,
        Some(value) => Some(value),
    };

    let retained_command = truncate_utf8_bytes(command, MAX_RETAINED_COMMAND_BYTES);
    let shell_command = shell_state.map_or_else(
        || {
            command_prefix.filter(|p| !p.trim().is_empty()).map_or_else(
                || command.to_string(),
                |prefix| format!("{prefix}\n{command}"),
            )
        },
        |state| state.command().to_owned(),
    );
    let shell_command = format!("trap 'code=$?; wait; exit $code' EXIT\n{shell_command}");

    let shell =
        shell_path.map_or_else(
            crate::tools::default_bash_shell,
            |path| Ok(path.to_string()),
        )?;
    let shell = shell.as_str();

    let mut cmd = crate::tools::command_with_default_sigpipe_in_dir(shell, cwd)
        .map_err(|e| Error::tool("bash", format!("Failed to prepare shell {shell}: {e}")))?;
    cmd.arg("-c")
        .arg(&shell_command)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null());
    #[cfg(not(windows))]
    cmd.stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    // Keep configured proxy routing identical to the direct foreground
    // runner for both managed foreground and explicit background commands.
    for (key, value) in crate::http::proxy::child_process_env() {
        cmd.env(key, value);
    }
    cmd.envs(crate::bash_mediation::NON_INTERACTIVE_ENV.iter().copied());
    crate::tools::isolate_command_process_group(&mut cmd);

    let artifact_dir = artifact_root.map_or_else(
        || crate::config::Config::global_dir().join("tool-output-artifacts"),
        Path::to_path_buf,
    );
    let jobs_dir = artifact_dir.join("jobs");
    std::fs::create_dir_all(&jobs_dir)
        .map_err(|e| Error::tool("bash", format!("Failed to create jobs artifact dir: {e}")))?;

    let check_admission = || {
        check_shell_job_admission(&owner, &cancelled)?;
        spawn_attempt.check()
    };
    let artifact_budget_lock = acquire_artifact_budget_lock(&jobs_dir, check_admission)?;
    let retention_policy = ArtifactRetentionPolicy::from_environment()?;
    let artifact_cleanup = enforce_artifact_retention(
        &jobs_dir,
        retention_policy,
        MAX_TOTAL_ARTIFACT_BYTES,
        MAX_ARTIFACT_FILES,
        MIN_RETAINED_ARTIFACT_FILES,
        &check_admission,
    )?;
    let cleanup_failure_context = artifact_cleanup.setup_failure_context();
    let (artifact_path, artifact) = create_job_artifact(&jobs_dir, &id).map_err(|e| {
        Error::tool(
            "bash",
            format!("Failed to create job artifact: {e}{cleanup_failure_context}"),
        )
    })?;
    drop(artifact_budget_lock);
    let artifact = Arc::new(Mutex::new(ArtifactSink::new(artifact, MAX_ARTIFACT_BYTES)));
    let tail_cap = if delivery == JobDelivery::Foreground {
        crate::tools::DEFAULT_MAX_BYTES.saturating_mul(2)
    } else {
        OUTPUT_TAIL_BYTES
    };
    let tail = Arc::new(Mutex::new(TailBuffer::new(tail_cap)));
    let output_sealed = Arc::new(AtomicBool::new(false));
    let settled_snapshot = Arc::new(Mutex::new(None));
    let settled_notify = Arc::new(Notify::new());
    let cancel_deadline = Arc::new(CancelDeadline::new());

    // Reserve the job slot before allocating either pipe. Windows children
    // receive synchronous writers while their parent readers use overlapped
    // I/O; using std's anonymous pipes would leave their reads uncancellable.
    #[cfg(windows)]
    let (stdout, stderr) = windows_job_pipe::configure(&mut cmd).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to prepare job output pipes: {err}{cleanup_failure_context}"),
        )
    })?;

    let started_at = Instant::now();
    let started_at_ms = now_ms();
    // Owner shutdown marks the registry before waiting for this lifecycle
    // lock. Recheck after the fallible artifact setup so a stalled pre-spawn
    // path cannot create a child after its session begins closing.
    #[cfg(test)]
    invoke_before_os_spawn_hook(owner_session_id);
    spawn_attempt
        .check()
        .map_err(|err| Error::tool("jobs", format!("{err}{cleanup_failure_context}")))?;
    check_shell_job_admission(&owner, &cancelled)
        .map_err(|err| Error::tool("jobs", format!("{err}{cleanup_failure_context}")))?;
    let child = owner.process().spawn_checked(&mut cmd).map_err(|e| {
        Error::tool(
            "bash",
            format!("Failed to spawn shell {shell}: {e}{cleanup_failure_context}"),
        )
    })?;
    // Command retains caller-supplied Stdio handles after spawn. Close those
    // parent copies immediately so only the child owns the pipe writers.
    drop(cmd);
    let pid = child.id();
    let mut child = BackgroundChild::new(child);
    // Cancellation concurrent with OS spawn still leaves exactly one guard
    // responsible for stopping and reaping the child before returning.
    if let Err(error) = check_shell_job_admission(&owner, &cancelled) {
        child.kill_and_wait();
        return Err(Error::tool(
            "jobs",
            format!("{error}{cleanup_failure_context}"),
        ));
    }
    #[cfg(not(windows))]
    let stdout = child
        .child
        .as_mut()
        .and_then(|child| child.stdout.take())
        .ok_or_else(|| Error::tool("bash", format!("Missing stdout{cleanup_failure_context}")))?;
    #[cfg(not(windows))]
    let stderr = child
        .child
        .as_mut()
        .and_then(|child| child.stderr.take())
        .ok_or_else(|| Error::tool("bash", format!("Missing stderr{cleanup_failure_context}")))?;
    #[cfg(not(windows))]
    prepare_job_stream(&stdout).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to prepare job stdout: {err}{cleanup_failure_context}"),
        )
    })?;
    #[cfg(not(windows))]
    prepare_job_stream(&stderr).map_err(|err| {
        Error::tool(
            "bash",
            format!("Failed to prepare job stderr: {err}{cleanup_failure_context}"),
        )
    })?;

    // Dedicated threads isolate artifact filesystem I/O from the runtime's
    // blocking pool. Pipe reads themselves are nonblocking on Unix/Windows.
    let stdout_tail = Arc::clone(&tail);
    let stdout_artifact = Arc::clone(&artifact);
    let stdout_sealed = Arc::clone(&output_sealed);
    let stdout_pump = std::thread::Builder::new()
        .name(format!("pi-job-{id}-stdout"))
        .spawn(move || pump_job_stream(stdout, &stdout_artifact, &stdout_tail, &stdout_sealed))
        .map_err(|err| {
            Error::tool(
                "bash",
                format!("Failed to start job stdout pump: {err}{cleanup_failure_context}"),
            )
        })?;
    let stderr_tail = Arc::clone(&tail);
    let stderr_artifact = Arc::clone(&artifact);
    let stderr_sealed = Arc::clone(&output_sealed);
    let stderr_pump = match std::thread::Builder::new()
        .name(format!("pi-job-{id}-stderr"))
        .spawn(move || pump_job_stream(stderr, &stderr_artifact, &stderr_tail, &stderr_sealed))
    {
        Ok(handle) => handle,
        Err(err) => {
            child.kill_and_wait();
            output_sealed.store(true, Ordering::Release);
            let mut stdout_pump = Some(stdout_pump);
            let _ = finish_pump(&mut stdout_pump, Instant::now() + OUTPUT_DRAIN_GRACE);
            return Err(Error::tool(
                "bash",
                format!("Failed to start job stderr pump: {err}{cleanup_failure_context}"),
            ));
        }
    };

    #[cfg(test)]
    invoke_before_registry_publication_hook(owner_session_id, pid);
    let (snapshot_source, handle) = {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let admission_error = if let Err(error) = spawn_attempt.check_publication(&reg) {
            Some(error)
        } else if cancelled.load(Ordering::Acquire) || owner.checkpoint().is_err() {
            Some(shell_job_cancelled_error())
        } else {
            None
        };
        if let Some(error) = admission_error {
            drop(reg);
            child.kill_and_wait();
            output_sealed.store(true, Ordering::Release);
            let drain_deadline = Instant::now() + OUTPUT_DRAIN_GRACE;
            let mut stdout_pump = Some(stdout_pump);
            let mut stderr_pump = Some(stderr_pump);
            let _ = finish_pump(&mut stdout_pump, drain_deadline);
            let _ = finish_pump(&mut stderr_pump, drain_deadline);
            return Err(Error::tool(
                "jobs",
                format!("{error}{cleanup_failure_context}"),
            ));
        }
        let entry = JobEntry {
            schema: JOB_SCHEMA,
            result: None,
            result_bytes: 0,
            owner_session_id: owner_session_id.to_string(),
            hub_registry: spawn_attempt.hub_registry.clone(),
            scope_lifecycle: spawn_attempt.scope_lifecycle.clone(),
            delivery,
            id: id.clone(),
            command: retained_command,
            started_at_ms,
            sequence,
            settled_sequence: None,
            status: JobStatus::Running,
            exit_code: None,
            pid: Some(pid),
            artifact_path,
            artifact_cleanup,
            tail: Arc::clone(&tail),
            artifact: Arc::clone(&artifact),
            output_complete: false,
            cancel_requested: false,
            process_live: true,
            settled_snapshot,
            settled_notify,
            cancel_deadline,
        };
        let snapshot_source = JobSnapshotSource::from_entry(&entry);
        let handle = JobWaitHandle {
            owner_session_id: owner_session_id.to_string(),
            hub_registry: entry.hub_registry.clone(),
            scope_lifecycle: entry.scope_lifecycle.clone(),
            id: id.clone(),
            settled_snapshot: Arc::clone(&entry.settled_snapshot),
            settled_notify: Arc::clone(&entry.settled_notify),
            cancel_deadline: Arc::clone(&entry.cancel_deadline),
        };
        reg.jobs.insert(id.clone(), entry);
        slot.commit(&mut reg);
        (snapshot_source, handle)
    };
    #[cfg(test)]
    invoke_after_registry_publication_hook(owner_session_id, &id);

    // The monitor is the sole process owner from this point through reap and
    // bounded output drain. Keep the resources behind a shared take-on-start
    // slot so a failed thread creation retains them for synchronous RAII
    // cleanup instead of dropping detached pump handles inside the closure.
    let monitor_id = id.clone();
    let monitor_resources = Arc::new(Mutex::new(Some(MonitorResources {
        id: id.clone(),
        child,
        stdout_pump: Some(stdout_pump),
        stderr_pump: Some(stderr_pump),
        output_sealed,
        artifact: Arc::clone(&artifact),
        tail: Arc::clone(&tail),
        monitor_started: false,
        settlement_published: false,
        shell_state: shell_state.cloned(),
    })));
    let thread_resources = Arc::clone(&monitor_resources);
    #[cfg(test)]
    let fail_monitor_spawn = monitor_spawn_failure_requested(owner_session_id);
    #[cfg(not(test))]
    let fail_monitor_spawn = false;
    #[cfg(test)]
    let panic_monitor = monitor_panic_requested(owner_session_id);
    let monitor_spawn = if fail_monitor_spawn {
        Err(std::io::Error::other("injected job monitor spawn failure"))
    } else {
        std::thread::Builder::new()
            .name(format!("pi-job-{id}-monitor"))
            .spawn(move || {
                let mut resources = thread_resources
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("monitor resources remain available at thread start");
                resources.monitor_started = true;
                #[cfg(test)]
                assert!(!panic_monitor, "injected job monitor panic");
                monitor_job(&monitor_id, started_at, timeout_secs, resources);
            })
    };
    if let Err(err) = monitor_spawn {
        let cleanup = monitor_resources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(cleanup);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
        return Err(Error::tool(
            "bash",
            format!("Failed to start job monitor: {err}{cleanup_failure_context}"),
        ));
    }

    // Ownership has reached the monitor before inspecting I/O-owned state.
    // A pump stalled in filesystem I/O must not strand the child, lifecycle
    // lock, and cancellation path inside this spawn call.
    Ok((
        JobSnapshot::from_source_best_effort(&snapshot_source),
        handle,
    ))
}

#[cfg(windows)]
pub(crate) mod windows_job_pipe {
    use mio::windows::NamedPipe;
    use mio::{Events, Interest, Poll, Registry, Token};
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    const REACTOR_POLL_INTERVAL: Duration = Duration::from_millis(250);
    const REACTOR_RETRY_INTERVAL: Duration = Duration::from_millis(100);
    const STDIN_WRITE_BYTES: usize = 8192;

    /// Mio retains an Arc for every submitted operation until Poll consumes its
    /// completion, including cancellation. A per-job Poll cannot safely retire
    /// on a deadline: its last callback may arrive afterward. This one reactor
    /// lives until process exit and never owns job writers, pumps, or artifacts.
    struct Reactor {
        registry: Registry,
        state: Arc<ReactorState>,
    }

    struct ReactorState {
        failed: AtomicBool,
        progress: Mutex<()>,
        ready: Condvar,
    }

    impl ReactorState {
        fn notify(&self) {
            let _progress = self
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.ready.notify_all();
        }
    }

    struct ReactorExit(Arc<ReactorState>);

    impl Drop for ReactorExit {
        fn drop(&mut self) {
            self.0.failed.store(true, Ordering::Release);
            self.0.notify();
        }
    }

    impl Reactor {
        fn start() -> io::Result<Self> {
            let mut poll = Poll::new()?;
            let registry = poll.registry().try_clone()?;
            let state = Arc::new(ReactorState {
                failed: AtomicBool::new(false),
                progress: Mutex::new(()),
                ready: Condvar::new(),
            });
            let worker_state = Arc::clone(&state);
            let _worker = std::thread::Builder::new()
                .name("pi-job-pipe-reactor".to_string())
                .spawn(move || {
                    let _exit = ReactorExit(Arc::clone(&worker_state));
                    let mut events = Events::with_capacity(128);
                    loop {
                        // Poll runs the IOCP callbacks that release cancelled
                        // I/O. Wake the bounded set of readers together after
                        // callbacks finish; each consumes its own Mio buffer.
                        match poll.poll(&mut events, Some(REACTOR_POLL_INTERVAL)) {
                            Ok(()) => {
                                if !events.is_empty() {
                                    worker_state.notify();
                                }
                            }
                            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                            Err(error) => {
                                if !worker_state.failed.swap(true, Ordering::AcqRel) {
                                    tracing::error!(
                                        event = "pi.jobs.pipe_reactor_failed",
                                        error = %error,
                                        "Windows job pipe reactor failed; refusing new jobs"
                                    );
                                }
                                worker_state.notify();
                                // Do not drop Poll with outstanding cancelled
                                // reads. Keep trying to reclaim their callbacks
                                // even though admission stays permanently shut.
                                std::thread::sleep(REACTOR_RETRY_INTERVAL);
                            }
                        }
                    }
                })?;
            Ok(Self { registry, state })
        }

        fn check(&self) -> io::Result<()> {
            if self.state.failed.load(Ordering::Acquire) {
                return Err(io::Error::other(
                    "PI_JOBS_PIPE_REACTOR: Windows job output reactor is unavailable",
                ));
            }
            Ok(())
        }
    }

    fn reactor() -> io::Result<&'static Reactor> {
        static REACTOR: OnceLock<Result<Reactor, String>> = OnceLock::new();
        match REACTOR.get_or_init(|| Reactor::start().map_err(|error| error.to_string())) {
            Ok(reactor) => {
                reactor.check()?;
                Ok(reactor)
            }
            Err(error) => Err(io::Error::other(format!(
                "PI_JOBS_PIPE_REACTOR: failed to start Windows job output reactor: {error}"
            ))),
        }
    }

    pub(crate) struct Reader {
        pipe: NamedPipe,
        reactor: &'static Reactor,
    }

    impl Reader {
        /// Poll buffered output without waiting for a readiness notification.
        /// Async helper runners retain their own byte, work and time budgets;
        /// an idle pipe returns WouldBlock and must never block their executor.
        ///
        /// # Errors
        ///
        /// Returns WouldBlock while idle, or an I/O error when the shared
        /// reactor or pipe fails. With a nonempty buffer, only a closed writer
        /// produces an empty read.
        pub(crate) fn try_read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.reactor.check()?;
            self.pipe.read(buffer)
        }
    }

    impl Read for Reader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let deadline = Instant::now() + super::OUTPUT_PUMP_POLL_INTERVAL;
            let state = &self.reactor.state;
            // Lock before checking the pipe, then atomically unlock to wait.
            // A completion between read and wait cannot lose its notification.
            // Poll releases Mio's internal locks before acquiring this mutex.
            let mut progress = state
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                self.reactor.check()?;
                match self.pipe.read(buffer) {
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        let Some(remaining) = deadline.checked_duration_since(Instant::now())
                        else {
                            return Err(error);
                        };
                        progress = state
                            .ready
                            .wait_timeout(progress, remaining)
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .0;
                    }
                    result => return result,
                }
            }
        }
    }

    impl Drop for Reader {
        fn drop(&mut self) {
            // Suppress new readiness notifications before NamedPipe's Drop
            // cancels its pending read. The shared Poll remains alive to reap
            // the completion-held Arc and close the actual server handle.
            let _ = self.reactor.registry.deregister(&mut self.pipe);
        }
    }

    pub(crate) struct Writer {
        pipe: NamedPipe,
        reactor: &'static Reactor,
    }

    impl Writer {
        /// Queue at most one bounded input chunk without waiting for the child.
        /// Mio owns the submitted bytes until their completion; acceptance here
        /// is not an RPC acknowledgment or proof that the child consumed them.
        ///
        /// # Errors
        ///
        /// Returns WouldBlock while a previous chunk remains pending, or an
        /// I/O error when the shared reactor or pipe fails.
        pub(crate) fn try_write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.reactor.check()?;
            if buffer.is_empty() {
                return Ok(0);
            }
            self.pipe
                .write(&buffer[..buffer.len().min(STDIN_WRITE_BYTES)])
        }
    }

    impl Drop for Writer {
        fn drop(&mut self) {
            let _ = self.reactor.registry.deregister(&mut self.pipe);
            // Mio's Drop cancels reads and connects, but preserves writes so
            // they can flush. Disconnect instead: a cancelled RPC must discard
            // pending input even when duplicated clients remain open and never
            // read. Never flush here. The shared Poll reaps the outstanding
            // completions after this endpoint has been retired.
            let _ = self.pipe.disconnect();
        }
    }

    pub(crate) fn stdin_pair() -> io::Result<(Writer, File)> {
        let reactor = reactor()?;
        let name = format!(
            r"\\.\pipe\pi-worker-stdin-{}",
            uuid::Uuid::new_v4().simple()
        );
        let mut pipe = NamedPipe::new(&name)?;
        // The child receives an ordinary synchronous stdin handle. As with
        // output pipes, connect the client first so there is no pending connect
        // completion that could submit fresh I/O after this owner is dropped.
        let reader = OpenOptions::new().read(true).open(&name)?;
        reactor
            .registry
            .register(&mut pipe, Token(0), Interest::WRITABLE)?;
        pipe.connect()?;
        reactor.check()?;
        Ok((Writer { pipe, reactor }, reader))
    }

    pub(crate) fn pair() -> io::Result<(Reader, File)> {
        let reactor = reactor()?;
        let name = format!(r"\\.\pipe\pi-job-{}", uuid::Uuid::new_v4().simple());
        let mut pipe = NamedPipe::new(&name)?;
        // The client must stay synchronous for child stdout/stderr. Opening it
        // first establishes the connection, so connect below takes the immediate
        // ERROR_PIPE_CONNECTED path instead of owning a pending connect whose
        // callback could submit a fresh read after the server has been dropped.
        let writer = OpenOptions::new().write(true).open(&name)?;
        reactor
            .registry
            .register(&mut pipe, Token(0), Interest::READABLE)?;
        pipe.connect()?;
        reactor.check()?;
        Ok((Reader { pipe, reactor }, writer))
    }

    pub(super) fn configure(command: &mut Command) -> io::Result<(Reader, Reader)> {
        let (stdout, stdout_writer) = pair()?;
        let (stderr, stderr_writer) = pair()?;
        command
            .stdout(Stdio::from(stdout_writer))
            .stderr(Stdio::from(stderr_writer));
        Ok((stdout, stderr))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn stdin_bytes() -> Vec<u8> {
            (0_u8..=250).cycle().take(256 * 1024).collect()
        }

        fn backpressure_stdin(writer: &mut Writer, bytes: &[u8]) -> usize {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut accepted = 0;
            loop {
                assert!(accepted < bytes.len(), "fixture never filled the pipe");
                match writer.try_write(&bytes[accepted..]) {
                    Ok(count) => {
                        assert!(count > 0 && count <= STDIN_WRITE_BYTES);
                        accepted += count;
                    }
                    // Mio 1.2.4 creates a 64 KiB pipe buffer. Queue beyond
                    // that capacity without any client reading, so this is
                    // actual stdin backpressure, not only a delayed callback.
                    Err(error)
                        if error.kind() == io::ErrorKind::WouldBlock && accepted > 64 * 1024 =>
                    {
                        return accepted;
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => panic!("queue worker stdin: {error}"),
                }
                assert!(
                    Instant::now() < deadline,
                    "stdin did not reach backpressure"
                );
            }
        }

        fn assert_disconnected(reader: &mut File) {
            let read = reader.read(&mut [0]);
            assert!(
                matches!(read, Ok(0) | Err(_)),
                "cancelled stdin delivered buffered command bytes: {read:?}"
            );
        }

        #[test]
        fn try_read_does_not_wait_for_the_readiness_notification_lock() {
            let _guard = super::super::process_test_guard();
            let (mut reader, writer) = pair().expect("Windows helper pipe");
            let state = Arc::clone(&reader.reactor.state);
            let progress = state
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (sent, received) = std::sync::mpsc::sync_channel(1);
            let worker = std::thread::spawn(move || {
                let result = reader.try_read(&mut [0]).map_err(|error| error.kind());
                let _ = sent.send(result);
                reader
            });
            // A blocking Read would wait for the mutex above. Always release
            // it before joining, including when this regression is detected,
            // so a failure leaves neither a blocked worker nor a locked reactor.
            let result = received.recv_timeout(Duration::from_secs(2));
            drop(progress);
            let reader = worker.join().expect("helper pipe poll worker");
            assert_eq!(result, Ok(Err(io::ErrorKind::WouldBlock)));
            drop(reader);
            drop(writer);
        }

        #[test]
        fn try_write_does_not_wait_for_the_readiness_notification_lock() {
            let _guard = super::super::process_test_guard();
            let (mut writer, reader) = stdin_pair().expect("Windows worker stdin");
            let state = Arc::clone(&writer.reactor.state);
            let progress = state
                .progress
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (sent, received) = std::sync::mpsc::sync_channel(1);
            let worker = std::thread::spawn(move || {
                let result = writer.try_write(b"x").map_err(|error| error.kind());
                let _ = sent.send(result);
                writer
            });
            let result = received.recv_timeout(Duration::from_secs(2));
            drop(progress);
            let writer = worker.join().expect("worker stdin poll thread");
            drop(writer);
            drop(reader);
            assert_eq!(result, Ok(Ok(1)));
        }

        #[test]
        fn dropping_backpressured_stdin_disconnects_duplicated_readers() {
            let _guard = super::super::process_test_guard();
            let (mut writer, mut reader) = stdin_pair().expect("Windows worker stdin");
            let mut retained_reader = reader.try_clone().expect("retained stdin client");
            backpressure_stdin(&mut writer, &stdin_bytes());
            let (sent, received) = std::sync::mpsc::sync_channel(1);
            let worker = std::thread::spawn(move || {
                drop(writer);
                let _ = sent.send(());
            });
            let retired = received.recv_timeout(Duration::from_secs(2));
            // Both clients remain open while Drop runs. A mistaken flush is
            // detected without stranding this test's cleanup: release clients
            // before joining even when the bounded retirement check fails.
            let reads = retired
                .is_ok()
                .then(|| (reader.read(&mut [0]), retained_reader.read(&mut [0])));
            drop(reader);
            drop(retained_reader);
            worker.join().expect("stdin retirement thread");
            assert!(retired.is_ok(), "stdin Drop waited for a client to read");
            let (first, retained) = reads.expect("retired stdin observations");
            for read in [first, retained] {
                assert!(
                    matches!(read, Ok(0) | Err(_)),
                    "cancelled stdin retained command bytes: {read:?}"
                );
            }
        }

        #[test]
        fn stdin_bytes_remain_exact_across_backpressure() {
            let _guard = super::super::process_test_guard();
            let (mut writer, mut reader) = stdin_pair().expect("Windows worker stdin");
            let bytes = stdin_bytes();
            let mut accepted = backpressure_stdin(&mut writer, &bytes);
            let expected = bytes.len();
            let (sent, received) = std::sync::mpsc::sync_channel(1);
            let worker = std::thread::spawn(move || {
                let mut actual = vec![0; expected];
                let read = reader.read_exact(&mut actual).map(|()| actual);
                let _ = sent.send(());
                read
            });
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut failure = None;
            while accepted < bytes.len() && Instant::now() < deadline {
                match writer.try_write(&bytes[accepted..]) {
                    Ok(0) => {
                        failure = Some(io::Error::new(io::ErrorKind::WriteZero, "worker stdin"));
                        break;
                    }
                    Ok(count) => accepted += count,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            // Acceptance into Mio is not delivery. Keep the writer alive until
            // the client confirms every byte, or disconnect it to release the
            // blocked reader before reporting any failed assertion.
            let wait = if accepted == bytes.len() {
                Duration::from_secs(10)
            } else {
                Duration::ZERO
            };
            let delivered = received.recv_timeout(wait);
            drop(writer);
            let actual = worker.join().expect("stdin consumer thread");
            assert!(failure.is_none(), "stdin write failed: {failure:?}");
            assert_eq!(accepted, bytes.len(), "stdin writes stopped progressing");
            assert!(delivered.is_ok(), "accepted stdin never reached the client");
            assert_eq!(actual.expect("complete stdin command"), bytes);
        }

        #[test]
        fn repeated_stdin_cancellation_reclaims_completion_handles() {
            const CHILD: &str = "PI_TEST_WINDOWS_STDIN_HANDLE_RECLAIM";
            if std::env::var_os(CHILD).is_some() {
                reactor().expect("warm shared reactor");
                let pid = sysinfo::get_current_pid().expect("current process");
                let mut system = sysinfo::System::new().expect("initialize sysinfo");
                system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
                let process = system.process(pid).expect("current process handle");
                let baseline = process.open_files().expect("Windows handle count");
                let bytes = stdin_bytes();
                let mut clients = Vec::new();
                for _ in 0..16 {
                    let (mut writer, mut reader) = stdin_pair().expect("Windows worker stdin");
                    let mut retained = reader.try_clone().expect("retained stdin client");
                    backpressure_stdin(&mut writer, &bytes);
                    drop(writer);
                    assert_disconnected(&mut reader);
                    assert_disconnected(&mut retained);
                    clients.extend([reader, retained]);
                }
                // Retained client handles are intentional. Server handles
                // held by cancelled read/write completions must still retire.
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    let handles = process.open_files().expect("Windows handle count");
                    if handles <= baseline + clients.len() {
                        break;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "cancelled stdin completions retained server handles: {handles} vs {}",
                        baseline + clients.len()
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
                return;
            }
            // Run handle accounting in its own process: parallel unit tests
            // legitimately open unrelated handles and cannot share a baseline.
            let _guard = super::super::process_test_guard();
            let mut command = Command::new(std::env::current_exe().expect("test binary"));
            command
                .args([
                    "--exact",
                    "jobs::windows_job_pipe::tests::repeated_stdin_cancellation_reclaims_completion_handles",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .stdin(Stdio::null());
            let child = crate::tools::spawn_command_with_job_discipline(&mut command)
                .expect("isolated stdin handle regression");
            let mut child = super::super::BackgroundChild::new(child);
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                if let Some(status) = child.try_wait().expect("observe handle regression") {
                    assert!(status.success(), "stdin handle regression failed: {status}");
                    break;
                }
                assert!(Instant::now() < deadline, "stdin handle regression stalled");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

#[cfg(unix)]
fn prepare_job_stream(reader: &impl std::os::fd::AsFd) -> std::io::Result<()> {
    let flags = rustix::fs::fcntl_getfl(reader)?;
    rustix::fs::fcntl_setfl(reader, flags | rustix::fs::OFlags::NONBLOCK)?;
    #[cfg(test)]
    JOB_STREAM_PREPARE_CALLS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

// Mirrors the Unix arm's fallible signature, which really can fail.
#[cfg(not(any(unix, windows)))]
#[allow(clippy::unnecessary_wraps, clippy::missing_const_for_fn)]
fn prepare_job_stream<R>(_reader: &R) -> std::io::Result<()> {
    Ok(())
}

#[cfg(all(test, unix))]
struct JobPumpThreadTestGuard;

#[cfg(all(test, unix))]
impl JobPumpThreadTestGuard {
    fn enter() -> Self {
        JOB_PUMP_THREADS_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

#[cfg(all(test, unix))]
impl Drop for JobPumpThreadTestGuard {
    fn drop(&mut self) {
        JOB_PUMP_THREADS_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Output-state contention must not turn a nonblocking pipe reader into an
/// uncancellable worker. The monitor can seal output without acquiring these
/// mutexes, so observe that fence while waiting and again after acquisition.
fn lock_job_output_state<'a, T>(
    state: &'a Mutex<T>,
    output_sealed: &AtomicBool,
    state_name: &str,
) -> std::io::Result<Option<std::sync::MutexGuard<'a, T>>> {
    loop {
        if output_sealed.load(Ordering::Acquire) {
            return Ok(None);
        }
        match state.try_lock() {
            Ok(guard) => {
                if output_sealed.load(Ordering::Acquire) {
                    return Ok(None);
                }
                return Ok(Some(guard));
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL);
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(std::io::Error::other(format!(
                    "job {state_name} state poisoned"
                )));
            }
        }
    }
}

fn pump_job_stream<R: Read>(
    mut reader: R,
    artifact: &Mutex<ArtifactSink>,
    tail: &Mutex<TailBuffer>,
    output_sealed: &AtomicBool,
) -> std::io::Result<()> {
    #[cfg(all(test, unix))]
    let _thread_guard = JobPumpThreadTestGuard::enter();
    let mut chunk = [0u8; 8192];
    loop {
        if output_sealed.load(Ordering::Acquire) {
            return Ok(());
        }
        #[cfg(windows)]
        let read_started = Instant::now();
        match reader.read(&mut chunk) {
            Ok(0) => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                #[cfg(windows)]
                // Windows waits for readiness inside Read. Do not add another
                // full idle delay after that bounded wait has already elapsed.
                std::thread::sleep(
                    OUTPUT_PUMP_POLL_INTERVAL.saturating_sub(read_started.elapsed()),
                );
                #[cfg(not(windows))]
                std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL);
            }
            Err(err) => return Err(err),
            Ok(n) => {
                if output_sealed.load(Ordering::Acquire) {
                    return Ok(());
                }
                let data = &chunk[..n];
                {
                    let Some(mut artifact) =
                        lock_job_output_state(artifact, output_sealed, "artifact")?
                    else {
                        return Ok(());
                    };
                    artifact.write(data);
                }
                match lock_job_output_state(tail, output_sealed, "tail") {
                    Ok(Some(mut tail)) => tail.push(data),
                    Ok(None) => return Ok(()),
                    // A poisoned tail remains best-effort; artifact failures
                    // retain their existing error path above.
                    Err(_) => {}
                }
            }
        }
    }
}

fn finish_pump(
    handle: &mut Option<std::thread::JoinHandle<std::io::Result<()>>>,
    deadline: Instant,
) -> bool {
    let Some(pump) = handle.as_ref() else {
        return true;
    };
    while !pump.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    if !pump.is_finished() {
        return false;
    }
    let pump = handle.take().expect("finished pump handle remains present");
    matches!(pump.join(), Ok(Ok(())))
}

struct MonitorResources {
    id: String,
    child: BackgroundChild,
    stdout_pump: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    stderr_pump: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    output_sealed: Arc<AtomicBool>,
    artifact: Arc<Mutex<ArtifactSink>>,
    tail: Arc<Mutex<TailBuffer>>,
    monitor_started: bool,
    settlement_published: bool,
    shell_state: Option<crate::tools::bash_session::ShellTransaction>,
}

impl MonitorResources {
    fn seal_output_best_effort(&self) {
        self.output_sealed.store(true, Ordering::Release);
        if let Ok(mut artifact) = self.artifact.try_lock() {
            artifact.seal();
        }
        if let Ok(mut tail) = self.tail.try_lock() {
            tail.seal();
        }
    }

    fn stop_pumps(&mut self, deadline: Instant) -> (bool, bool) {
        (
            finish_pump(&mut self.stdout_pump, deadline),
            finish_pump(&mut self.stderr_pump, deadline),
        )
    }
}

impl Drop for MonitorResources {
    fn drop(&mut self) {
        let _ = self.child.kill_and_wait();
        self.output_sealed.store(true, Ordering::Release);
        let deadline = Instant::now() + OUTPUT_DRAIN_GRACE;
        let _ = self.stop_pumps(deadline);
        self.seal_output_best_effort();
        if !self.settlement_published {
            if let Some(shell_state) = &self.shell_state {
                shell_state.finish(false);
            }
            if self.monitor_started {
                settle_job_and_enqueue_notice(&self.id, JobStatus::Failed, None, false);
            } else {
                settle_job_without_notice(&self.id, JobStatus::Failed, None, false);
            }
            self.settlement_published = true;
        }
    }
}

fn last_chars(text: &str, cap: usize) -> String {
    let char_count = text.chars().count();
    text.chars().skip(char_count.saturating_sub(cap)).collect()
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    const SUFFIX: &str = "\n...[truncated]";
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let suffix = &SUFFIX[..SUFFIX.len().min(max_bytes)];
    let content_cap = max_bytes - suffix.len();
    let mut end = content_cap.min(text.len());
    while !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    let mut truncated = String::with_capacity(max_bytes);
    truncated.push_str(&text[..end]);
    truncated.push_str(suffix);
    truncated
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::too_many_lines, clippy::significant_drop_tightening)]
fn monitor_job(
    id: &str,
    started_at: Instant,
    timeout_secs: Option<u64>,
    mut resources: MonitorResources,
) {
    let timeout = timeout_secs.map(Duration::from_secs);
    let mut terminate_at: Option<Instant> = None;
    let mut termination_status: Option<JobStatus> = None;
    let root_pid = resources.child.id();

    let exit_code = loop {
        // Keep the nonblocking reap observation and `process_live` transition
        // under the same registry lock used by cancellation. Once wait reports
        // an exit, no concurrent caller can relabel that natural exit as a
        // cancellation of a recycled numeric PID.
        let wait_result = {
            let mut reg = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let result = resources.child.try_wait();
            if matches!(result, Ok(Some(_)))
                && let Some(job) = reg.jobs.get_mut(id)
            {
                job.pid = None;
                job.process_live = false;
            }
            result
        };
        match wait_result {
            Ok(Some(status)) => {
                // The root has been reaped, but descendants may still own its
                // process-group/job handles and inherited output pipes. Close
                // that discipline before settlement so no child or pump
                // thread survives a natural root exit.
                if let Some(root_pid) = root_pid {
                    crate::tools::terminate_reaped_child_discipline(root_pid);
                }
                resources.child.disarm();
                break status.code();
            }
            Ok(None) => {}
            Err(_) => break resources.child.kill_and_wait(),
        }

        let now = Instant::now();
        if let Some(deadline) = terminate_at {
            if now >= deadline {
                break resources.child.kill_and_wait();
            }
        } else {
            let cancel_requested = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .jobs
                .get(id)
                .is_some_and(|job| job.cancel_requested);
            if cancel_requested {
                termination_status = Some(JobStatus::Killed);
                resources.child.terminate();
                terminate_at = Some(now + TERMINATE_GRACE);
            } else if let Some(timeout) = timeout
                && now.duration_since(started_at) >= timeout
            {
                termination_status = Some(JobStatus::TimedOut);
                resources.child.terminate();
                terminate_at = Some(now + TERMINATE_GRACE);
            }
        }

        std::thread::sleep(Duration::from_millis(25));
    };

    // KILL/wait and error-recovery paths reap outside the nonblocking seam
    // above. Clear their process identity before draining output too.
    {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(job) = reg.jobs.get_mut(id) {
            job.pid = None;
            job.process_live = false;
        }
    }

    let drain_deadline = Instant::now() + OUTPUT_DRAIN_GRACE;
    let (stdout_complete, stderr_complete) = resources.stop_pumps(drain_deadline);
    let output_complete = stdout_complete && stderr_complete;
    resources.output_sealed.store(true, Ordering::Release);
    let stop_deadline = Instant::now() + OUTPUT_PUMP_POLL_INTERVAL.saturating_mul(10);
    let (stdout_stopped, stderr_stopped) = resources.stop_pumps(stop_deadline);
    if (!stdout_stopped || !stderr_stopped)
        && let Ok(mut artifact) = resources.artifact.try_lock()
        && artifact.write_error.is_none()
    {
        artifact.write_error =
            Some("output pump did not stop after the bounded cancellation deadline".to_string());
    }
    if output_complete {
        resources
            .artifact
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .seal();
        resources
            .tail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .seal();
    } else {
        if let Ok(mut artifact) = resources.artifact.try_lock() {
            artifact.seal();
        }
        if let Ok(mut tail) = resources.tail.try_lock() {
            tail.seal();
        }
    }

    // Settle only after reap and bounded pipe drain. Classify by the action
    // that actually initiated termination, not by a cancellation request that
    // may have arrived after the OS process exited but before reap observation.
    let status = termination_status.unwrap_or(if exit_code == Some(0) {
        JobStatus::Exited
    } else {
        JobStatus::Failed
    });
    if let Some(shell_state) = &resources.shell_state {
        shell_state.finish(termination_status.is_none() && exit_code.is_some_and(|code| code >= 0));
    }
    settle_job_and_enqueue_notice(id, status, exit_code, output_complete);
    resources.settlement_published = true;
}

fn settle_job_and_enqueue_notice(
    id: &str,
    status: JobStatus,
    exit_code: Option<i32>,
    output_complete: bool,
) {
    settle_job(id, status, exit_code, output_complete, true);
}

fn settle_job_without_notice(
    id: &str,
    status: JobStatus,
    exit_code: Option<i32>,
    output_complete: bool,
) {
    settle_job(id, status, exit_code, output_complete, false);
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn settle_job(
    id: &str,
    status: JobStatus,
    exit_code: Option<i32>,
    output_complete: bool,
    emit_notice: bool,
) {
    // Build the potentially I/O-contended snapshot without holding the global
    // registry. The best-effort mode prevents a blocked artifact write from
    // stalling settlement or unrelated job operations.
    let source = {
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.jobs
            .get(id)
            .filter(|job| !job.status.settled())
            .map(|job| {
                let mut source = JobSnapshotSource::from_entry(job);
                source.status = status;
                source.exit_code = exit_code;
                source.pid = None;
                source.output_complete = output_complete;
                source
            })
    };
    let Some(source) = source else {
        return;
    };
    let snapshot = JobSnapshot::from_source_best_effort(&source);
    let notice = emit_notice.then(|| job_completion_notice(&snapshot));

    let notify = {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if reg.jobs.get(id).is_none_or(|job| job.status.settled()) {
            return;
        }
        let settled_sequence = reg.next_settled_sequence;
        reg.next_settled_sequence = reg.next_settled_sequence.saturating_add(1);
        let Some(job) = reg.jobs.get_mut(id) else {
            return;
        };
        record_job_settlement(
            job,
            status,
            exit_code,
            output_complete,
            settled_sequence,
            snapshot,
        );
        let notify = Arc::clone(&job.settled_notify);
        let owner_session_id = job.owner_session_id.clone();
        let hub_registry = job.hub_registry.clone();
        let delivery = job.delivery;
        job.cancel_deadline.finish();
        if delivery == JobDelivery::Background
            && let Some(notice) = notice
        {
            enqueue_owned_completion_notice(&mut reg, &owner_session_id, &notice, hub_registry);
        }
        if delivery == JobDelivery::Abandoned {
            reg.jobs.remove(id);
        }
        prune_settled_jobs(&mut reg);
        notify
    };
    notify.notify_waiters();
}

fn job_completion_notice(snapshot: &JobSnapshot) -> String {
    let tail_excerpt = last_chars(&snapshot.output_tail, 4096);
    format!(
        "[background job {} settled: {} (exit {}; outputComplete={}; artifactTruncated={})]\ncommand: {}\nartifact: {}\noutput tail:\n{}",
        snapshot.id,
        snapshot.status,
        snapshot
            .exit_code
            .map_or_else(|| "n/a".to_string(), |code| code.to_string()),
        snapshot.output_complete,
        snapshot.artifact_truncated,
        snapshot.command.lines().next().unwrap_or(&snapshot.command),
        snapshot.artifact_path,
        if tail_excerpt.is_empty() {
            "(no output)"
        } else {
            &tail_excerpt
        }
    )
}

/// Publish a prepared terminal snapshot while the caller holds the registry
/// lock. Keeping this boundary explicit also makes the prepare/promote/publish
/// race reproducible without relying on OS scheduler timing in tests.
fn record_job_settlement(
    job: &mut JobEntry,
    status: JobStatus,
    exit_code: Option<i32>,
    output_complete: bool,
    settled_sequence: u64,
    mut snapshot: JobSnapshot,
) {
    job.status = status;
    job.exit_code = exit_code;
    job.pid = None;
    job.process_live = false;
    job.output_complete = output_complete;
    job.settled_sequence = Some(settled_sequence);
    if !output_complete {
        // A pump can still own the sink after its drain deadline. Its file
        // must stay locked until that writer releases it, but a retained
        // terminal descriptor must not extend the full live-job reservation.
        // Keep only the artifact state observed at publication for snapshots.
        job.artifact = Arc::new(Mutex::new(ArtifactSink {
            file: None,
            bytes_written: 0,
            cap: 0,
            truncated: snapshot.artifact_truncated,
            write_error: snapshot.artifact_error.clone(),
        }));
    }
    // The monitor may have captured a foreground-sized snapshot before
    // promotion won the registry lock. The final delivery mode is decisive.
    if job.delivery == JobDelivery::Background {
        snapshot.limit_output_tail(OUTPUT_TAIL_BYTES);
    }
    *job.settled_snapshot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot);
}

fn prune_settled_jobs(reg: &mut JobRegistry) {
    // Native task results can contain structured data beyond the shell tail.
    // Bound their aggregate retention independently from descriptor count.
    const MAX_RETAINED_TASK_RESULT_BYTES: usize = 32 * 1024 * 1024;
    let mut task_results: Vec<_> = reg
        .jobs
        .values()
        .filter(|job| job.status.settled() && job.result_bytes > 0)
        .filter_map(|job| {
            job.settled_sequence
                .map(|sequence| (sequence, job.id.clone(), job.result_bytes))
        })
        .collect();
    task_results.sort();
    // Live progress shares this budget. Only older settled entries are evicted;
    // a live task's latest observation must remain available to its owner.
    let mut retained_bytes = reg
        .jobs
        .values()
        .fold(0usize, |total, job| total.saturating_add(job.result_bytes));
    for (_, id, bytes) in task_results {
        if retained_bytes <= MAX_RETAINED_TASK_RESULT_BYTES {
            break;
        }
        reg.jobs.remove(&id);
        retained_bytes = retained_bytes.saturating_sub(bytes);
    }
    let mut settled_by_owner: HashMap<String, Vec<(u64, String)>> = HashMap::new();
    for job in reg
        .jobs
        .values()
        .filter(|job| job.status.settled() && job.delivery == JobDelivery::Background)
    {
        if let Some(sequence) = job.settled_sequence {
            settled_by_owner
                .entry(job.owner_session_id.clone())
                .or_default()
                .push((sequence, job.id.clone()));
        }
    }

    let mut remove_ids = Vec::new();
    for settled in settled_by_owner.values_mut() {
        settled.sort();
        let remove_count = settled
            .len()
            .saturating_sub(MAX_RETAINED_SETTLED_JOBS_PER_SESSION);
        remove_ids.extend(settled.iter().take(remove_count).map(|(_, id)| id.clone()));
    }
    for id in remove_ids {
        reg.jobs.remove(&id);
    }

    let mut settled: Vec<_> = reg
        .jobs
        .values()
        .filter(|job| job.status.settled() && job.delivery == JobDelivery::Background)
        .filter_map(|job| {
            job.settled_sequence
                .map(|sequence| (sequence, job.id.clone()))
        })
        .collect();
    settled.sort();
    let remove_count = settled
        .len()
        .saturating_sub(MAX_TOTAL_RETAINED_SETTLED_JOBS);
    for (_, id) in settled.into_iter().take(remove_count) {
        reg.jobs.remove(&id);
    }
}

fn native_job_visible(job: &JobEntry, hub: Option<&crate::agent_hub::SharedHub>) -> bool {
    hub.is_none_or(|hub| {
        job.hub_registry
            .as_ref()
            .is_none_or(|owner| Arc::ptr_eq(owner, hub))
    })
}

/// List snapshots owned by one session, newest last. Inside a tool invocation,
/// jobs also require the live parent hub captured at launch. Unscoped host
/// calls retain the explicit durable-owner contract.
///
/// # Errors
/// Tool error when the registry is poisoned.
pub fn list(owner_session_id: &str) -> Result<Vec<JobSnapshot>> {
    let hub = crate::agent_hub::invocation_registry();
    let reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let mut sources: Vec<_> = reg
        .jobs
        .values()
        .filter(|job| {
            job.owner_session_id == owner_session_id
                && job.delivery == JobDelivery::Background
                && native_job_visible(job, hub.as_ref())
        })
        .map(|job| {
            let settled = job
                .settled_snapshot
                .try_lock()
                .ok()
                .and_then(|snapshot| snapshot.clone());
            (job.sequence, settled, JobSnapshotSource::from_entry(job))
        })
        .collect();
    sources.sort_by_key(|(sequence, _, _)| *sequence);
    drop(reg);
    Ok(sources
        .iter()
        .map(|(_, settled, source)| {
            settled
                .clone()
                .unwrap_or_else(|| JobSnapshot::from_source_best_effort(source))
        })
        .collect())
}

/// Whether one session still owns background work or an undelivered result.
///
/// Print mode uses this non-consuming observation before exiting. Inspecting
/// notices and running jobs under the same lock closes the settlement race:
/// publication cannot make a job disappear between two separate checks while
/// its completion notice has yet to be observed. Admissions captured before a
/// job is registered count too. Published foreground commands and other
/// sessions do not count.
///
/// # Errors
/// Tool error when the registry is poisoned or the owner is unavailable.
pub fn has_pending_work(owner_session_id: &str) -> Result<bool> {
    if owner_session_id.trim().is_empty() {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SESSION_UNAVAILABLE: current agent session identity is unavailable"
                .to_string(),
        ));
    }
    let hub = crate::agent_hub::invocation_registry();
    let scope = hub
        .as_ref()
        .map(|hub| {
            hub.lock()
                .map(|hub| hub.job_scope())
                .map_err(|_| Error::tool("jobs", "parent hub is poisoned"))
        })
        .transpose()?
        .flatten();
    let reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let spawning = scope
        .as_ref()
        .map_or_else(
            || reg.owner_spawns_in_flight.get(owner_session_id),
            |scope| {
                reg.scoped_spawns_in_flight
                    .get(&(scope.instance_id.clone(), owner_session_id.to_string()))
            },
        )
        .is_some_and(|count| *count > 0);
    Ok(spawning
        || reg.jobs.values().any(|job| {
            job.owner_session_id == owner_session_id
                && job.delivery == JobDelivery::Background
                && !job.status.settled()
                && native_job_visible(job, hub.as_ref())
        })
        || reg.notices.iter().any(|notice| {
            notice.owner_session_id == owner_session_id
                && hub.as_ref().is_none_or(|hub| {
                    notice
                        .hub_registry
                        .as_ref()
                        .is_none_or(|owner| Arc::ptr_eq(owner, hub))
                })
        }))
}

fn unknown_job_error(id: &str) -> Error {
    Error::tool(
        "jobs",
        format!("PI_JOBS_UNKNOWN_ID: no background job named '{id}'"),
    )
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn wait_handle(owner_session_id: &str, id: &str) -> Result<JobWaitHandle> {
    let hub = crate::agent_hub::invocation_registry();
    let reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let job = reg
        .jobs
        .get(id)
        .filter(|job| {
            job.owner_session_id == owner_session_id && native_job_visible(job, hub.as_ref())
        })
        .ok_or_else(|| unknown_job_error(id))?;
    Ok(JobWaitHandle {
        owner_session_id: owner_session_id.to_string(),
        hub_registry: job.hub_registry.clone(),
        scope_lifecycle: job.scope_lifecycle.clone(),
        id: id.to_string(),
        settled_snapshot: Arc::clone(&job.settled_snapshot),
        settled_notify: Arc::clone(&job.settled_notify),
        cancel_deadline: Arc::clone(&job.cancel_deadline),
    })
}

fn settled_snapshot(handle: &JobWaitHandle) -> Option<JobSnapshot> {
    handle
        .settled_snapshot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn snapshot_now_best_effort(handle: &JobWaitHandle) -> Result<JobSnapshot> {
    if let Some(snapshot) = settled_snapshot(handle) {
        return Ok(snapshot);
    }
    let reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    if let Some(job) = reg
        .jobs
        .get(&handle.id)
        .filter(|job| job.owner_session_id == handle.owner_session_id)
    {
        let source = JobSnapshotSource::from_entry(job);
        drop(reg);
        return Ok(JobSnapshot::from_source_best_effort(&source));
    }
    drop(reg);
    if let Some(snapshot) = settled_snapshot(handle) {
        return Ok(snapshot);
    }
    Err(unknown_job_error(&handle.id))
}

fn wait_with_handle(handle: &JobWaitHandle, timeout: Duration) -> Result<JobSnapshot> {
    let _dependency = hold_native_job_wait(handle, timeout)?;
    let started = Instant::now();
    loop {
        if let Some(snapshot) = settled_snapshot(handle) {
            return Ok(snapshot);
        }
        if started.elapsed() >= timeout {
            return snapshot_now_best_effort(handle);
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn hold_native_job_wait(
    handle: &JobWaitHandle,
    timeout: Duration,
) -> Result<Option<Arc<crate::agent_hub::DependencyHold>>> {
    if timeout.is_zero() || settled_snapshot(handle).is_some() || current_native_task().is_some() {
        // Background work can wait internally while the parent remains free
        // to answer. Only the foreground observer owns a parent dependency.
        return Ok(None);
    }
    let native = {
        let reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned"))?;
        reg.jobs.get(&handle.id).is_some_and(|job| {
            job.owner_session_id == handle.owner_session_id && job.schema == host_task::TASK_SCHEMA
        })
    };
    if !native {
        return Ok(None);
    }
    let hub = handle.hub_registry.as_ref().ok_or_else(|| {
        Error::tool(
            "hub",
            "PI_HUB_WAIT_REGISTRY: native job lost its owning session hub",
        )
    })?;
    hub.lock()
        .map_err(|_| Error::tool("hub", "PI_HUB_WAIT_REGISTRY: registry is poisoned"))?
        .hold_job_results(
            NativeTaskOwner {
                session: handle.owner_session_id.clone(),
                job: handle.id.clone(),
            },
            timeout,
        )
        .map(Some)
}

fn remaining_wait_slice(now: Instant, deadline: Option<Instant>) -> Option<Duration> {
    match deadline {
        Some(deadline) if now >= deadline => None,
        Some(deadline) => Some(
            deadline
                .saturating_duration_since(now)
                .min(MAX_ASYNC_WAIT_SLICE),
        ),
        None => Some(MAX_ASYNC_WAIT_SLICE),
    }
}

/// Wait for a job to settle (bounded), returning its snapshot either way.
///
/// # Errors
/// Named `PI_JOBS_UNKNOWN_ID` for unknown or foreign-session job ids.
#[allow(clippy::significant_drop_tightening)]
pub fn wait(owner_session_id: &str, id: &str, timeout: Duration) -> Result<JobSnapshot> {
    let handle = wait_handle(owner_session_id, id)?;
    wait_with_handle(&handle, timeout)
}

/// Async variant used by tool execution so a long wait continues yielding to
/// abort/steering and unrelated sessions.
/// Owner cancellation wakes an idle observer without cancelling its background
/// work or consuming the eventual completion notice.
///
/// # Errors
/// Named `PI_JOBS_UNKNOWN_ID` for unknown or foreign-session job ids, or
/// `PI_JOBS_WAIT_CANCELLED` when the waiting owner is cancelled.
pub async fn wait_async(
    owner_session_id: &str,
    id: &str,
    timeout: Duration,
) -> Result<JobSnapshot> {
    wait_async_with_slice(owner_session_id, id, timeout, MAX_ASYNC_WAIT_SLICE).await
}

async fn wait_async_with_slice(
    owner_session_id: &str,
    id: &str,
    timeout: Duration,
    max_wait_slice: Duration,
) -> Result<JobSnapshot> {
    let handle = wait_handle(owner_session_id, id)?;
    wait_async_with_handle(&handle, timeout, max_wait_slice).await
}

async fn wait_async_with_handle(
    handle: &JobWaitHandle,
    timeout: Duration,
    max_wait_slice: Duration,
) -> Result<JobSnapshot> {
    /// Timer-driver variant of remaining_wait_slice.
    fn remaining_wait_slice_at(now: Time, deadline: Option<Time>) -> Option<Duration> {
        match deadline {
            Some(deadline) if now >= deadline => None,
            Some(deadline) => {
                Some(Duration::from_nanos(deadline.duration_since(now)).min(MAX_ASYNC_WAIT_SLICE))
            }
            None => Some(MAX_ASYNC_WAIT_SLICE),
        }
    }

    let cx = crate::agent_cx::AgentCx::for_current_or_request();
    let dependency = hold_native_job_wait(handle, timeout)?;
    let max_wait_slice = if dependency.is_some() {
        // Completion notifications remain the primary wakeup. This bound
        // also observes cancellation when the child needs the waiting parent.
        max_wait_slice.min(Duration::from_millis(100))
    } else {
        max_wait_slice
    };
    let now = cx
        .cx()
        .timer_driver()
        .map_or_else(asupersync::time::wall_now, |timer| timer.now());
    // Public callers can supply any Duration. An unrepresentable deadline
    // remains an effectively unbounded wait, just as in the synchronous API;
    // wrapping nanoseconds must never turn a centuries-long wait into a poll.
    let deadline = u64::try_from(timeout.as_nanos())
        .ok()
        .and_then(|nanos| now.as_nanos().checked_add(nanos))
        .map(Time::from_nanos);
    // Notify and Sleep do not register with this owner's cancellation lane.
    // Retain a local sender that never publishes: the cancel-aware receive
    // wakes even a quiet shell wait without a timer tick or job completion.
    // Dropping this wait retires the registration with no detached task.
    let cancellation_owner = cx.clone();
    let cancelled = async move {
        let (sender, mut receiver) = asupersync::channel::oneshot::channel::<()>();
        let _ = receiver.recv(cancellation_owner.cx()).await;
        drop(sender);
    }
    .fuse();
    futures::pin_mut!(cancelled);
    let clock = cx.time();
    loop {
        if let Some(snapshot) = settled_snapshot(handle) {
            return Ok(snapshot);
        }
        cx.checkpoint().map_err(|_| {
            Error::tool(
                "jobs",
                "PI_JOBS_WAIT_CANCELLED: job wait owner is cancelled",
            )
        })?;
        let now = cx
            .cx()
            .timer_driver()
            .map_or_else(asupersync::time::wall_now, |timer| timer.now());
        let Some(sleep_for) =
            remaining_wait_slice_at(now, deadline).map(|sleep_for| sleep_for.min(max_wait_slice))
        else {
            return snapshot_now_best_effort(handle);
        };
        let notified = handle
            .settled_notify
            .wait_until(|| settled_snapshot(handle).is_some())
            .fuse();
        let deadline_sleep = clock.sleep(sleep_for).fuse();
        futures::pin_mut!(notified, deadline_sleep);
        let progress = futures::future::select(notified, deadline_sleep);
        futures::pin_mut!(progress);
        if let futures::future::Either::Right(((), _)) =
            futures::future::select(progress, cancelled.as_mut()).await
        {
            // Preserve an already-published terminal result when settlement
            // races observer cancellation. Cancelling a wait does not cancel
            // its background work or consume the owner's completion notice.
            return settled_snapshot(handle).ok_or_else(|| {
                Error::tool(
                    "jobs",
                    "PI_JOBS_WAIT_CANCELLED: job wait owner is cancelled",
                )
            });
        }
    }
}

async fn wait_for_settlement_wall(
    handle: &JobWaitHandle,
    timeout: Duration,
) -> Result<JobSnapshot> {
    if let Some(snapshot) = settled_snapshot(handle) {
        return Ok(snapshot);
    }
    let _started_deadline = handle.cancel_deadline.start(timeout)?;
    let settlement = handle
        .settled_notify
        .wait_until(|| settled_snapshot(handle).is_some())
        .fuse();
    let deadline = handle
        .cancel_deadline
        .notify
        .wait_until(|| handle.cancel_deadline.expired.load(Ordering::Acquire))
        .fuse();
    futures::pin_mut!(settlement, deadline);
    match futures::future::select(settlement, deadline).await {
        futures::future::Either::Left(((), _)) => settled_snapshot(handle)
            .ok_or_else(|| Error::tool("jobs", "job settlement notification lost".to_string())),
        futures::future::Either::Right(((), _)) => snapshot_now_best_effort(handle),
    }
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn request_cancel(owner_session_id: &str, id: &str) -> Result<JobWaitHandle> {
    let hub = crate::agent_hub::invocation_registry();
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let Some(job) = reg.jobs.get_mut(id).filter(|job| {
        job.owner_session_id == owner_session_id && native_job_visible(job, hub.as_ref())
    }) else {
        return Err(unknown_job_error(id));
    };
    if job.status.settled() || !job.process_live {
        return Err(Error::tool(
            "jobs",
            format!(
                "PI_JOBS_NOT_RUNNING: job '{id}' no longer owns running work ({})",
                job.status.as_str()
            ),
        ));
    }
    job.cancel_requested = true;
    Ok(JobWaitHandle {
        owner_session_id: owner_session_id.to_string(),
        hub_registry: job.hub_registry.clone(),
        scope_lifecycle: job.scope_lifecycle.clone(),
        id: id.to_string(),
        settled_snapshot: Arc::clone(&job.settled_snapshot),
        settled_notify: Arc::clone(&job.settled_notify),
        cancel_deadline: Arc::clone(&job.cancel_deadline),
    })
}

/// Cancel a running job with the bash timeout escalation (TERM → grace →
/// KILL + tree walk).
///
/// # Errors
/// Named `PI_JOBS_UNKNOWN_ID` for unknown job ids; `PI_JOBS_NOT_RUNNING`
/// when the job already settled.
#[allow(clippy::significant_drop_tightening)]
pub fn cancel(owner_session_id: &str, id: &str) -> Result<JobSnapshot> {
    let handle = request_cancel(owner_session_id, id)?;
    // The monitor thread applies the KILL escalation and records the final
    // status; wait briefly so the snapshot reflects the settle.
    let snapshot = wait_with_handle(&handle, Duration::from_secs(10))?;
    if snapshot.status == JobStatus::Running.as_str() {
        return Err(Error::tool(
            "jobs",
            format!("PI_JOBS_CANCEL_TIMEOUT: job '{id}' did not settle after cancellation"),
        ));
    }
    Ok(snapshot)
}

/// Async cancellation variant for tool entry points. The process monitor owns
/// TERM → KILL escalation; this wait yields to the runtime instead of pinning an
/// executor worker for the grace period.
///
/// # Errors
/// Same named errors as [`cancel`], plus `PI_JOBS_CANCEL_TIMEOUT` if the monitor
/// cannot publish a terminal state within the bounded cleanup window.
pub async fn cancel_async(owner_session_id: &str, id: &str) -> Result<JobSnapshot> {
    let handle = request_cancel(owner_session_id, id)?;
    let snapshot = wait_for_settlement_wall(&handle, Duration::from_secs(10)).await?;
    if snapshot.status == JobStatus::Running.as_str() {
        return Err(Error::tool(
            "jobs",
            format!("PI_JOBS_CANCEL_TIMEOUT: job '{id}' did not settle after cancellation"),
        ));
    }
    Ok(snapshot)
}

/// Drain pending completion notices as follow-up messages for the agent.
/// The Agent's owner-aware job handoff calls this on every poll.
#[must_use]
pub fn take_completion_notices(owner_session_id: &str) -> Vec<Message> {
    let hub = crate::agent_hub::invocation_registry();
    take_owned_completion_notices(owner_session_id, hub.as_ref())
        .into_iter()
        .map(|(_, message)| message)
        .collect()
}

/// Keep native authority attached while an Agent stages a notice. Returning a
/// staged notice must preserve that authority even after its job is evicted.
pub(crate) fn take_owned_completion_notices(
    owner_session_id: &str,
    hub: Option<&crate::agent_hub::SharedHub>,
) -> Vec<(Option<crate::agent_hub::SharedHub>, Message)> {
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut matched = Vec::new();
    let mut retained = VecDeque::with_capacity(reg.notices.len());
    while let Some(notice) = reg.notices.pop_front() {
        if notice.owner_session_id == owner_session_id
            && hub.is_none_or(|hub| {
                notice
                    .hub_registry
                    .as_ref()
                    .is_none_or(|owner| Arc::ptr_eq(owner, hub))
            })
        {
            matched.push((notice.hub_registry, completion_notice_message(notice.text)));
        } else {
            retained.push_back(notice);
        }
    }
    reg.notices = retained;
    matched
}

/// Return staged notices to the bounded registry when the live Agent session
/// changes before delivery. Entries are prepended because they predate notices
/// that could have settled while they were staged; normal per-owner and global
/// retention then discards the oldest entries if either bound is exceeded.
// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
pub(crate) fn restore_completion_notices(notices: Vec<OwnedJobNotice<Message>>) {
    let restored = notices
        .into_iter()
        .filter_map(|(owner_session_id, hub_registry, message)| {
            if owner_session_id.trim().is_empty() {
                return None;
            }
            let Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) = message
            else {
                return None;
            };
            Some(CompletionNotice {
                owner_session_id,
                hub_registry,
                text: truncate_utf8_bytes(&text, MAX_COMPLETION_NOTICE_BYTES),
            })
        })
        .collect::<Vec<_>>();
    if restored.is_empty() {
        return;
    }

    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dropped = restore_completion_notices_into(&mut reg, restored);
    if dropped > 0 {
        tracing::warn!(
            dropped,
            "restored completion notices exceeded bounded retention; discarded oldest notices"
        );
    }
}

fn restore_completion_notices_into(
    reg: &mut JobRegistry,
    restored: Vec<CompletionNotice>,
) -> usize {
    for notice in restored.into_iter().rev() {
        reg.notices.push_front(notice);
    }
    prune_completion_notices(reg)
}

fn prune_completion_notices(reg: &mut JobRegistry) -> usize {
    let before = reg.notices.len();
    let mut owner_counts = HashMap::<String, usize>::new();
    for notice in &reg.notices {
        *owner_counts
            .entry(notice.owner_session_id.clone())
            .or_default() += 1;
    }

    let mut retained = VecDeque::with_capacity(reg.notices.len());
    while let Some(notice) = reg.notices.pop_front() {
        if let Some(owner_count) = owner_counts.get_mut(&notice.owner_session_id)
            && *owner_count > MAX_COMPLETION_NOTICES_PER_SESSION
        {
            *owner_count -= 1;
            continue;
        }
        retained.push_back(notice);
    }
    reg.notices = retained;
    while reg.notices.len() > MAX_TOTAL_COMPLETION_NOTICES {
        let _ = reg.notices.pop_front();
    }
    before.saturating_sub(reg.notices.len())
}

fn completion_notice_message(text: String) -> Message {
    Message::User(UserMessage {
        content: UserContent::Text(text),
        timestamp: now_ms(),
    })
}

/// Enqueue a host-produced background completion for the existing follow-up delivery path.
///
/// Native host commands such as `/tan` use [`push_completion_notice_in_hub`]
/// to retain their live parent authority through the same delivery path.
///
/// # Errors
/// Returns `PI_JOBS_SESSION_UNAVAILABLE` when the owner identity is empty or
/// whitespace-only.
pub fn push_completion_notice(owner_session_id: &str, text: impl Into<String>) -> Result<()> {
    if owner_session_id.trim().is_empty() {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SESSION_UNAVAILABLE: completion notice owner is empty".to_string(),
        ));
    }
    let text = text.into();
    let text = truncate_utf8_bytes(&text, MAX_COMPLETION_NOTICE_BYTES);
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    enqueue_completion_notice(&mut reg, owner_session_id, &text);
    Ok(())
}

/// Publish a native host command's completion to its captured live parent.
/// This is the explicit owner boundary for commands such as `/tan`.
///
/// # Errors
/// Returns `PI_JOBS_SESSION_UNAVAILABLE` when the durable owner is empty,
/// `PI_HUB_SESSION_UNAVAILABLE` for a poisoned hub, or `PI_HUB_SESSION_CHANGED`
/// when a scoped hub belongs to a different durable session.
pub fn push_completion_notice_in_hub(
    owner_session_id: &str,
    text: impl Into<String>,
    hub: &crate::agent_hub::SharedHub,
) -> Result<()> {
    if owner_session_id.trim().is_empty() {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SESSION_UNAVAILABLE: completion notice owner is empty",
        ));
    }
    let admitted = hub
        .lock()
        .map_err(|_| Error::tool("jobs", "PI_HUB_SESSION_UNAVAILABLE: parent hub is poisoned"))?
        .admits_native_owner(owner_session_id);
    if !admitted {
        return Err(Error::tool(
            "jobs",
            "PI_HUB_SESSION_CHANGED: completion owner differs from the captured parent session",
        ));
    }
    let text = text.into();
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    enqueue_owned_completion_notice(&mut reg, owner_session_id, &text, Some(Arc::clone(hub)));
    Ok(())
}

fn enqueue_completion_notice(reg: &mut JobRegistry, owner_session_id: &str, text: &str) {
    enqueue_owned_completion_notice(reg, owner_session_id, text, None);
}

fn enqueue_owned_completion_notice(
    reg: &mut JobRegistry,
    owner_session_id: &str,
    text: &str,
    hub_registry: Option<crate::agent_hub::SharedHub>,
) {
    let owner_notice_count = reg
        .notices
        .iter()
        .filter(|notice| notice.owner_session_id == owner_session_id)
        .count();
    if owner_notice_count >= MAX_COMPLETION_NOTICES_PER_SESSION
        && let Some(oldest) = reg
            .notices
            .iter()
            .position(|notice| notice.owner_session_id == owner_session_id)
    {
        let _ = reg.notices.remove(oldest);
    }
    reg.notices.push_back(CompletionNotice {
        owner_session_id: owner_session_id.to_string(),
        hub_registry,
        text: truncate_utf8_bytes(text, MAX_COMPLETION_NOTICE_BYTES),
    });
    while reg.notices.len() > MAX_TOTAL_COMPLETION_NOTICES {
        let _ = reg.notices.pop_front();
    }
}

/// A permanently retired live registry whose published work still needs to
/// settle. Construction synchronously closes admission and requests every
/// owned cancellation; this token never reopens the registry when dropped.
pub struct JobScopeShutdown {
    lifecycle: Arc<JobScopeLifecycle>,
    hubs: Vec<crate::agent_hub::SharedHub>,
}

impl JobScopeShutdown {
    /// Wait for in-flight spawn publication to stop, then confirm that this
    /// registry's jobs, native children and foreground resources have completed
    /// cancellation, reap, output draining and pending worktree disposition.
    /// Other live registries, including ones loading the same saved session,
    /// remain available throughout this bounded operation.
    pub async fn finish(self) -> Result<()> {
        // Both cleanup paths must be observed even if one fails. Neither uses
        // the cancelled caller's timer or requires its session resolver/store.
        let jobs = async {
            let handles = self.snapshot().await?;
            finish_shutdown_handles(&handles).await
        };
        let children = self.finish_children(SESSION_SHUTDOWN_TIMEOUT);
        match futures::join!(jobs, children) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(jobs), Err(children)) => Err(Error::tool("jobs", format!("{jobs}; {children}"))),
        }
    }

    async fn finish_children(&self, timeout: Duration) -> Result<()> {
        if scope_children_settled(&self.lifecycle, &self.hubs)? {
            return Ok(());
        }
        let receiver = {
            #[cfg(test)]
            let _shutdown_isolation = acquire_shutdown_capacity_read_guard();
            let worker = SessionShutdownWorker::reserve()?;
            let hubs = self.hubs.clone();
            let lifecycle = Arc::clone(&self.lifecycle);
            let started = Instant::now();
            let (sender, receiver) = futures::channel::oneshot::channel();
            std::thread::Builder::new()
                .name("pi-scope-child-shutdown".to_string())
                .spawn(move || {
                    let result = wait_scope_children(&lifecycle, &hubs, started, timeout, || sender.is_canceled());
                    let _ = sender.send(result);
                    drop(worker);
                })
                .map_err(|error| {
                    Error::tool(
                        "hub",
                        format!("PI_HUB_SCOPE_SHUTDOWN_WORKER: failed to start cleanup observer: {error}"),
                    )
                })?;
            receiver
        };
        receiver.await.map_err(|_| {
            Error::tool(
                "hub",
                "PI_HUB_SCOPE_SHUTDOWN_WORKER: cleanup observer exited without a result",
            )
        })?
    }

    async fn snapshot(&self) -> Result<Vec<JobWaitHandle>> {
        let receiver = {
            #[cfg(test)]
            let _shutdown_isolation = acquire_shutdown_capacity_read_guard();
            if let Ok(lifecycle) = lifecycle_lock().try_lock() {
                let handles = scope_shutdown_handles(&self.lifecycle)?;
                drop(lifecycle);
                return Ok(handles);
            }
            let worker = SessionShutdownWorker::reserve()?;
            let scope = Arc::clone(&self.lifecycle);
            let started = Instant::now();
            let (sender, receiver) = futures::channel::oneshot::channel();
            std::thread::Builder::new()
                .name("pi-jobs-scope-shutdown".to_string())
                .spawn(move || {
                    let result = snapshot_scope_shutdown(&scope, started, || sender.is_canceled());
                    let _ = sender.send(result);
                    drop(worker);
                })
                .map_err(|error| {
                    Error::tool(
                        "jobs",
                        format!("PI_JOBS_SESSION_SHUTDOWN_WORKER: failed to start worker: {error}"),
                    )
                })?;
            receiver
        };
        receiver.await.map_err(|_| {
            Error::tool(
                "jobs",
                "PI_JOBS_SESSION_SHUTDOWN_WORKER: worker exited without a scope snapshot",
            )
        })?
    }
}

fn scope_children_settled(
    lifecycle: &JobScopeLifecycle,
    hubs: &[crate::agent_hub::SharedHub],
) -> Result<bool> {
    let mut settled = lifecycle.active_invocations.load(Ordering::SeqCst) == 0;
    for hub in hubs {
        match hub.try_lock() {
            Ok(mut hub) => {
                // A contended hub may have skipped synchronous retirement.
                // Cancel its roster before accepting even an empty native
                // lease set, including public Starting-only registrations.
                hub.retire_scope_children();
                settled &= !hub.native_cleanup_pending();
            }
            Err(std::sync::TryLockError::WouldBlock) => settled = false,
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(Error::tool(
                    "hub",
                    "PI_HUB_SCOPE_SHUTDOWN_POISONED: cannot verify native child cleanup",
                ));
            }
        }
    }
    if settled {
        lifecycle.ensure_cleanup_confirmed()?;
    }
    Ok(settled)
}

fn wait_scope_children(
    lifecycle: &JobScopeLifecycle,
    hubs: &[crate::agent_hub::SharedHub],
    started: Instant,
    timeout: Duration,
    abandoned: impl Fn() -> bool,
) -> Result<()> {
    let deadline = started.checked_add(timeout).unwrap_or(started);
    loop {
        if abandoned() {
            return Err(Error::tool(
                "hub",
                "PI_HUB_SCOPE_SHUTDOWN_ABANDONED: native cleanup observer was dropped",
            ));
        }
        if scope_children_settled(lifecycle, hubs)? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            lifecycle.ensure_cleanup_confirmed()?;
            return Err(Error::tool(
                "hub",
                "PI_HUB_SCOPE_SHUTDOWN_INCOMPLETE: native child execution, process reap or foreground cleanup remains pending",
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn snapshot_scope_shutdown(
    scope: &Arc<JobScopeLifecycle>,
    started: Instant,
    abandoned: impl Fn() -> bool,
) -> Result<Vec<JobWaitHandle>> {
    let deadline = started
        .checked_add(SESSION_SHUTDOWN_TIMEOUT)
        .unwrap_or(started);
    let _lifecycle = loop {
        if abandoned() {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_SESSION_SHUTDOWN_ABANDONED: scope shutdown snapshot receiver was dropped",
            ));
        }
        match lifecycle_lock().try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(Error::tool("jobs", "jobs lifecycle lock poisoned"));
            }
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() >= deadline => {
                return Err(Error::tool(
                    "jobs",
                    "PI_JOBS_SESSION_SHUTDOWN_LOCK_TIMEOUT: live registry could not acquire the jobs lifecycle fence",
                ));
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    scope_shutdown_handles(scope)
}

// Caller holds the lifecycle fence: an unpublished child has either retired,
// or belongs to a queued admission that now fails before OS process creation.
#[allow(clippy::significant_drop_tightening)]
fn scope_shutdown_handles(scope: &Arc<JobScopeLifecycle>) -> Result<Vec<JobWaitHandle>> {
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned"))?;
    let mut handles = Vec::new();
    for job in reg.jobs.values_mut().filter(|job| {
        job.scope_lifecycle
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, scope))
            && !job.status.settled()
    }) {
        if job.process_live {
            job.cancel_requested = true;
        }
        handles.push(JobWaitHandle {
            owner_session_id: job.owner_session_id.clone(),
            hub_registry: job.hub_registry.clone(),
            scope_lifecycle: job.scope_lifecycle.clone(),
            id: job.id.clone(),
            settled_snapshot: Arc::clone(&job.settled_snapshot),
            settled_notify: Arc::clone(&job.settled_notify),
            cancel_deadline: Arc::clone(&job.cancel_deadline),
        });
    }
    Ok(handles)
}

struct SessionShutdownAttempt {
    owner_session_id: String,
    finished: bool,
}

impl SessionShutdownAttempt {
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn begin(owner_session_id: &str) -> Result<Self> {
        let mut reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
        // Fence existing work at the same boundary as new admission. The
        // global lifecycle lane may be held by an unrelated, stalled spawn;
        // cancellation must still reach this owner's monitors if acquiring
        // that lane later times out. Preserve already-completed publication
        // and every other session's work.
        for job in reg.jobs.values_mut().filter(|job| {
            job.owner_session_id == owner_session_id && !job.status.settled() && job.process_live
        }) {
            job.cancel_requested = true;
        }
        let current_generation = reg
            .owner_shutdown_generations
            .get(owner_session_id)
            .copied()
            .unwrap_or_default();
        let Some(next_generation) = current_generation.checked_add(1) else {
            reg.closing_owners
                .entry(owner_session_id.to_string())
                .or_default()
                .active_attempts = usize::MAX;
            return Err(Error::tool(
                "jobs",
                format!(
                    "PI_JOBS_SESSION_SHUTDOWN_OVERFLOW: shutdown generation exhausted for session {owner_session_id:?}"
                ),
            ));
        };
        reg.owner_shutdown_generations
            .insert(owner_session_id.to_string(), next_generation);
        let state = reg
            .closing_owners
            .entry(owner_session_id.to_string())
            .or_default();
        state.active_attempts = state.active_attempts.checked_add(1).ok_or_else(|| {
            Error::tool(
                "jobs",
                format!(
                    "PI_JOBS_SESSION_SHUTDOWN_OVERFLOW: too many concurrent shutdown attempts for session {owner_session_id:?}"
                ),
            )
        })?;
        Ok(Self {
            owner_session_id: owner_session_id.to_string(),
            finished: false,
        })
    }

    fn finish_success(mut self) -> Result<()> {
        self.finished = true;
        finish_session_shutdown_attempt(&self.owner_session_id, true)
    }
}

impl Drop for SessionShutdownAttempt {
    fn drop(&mut self) {
        if !self.finished {
            let _ = finish_session_shutdown_attempt(&self.owner_session_id, false);
        }
    }
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn finish_session_shutdown_attempt(owner_session_id: &str, clear_when_safe: bool) -> Result<()> {
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let Some(state) = reg.closing_owners.get_mut(owner_session_id) else {
        return Err(Error::tool(
            "jobs",
            format!(
                "PI_JOBS_SESSION_SHUTDOWN_STATE_LOST: session {owner_session_id:?} has no shutdown state"
            ),
        ));
    };
    state.active_attempts = state.active_attempts.checked_sub(1).ok_or_else(|| {
        Error::tool(
            "jobs",
            format!(
                "PI_JOBS_SESSION_SHUTDOWN_STATE_LOST: session {owner_session_id:?} has no active shutdown attempt"
            ),
        )
    })?;
    let last_attempt = state.active_attempts == 0;
    let all_jobs_settled = !reg
        .jobs
        .values()
        .any(|job| job.owner_session_id == owner_session_id && !job.status.settled());
    if clear_when_safe && last_attempt && all_jobs_settled {
        reg.closing_owners.remove(owner_session_id);
        remove_quiescent_owner_generation(&mut reg, owner_session_id);
    }
    Ok(())
}

struct SessionShutdownWorker;

impl SessionShutdownWorker {
    fn reserve() -> Result<Self> {
        let mut reg = registry()
            .lock()
            .map_err(|_| Error::tool("jobs", "jobs registry poisoned"))?;
        if reg.shutdown_workers >= MAX_SESSION_SHUTDOWN_WORKERS {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_SESSION_SHUTDOWN_AT_CAPACITY: too many concurrent shutdown snapshots; retry after one completes",
            ));
        }
        reg.shutdown_workers += 1;
        drop(reg);
        Ok(Self)
    }
}

impl Drop for SessionShutdownWorker {
    fn drop(&mut self) {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.shutdown_workers = reg.shutdown_workers.saturating_sub(1);
    }
}

#[cfg_attr(test, allow(clippy::significant_drop_tightening))]
async fn request_session_shutdown(
    owner_session_id: &str,
) -> Result<(SessionShutdownAttempt, Vec<JobWaitHandle>)> {
    if owner_session_id.trim().is_empty() {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SESSION_UNAVAILABLE: current agent session identity is unavailable",
        ));
    }
    let receiver = {
        #[cfg(test)]
        let _shutdown_isolation = acquire_shutdown_capacity_read_guard();
        // The uncontended path only snapshots in-memory state. Do not allocate a
        // thread or consume the bounded waiting lane for an immediately available
        // fence, including ordinary empty-session teardown.
        if let Ok(lifecycle) = lifecycle_lock().try_lock() {
            let attempt = SessionShutdownAttempt::begin(owner_session_id)?;
            let handles = session_shutdown_handles(owner_session_id)?;
            drop(lifecycle);
            return Ok((attempt, handles));
        }
        let worker = SessionShutdownWorker::reserve()?;
        // Publish cancellation before the worker waits behind an unrelated launch.
        // The attempt travels with the result: losing either the worker or its
        // receiver leaves the same fail-closed fence as an interrupted settlement.
        let attempt = SessionShutdownAttempt::begin(owner_session_id)?;
        let started = Instant::now();
        let (sender, receiver) = futures::channel::oneshot::channel();
        // spawn_blocking runs inline without a runtime blocking pool. A dedicated,
        // capacity-limited worker keeps this fence off even a current-thread
        // executor; thread creation failure must never fall back to inline work.
        std::thread::Builder::new()
            .name("pi-jobs-session-shutdown".to_string())
            .spawn(move || {
                let result =
                    snapshot_session_shutdown(attempt, started, SESSION_SHUTDOWN_TIMEOUT, || {
                        sender.is_canceled()
                    });
                let _ = sender.send(result);
                drop(worker);
            })
            .map_err(|error| {
                Error::tool(
                    "jobs",
                    format!("PI_JOBS_SESSION_SHUTDOWN_WORKER: failed to start worker: {error}"),
                )
            })?;
        receiver
    };
    // Teardown remains usable after its invoking task has been cancelled.
    // Dropping this future still closes the receiver and retires a waiting
    // worker without clearing the cancellation fence prematurely.
    receiver.await.map_err(|_| {
        Error::tool(
            "jobs",
            "PI_JOBS_SESSION_SHUTDOWN_WORKER: worker exited without a shutdown snapshot",
        )
    })?
}

#[cfg(test)]
fn request_session_shutdown_with_timeout(
    owner_session_id: &str,
    lifecycle_timeout: Duration,
) -> Result<(SessionShutdownAttempt, Vec<JobWaitHandle>)> {
    if owner_session_id.trim().is_empty() {
        return Err(Error::tool(
            "jobs",
            "PI_JOBS_SESSION_UNAVAILABLE: current agent session identity is unavailable"
                .to_string(),
        ));
    }

    let attempt = SessionShutdownAttempt::begin(owner_session_id)?;
    snapshot_session_shutdown(attempt, Instant::now(), lifecycle_timeout, || false)
}

// Guard scope is deliberate; tightening drops would change lock-hold semantics.
#[allow(clippy::significant_drop_tightening)]
fn snapshot_session_shutdown(
    attempt: SessionShutdownAttempt,
    started: Instant,
    lifecycle_timeout: Duration,
    abandoned: impl Fn() -> bool,
) -> Result<(SessionShutdownAttempt, Vec<JobWaitHandle>)> {
    let owner_session_id = attempt.owner_session_id.as_str();
    // The caller published the closing fence before dispatching this wait.
    // Spawn checks it both before OS creation and again before registry
    // publication, so an in-flight owner cannot escape the later snapshot.
    let deadline = started.checked_add(lifecycle_timeout).unwrap_or(started);
    let _lifecycle = loop {
        if abandoned() {
            return Err(Error::tool(
                "jobs",
                "PI_JOBS_SESSION_SHUTDOWN_ABANDONED: shutdown snapshot receiver was dropped",
            ));
        }
        match lifecycle_lock().try_lock() {
            Ok(guard) => break guard,
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(Error::tool(
                    "jobs",
                    "jobs lifecycle lock poisoned".to_string(),
                ));
            }
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() >= deadline => {
                return Err(Error::tool(
                    "jobs",
                    format!(
                        "PI_JOBS_SESSION_SHUTDOWN_LOCK_TIMEOUT: session {owner_session_id:?} could not acquire the jobs lifecycle fence within {} seconds",
                        lifecycle_timeout.as_secs_f64()
                    ),
                ));
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    let handles = session_shutdown_handles(owner_session_id)?;
    Ok((attempt, handles))
}

// Both callers hold the lifecycle fence while taking this registry snapshot.
#[allow(clippy::significant_drop_tightening)]
fn session_shutdown_handles(owner_session_id: &str) -> Result<Vec<JobWaitHandle>> {
    let mut reg = registry()
        .lock()
        .map_err(|_| Error::tool("jobs", "jobs registry poisoned".to_string()))?;
    let mut handles = Vec::new();
    for job in reg
        .jobs
        .values_mut()
        .filter(|job| job.owner_session_id == owner_session_id && !job.status.settled())
    {
        if job.process_live {
            job.cancel_requested = true;
        }
        handles.push(JobWaitHandle {
            owner_session_id: owner_session_id.to_string(),
            hub_registry: job.hub_registry.clone(),
            scope_lifecycle: job.scope_lifecycle.clone(),
            id: job.id.clone(),
            settled_snapshot: Arc::clone(&job.settled_snapshot),
            settled_notify: Arc::clone(&job.settled_notify),
            cancel_deadline: Arc::clone(&job.cancel_deadline),
        });
    }
    Ok(handles)
}

/// Kill every running background job owned by one agent session.
///
/// This explicit host teardown applies to the durable session owner, including
/// jobs launched by independently loaded handles of that same saved session.
/// Model-facing job controls instead require the current live parent hub.
/// Jobs belonging to other durable session owners remain untouched.
///
/// # Errors
/// Named `PI_JOBS_SESSION_UNAVAILABLE` for a blank owner, registry/lifecycle
/// errors, `PI_JOBS_SESSION_SHUTDOWN_LOCK_TIMEOUT` when the closing fence
/// cannot be acquired, or `PI_JOBS_SESSION_SHUTDOWN_INCOMPLETE` when any
/// requested job remains unsettled after the bounded cancellation window.
/// `PI_JOBS_SESSION_SHUTDOWN_AT_CAPACITY` rejects excess concurrent snapshots
/// before admission, and `PI_JOBS_SESSION_SHUTDOWN_WORKER` reports a worker
/// creation or delivery failure. Both can be retried without an inline wait.
pub async fn kill_session(owner_session_id: &str) -> Result<()> {
    let (attempt, handles) = request_session_shutdown(owner_session_id).await?;
    finish_shutdown_handles(&handles).await?;
    attempt.finish_success()
}

async fn finish_shutdown_handles(handles: &[JobWaitHandle]) -> Result<()> {
    let results = futures::future::join_all(
        handles
            .iter()
            .map(|handle| wait_for_settlement_wall(handle, SESSION_SHUTDOWN_TIMEOUT)),
    )
    .await;
    let mut failures = Vec::new();
    for (handle, result) in handles.iter().zip(results) {
        match result {
            Ok(snapshot) if snapshot.status == JobStatus::Running.as_str() => {
                failures.push(format!("{}: cancellation timed out", handle.id));
            }
            Ok(_) => {}
            Err(err) => failures.push(format!("{}: {err}", handle.id)),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(Error::tool(
            "jobs",
            format!(
                "PI_JOBS_SESSION_SHUTDOWN_INCOMPLETE: {}",
                failures.join("; ")
            ),
        ))
    }
}

/// Permanently close job admission and cancel every published job.
///
/// Final process shutdown must publish this fence before waiting for an
/// in-flight spawn's lifecycle lock. Otherwise a queued spawn can start after
/// the cleanup snapshot and leave a child outside the shutdown sweep. Shells
/// and native tasks recheck this fence before publication, while existing
/// owners retain their normal reap, output-drain and settlement paths.
pub fn shutdown_all() {
    {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.shutting_down = true;
        for job in reg.jobs.values_mut() {
            if !job.status.settled() && job.process_live {
                job.cancel_requested = true;
            }
        }
    }
    kill_all();
}

/// Cancel the current job snapshot without closing admission for later work.
/// Final process teardown must use [`shutdown_all`] instead so queued spawns
/// cannot escape the cancellation snapshot.
pub fn kill_all() {
    let _lifecycle = lifecycle_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let jobs: Vec<(String, String)> = {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for job in reg.jobs.values_mut() {
            if !job.status.settled() && job.process_live {
                job.cancel_requested = true;
            }
        }
        reg.jobs
            .values()
            .filter(|job| !job.status.settled())
            .map(|job| (job.owner_session_id.clone(), job.id.clone()))
            .collect()
    };
    for (owner_session_id, id) in jobs {
        let _ = wait(
            &owner_session_id,
            &id,
            TERMINATE_GRACE + OUTPUT_DRAIN_GRACE + Duration::from_secs(1),
        );
    }
}

#[cfg(test)]
fn shutdown_capacity_isolation_lock() -> &'static std::sync::RwLock<()> {
    static ISOLATION: std::sync::RwLock<()> = std::sync::RwLock::new(());
    &ISOLATION
}

#[cfg(test)]
std::thread_local! {
    static HOLDS_SHUTDOWN_CAPACITY_ISOLATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) struct ShutdownCapacityIsolationGuard {
    _guard: std::sync::RwLockWriteGuard<'static, ()>,
    previous: bool,
}

#[cfg(test)]
impl ShutdownCapacityIsolationGuard {
    pub(crate) fn acquire() -> Self {
        let guard = shutdown_capacity_isolation_lock()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = HOLDS_SHUTDOWN_CAPACITY_ISOLATION.with(|flag| flag.replace(true));
        Self {
            _guard: guard,
            previous,
        }
    }
}

#[cfg(test)]
impl Drop for ShutdownCapacityIsolationGuard {
    fn drop(&mut self) {
        HOLDS_SHUTDOWN_CAPACITY_ISOLATION.with(|flag| flag.set(self.previous));
    }
}

#[cfg(test)]
fn acquire_shutdown_capacity_read_guard() -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if HOLDS_SHUTDOWN_CAPACITY_ISOLATION.with(std::cell::Cell::get) {
        return None;
    }
    Some(
        shutdown_capacity_isolation_lock()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

#[cfg(test)]
pub(crate) fn process_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SESSION_ID: &str = "jobs-test-session";

    pub(super) struct SpawnBackgroundTestHookGuard;

    impl Drop for SpawnBackgroundTestHookGuard {
        fn drop(&mut self) {
            *spawn_background_test_hooks()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                SpawnBackgroundTestHooks::default();
        }
    }

    pub(super) fn install_spawn_background_test_hooks(
        hooks: SpawnBackgroundTestHooks,
    ) -> SpawnBackgroundTestHookGuard {
        *spawn_background_test_hooks()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
        SpawnBackgroundTestHookGuard
    }

    #[test]
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn spawn_background_test_hooks_are_scoped_to_the_configured_owner() {
        let _guard = process_test_guard();
        let after_initial = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let before_spawn = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let before_publication = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let after_publication = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some("hook-owner".to_string()),
            after_initial_owner_check: Some({
                let calls = Arc::clone(&after_initial);
                Arc::new(move || {
                    calls.fetch_add(1, Ordering::AcqRel);
                })
            }),
            before_os_spawn: Some({
                let calls = Arc::clone(&before_spawn);
                Arc::new(move || {
                    calls.fetch_add(1, Ordering::AcqRel);
                })
            }),
            before_registry_publication: Some({
                let calls = Arc::clone(&before_publication);
                Arc::new(move |_| {
                    calls.fetch_add(1, Ordering::AcqRel);
                })
            }),
            after_registry_publication: Some({
                let calls = Arc::clone(&after_publication);
                Arc::new(move |_| {
                    calls.fetch_add(1, Ordering::AcqRel);
                })
            }),
            fail_monitor_spawn: true,
            panic_monitor_after_start: true,
            before_native_registry_publication: None,
        });

        invoke_after_initial_owner_check_hook("foreign-owner");
        invoke_before_os_spawn_hook("foreign-owner");
        invoke_before_registry_publication_hook("foreign-owner", 1);
        invoke_after_registry_publication_hook("foreign-owner", "job-foreign");
        assert!(!monitor_spawn_failure_requested("foreign-owner"));
        assert!(!monitor_panic_requested("foreign-owner"));
        assert_eq!(after_initial.load(Ordering::Acquire), 0);
        assert_eq!(before_spawn.load(Ordering::Acquire), 0);
        assert_eq!(before_publication.load(Ordering::Acquire), 0);
        assert_eq!(after_publication.load(Ordering::Acquire), 0);

        invoke_after_initial_owner_check_hook("hook-owner");
        invoke_before_os_spawn_hook("hook-owner");
        invoke_before_registry_publication_hook("hook-owner", 1);
        invoke_after_registry_publication_hook("hook-owner", "job-owned");
        assert!(monitor_spawn_failure_requested("hook-owner"));
        assert!(monitor_panic_requested("hook-owner"));
        assert_eq!(after_initial.load(Ordering::Acquire), 1);
        assert_eq!(before_spawn.load(Ordering::Acquire), 1);
        assert_eq!(before_publication.load(Ordering::Acquire), 1);
        assert_eq!(after_publication.load(Ordering::Acquire), 1);
    }

    #[derive(Default)]
    pub(super) struct SpawnHookGate {
        state: Mutex<SpawnHookGateState>,
        changed: Condvar,
    }

    #[derive(Default)]
    struct SpawnHookGateState {
        entered: bool,
        released: bool,
        timed_out: bool,
    }

    // Guard scope is deliberate; these condvar helpers must hold their guards
    // across the wait, so tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    impl SpawnHookGate {
        pub(super) fn enter_and_wait(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.entered = true;
            self.changed.notify_all();
            let (mut state, timeout) = self
                .changed
                .wait_timeout_while(state, Duration::from_secs(2), |state| !state.released)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if timeout.timed_out() && !state.released {
                state.timed_out = true;
            }
        }

        pub(super) fn wait_until_entered(&self) {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (state, timeout) = self
                .changed
                .wait_timeout_while(state, Duration::from_secs(2), |state| !state.entered)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(
                state.entered && !timeout.timed_out(),
                "background spawn did not reach its race hook"
            );
        }

        pub(super) fn release(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.released = true;
            self.changed.notify_all();
        }

        pub(super) fn assert_not_timed_out(&self) {
            assert!(
                !self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .timed_out,
                "spawn race hook was not released within its test budget"
            );
        }
    }

    #[derive(Default)]
    struct CountedSpawnHookGate {
        state: Mutex<CountedSpawnHookGateState>,
        changed: Condvar,
    }

    #[derive(Default)]
    struct CountedSpawnHookGateState {
        entered: usize,
        release_permits: usize,
        timed_out: bool,
    }

    // Guard scope is deliberate; these condvar helpers must hold their guards
    // across the wait, so tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    impl CountedSpawnHookGate {
        fn enter_and_wait(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.entered += 1;
            self.changed.notify_all();
            let (mut state, timeout) = self
                .changed
                .wait_timeout_while(state, Duration::from_secs(2), |state| {
                    state.release_permits == 0
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if timeout.timed_out() && state.release_permits == 0 {
                state.timed_out = true;
            } else {
                state.release_permits -= 1;
            }
        }

        fn wait_until_entered(&self, expected: usize) {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (state, timeout) = self
                .changed
                .wait_timeout_while(state, Duration::from_secs(2), |state| {
                    state.entered < expected
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(
                state.entered >= expected && !timeout.timed_out(),
                "only {} of {expected} background spawns reached their race hook",
                state.entered
            );
        }

        fn release_one(&self) {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.release_permits += 1;
            self.changed.notify_one();
        }

        fn assert_not_timed_out(&self) {
            assert!(
                !self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .timed_out,
                "a counted background spawn hook timed out before release"
            );
        }
    }

    fn temp_root() -> PathBuf {
        static NEXT_ROOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let sequence = NEXT_ROOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("pi-jobs-test-{}-{sequence}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp root");
        dir
    }

    pub(super) fn synthetic_entry(
        id: &str,
        artifact_path: PathBuf,
        sequence: u64,
        process_live: bool,
    ) -> JobEntry {
        let file = std::fs::File::create(&artifact_path).expect("synthetic artifact");
        JobEntry {
            schema: JOB_SCHEMA,
            result: None,
            result_bytes: 0,
            owner_session_id: TEST_SESSION_ID.to_string(),
            hub_registry: None,
            scope_lifecycle: None,
            delivery: JobDelivery::Background,
            id: id.to_string(),
            command: "true".to_string(),
            started_at_ms: 1,
            sequence,
            settled_sequence: None,
            status: JobStatus::Running,
            exit_code: None,
            pid: process_live.then_some(123_456),
            artifact_path,
            artifact_cleanup: ArtifactCleanupOutcome {
                policy: ArtifactRetentionPolicy::Preserve.as_str().to_string(),
                removed_files: 0,
                reclaimed_bytes: 0,
            },
            tail: Arc::new(Mutex::new(TailBuffer::new(8))),
            artifact: Arc::new(Mutex::new(ArtifactSink::new(file, 16))),
            output_complete: false,
            cancel_requested: false,
            process_live,
            settled_snapshot: Arc::new(Mutex::new(None)),
            settled_notify: Arc::new(Notify::new()),
            cancel_deadline: Arc::new(CancelDeadline::new()),
        }
    }

    #[cfg(unix)]
    fn process_exists(pid: u32) -> bool {
        std::process::Command::new("/bin/kill")
            .args(["-0", &pid.to_string()])
            .status()
            .is_ok_and(|status| status.success())
    }

    fn wait_for_output(id: &str, marker: &str, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            let snapshot = wait(TEST_SESSION_ID, id, Duration::ZERO).expect("job snapshot");
            if snapshot.output_tail.contains(marker) {
                return;
            }
            assert!(Instant::now() < deadline, "job never emitted {marker:?}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn wait_for_path(path: &Path, timeout: Duration) {
        let started = Instant::now();
        while !path.exists() {
            assert!(
                started.elapsed() < timeout,
                "timed out waiting for {}",
                path.display()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn wait_for_launch_cleanup(owner: &str) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let cleaned = {
                let reg = registry().lock().expect("launch cleanup registry");
                !reg.owner_spawns_in_flight.contains_key(owner)
                    && !reg.jobs.values().any(|job| job.owner_session_id == owner)
            };
            if cleaned {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "abandoned launch must retire its admission and owned process"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[cfg(unix)]
    #[test]
    fn bash_tool_admission_yields_and_drop_prevents_dispatch() {
        use crate::tools::Tool;
        use std::future::Future;

        let _guard = process_test_guard();
        for background in [None, Some(true)] {
            let root = tempfile::tempdir().expect("isolated Bash workspace");
            let artifacts = root.path().join("artifacts");
            let owner_id = format!("async-bash-{}", uuid::Uuid::new_v4().simple());
            let actor = crate::agent_cx::AgentCx::for_request();
            let gate = Arc::new(SpawnHookGate::default());
            let hook_gate = Arc::clone(&gate);
            let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
                owner_session_id: Some(owner_id.clone()),
                after_initial_owner_check: Some(Arc::new(move || hook_gate.enter_and_wait())),
                ..SpawnBackgroundTestHooks::default()
            });
            let mut tool = crate::tools::BashTool::with_artifact_root(root.path(), &artifacts)
                .with_mediation(Some(crate::config::BashSettings {
                    persistent: Some(false),
                    pty: Some("off".to_string()),
                    ..Default::default()
                }));
            tool.bind_job_session_scope(JobSessionScope::fixed(&owner_id));
            let mut launch = Box::pin(actor.with_current(tool.execute(
                "async-admission",
                serde_json::json!({
                    "command": "printf forbidden > command-started",
                    "background": background,
                    "timeout": 0,
                }),
                None,
            )));
            let mut task = std::task::Context::from_waker(futures::task::noop_waker_ref());
            let yielded = launch.as_mut().poll(&mut task).is_pending();
            gate.wait_until_entered();
            drop(launch);
            gate.release();
            wait_for_launch_cleanup(&owner_id);
            assert!(
                yielded,
                "Bash admission must yield before slow setup completes"
            );
            gate.assert_not_timed_out();
            assert!(!root.path().join("command-started").exists());
            assert!(
                !artifacts.exists(),
                "dropped admission must stop before artifact I/O"
            );
            assert!(take_completion_notices(&owner_id).is_empty());
            assert!(
                !actor.is_cancel_requested(),
                "dropping one launch must not cancel its caller"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn async_shell_cancellation_retires_while_artifact_lock_remains_held() {
        use std::future::Future;
        use std::task::Poll;

        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("isolated job workspace");
        let jobs_dir = root.path().join("jobs");
        std::fs::create_dir_all(&jobs_dir).expect("artifact directory");
        let budget_lock = acquire_artifact_budget_lock(&jobs_dir, || Ok(())).expect("hold budget");
        let owner_id = format!("async-budget-{}", uuid::Uuid::new_v4().simple());
        let actor = crate::agent_cx::AgentCx::for_request();
        let gate = Arc::new(SpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner_id.clone()),
            after_initial_owner_check: Some(Arc::new(move || hook_gate.enter_and_wait())),
            ..SpawnBackgroundTestHooks::default()
        });
        let mut launch = Box::pin(actor.with_current(spawn_background_async(
            &owner_id,
            root.path(),
            Some("/bin/sh"),
            None,
            "printf forbidden > command-started",
            Some(5),
            Some(root.path()),
        )));
        let mut task = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(launch.as_mut().poll(&mut task).is_pending());
        gate.wait_until_entered();
        gate.release();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if matches!(
                lifecycle_lock().try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "worker did not enter artifact admission"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        actor.cancel_with(
            asupersync::types::CancelKind::User,
            Some("cancel blocked launch"),
        );
        let error = match launch.as_mut().poll(&mut task) {
            Poll::Ready(Err(error)) => error,
            _ => {
                panic!(
                    "owner cancellation must wake admission without releasing the filesystem lock"
                )
            }
        };
        assert!(error.to_string().contains("PI_JOBS_CANCELLED"), "{error}");
        drop(launch);
        wait_for_launch_cleanup(&owner_id);
        gate.assert_not_timed_out();
        assert!(!root.path().join("command-started").exists());
        assert!(take_completion_notices(&owner_id).is_empty());
        drop(budget_lock);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn abandoned_async_shell_handoffs_reap_and_suppress_notices() {
        use std::future::Future;

        let _guard = process_test_guard();
        for queued_result in [false, true] {
            let root = tempfile::tempdir().expect("isolated job workspace");
            let owner_id = format!("async-handoff-{}", uuid::Uuid::new_v4().simple());
            let gate = Arc::new(SpawnHookGate::default());
            let hook_gate = Arc::clone(&gate);
            let pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let hook_pid = Arc::clone(&pid);
            let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
                owner_session_id: Some(owner_id.clone()),
                after_registry_publication: Some(Arc::new(move |id| {
                    hook_pid.store(
                        registry().lock().expect("published child").jobs[id]
                            .pid
                            .expect("live PID"),
                        Ordering::Release,
                    );
                    hook_gate.enter_and_wait();
                })),
                ..SpawnBackgroundTestHooks::default()
            });
            let wakes = Arc::new(WaitWakeCounter::default());
            let waker = std::task::Waker::from(Arc::clone(&wakes));
            let mut task = std::task::Context::from_waker(&waker);
            let mut launch = Box::pin(spawn_background_async(
                &owner_id,
                root.path(),
                Some("/bin/sh"),
                None,
                "sleep 300",
                Some(300),
                Some(root.path()),
            ));
            assert!(launch.as_mut().poll(&mut task).is_pending());
            gate.wait_until_entered();
            if queued_result {
                gate.release();
                let deadline = Instant::now() + Duration::from_secs(2);
                while wakes.0.load(Ordering::SeqCst) == 0 {
                    assert!(
                        Instant::now() < deadline,
                        "worker did not queue its owned result"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                // Never poll the ready receiver. Drop must retire its queued
                // ForegroundJob, not leave an inaccessible background process.
                drop(launch);
            } else {
                drop(launch);
                gate.release();
            }
            wait_for_launch_cleanup(&owner_id);
            gate.assert_not_timed_out();
            let pid = pid.load(Ordering::Acquire);
            assert_ne!(pid, 0, "the race must exercise an actual OS child");
            let error = std::fs::metadata(format!("/proc/{pid}"))
                .expect_err("abandoned child must be killed and reaped");
            assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
            assert!(take_completion_notices(&owner_id).is_empty());
        }
    }

    #[test]
    fn async_admission_reserves_capacity_before_starting_workers() {
        use std::future::Future;
        use std::task::Poll;

        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("isolated job workspace");
        let owner_id = format!("async-capacity-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(CountedSpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner_id.clone()),
            after_initial_owner_check: Some(Arc::new(move || hook_gate.enter_and_wait())),
            ..SpawnBackgroundTestHooks::default()
        });
        let mut task = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut launches = Vec::new();
        for _ in 0..MAX_CONCURRENT_JOBS {
            let mut launch = Box::pin(spawn_background_async(
                &owner_id,
                root.path(),
                None,
                None,
                "true",
                Some(5),
                Some(root.path()),
            ));
            assert!(launch.as_mut().poll(&mut task).is_pending());
            launches.push(launch);
        }
        gate.wait_until_entered(MAX_CONCURRENT_JOBS);
        let mut excess = Box::pin(spawn_background_async(
            &owner_id,
            root.path(),
            None,
            None,
            "true",
            Some(5),
            Some(root.path()),
        ));
        let rejected = matches!(excess.as_mut().poll(&mut task), Poll::Ready(Err(error))
            if error.to_string().contains("PI_JOBS_AT_CAPACITY"));
        drop(excess);
        drop(launches);
        for _ in 0..MAX_CONCURRENT_JOBS {
            gate.release_one();
        }
        wait_for_launch_cleanup(&owner_id);
        assert!(
            rejected,
            "the ninth admission must not allocate a waiting worker"
        );
        gate.assert_not_timed_out();
        assert_eq!(registry().lock().expect("released slots").starting_jobs, 0);
        assert!(!root.path().join("jobs").exists());
    }

    #[test]
    fn explicit_background_handoff_retains_completed_jobs_and_rejects_stale_owners() {
        let _guard = process_test_guard();
        for shutdown_first in [false, true] {
            let root = tempfile::tempdir().expect("isolated job workspace");
            let owner_id = format!("async-completed-{}", uuid::Uuid::new_v4().simple());
            let (job, admission) = futures::executor::block_on(spawn_managed_async(
                &owner_id,
                root.path(),
                None,
                None,
                "printf complete",
                Some(5),
                Some(root.path()),
                None,
            ))
            .expect("admit guarded command");
            let id = job.handle.id.clone();
            let settled = wait_with_handle(&job.handle, Duration::from_secs(10))
                .expect("command completed before handoff");
            assert_eq!(settled.status, "exited");
            assert!(list(&owner_id).expect("unpublished jobs").is_empty());
            assert!(take_completion_notices(&owner_id).is_empty());
            if shutdown_first {
                SessionShutdownAttempt::begin(&owner_id)
                    .expect("owner shutdown fence")
                    .finish_success()
                    .expect("completed empty shutdown");
                let error = job
                    .publish_background(admission.generation())
                    .expect_err("a completed shutdown must invalidate the pending handoff");
                assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING"));
                assert!(take_completion_notices(&owner_id).is_empty());
                assert!(
                    !registry()
                        .lock()
                        .expect("discarded job")
                        .jobs
                        .contains_key(&id)
                );
            } else {
                let published = job
                    .publish_background(admission.generation())
                    .expect("publish explicit background completion");
                assert_eq!(published.status, "exited");
                assert_eq!(published.output_tail, "complete");
                assert_eq!(list(&owner_id).expect("retained completed job").len(), 1);
                assert_eq!(take_completion_notices(&owner_id).len(), 1);
                assert!(take_completion_notices(&owner_id).is_empty());
                registry().lock().expect("test cleanup").jobs.remove(&id);
            }
        }
    }

    #[cfg(unix)]
    fn expect_refused_shell_launch(owner_session_id: &str, result: Result<JobSnapshot>) -> Error {
        match result {
            Err(error) => error,
            Ok(job) => {
                // A mutation must fail without leaving its unexpected child
                // or completion notice behind for another test.
                let _ = cancel(owner_session_id, &job.id);
                let _ = wait(owner_session_id, &job.id, Duration::from_secs(10));
                let _ = take_completion_notices(owner_session_id);
                panic!("refused invocation unexpectedly launched job {}", job.id);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn shell_jobs_reject_restricted_and_cancelled_owners_before_artifact_io() {
        use crate::agent_cx::AgentCx;
        type WithoutSpawn = asupersync::cx::cap::CapSet<false, true, true, true, true>;
        type WithoutIo = asupersync::cx::cap::CapSet<true, true, true, false, true>;

        let _guard = process_test_guard();
        let no_spawn = {
            let restricted = asupersync::Cx::for_request().restrict::<WithoutSpawn>();
            let _current = restricted.set_current_restricted();
            AgentCx::for_current_or_request()
        };
        let no_io = {
            let restricted = asupersync::Cx::for_request().restrict::<WithoutIo>();
            let _current = restricted.set_current_restricted();
            AgentCx::for_current_or_request()
        };
        let cancelled = AgentCx::for_request();
        cancelled.cancel_with(
            asupersync::types::CancelKind::User,
            Some("cancelled before shell admission"),
        );
        for (actor, code) in [
            (no_spawn, "PI_BASH_PERMISSION"),
            (no_io, "PI_BASH_PERMISSION"),
            (cancelled, "PI_JOBS_CANCELLED"),
        ] {
            let root = tempfile::tempdir().expect("isolated shell workspace");
            let artifacts = root.path().join("artifacts");
            let owner = format!("shell-denied-{}", uuid::Uuid::new_v4().simple());
            let _current = actor.cx().clone().set_current_restricted();
            let error = expect_refused_shell_launch(
                &owner,
                spawn_background(
                    &owner,
                    root.path(),
                    Some("/bin/sh"),
                    None,
                    "printf forbidden > command-started",
                    Some(5),
                    Some(&artifacts),
                ),
            );
            assert!(error.to_string().contains(code), "{error}");
            assert!(!root.path().join("command-started").exists());
            assert!(!artifacts.exists(), "refusal must precede artifact setup");
            assert!(list(&owner).expect("owner listing").is_empty());
            assert!(!has_pending_work(&owner).expect("owner admission state"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn shell_job_dispatch_supports_unscoped_and_timerless_callers() {
        use crate::agent_cx::AgentCx;
        type WithoutTimer = asupersync::cx::cap::CapSet<true, false, true, true, true>;

        let _guard = process_test_guard();
        let _unscoped = asupersync::Cx::set_current(None);
        let no_timer = {
            let restricted = asupersync::Cx::for_request().restrict::<WithoutTimer>();
            let _current = restricted.set_current_restricted();
            AgentCx::for_current_or_request()
        };
        assert!(asupersync::Cx::current().is_none());
        assert!(!no_timer.capabilities().time);
        for actor in [None, Some(no_timer)] {
            let root = tempfile::tempdir().expect("isolated shell workspace");
            let owner = format!("shell-allowed-{}", uuid::Uuid::new_v4().simple());
            let _current = actor
                .as_ref()
                .map(|actor| actor.cx().clone().set_current_restricted());
            let job = spawn_background(
                &owner,
                root.path(),
                Some("/bin/sh"),
                None,
                "printf allowed > command-started",
                Some(5),
                Some(root.path()),
            )
            .expect("synchronous dispatch needs I/O and spawn, not an async timer");
            let settled = wait(&owner, &job.id, Duration::from_secs(10))
                .expect("monitor settles admitted command");
            assert_eq!(settled.status, "exited");
            assert_eq!(settled.exit_code, Some(0));
            assert_eq!(
                std::fs::read(root.path().join("command-started")).expect("command marker"),
                b"allowed"
            );
            assert_eq!(take_completion_notices(&owner).len(), 1);
            assert!(!has_pending_work(&owner).expect("owner finished"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn shell_job_cancellation_during_setup_prevents_os_spawn() {
        use crate::agent_cx::AgentCx;

        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("isolated shell workspace");
        let owner = format!("shell-cancel-pre-spawn-{}", uuid::Uuid::new_v4().simple());
        let actor = AgentCx::for_request();
        let hook_actor = actor.clone();
        let reached_publication = Arc::new(AtomicBool::new(false));
        let observed_publication = Arc::clone(&reached_publication);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            before_os_spawn: Some(Arc::new(move || {
                hook_actor.cancel_with(
                    asupersync::types::CancelKind::User,
                    Some("cancelled while preparing shell artifacts"),
                );
            })),
            before_registry_publication: Some(Arc::new(move |_| {
                observed_publication.store(true, Ordering::Release);
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let _current = actor.cx().clone().set_current_restricted();
        let error = expect_refused_shell_launch(
            &owner,
            spawn_background(
                &owner,
                root.path(),
                Some("/bin/sh"),
                None,
                "printf forbidden > command-started",
                Some(5),
                Some(root.path()),
            ),
        );
        assert!(error.to_string().contains("PI_JOBS_CANCELLED"), "{error}");
        assert!(!reached_publication.load(Ordering::Acquire));
        assert!(!root.path().join("command-started").exists());
        assert!(list(&owner).expect("owner listing").is_empty());
        assert!(take_completion_notices(&owner).is_empty());
        assert!(!has_pending_work(&owner).expect("spawn capture was retired"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shell_job_cancellation_after_spawn_reaps_before_returning_refusal() {
        use crate::agent_cx::AgentCx;

        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("isolated shell workspace");
        let owner = format!("shell-cancel-post-spawn-{}", uuid::Uuid::new_v4().simple());
        let actor = AgentCx::for_request();
        let hook_actor = actor.clone();
        let marker = root.path().join("command-started");
        let hook_marker = marker.clone();
        let spawned_pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let observed_pid = Arc::clone(&spawned_pid);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            before_registry_publication: Some(Arc::new(move |pid| {
                observed_pid.store(pid, Ordering::Release);
                wait_for_path(&hook_marker, Duration::from_secs(10));
                assert!(
                    PathBuf::from(format!("/proc/{pid}")).is_dir(),
                    "the process probe must observe the live fixture before cancellation"
                );
                hook_actor.cancel_with(
                    asupersync::types::CancelKind::User,
                    Some("cancelled after the OS process started"),
                );
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let _current = actor.cx().clone().set_current_restricted();
        let error = expect_refused_shell_launch(
            &owner,
            spawn_background(
                &owner,
                root.path(),
                Some("/bin/sh"),
                None,
                "printf started > command-started; exec sleep 300",
                Some(300),
                Some(root.path()),
            ),
        );
        assert!(error.to_string().contains("PI_JOBS_CANCELLED"), "{error}");
        assert_eq!(
            std::fs::read(&marker).expect("real process marker"),
            b"started"
        );
        let pid = spawned_pid.load(Ordering::Acquire);
        assert_ne!(pid, 0);
        let probe = std::fs::metadata(format!("/proc/{pid}"))
            .expect_err("the rejected child must be reaped, not left running or zombied");
        assert_eq!(probe.kind(), std::io::ErrorKind::NotFound);
        assert!(list(&owner).expect("owner listing").is_empty());
        assert!(take_completion_notices(&owner).is_empty());
        assert!(!has_pending_work(&owner).expect("spawn capture was retired"));
    }

    #[test]
    fn tail_buffer_keeps_last_bytes() {
        let mut tail = TailBuffer::new(8);
        tail.push(b"hello ");
        tail.push(b"world!");
        // "hello world!" is 12 bytes; the tail retains the last 8.
        assert_eq!(tail.text(), "o world!");
    }

    #[test]
    fn completion_excerpt_keeps_most_recent_characters() {
        let text = format!("{}LATEST", "x".repeat(5000));
        let excerpt = last_chars(&text, 4096);
        assert_eq!(excerpt.chars().count(), 4096);
        assert!(excerpt.ends_with("LATEST"));
    }

    #[test]
    fn artifact_sink_caps_bytes_and_reports_write_errors() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("artifact.log");
        let file = std::fs::File::create(&path).expect("create artifact");
        let mut sink = ArtifactSink::new(file, 4);
        sink.write(b"abcdef");
        assert_eq!(sink.bytes_written, 4);
        assert!(sink.truncated);
        assert!(sink.write_error.is_none());
        assert_eq!(std::fs::metadata(&path).expect("metadata").len(), 4);

        let read_only = std::fs::File::open(&path).expect("open read-only");
        let mut failing = ArtifactSink::new(read_only, 8);
        failing.write(b"x");
        assert!(failing.write_error.is_some());
        failing.write(b"ignored after first failure");
        assert_eq!(failing.bytes_written, 0);

        sink.seal();
        assert!(sink.file.is_none(), "settlement must close the artifact fd");
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)] // Keep contention through cancellation.
    fn sealed_pump_joins_while_output_tail_remains_locked() {
        const OUTPUT: &[u8] = b"buffered output before cancellation";
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("contended-pump.log");
        let file = std::fs::File::create(&path).expect("pump artifact");
        let artifact = Arc::new(Mutex::new(ArtifactSink::new(file, 64)));
        let tail = Arc::new(Mutex::new(TailBuffer::new(64)));
        let sealed = Arc::new(AtomicBool::new(false));
        let tail_guard = tail.lock().expect("hold output tail");
        let pump_artifact = Arc::clone(&artifact);
        let pump_tail = Arc::clone(&tail);
        let pump_sealed = Arc::clone(&sealed);
        let mut pump = Some(std::thread::spawn(move || {
            pump_job_stream(
                std::io::Cursor::new(OUTPUT),
                &pump_artifact,
                &pump_tail,
                &pump_sealed,
            )
        }));

        // Artifact publication proves the real pump passed its post-read seal
        // check. It must now acquire the tail mutex before it can observe EOF;
        // sealing before the read would not exercise the original deadlock.
        let deadline = Instant::now() + Duration::from_secs(2);
        let artifact_written = loop {
            if artifact
                .try_lock()
                .is_ok_and(|sink| sink.bytes_written == OUTPUT.len())
            {
                break true;
            }
            if Instant::now() >= deadline {
                break false;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        sealed.store(true, Ordering::Release);
        let joined_while_locked = finish_pump(&mut pump, Instant::now() + Duration::from_secs(2));

        // Always release contention and reap the worker before assertions, so
        // the old blocking implementation fails without leaking a test thread.
        drop(tail_guard);
        let cleaned_up = finish_pump(&mut pump, Instant::now() + Duration::from_secs(2));
        assert!(
            artifact_written,
            "the pump must consume and persist its input"
        );
        assert!(cleaned_up, "the pump must stop after test cleanup");
        assert!(
            joined_while_locked,
            "sealing must join the pump without waiting for the output-state mutex"
        );
        assert!(pump.is_none());
        assert!(
            tail.lock().expect("output tail").text().is_empty(),
            "a sealed pump must not publish its buffered chunk after contention clears"
        );
        assert_eq!(std::fs::read(&path).expect("artifact output"), OUTPUT);
    }

    #[cfg(unix)]
    #[test]
    fn sealed_nonblocking_pipe_pump_joins_while_writer_remains_open() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let mut child = std::process::Command::new("/bin/sh")
            .args(["-c", "sleep 30"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("pipe-holder child");
        let stdout = child.stdout.take().expect("child stdout");
        prepare_job_stream(&stdout).expect("nonblocking child pipe");
        let artifact_file =
            std::fs::File::create(temp.path().join("pump.log")).expect("pump artifact");
        let artifact = Arc::new(Mutex::new(ArtifactSink::new(artifact_file, 64)));
        let tail = Arc::new(Mutex::new(TailBuffer::new(64)));
        let sealed = Arc::new(AtomicBool::new(false));
        let pump_artifact = Arc::clone(&artifact);
        let pump_tail = Arc::clone(&tail);
        let pump_sealed = Arc::clone(&sealed);
        let pump = std::thread::spawn(move || {
            pump_job_stream(stdout, &pump_artifact, &pump_tail, &pump_sealed)
        });
        std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL.saturating_mul(2));
        assert!(
            !pump.is_finished(),
            "an open writer with no data must keep an unsealed pump pending"
        );

        sealed.store(true, Ordering::Release);
        let mut pump = Some(pump);
        let joined = finish_pump(
            &mut pump,
            Instant::now() + OUTPUT_PUMP_POLL_INTERVAL.saturating_mul(10),
        );
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            joined,
            "sealing must stop and join the reader even while the writer remains open"
        );
        assert!(pump.is_none());
    }

    #[cfg(windows)]
    fn assert_windows_pipe_bytes(reader: &mut windows_job_pipe::Reader, expected: &[u8]) {
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut received = vec![0; expected.len()];
        let mut count = 0;
        while count < received.len() && Instant::now() < deadline {
            match reader.read(&mut received[count..]) {
                Ok(0) => panic!("an open writer must not produce EOF"),
                Ok(bytes) => count += bytes,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(error) => panic!("read Windows job pipe: {error}"),
            }
        }
        assert_eq!(&received[..count], expected);
    }

    #[cfg(windows)]
    fn assert_windows_pipe_writer_closed(writer: &mut std::fs::File) {
        // Every probe fits in the pipe's 64 KiB buffer even if a cancelled
        // read leaked its completion-owned Arc. Only server-handle retirement
        // makes this retained client observe a broken pipe.
        for _ in 0..64 {
            match writer.write(b"x") {
                Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => return,
                Ok(1) => std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL),
                result => panic!("unexpected pipe retirement probe: {result:?}"),
            }
        }
        panic!("cancelled reader retained its Windows server handle");
    }

    #[cfg(windows)]
    #[test]
    fn windows_job_pipe_distinguishes_idle_data_and_eof() {
        let _guard = process_test_guard();
        let (mut reader, mut writer) = windows_job_pipe::pair().expect("Windows job pipe");
        let mut byte = [0];
        assert_eq!(
            reader.read(&mut byte).expect_err("idle pipe").kind(),
            std::io::ErrorKind::WouldBlock
        );
        writer.write_all(b"first").expect("first output");
        assert_windows_pipe_bytes(&mut reader, b"first");
        assert_eq!(
            reader.read(&mut byte).expect_err("idle gap").kind(),
            std::io::ErrorKind::WouldBlock
        );
        writer.write_all(b"second").expect("second output");
        assert_windows_pipe_bytes(&mut reader, b"second");
        drop(writer);

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match reader.read(&mut byte) {
                Ok(0) => break,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "closed writer must produce EOF");
                }
                result => panic!("unexpected result after writer closed: {result:?}"),
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_sealed_pipe_pump_joins_and_closes_server_with_writer_held() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("pump.log");
        let file = std::fs::File::create(&path).expect("pump artifact");
        let artifact = Arc::new(Mutex::new(ArtifactSink::new(file, 64)));
        let tail = Arc::new(Mutex::new(TailBuffer::new(64)));
        let sealed = Arc::new(AtomicBool::new(false));
        let (reader, mut writer) = windows_job_pipe::pair().expect("Windows job pipe");
        let pump_artifact = Arc::clone(&artifact);
        let pump_tail = Arc::clone(&tail);
        let pump_sealed = Arc::clone(&sealed);
        let mut pump = Some(std::thread::spawn(move || {
            pump_job_stream(reader, &pump_artifact, &pump_tail, &pump_sealed)
        }));
        writer
            .write_all(&[b'b'; 128])
            .expect("output beyond artifact cap");
        writer.write_all(b"before-seal").expect("final output");
        let deadline = Instant::now() + Duration::from_secs(2);
        while !tail.lock().expect("tail").text().ends_with("before-seal") {
            assert!(Instant::now() < deadline, "pump must consume output");
            std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL);
        }
        assert!(
            !pump.as_ref().expect("live pump").is_finished(),
            "an open writer must leave an unsealed pump pending"
        );
        let tail_before = tail.lock().expect("tail").text();
        let bytes_before = std::fs::read(&path).expect("artifact bytes");
        assert_eq!(bytes_before.len(), 64);
        assert!(artifact.lock().expect("artifact").truncated);

        sealed.store(true, Ordering::Release);
        assert!(
            finish_pump(&mut pump, Instant::now() + OUTPUT_DRAIN_GRACE),
            "sealing must join the pump while its writer remains open"
        );
        assert!(pump.is_none());
        assert_windows_pipe_writer_closed(&mut writer);
        assert_eq!(tail.lock().expect("tail").text(), tail_before);
        assert_eq!(
            std::fs::read(&path).expect("settled artifact"),
            bytes_before
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_repeated_pipe_cancellation_retires_handles_with_writers_held() {
        let _guard = process_test_guard();
        let mut writers = Vec::new();
        for attempt in 0..32 {
            let (mut reader, mut writer) = windows_job_pipe::pair().expect("Windows job pipe");
            let result = if attempt % 2 == 0 {
                reader.try_read(&mut [0])
            } else {
                reader.read(&mut [0])
            };
            assert_eq!(
                result.expect_err("pending read").kind(),
                std::io::ErrorKind::WouldBlock
            );
            drop(reader);
            assert_windows_pipe_writer_closed(&mut writer);
            writers.push(writer);
        }
        assert_eq!(
            writers.len(),
            32,
            "writers stayed open across every retirement"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_job_pipe_output_child() {
        if std::env::var_os("PI_JOBS_WINDOWS_PIPE_CHILD").is_none() {
            return;
        }
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(&[b'o'; 32 * 1024])
            .expect("child stdout burst");
        stdout
            .write_all(b"stdout-finished\n")
            .expect("stdout marker");
        stdout.flush().expect("flush stdout");
        let mut stderr = std::io::stderr().lock();
        stderr
            .write_all(&[b'e'; 32 * 1024])
            .expect("child stderr burst");
        stderr
            .write_all(b"stderr-finished\n")
            .expect("stderr marker");
        stderr.flush().expect("flush stderr");
    }

    #[cfg(windows)]
    #[test]
    fn windows_configured_child_pipes_drain_both_streams_to_eof() {
        let _guard = process_test_guard();
        let mut command = std::process::Command::new(std::env::current_exe().expect("test binary"));
        command
            .args([
                "--exact",
                "jobs::tests::windows_job_pipe_output_child",
                "--nocapture",
            ])
            .env("PI_JOBS_WINDOWS_PIPE_CHILD", "1")
            .stdin(std::process::Stdio::null());
        let (mut stdout, mut stderr) =
            windows_job_pipe::configure(&mut command).expect("configure child output");
        let child = crate::tools::spawn_command_with_job_discipline(&mut command)
            .expect("spawn child with Windows Job discipline");
        // Command retains the parent writer copies for reuse. Match the
        // production handoff so EOF proves that these copies were disposed.
        drop(command);
        let pid = child.id();
        let mut child = BackgroundChild::new(child);
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();
        let mut stdout_eof = false;
        let mut stderr_eof = false;
        let mut buffer = [0; 8192];
        let deadline = Instant::now() + Duration::from_secs(5);
        while !(stdout_eof && stderr_eof) && Instant::now() < deadline {
            for (reader, bytes, eof) in [
                (&mut stdout, &mut stdout_bytes, &mut stdout_eof),
                (&mut stderr, &mut stderr_bytes, &mut stderr_eof),
            ] {
                if *eof {
                    continue;
                }
                match reader.read(&mut buffer) {
                    Ok(0) => *eof = true,
                    Ok(count) => bytes.extend_from_slice(&buffer[..count]),
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(error) => panic!("read configured child output: {error}"),
                }
            }
        }
        let status = loop {
            if let Some(status) = child.try_wait().expect("reap output child") {
                crate::tools::terminate_reaped_child_discipline(pid);
                child.disarm();
                break Some(status);
            }
            if Instant::now() >= deadline {
                let _ = child.kill_and_wait();
                break None;
            }
            std::thread::sleep(OUTPUT_PUMP_POLL_INTERVAL);
        };
        assert!(
            status.is_some_and(|status| status.success()),
            "child must exit successfully"
        );
        assert!(
            stdout_eof && stderr_eof,
            "both child streams must reach actual EOF"
        );
        let stdout_text = String::from_utf8(stdout_bytes).expect("stdout UTF-8");
        let stderr_text = String::from_utf8(stderr_bytes).expect("stderr UTF-8");
        assert!(stdout_text.contains(&format!("{}stdout-finished\n", "o".repeat(32 * 1024))));
        assert!(!stdout_text.contains("stderr-finished"));
        assert_eq!(
            stderr_text,
            format!("{}stderr-finished\n", "e".repeat(32 * 1024))
        );
    }

    #[cfg(unix)]
    #[test]
    fn artifact_creation_is_exclusive_and_does_not_follow_symlinks() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().expect("tempdir");
        let jobs_dir = temp.path().join("jobs");
        std::fs::create_dir_all(&jobs_dir).expect("jobs dir");
        let victim = temp.path().join("victim.txt");
        std::fs::write(&victim, "preserve-me").expect("victim");
        symlink(&victim, jobs_dir.join("job-planted.log")).expect("planted symlink");

        let error = create_job_artifact(&jobs_dir, "job-planted")
            .expect_err("create_new must refuse an existing symlink");
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read_to_string(&victim).expect("victim remains readable"),
            "preserve-me"
        );
    }

    #[cfg(unix)]
    #[test]
    fn artifact_budget_lock_does_not_follow_symlinks() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().expect("tempdir");
        let jobs_dir = temp.path().join("jobs");
        std::fs::create_dir_all(&jobs_dir).expect("jobs dir");
        let victim = temp.path().join("victim.txt");
        std::fs::write(&victim, "preserve-me").expect("victim");
        symlink(&victim, jobs_dir.join(".artifact-budget.lock")).expect("planted symlink");

        let error = acquire_artifact_budget_lock(&jobs_dir, || Ok(()))
            .expect_err("NOFOLLOW must reject a planted budget-lock symlink");
        assert!(error.to_string().contains("artifact budget lock"));
        assert_eq!(
            std::fs::read_to_string(&victim).expect("victim remains readable"),
            "preserve-me"
        );
    }

    #[test]
    fn artifact_budget_lock_cancellation_returns_while_the_holder_keeps_its_lock() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let holder = acquire_artifact_budget_lock(directory.path(), || Ok(()))
            .expect("hold the artifact budget lock");
        let path = directory.path().join(".artifact-budget.lock");
        let waiter = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("independent waiting handle");
        let owner = crate::agent_cx::AgentCx::for_request();
        let worker_owner = owner.clone();
        let (contended, entered) = std::sync::mpsc::sync_channel(1);
        let (completed, completion) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let calls = std::sync::atomic::AtomicUsize::new(0);
            let result = wait_for_artifact_budget_lock(
                waiter,
                || {
                    if calls.fetch_add(1, Ordering::AcqRel) == 1 {
                        // A second checkpoint requires an unsuccessful lock
                        // attempt, not just a scheduling delay.
                        contended.send(()).expect("announce lock contention");
                    }
                    worker_owner
                        .checkpoint()
                        .map_err(|_| shell_job_cancelled_error())
                },
                ARTIFACT_LOCK_WAIT_TIMEOUT,
            )
            .map(drop)
            .map_err(|error| error.to_string());
            let _ = completed.send(result.clone());
            result
        });
        let did_contend = entered.recv_timeout(Duration::from_secs(3));
        owner.cancel_with(
            asupersync::types::CancelKind::User,
            Some("cancel a contended artifact admission"),
        );
        let before_release = completion.recv_timeout(Duration::from_secs(3));
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("lock ownership probe");
        let holder_still_owned = matches!(
            fs4::FileExt::try_lock(&probe),
            Err(fs4::TryLockError::WouldBlock)
        );
        // Release and join before asserting, including when a mutation uses
        // a blocking lock call and the waiter did not observe cancellation.
        drop(holder);
        let joined = worker.join().expect("artifact lock waiter");
        assert!(did_contend.is_ok(), "waiter must encounter the held lock");
        assert!(
            matches!(before_release, Ok(Err(ref error)) if error.contains("PI_JOBS_CANCELLED")),
            "cancellation must return before the holder releases its lock: {before_release:?}"
        );
        assert!(joined.is_err());
        assert!(
            holder_still_owned,
            "cancelling a waiter cannot unlock its peer"
        );
        let next = acquire_artifact_budget_lock(directory.path(), || Ok(()))
            .expect("subsequent admission can acquire the released lock");
        assert!(matches!(
            fs4::FileExt::try_lock(&probe),
            Err(fs4::TryLockError::WouldBlock)
        ));
        drop(next);
        fs4::FileExt::try_lock(&probe).expect("last successful owner released its lock");
    }

    #[test]
    fn artifact_budget_lock_timeout_does_not_wait_for_the_holder_to_exit() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let holder = acquire_artifact_budget_lock(directory.path(), || Ok(()))
            .expect("hold the artifact budget lock");
        let waiter = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(directory.path().join(".artifact-budget.lock"))
            .expect("independent waiting handle");
        let (completed, completion) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let result =
                wait_for_artifact_budget_lock(waiter, || Ok(()), Duration::from_millis(40))
                    .map(drop)
                    .map_err(|error| error.to_string());
            let _ = completed.send(result.clone());
            result
        });
        let before_release = completion.recv_timeout(Duration::from_secs(3));
        drop(holder);
        let joined = worker.join().expect("artifact timeout waiter");
        assert!(
            matches!(before_release, Ok(Err(ref error)) if error.contains("PI_JOBS_ARTIFACT_LOCK_TIMEOUT")),
            "admission deadline must expire while the peer owns its lock: {before_release:?}"
        );
        assert!(joined.is_err());
        acquire_artifact_budget_lock(directory.path(), || Ok(()))
            .expect("timed out waiter leaves no lock behind");
    }

    #[cfg(unix)]
    #[test]
    fn cancelled_artifact_admission_releases_lifecycle_for_other_sessions() {
        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("blocked job artifact root");
        let jobs_dir = root.path().join("jobs");
        std::fs::create_dir_all(&jobs_dir).expect("jobs directory");
        let holder = acquire_artifact_budget_lock(&jobs_dir, || Ok(()))
            .expect("hold shared artifact budget");
        let owner_session_id = format!("blocked-job-{}", uuid::Uuid::new_v4().simple());
        let worker_session_id = owner_session_id.clone();
        let owner = crate::agent_cx::AgentCx::for_request();
        let worker_owner = owner.clone();
        let worker_root = root.path().to_path_buf();
        let baseline_starting = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .starting_jobs;
        let (completed, completion) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let _owner = worker_owner.cx().clone().set_current_restricted();
            let result = spawn_background(
                &worker_session_id,
                &worker_root,
                None,
                None,
                "printf should-not-launch",
                Some(30),
                Some(&worker_root),
            )
            .map(|snapshot| snapshot.id)
            .map_err(|error| error.to_string());
            let _ = completed.send(result.clone());
            result
        });
        let observe_deadline = Instant::now() + Duration::from_secs(3);
        let mut reserved = false;
        while !worker.is_finished() && Instant::now() < observe_deadline {
            reserved = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .starting_jobs
                > baseline_starting;
            if reserved {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        owner.cancel_with(
            asupersync::types::CancelKind::User,
            Some("cancel shell admission behind a peer lock"),
        );
        let before_release = completion.recv_timeout(Duration::from_secs(3));
        // Exercise another real admission while the original artifact lock
        // remains held. It must regain both the lifecycle lane and job slot.
        let sibling = if matches!(&before_release, Ok(Err(_))) {
            let sibling_root = tempfile::tempdir().expect("sibling artifact root");
            Some(
                spawn_background(
                    "artifact-lock-sibling",
                    sibling_root.path(),
                    None,
                    None,
                    "printf sibling-launched",
                    Some(30),
                    Some(sibling_root.path()),
                )
                .and_then(|snapshot| {
                    wait(
                        "artifact-lock-sibling",
                        &snapshot.id,
                        Duration::from_secs(10),
                    )
                }),
            )
        } else {
            None
        };
        // Never leave a failed regression waiting forever in flock.
        drop(holder);
        let joined = worker.join().expect("blocked shell admission");
        assert!(
            reserved,
            "the launch must reserve capacity before cancellation"
        );
        assert!(
            matches!(&before_release, Ok(Err(_))),
            "cancellation must refuse launch without releasing the peer lock: {before_release:?}"
        );
        assert!(joined.is_err());
        assert!(
            list(&owner_session_id)
                .expect("cancelled owner jobs")
                .is_empty()
        );
        assert!(take_completion_notices(&owner_session_id).is_empty());
        let sibling = sibling
            .expect("sibling admission attempted")
            .expect("sibling job");
        assert_eq!(sibling.status, "exited");
        assert!(sibling.output_tail.contains("sibling-launched"));
        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .starting_jobs,
            baseline_starting
        );
    }

    #[test]
    fn aggregate_artifact_budget_refuses_bytes_and_entries() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(temp.path().join("one.log"), b"12345").expect("first artifact");
        let bytes_error = ensure_artifact_budget(temp.path(), 4, 10)
            .expect_err("stored bytes above the budget must refuse new jobs");
        assert!(
            bytes_error
                .to_string()
                .contains("PI_JOBS_ARTIFACT_CAPACITY")
        );

        std::fs::write(temp.path().join("two.log"), b"").expect("second artifact");
        let entries_error = ensure_artifact_budget(temp.path(), u64::MAX, 2)
            .expect_err("entry count at the budget must refuse new jobs");
        assert!(
            entries_error
                .to_string()
                .contains("PI_JOBS_ARTIFACT_CAPACITY")
        );
    }

    #[test]
    fn artifact_budget_counts_growth_before_the_writer_seals() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let (path, file) =
            create_job_artifact(temp.path(), "job-growing").expect("create and reserve artifact");
        let scanned_metadata = std::fs::symlink_metadata(&path).expect("initial metadata");
        assert_eq!(scanned_metadata.len(), 0);

        // Reproduce the scan/write/seal interleaving without scheduler timing:
        // the scanner retains its old metadata while the real sink grows and
        // releases the lock before per-file accounting resumes.
        let mut sink = ArtifactSink::new(file, MAX_ARTIFACT_BYTES);
        sink.write(b"final output");
        assert!(sink.write_error.is_none());
        sink.seal();
        let final_bytes = std::fs::metadata(&path).expect("final metadata").len();
        assert!(final_bytes > scanned_metadata.len());

        let reserved = artifact_file_reserved_bytes(&path, &scanned_metadata)
            .expect("measure artifact after sealing");
        assert_eq!(reserved, final_bytes);
        let next_job_reservation = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        assert!(
            !artifact_capacity_available(reserved, 1, next_job_reservation, 10),
            "growth after the directory snapshot must count against the next job's budget"
        );
        assert!(artifact_capacity_available(
            reserved,
            1,
            next_job_reservation + final_bytes,
            10,
        ));
    }

    #[test]
    fn aggregate_artifact_budget_reserves_locked_live_files_at_full_cap() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let live_path = temp.path().join("job-live.log");
        let mut live = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&live_path)
            .expect("live artifact");
        fs4::FileExt::lock(&live).expect("reserve live artifact");
        live.write_all(b"partial output")
            .expect("write live artifact");

        let live_reservation = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        assert_eq!(
            artifact_directory_usage(temp.path(), &|| Ok(())).expect("account for live artifact"),
            (live_reservation, 1),
            "stored bytes are part of the live reservation, not an additional charge"
        );
        let two_job_budget = live_reservation.saturating_mul(2);
        ensure_artifact_budget(temp.path(), two_job_budget, 10)
            .expect("one live artifact and one prospective job fit exactly two caps");
        let error = ensure_artifact_budget(temp.path(), two_job_budget - 1, 10)
            .expect_err("live artifact plus prospective job must reserve two full caps");
        assert!(error.to_string().contains("PI_JOBS_ARTIFACT_CAPACITY"));
        fs4::FileExt::unlock(&live).expect("release live artifact reservation");
    }

    #[test]
    fn artifact_retention_policy_defaults_to_rotate_and_preserve_is_opt_in() {
        assert_eq!(
            ArtifactRetentionPolicy::from_value(None).expect("default policy"),
            ArtifactRetentionPolicy::Rotate
        );
        assert_eq!(
            ArtifactRetentionPolicy::from_value(Some(OsStr::new(""))).expect("empty policy"),
            ArtifactRetentionPolicy::Rotate
        );
        assert_eq!(
            ArtifactRetentionPolicy::from_value(Some(OsStr::new(" preserve ")))
                .expect("preserve policy"),
            ArtifactRetentionPolicy::Preserve
        );
        assert_eq!(
            ArtifactRetentionPolicy::from_value(Some(OsStr::new("ROTATE"))).expect("rotate policy"),
            ArtifactRetentionPolicy::Rotate
        );
        let error = ArtifactRetentionPolicy::from_value(Some(OsStr::new("delete-all")))
            .expect_err("unknown cleanup policies must fail closed");
        assert!(error.to_string().contains("expected preserve or rotate"));
    }

    #[test]
    fn managed_artifact_name_validation_is_exact() {
        assert!(is_managed_job_artifact_name(OsStr::new(
            "job-0123456789abcdef0123456789abcdef.log"
        )));
        for invalid in [
            "job-0123456789abcdef0123456789abcde.log",
            "job-0123456789abcdef0123456789abcdef0.log",
            "job-0123456789ABCDEF0123456789ABCDEF.log",
            "job-0123456789abcdef0123456789abcdef.txt",
            "../job-0123456789abcdef0123456789abcdef.log",
            "job-0123456789abcdef/0123456789abcdef.log",
        ] {
            assert!(
                !is_managed_job_artifact_name(OsStr::new(invalid)),
                "invalid artifact name was accepted: {invalid:?}"
            );
        }
    }

    #[test]
    fn job_snapshot_serializes_artifact_cleanup_outcome() {
        let temp = tempfile::tempdir().expect("tempdir");
        let id = "job-cleanup-snapshot";
        let mut entry = synthetic_entry(id, temp.path().join("snapshot.log"), 0, false);
        entry.artifact_cleanup = ArtifactCleanupOutcome {
            policy: "rotate".to_string(),
            removed_files: 3,
            reclaimed_bytes: 17,
        };
        let snapshot = JobSnapshot::from_source_best_effort(&JobSnapshotSource::from_entry(&entry));
        let value = serde_json::to_value(snapshot).expect("serialize job snapshot");
        assert_eq!(value["artifactCleanup"]["policy"], "rotate");
        assert_eq!(value["artifactCleanup"]["removedFiles"], 3);
        assert_eq!(value["artifactCleanup"]["reclaimedBytes"], 17);
    }

    #[test]
    fn artifact_preservation_policy_never_removes_managed_files() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("job-00000000000000000000000000000000.log");
        std::fs::write(&path, b"preserve-me").expect("artifact fixture");
        let error = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Preserve,
            u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits"),
            10,
            0,
            &|| Ok(()),
        )
        .expect_err("preservation refuses capacity instead of deleting");
        assert!(error.to_string().contains("retention policy: preserve"));
        assert_eq!(
            std::fs::read_to_string(path).expect("preserved artifact"),
            "preserve-me"
        );
    }

    #[test]
    fn artifact_inventory_stops_during_both_directory_passes() {
        let temp = tempfile::tempdir().expect("artifact directory");
        for index in 0..8 {
            std::fs::write(temp.path().join(format!("job-{index:032x}.log")), b"log")
                .expect("settled artifact");
        }
        for scan_candidates in [false, true] {
            let visits = std::cell::Cell::new(0);
            let checkpoint = || {
                visits.set(visits.get() + 1);
                if visits.get() == 3 {
                    return Err(shell_job_cancelled_error());
                }
                Ok(())
            };
            let result = if scan_candidates {
                artifact_cleanup_candidates(temp.path(), &checkpoint).map(|_| ())
            } else {
                artifact_directory_usage(temp.path(), &checkpoint).map(|_| ())
            };
            assert!(matches!(result, Err(Error::Tool { tool, message })
                if tool == "jobs" && message.contains("PI_JOBS_CANCELLED")));
            assert_eq!(visits.get(), 3);
        }
    }

    #[test]
    fn cancelled_rotation_preserves_locked_candidate_and_reports_prior_removals() {
        let temp = tempfile::tempdir().expect("artifact directory");
        let paths: Vec<_> = (0..3)
            .map(|index| {
                let path = temp.path().join(format!("job-{index:032x}.log"));
                std::fs::write(&path, b"data").expect("settled artifact");
                filetime::set_file_mtime(
                    &path,
                    filetime::FileTime::from_unix_time(1_700_000_000 + index, 0),
                )
                .expect("ordered artifacts");
                path
            })
            .collect();
        // An independent handle observes the checkpoint inside the locked
        // unlink. The earlier candidate has already been removed by then.
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&paths[1])
            .expect("probe second artifact");
        let checkpoint = || match fs4::FileExt::try_lock(&probe) {
            Ok(()) => fs4::FileExt::unlock(&probe).map_err(Error::from),
            Err(fs4::TryLockError::WouldBlock) => Err(Error::tool(
                "jobs",
                "PI_JOBS_TASK_TIMEOUT: original launch deadline elapsed",
            )),
            Err(fs4::TryLockError::Error(error)) => Err(error.into()),
        };
        let error = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            u64::MAX,
            2,
            1,
            &checkpoint,
        )
        .expect_err("deadline inside final identity check must preserve this file");
        let Error::Tool { tool, message } = error else {
            panic!("lost task admission error: {error}");
        };
        assert_eq!(tool, "jobs");
        assert!(message.starts_with("PI_JOBS_TASK_TIMEOUT"));
        assert!(message.contains("removedFiles=1, reclaimedBytes=4"));
        assert!(!paths[0].exists());
        assert_eq!(std::fs::read(&paths[1]).expect("cancelled unlink"), b"data");
        assert_eq!(std::fs::read(&paths[2]).expect("retention floor"), b"data");
        fs4::FileExt::try_lock(&probe).expect("cancelled rotation released its lock");
    }

    #[test]
    fn artifact_cleanup_candidate_identity_rejects_same_name_replacement() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join("job-00000000000000000000000000000000.log");
        std::fs::write(&path, b"old!").expect("old artifact");
        let candidate = artifact_cleanup_candidates(temp.path(), &|| Ok(()))
            .expect("candidate inventory")
            .pop()
            .expect("managed candidate");
        std::fs::rename(&path, temp.path().join("displaced.log"))
            .expect("replace candidate identity");
        std::fs::write(&path, b"new!").expect("same-name replacement");

        assert_eq!(
            remove_unlocked_artifact(&candidate, &|| Ok(())).expect("identity check"),
            None
        );
        assert_eq!(
            std::fs::read_to_string(path).expect("replacement preserved"),
            "new!"
        );
    }

    #[test]
    fn artifact_rotation_rechecks_identity_after_the_locked_admission_check() {
        let directory = tempfile::tempdir().expect("artifact directory");
        let path = directory
            .path()
            .join("job-00000000000000000000000000000000.log");
        let displaced = directory.path().join("displaced");
        std::fs::write(&path, b"old").expect("settled artifact");
        let candidate = artifact_cleanup_candidates(directory.path(), &|| Ok(()))
            .expect("inventory")
            .pop()
            .expect("managed artifact");
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("independent handle");
        let checkpoint = || match fs4::FileExt::try_lock(&probe) {
            Ok(()) => fs4::FileExt::unlock(&probe).map_err(Error::from),
            Err(fs4::TryLockError::WouldBlock) => {
                std::fs::rename(&path, &displaced)?;
                std::fs::write(&path, b"replacement")?;
                Ok(())
            }
            Err(fs4::TryLockError::Error(error)) => Err(error.into()),
        };
        assert_eq!(
            remove_unlocked_artifact(&candidate, &checkpoint).expect("check locked identity"),
            None
        );
        assert_eq!(
            std::fs::read(&path).expect("replacement preserved"),
            b"replacement"
        );
        assert_eq!(
            std::fs::read(displaced).expect("old file preserved"),
            b"old"
        );
    }

    #[test]
    fn artifact_rotation_reclaims_oldest_settled_files_and_reports_outcome() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let mut paths = Vec::new();
        for index in 0..4u64 {
            let path = temp.path().join(format!("job-{index:032x}.log"));
            std::fs::write(&path, b"data").expect("artifact fixture");
            filetime::set_file_mtime(
                &path,
                filetime::FileTime::from_unix_time(
                    1_700_000_000 + i64::try_from(index).expect("index fits"),
                    0,
                ),
            )
            .expect("artifact timestamp");
            paths.push(path);
        }
        let reserved = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        let outcome = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            reserved + 8,
            10,
            2,
            &|| Ok(()),
        )
        .expect("rotation admits one new artifact");
        assert_eq!(
            outcome,
            ArtifactCleanupOutcome {
                policy: "rotate".to_string(),
                removed_files: 2,
                reclaimed_bytes: 8,
            }
        );
        assert!(!paths[0].exists());
        assert!(!paths[1].exists());
        assert!(paths[2].exists());
        assert!(paths[3].exists());

        let restart_outcome = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            reserved + 8,
            10,
            2,
            &|| Ok(()),
        )
        .expect("the retained restart state remains within budget");
        assert_eq!(restart_outcome.removed_files, 0);
        assert_eq!(restart_outcome.reclaimed_bytes, 0);
    }

    #[test]
    fn failed_rotation_reports_partial_cleanup_outcome() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        for index in 0..3u64 {
            let path = temp.path().join(format!("job-{index:032x}.log"));
            std::fs::write(&path, b"data").expect("artifact fixture");
            filetime::set_file_mtime(
                &path,
                filetime::FileTime::from_unix_time(
                    1_700_000_000 + i64::try_from(index).expect("index fits"),
                    0,
                ),
            )
            .expect("artifact timestamp");
        }
        let reserved = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        let error = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            reserved.saturating_add(4),
            10,
            2,
            &|| Ok(()),
        )
        .expect_err("the recent-artifact floor prevents sufficient reclamation");
        let message = error.to_string();
        assert!(message.contains("cleanup removed 1 files"));
        assert!(message.contains("reclaimed 4 bytes"));
        assert_eq!(
            std::fs::read_dir(temp.path())
                .expect("artifact directory")
                .filter_map(std::result::Result::ok)
                .filter(|entry| is_managed_job_artifact_name(&entry.file_name()))
                .count(),
            2,
            "the two newest artifacts remain after partial rotation"
        );
    }

    #[test]
    fn artifact_rotation_preserves_active_and_newest_settled_files() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let mut paths = Vec::new();
        for index in 0..3u64 {
            let path = temp.path().join(format!("job-{index:032x}.log"));
            std::fs::write(&path, b"data").expect("artifact fixture");
            filetime::set_file_mtime(
                &path,
                filetime::FileTime::from_unix_time(
                    1_700_000_000 + i64::try_from(index).expect("index fits"),
                    0,
                ),
            )
            .expect("artifact timestamp");
            paths.push(path);
        }
        let active = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&paths[0])
            .expect("active artifact");
        fs4::FileExt::lock(&active).expect("active artifact lock");

        let reserved = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        let outcome = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            reserved.saturating_mul(2).saturating_add(4),
            10,
            1,
            &|| Ok(()),
        )
        .expect("one unlocked settled artifact is reclaimable");
        assert_eq!(outcome.removed_files, 1);
        assert_eq!(outcome.reclaimed_bytes, 4);
        assert!(paths[0].exists(), "active artifact must be preserved");
        assert!(!paths[1].exists(), "oldest settled artifact rotates first");
        assert!(
            paths[2].exists(),
            "newest settled artifact must be preserved"
        );
        fs4::FileExt::unlock(&active).expect("release active artifact");
    }

    #[cfg(unix)]
    #[test]
    fn artifact_rotation_never_follows_or_removes_symlinks() {
        use std::os::unix::fs::symlink;

        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let victim = temp.path().join("victim.txt");
        std::fs::write(&victim, b"preserve-me").expect("victim fixture");
        let planted = temp.path().join("job-00000000000000000000000000000000.log");
        symlink(&victim, &planted).expect("planted artifact symlink");

        let error = enforce_artifact_retention(
            temp.path(),
            ArtifactRetentionPolicy::Rotate,
            u64::MAX,
            1,
            0,
            &|| Ok(()),
        )
        .expect_err("a symlink cannot become a cleanup candidate");
        assert!(error.to_string().contains("PI_JOBS_ARTIFACT_CAPACITY"));
        assert!(planted.symlink_metadata().is_ok());
        assert_eq!(
            std::fs::read_to_string(&victim).expect("victim remains readable"),
            "preserve-me"
        );
    }

    #[test]
    fn artifact_budget_lock_child() {
        let Ok(mode) = std::env::var("PI_JOBS_BUDGET_LOCK_CHILD") else {
            return;
        };
        let jobs_dir = PathBuf::from(
            std::env::var_os("PI_JOBS_BUDGET_LOCK_DIR").expect("child lock directory"),
        );
        let marker_dir = PathBuf::from(
            std::env::var_os("PI_JOBS_BUDGET_MARKER_DIR").expect("child marker directory"),
        );
        if mode == "probe" {
            std::fs::write(marker_dir.join("probe-attempted"), b"").expect("probe marker");
        }
        let _lock = acquire_artifact_budget_lock(&jobs_dir, || Ok(())).expect("child budget lock");
        match mode.as_str() {
            "holder" => {
                std::fs::write(marker_dir.join("holder-acquired"), b"").expect("holder marker");
                wait_for_path(&marker_dir.join("release-holder"), Duration::from_secs(5));
            }
            "probe" => {
                std::fs::write(marker_dir.join("probe-acquired"), b"")
                    .expect("probe acquired marker");
            }
            other => panic!("unknown child mode {other:?}"),
        }
    }

    #[test]
    fn artifact_budget_lock_serializes_independent_processes() {
        let _guard = process_test_guard();
        let temp = tempfile::tempdir().expect("tempdir");
        let jobs_dir = temp.path().join("jobs");
        let marker_dir = temp.path().join("markers");
        std::fs::create_dir_all(&jobs_dir).expect("jobs directory");
        std::fs::create_dir_all(&marker_dir).expect("marker directory");
        let test_binary = std::env::current_exe().expect("current test binary");
        let spawn_child = |mode: &str| {
            std::process::Command::new(&test_binary)
                .args(["--exact", "jobs::tests::artifact_budget_lock_child"])
                .env("PI_JOBS_BUDGET_LOCK_CHILD", mode)
                .env("PI_JOBS_BUDGET_LOCK_DIR", &jobs_dir)
                .env("PI_JOBS_BUDGET_MARKER_DIR", &marker_dir)
                .spawn()
                .expect("spawn budget-lock child")
        };

        let mut holder = spawn_child("holder");
        wait_for_path(&marker_dir.join("holder-acquired"), Duration::from_secs(2));
        let mut probe = spawn_child("probe");
        wait_for_path(&marker_dir.join("probe-attempted"), Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(100));
        let probe_was_blocked = !marker_dir.join("probe-acquired").exists();
        std::fs::write(marker_dir.join("release-holder"), b"").expect("release holder");
        assert!(holder.wait().expect("wait for holder").success());
        assert!(probe.wait().expect("wait for probe").success());
        assert!(
            probe_was_blocked,
            "the second process acquired the artifact budget lock concurrently"
        );
        assert!(marker_dir.join("probe-acquired").exists());
    }

    #[test]
    fn cancellation_deadline_monitor_is_coalesced_per_job() {
        let deadline = Arc::new(CancelDeadline::new());
        assert!(
            deadline
                .start(Duration::from_secs(2))
                .expect("start first deadline")
        );
        assert!(
            !deadline
                .start(Duration::from_secs(2))
                .expect("reuse first deadline"),
            "a duplicate cancellation must not create another OS deadline thread"
        );
        deadline.finish();
    }

    #[test]
    fn cancellation_deadline_spawn_failure_cannot_fool_a_duplicate_starter() {
        let deadline = Arc::new(CancelDeadline::new());
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let first_deadline = Arc::clone(&deadline);
        let first = std::thread::spawn(move || {
            first_deadline.start_with(Duration::from_secs(2), move |_, _| {
                entered_tx.send(()).expect("announce injected spawn");
                release_rx.recv().expect("release injected spawn");
                Err(std::io::Error::other("injected thread spawn failure"))
            })
        });
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("first starter reached injected spawn");

        let (second_tx, second_rx) = std::sync::mpsc::channel();
        let second_deadline = Arc::clone(&deadline);
        let second = std::thread::spawn(move || {
            let result = second_deadline.start(Duration::from_secs(2));
            second_tx.send(result).expect("return second start result");
        });
        assert!(
            second_rx.recv_timeout(Duration::from_millis(25)).is_err(),
            "duplicate starter must wait until the in-flight spawn succeeds or fails"
        );

        release_tx.send(()).expect("release first starter");
        assert!(
            first.join().expect("first starter thread").is_err(),
            "the injected spawn must fail"
        );
        assert!(
            second_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("second starter result")
                .expect("second starter must retry successfully"),
            "the second starter must create the deadline thread after the failure"
        );
        deadline.finish();
        second.join().expect("second starter thread");
    }

    pub(super) fn run_final_shutdown_fixture(test_name: &str, case: &str) {
        let proof = tempfile::tempdir().expect("final-shutdown proof directory");
        let completed = proof.path().join("completed");
        let mut command =
            std::process::Command::new(std::env::current_exe().expect("current test executable"));
        command
            .args(["--exact", test_name, "--nocapture"])
            .env("PI_JOBS_FINAL_SHUTDOWN_CASE", case)
            .env("PI_JOBS_FINAL_SHUTDOWN_PROOF", &completed);
        crate::tools::isolate_command_process_group(&mut command);
        let child = crate::tools::spawn_command_with_job_discipline(&mut command)
            .expect("spawn isolated final-shutdown fixture");
        let mut child = BackgroundChild::new(child);
        let deadline = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll final-shutdown fixture") {
                if let Some(pid) = child.id() {
                    crate::tools::terminate_reaped_child_discipline(pid);
                }
                child.disarm();
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "final-shutdown fixture {case:?} exceeded its deadline"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(
            status.success(),
            "final-shutdown fixture {case:?}: {status}"
        );
        assert!(
            completed.is_file(),
            "the selected child test must execute its assertions"
        );
    }

    pub(super) fn record_final_shutdown_fixture_completion() {
        let completed =
            std::env::var_os("PI_JOBS_FINAL_SHUTDOWN_PROOF").expect("isolated fixture proof path");
        std::fs::write(completed, b"completed").expect("record completed shutdown assertions");
    }

    pub(super) fn observe_final_shutdown_fence() -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .shutting_down
            {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[cfg(unix)]
    #[test]
    fn final_shutdown_fences_shell_admission_before_and_after_os_spawn() {
        let Ok(case) = std::env::var("PI_JOBS_FINAL_SHUTDOWN_CASE") else {
            for case in ["captured", "before_spawn", "before_publication"] {
                run_final_shutdown_fixture(
                    "jobs::tests::final_shutdown_fences_shell_admission_before_and_after_os_spawn",
                    case,
                );
            }
            return;
        };
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("final-shutdown-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(SpawnHookGate::default());
        let paused_gate = Arc::clone(&gate);
        let pause: Arc<dyn Fn() + Send + Sync> = Arc::new(move || paused_gate.enter_and_wait());
        let spawned_pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let hook_pid = Arc::clone(&spawned_pid);
        let publication_gate = Arc::clone(&gate);
        let pause_at_publication = case == "before_publication";
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            after_initial_owner_check: (case == "captured").then(|| Arc::clone(&pause)),
            before_os_spawn: (case == "before_spawn").then(|| Arc::clone(&pause)),
            before_registry_publication: Some(Arc::new(move |pid| {
                hook_pid.store(pid, Ordering::Release);
                if pause_at_publication {
                    publication_gate.enter_and_wait();
                }
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let spawn_owner = owner.clone();
        let spawn_root = root.clone();
        let starter = std::thread::spawn(move || {
            spawn_background(
                &spawn_owner,
                &spawn_root,
                None,
                None,
                "sleep 300",
                Some(300),
                Some(&spawn_root),
            )
        });
        gate.wait_until_entered();
        let shutdown = std::thread::spawn(shutdown_all);
        let fenced_before_release = observe_final_shutdown_fence();
        gate.release();
        let result = starter.join().expect("paused shell starter");
        shutdown.join().expect("final shutdown worker");
        if let Ok(snapshot) = &result {
            let _ = cancel(&owner, &snapshot.id);
        }
        assert!(
            fenced_before_release,
            "shutdown must fence before waiting for lifecycle"
        );
        gate.assert_not_timed_out();
        let error = result.expect_err("final shutdown must reject the paused launch");
        assert!(
            error.to_string().contains("PI_JOBS_SHUTTING_DOWN"),
            "{error}"
        );
        let pid = spawned_pid.load(Ordering::Acquire);
        if pause_at_publication {
            assert_ne!(pid, 0, "publication fixture must create a real child");
            assert!(
                !process_exists(pid),
                "refused child must be killed and reaped"
            );
        } else {
            assert_eq!(pid, 0, "shutdown must reject before OS spawn");
        }
        assert!(list(&owner).expect("owner jobs").is_empty());
        assert!(take_completion_notices(&owner).is_empty());
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(reg.starting_jobs, 0, "failed launch must release capacity");
        assert!(reg.owner_spawns_in_flight.is_empty());
        drop(reg);
        let error = spawn_background(
            "new-owner-after-shutdown",
            &root,
            None,
            None,
            "true",
            Some(1),
            Some(&root),
        )
        .expect_err("new owners must not reopen final shutdown");
        assert!(error.to_string().contains("PI_JOBS_SHUTTING_DOWN"));
        record_final_shutdown_fixture_completion();
    }

    fn wait_for_shutdown_workers_to_retire_within(timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .shutdown_workers
                == 0
            {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn wait_for_shutdown_workers_to_retire() {
        assert!(
            wait_for_shutdown_workers_to_retire_within(Duration::from_secs(5)),
            "abandoned shutdown workers must retire without waiting for the lifecycle lock"
        );
    }

    #[test]
    fn uncontended_session_shutdown_needs_no_worker_even_at_waiter_capacity() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let _guard = process_test_guard();
        let _shutdown_isolation = ShutdownCapacityIsolationGuard::acquire();
        wait_for_shutdown_workers_to_retire();
        let workers = (0..MAX_SESSION_SHUTDOWN_WORKERS)
            .map(|_| SessionShutdownWorker::reserve().expect("reserve waiting lane"))
            .collect::<Vec<_>>();
        let owner = format!("shutdown-immediate-{}", uuid::Uuid::new_v4().simple());
        let mut shutdown = Box::pin(kill_session(&owner));
        let mut task = Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            matches!(shutdown.as_mut().poll(&mut task), Poll::Ready(Ok(()))),
            "an available lifecycle fence must complete empty teardown on its first poll"
        );
        {
            let reg = registry().lock().expect("immediate shutdown state");
            assert_eq!(reg.shutdown_workers, MAX_SESSION_SHUTDOWN_WORKERS);
            assert!(!reg.closing_owners.contains_key(&owner));
            assert!(!reg.owner_shutdown_generations.contains_key(&owner));
        }
        drop(workers);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn session_shutdown_yields_without_a_blocking_pool_and_fences_its_owner() {
        use std::future::Future;
        use std::task::Context;

        let _guard = process_test_guard();
        let _shutdown_isolation = ShutdownCapacityIsolationGuard::acquire();
        wait_for_shutdown_workers_to_retire();
        let root = temp_root();
        let owner = format!("shutdown-yield-{}", uuid::Uuid::new_v4().simple());
        let peer = format!("shutdown-yield-peer-{}", uuid::Uuid::new_v4().simple());
        let id = format!("job-{}", uuid::Uuid::new_v4().simple());
        let peer_id = format!("job-{}", uuid::Uuid::new_v4().simple());
        let mut entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, true);
        entry.owner_session_id.clone_from(&owner);
        let mut peer_entry =
            synthetic_entry(&peer_id, root.join(format!("{peer_id}.log")), 1, true);
        peer_entry.owner_session_id.clone_from(&peer);
        {
            let mut reg = registry().lock().expect("install shutdown fixtures");
            reg.jobs.insert(id.clone(), entry);
            reg.jobs.insert(peer_id.clone(), peer_entry);
        }
        let lifecycle = lifecycle_lock().lock().expect("pause unrelated admission");
        let mut shutdown = Box::pin(kill_session(&owner));
        let mut task = Context::from_waker(futures::task::noop_waker_ref());
        // Poll on this thread without any runtime blocking pool. The old
        // spawn_blocking fallback waits here until the lifecycle timeout and
        // returns Ready(Err); this must yield while we still hold the lock.
        let first_poll_pending = shutdown.as_mut().poll(&mut task).is_pending();
        let (owner_closing, job_cancel_requested, peer_cancel_requested, peer_closing) = {
            let reg = registry().lock().expect("observe shutdown fence");
            (
                reg.closing_owners.contains_key(&owner),
                reg.jobs[&id].cancel_requested,
                reg.jobs[&peer_id].cancel_requested,
                reg.closing_owners.contains_key(&peer),
            )
        };
        let admission_blocked = ensure_session_accepting_jobs(&owner).is_err();
        settle_job_without_notice(&id, JobStatus::Killed, None, true);
        // Release before assertions so any failure cannot poison lifecycle_lock().
        drop(lifecycle);
        let shutdown_result = futures::executor::block_on(shutdown);
        wait_for_shutdown_workers_to_retire();
        let (owner_cleared, peer_still_uncancelled) = {
            let mut reg = registry().lock().expect("retire shutdown fixtures");
            let state = (
                !reg.closing_owners.contains_key(&owner),
                !reg.jobs[&peer_id].cancel_requested,
            );
            reg.jobs.remove(&id);
            reg.jobs.remove(&peer_id);
            state
        };
        assert!(
            first_poll_pending,
            "session teardown must yield before another task can release the lifecycle fence"
        );
        assert!(owner_closing);
        assert!(job_cancel_requested);
        assert!(!peer_cancel_requested);
        assert!(!peer_closing);
        assert!(admission_blocked);
        shutdown_result.expect("owner teardown completes after release");
        assert!(owner_cleared);
        assert!(peer_still_uncancelled);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn abandoned_session_shutdowns_reclaim_bounded_workers_before_lifecycle_release() {
        use std::future::Future;
        use std::task::{Context, Poll};

        let _guard = process_test_guard();
        let _shutdown_isolation = ShutdownCapacityIsolationGuard::acquire();
        wait_for_shutdown_workers_to_retire();
        let owners = (0..MAX_SESSION_SHUTDOWN_WORKERS)
            .map(|_| format!("shutdown-drop-{}", uuid::Uuid::new_v4().simple()))
            .collect::<Vec<_>>();
        let excess_owner = format!("shutdown-excess-{}", uuid::Uuid::new_v4().simple());
        let lifecycle = lifecycle_lock().lock().expect("pause admission");
        let mut shutdowns = owners
            .iter()
            .map(|owner| Box::pin(kill_session(owner)))
            .collect::<Vec<_>>();
        let mut task = Context::from_waker(futures::task::noop_waker_ref());
        let all_pending = shutdowns
            .iter_mut()
            .all(|shutdown| shutdown.as_mut().poll(&mut task).is_pending());
        let workers_at_capacity = registry().lock().expect("worker capacity").shutdown_workers;
        let mut excess = Box::pin(kill_session(&excess_owner));
        let excess_poll = excess.as_mut().poll(&mut task);
        let (excess_workers_count, excess_not_closing, excess_no_generation) = {
            let reg = registry().lock().expect("capacity rejection state");
            (
                reg.shutdown_workers,
                !reg.closing_owners.contains_key(&excess_owner),
                !reg.owner_shutdown_generations.contains_key(&excess_owner),
            )
        };

        drop(shutdowns);
        // Keep the lock held: dropping the receivers, rather than lock release
        // or the ten-second timeout, must be what retires all eight workers.
        let workers_retired_before_release =
            wait_for_shutdown_workers_to_retire_within(Duration::from_secs(5));
        let abandoned_states = {
            let reg = registry().lock().expect("abandoned shutdown fences");
            owners
                .iter()
                .map(|owner| {
                    (
                        reg.closing_owners
                            .get(owner)
                            .map(|state| state.active_attempts),
                        reg.owner_shutdown_generations.contains_key(owner),
                    )
                })
                .collect::<Vec<_>>()
        };
        let admissions_blocked = owners
            .iter()
            .map(|owner| ensure_session_accepting_jobs(owner).is_err())
            .collect::<Vec<_>>();
        // Release before assertions so any failure cannot poison lifecycle_lock().
        drop(lifecycle);

        assert!(all_pending);
        assert_eq!(workers_at_capacity, MAX_SESSION_SHUTDOWN_WORKERS);
        let Poll::Ready(Err(error)) = excess_poll else {
            panic!("a full worker lane must reject without allocating another thread");
        };
        assert!(
            error
                .to_string()
                .contains("PI_JOBS_SESSION_SHUTDOWN_AT_CAPACITY")
        );
        assert_eq!(excess_workers_count, MAX_SESSION_SHUTDOWN_WORKERS);
        assert!(excess_not_closing);
        assert!(excess_no_generation);
        assert!(
            workers_retired_before_release,
            "abandoned shutdown workers must retire without waiting for the lifecycle lock"
        );
        for (active_attempts, has_generation) in abandoned_states {
            assert_eq!(active_attempts, Some(0));
            assert!(has_generation);
        }
        for blocked in admissions_blocked {
            assert!(blocked);
        }
        for owner in &owners {
            ensure_session_accepting_jobs(owner).expect("safe abandoned-fence reconciliation");
        }
        futures::executor::block_on(kill_session(&excess_owner))
            .expect("capacity becomes reusable after abandoned workers retire");
        wait_for_shutdown_workers_to_retire();
    }

    #[test]
    fn session_shutdown_fences_spawns_and_waits_for_reaped_monitor_settlement() {
        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-shutdown-fence-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let shutdown = std::thread::spawn(move || {
            let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
                .build()
                .expect("shutdown runtime");
            done_tx
                .send(runtime.block_on(kill_session(TEST_SESSION_ID)))
                .expect("return shutdown result");
        });

        let closing_deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .contains_key(TEST_SESSION_ID)
            {
                break;
            }
            assert!(
                Instant::now() < closing_deadline,
                "session shutdown never published its owner fence"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "a reaped but unsettled monitor must keep owner shutdown pending"
        );
        let spawn_error = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            "sleep 300",
            Some(300),
            Some(&root),
        )
        .expect_err("a closing owner must reject new background jobs");
        assert!(
            spawn_error.to_string().contains("PI_JOBS_SESSION_CLOSING"),
            "unexpected closing-owner error: {spawn_error}"
        );

        settle_job_and_enqueue_notice(&id, JobStatus::Exited, Some(0), true);
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("owner shutdown completion")
            .expect("owner shutdown result");
        shutdown.join().expect("shutdown thread");
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!reg.closing_owners.contains_key(TEST_SESSION_ID));
        reg.jobs.remove(&id);
        drop(reg);
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[test]
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn shutdown_fence_after_initial_check_is_seen_under_lifecycle_lock() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("shutdown-under-lock-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(SpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let reached_pre_spawn = Arc::new(AtomicBool::new(false));
        let hook_reached_pre_spawn = Arc::clone(&reached_pre_spawn);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            after_initial_owner_check: Some(Arc::new(move || {
                hook_gate.enter_and_wait();
            })),
            before_os_spawn: Some(Arc::new(move || {
                hook_reached_pre_spawn.store(true, Ordering::Release);
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let spawn_owner = owner.clone();
        let spawn_root = root;
        let spawn = std::thread::spawn(move || {
            spawn_background(
                &spawn_owner,
                &spawn_root,
                None,
                None,
                "true",
                Some(300),
                Some(&spawn_root),
            )
        });

        gate.wait_until_entered();
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("shutdown runtime");
        runtime
            .block_on(kill_session(&owner))
            .expect("empty owner shutdown");
        assert!(
            !registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .contains_key(&owner),
            "successful empty shutdown should clear its active latch"
        );
        assert!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .owner_shutdown_generations
                .contains_key(&owner),
            "the generation must remain while an old captured spawn is paused"
        );
        gate.release();
        let error = match spawn.join().expect("background spawn thread") {
            Err(error) => error,
            Ok(snapshot) => {
                let _ = cancel(&owner, &snapshot.id);
                panic!("owner spawn escaped a completed shutdown after its early check")
            }
        };
        gate.assert_not_timed_out();
        assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING"));
        assert!(
            !reached_pre_spawn.load(Ordering::Acquire),
            "under-lifecycle owner check must reject before artifact and OS-spawn setup"
        );
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!reg.owner_spawns_in_flight.contains_key(&owner));
        assert!(
            !reg.owner_shutdown_generations.contains_key(&owner),
            "the final stale spawn departure should reclaim its generation"
        );
    }

    #[test]
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn shutdown_generation_waits_for_every_stale_spawn_capture() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("shutdown-two-captures-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(CountedSpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            after_initial_owner_check: Some(Arc::new(move || {
                hook_gate.enter_and_wait();
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let mut spawns = Vec::new();
        for _ in 0..2 {
            let result_tx = result_tx.clone();
            let spawn_owner = owner.clone();
            let spawn_root = root.clone();
            spawns.push(std::thread::spawn(move || {
                let result = spawn_background(
                    &spawn_owner,
                    &spawn_root,
                    None,
                    None,
                    "true",
                    Some(300),
                    Some(&spawn_root),
                );
                result_tx.send(result).expect("return spawn result");
            }));
        }
        drop(result_tx);

        gate.wait_until_entered(2);
        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .owner_spawns_in_flight
                .get(&owner)
                .copied(),
            Some(2)
        );
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("shutdown runtime");
        runtime
            .block_on(kill_session(&owner))
            .expect("empty owner shutdown");

        gate.release_one();
        match result_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("first stale spawn result")
        {
            Err(error) => assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING")),
            Ok(snapshot) => {
                let _ = cancel(&owner, &snapshot.id);
                panic!("first stale spawn escaped the completed shutdown")
            }
        }
        {
            let reg = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(reg.owner_spawns_in_flight.get(&owner).copied(), Some(1));
            assert!(
                reg.owner_shutdown_generations.contains_key(&owner),
                "one remaining stale capture must keep the generation alive"
            );
        }

        gate.release_one();
        match result_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("second stale spawn result")
        {
            Err(error) => assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING")),
            Ok(snapshot) => {
                let _ = cancel(&owner, &snapshot.id);
                panic!("second stale spawn escaped the completed shutdown")
            }
        }
        gate.assert_not_timed_out();
        for spawn in spawns {
            spawn.join().expect("background spawn thread");
        }
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(!reg.owner_spawns_in_flight.contains_key(&owner));
        assert!(!reg.owner_shutdown_generations.contains_key(&owner));
    }

    #[test]
    fn shutdown_fence_during_artifact_setup_prevents_os_spawn() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("shutdown-pre-spawn-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(SpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let reached_os_spawn = Arc::new(AtomicBool::new(false));
        let hook_reached_os_spawn = Arc::clone(&reached_os_spawn);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            before_os_spawn: Some(Arc::new(move || {
                hook_gate.enter_and_wait();
            })),
            before_registry_publication: Some(Arc::new(move |_| {
                hook_reached_os_spawn.store(true, Ordering::Release);
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let starting_jobs_before = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .starting_jobs;
        let spawn_owner = owner.clone();
        let spawn_root = root;
        let spawn = std::thread::spawn(move || {
            spawn_background(
                &spawn_owner,
                &spawn_root,
                None,
                None,
                "sleep 300",
                Some(300),
                Some(&spawn_root),
            )
        });

        gate.wait_until_entered();
        let attempt = SessionShutdownAttempt::begin(&owner).expect("publish shutdown fence");
        gate.release();
        let error = match spawn.join().expect("background spawn thread") {
            Err(error) => error,
            Ok(snapshot) => {
                let _ = cancel(&owner, &snapshot.id);
                panic!("owner spawn escaped a fence published before OS spawn")
            }
        };
        gate.assert_not_timed_out();
        assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING"));
        assert!(
            !reached_os_spawn.load(Ordering::Acquire),
            "pre-spawn owner check must reject before creating a child"
        );
        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .starting_jobs,
            starting_jobs_before,
            "rejected spawn must restore capacity accounting"
        );
        attempt.finish_success().expect("finish shutdown attempt");
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_fence_after_os_spawn_reaps_child_before_publication() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("shutdown-post-spawn-{}", uuid::Uuid::new_v4().simple());
        let gate = Arc::new(SpawnHookGate::default());
        let hook_gate = Arc::clone(&gate);
        let spawned_pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let hook_spawned_pid = Arc::clone(&spawned_pid);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            before_registry_publication: Some(Arc::new(move |pid| {
                hook_spawned_pid.store(pid, Ordering::Release);
                hook_gate.enter_and_wait();
            })),
            ..SpawnBackgroundTestHooks::default()
        });
        let starting_jobs_before = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .starting_jobs;
        let spawn_owner = owner.clone();
        let spawn_root = root;
        let spawn = std::thread::spawn(move || {
            spawn_background(
                &spawn_owner,
                &spawn_root,
                None,
                None,
                "sleep 300",
                Some(300),
                Some(&spawn_root),
            )
        });

        gate.wait_until_entered();
        let pid = spawned_pid.load(Ordering::Acquire);
        assert_ne!(pid, 0, "post-spawn hook must observe the child pid");
        assert!(
            process_exists(pid),
            "test child must be live before fencing"
        );
        let attempt = SessionShutdownAttempt::begin(&owner).expect("publish shutdown fence");
        gate.release();
        let error = match spawn.join().expect("background spawn thread") {
            Err(error) => error,
            Ok(snapshot) => {
                let _ = cancel(&owner, &snapshot.id);
                panic!("owner child was published after its shutdown fence")
            }
        };
        gate.assert_not_timed_out();
        assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING"));
        assert!(!process_exists(pid), "rejected child must be reaped");
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            reg.jobs.values().all(|job| job.owner_session_id != owner),
            "rejected child must never enter the registry"
        );
        assert_eq!(reg.starting_jobs, starting_jobs_before);
        drop(reg);
        attempt.finish_success().expect("finish shutdown attempt");
    }

    #[test]
    fn concurrent_session_shutdown_attempts_keep_fence_until_last_success() {
        let _guard = process_test_guard();
        let owner = format!("shutdown-overlap-{}", uuid::Uuid::new_v4().simple());
        let (first, first_handles) =
            request_session_shutdown_with_timeout(&owner, Duration::from_secs(1))
                .expect("first shutdown snapshot");
        let (second, second_handles) =
            request_session_shutdown_with_timeout(&owner, Duration::from_secs(1))
                .expect("second shutdown snapshot");
        assert!(first_handles.is_empty());
        assert!(second_handles.is_empty());
        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .get(&owner)
                .map(|state| state.active_attempts),
            Some(2)
        );

        first.finish_success().expect("first shutdown completion");
        assert!(
            ensure_session_accepting_jobs(&owner).is_err(),
            "one successful caller must not clear another caller's owner fence"
        );
        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .get(&owner)
                .map(|state| state.active_attempts),
            Some(1)
        );

        second.finish_success().expect("second shutdown completion");
        ensure_session_accepting_jobs(&owner).expect("last success reopens owner");
        assert!(
            !registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .contains_key(&owner)
        );
    }

    #[test]
    // Guard scope is deliberate; tightening drops would change lock-hold semantics.
    #[allow(clippy::significant_drop_tightening)]
    fn quiescent_owner_shutdown_generations_do_not_accumulate() {
        let _guard = process_test_guard();
        let generations_before = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .owner_shutdown_generations
            .len();

        for index in 0..64 {
            let owner = format!(
                "shutdown-generation-churn-{index}-{}",
                uuid::Uuid::new_v4().simple()
            );
            SessionShutdownAttempt::begin(&owner)
                .expect("begin quiescent shutdown")
                .finish_success()
                .expect("finish quiescent shutdown");
            let reg = registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(!reg.closing_owners.contains_key(&owner));
            assert!(!reg.owner_spawns_in_flight.contains_key(&owner));
            assert!(!reg.owner_shutdown_generations.contains_key(&owner));
        }

        assert_eq!(
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .owner_shutdown_generations
                .len(),
            generations_before,
            "short-lived quiescent owners must not grow the process registry"
        );
    }

    #[test]
    fn session_shutdown_lifecycle_fence_acquisition_is_bounded() {
        let _guard = process_test_guard();
        let _shutdown_isolation = ShutdownCapacityIsolationGuard::acquire();
        let owner = format!("shutdown-lock-{}", uuid::Uuid::new_v4().simple());
        let lifecycle_guard = lifecycle_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let request_owner = owner.clone();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let request = std::thread::spawn(move || {
            result_tx
                .send(request_session_shutdown_with_timeout(
                    &request_owner,
                    Duration::from_millis(25),
                ))
                .expect("return bounded shutdown request");
        });

        let request_result = match result_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(result) => result,
            Err(err) => {
                drop(lifecycle_guard);
                request.join().expect("shutdown-fence request thread");
                panic!("shutdown fence acquisition did not remain bounded: {err}");
            }
        };
        let closing_while_held = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .closing_owners
            .contains_key(&owner);
        let admission_blocked_while_held = ensure_session_accepting_jobs(&owner).is_err();
        // Release before assertions so any failure cannot poison lifecycle_lock().
        drop(lifecycle_guard);
        request.join().expect("shutdown-fence request thread");
        let error = match request_result {
            Err(error) => error,
            Ok((_attempt, _handles)) => {
                panic!("held lifecycle lock unexpectedly allowed owner shutdown")
            }
        };
        assert!(
            error
                .to_string()
                .contains("PI_JOBS_SESSION_SHUTDOWN_LOCK_TIMEOUT"),
            "unexpected lifecycle-timeout error: {error}"
        );
        assert!(
            closing_while_held,
            "a timed-out fence must keep rejecting late owner spawns"
        );
        assert!(
            admission_blocked_while_held,
            "an in-flight lifecycle owner must prevent premature fence reconciliation"
        );
        ensure_session_accepting_jobs(&owner).expect("safe stale-fence reconciliation");
        assert!(
            !registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .closing_owners
                .contains_key(&owner)
        );
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::significant_drop_tightening)]
    fn session_shutdown_timeout_still_reaps_owned_shell_and_preserves_peer() {
        let _guard = process_test_guard();
        let _shutdown_isolation = ShutdownCapacityIsolationGuard::acquire();
        let root = temp_root();
        let owner = format!("shutdown-running-{}", uuid::Uuid::new_v4().simple());
        let peer_owner = format!("shutdown-peer-{}", uuid::Uuid::new_v4().simple());
        let owned = spawn_background(
            &owner,
            &root,
            None,
            None,
            "sleep 300",
            Some(300),
            Some(&root),
        )
        .expect("start owned shell");
        let peer = spawn_background(
            &peer_owner,
            &root,
            None,
            None,
            "sleep 300",
            Some(300),
            Some(&root),
        )
        .expect("start peer shell");
        let owned_pid = owned.pid.expect("owned child pid");
        let lifecycle = lifecycle_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let shutdown_error = request_session_shutdown_with_timeout(&owner, Duration::ZERO).err();
        let observed = wait(&owner, &owned.id, Duration::from_secs(10))
            .expect("observe owner while lifecycle remains held");
        let reaped_before_release = !std::process::Command::new("/bin/kill")
            .args(["-0", &owned_pid.to_string()])
            .status()
            .expect("execute process existence probe")
            .success();
        let peer_observed =
            wait(&peer_owner, &peer.id, Duration::ZERO).expect("observe unrelated session");
        let admission_fenced = ensure_session_accepting_jobs(&owner).is_err();
        drop(lifecycle);
        if observed.status == "running" {
            cancel(&owner, &owned.id).expect("retire unfinished owner fixture");
        }
        if peer_observed.status == "running" {
            cancel(&peer_owner, &peer.id).expect("retire peer fixture");
        }
        ensure_session_accepting_jobs(&owner).expect("reconcile failed shutdown after settlement");

        let error = shutdown_error.expect("held lifecycle must reject the shutdown snapshot");
        assert!(
            error
                .to_string()
                .contains("PI_JOBS_SESSION_SHUTDOWN_LOCK_TIMEOUT")
        );
        assert_eq!(observed.status, "killed");
        assert!(
            reaped_before_release,
            "the owned child must be reaped without acquiring lifecycle"
        );
        assert_eq!(peer_observed.status, "running");
        assert!(
            admission_fenced,
            "failed shutdown cannot reopen its owner while lifecycle is held"
        );
    }

    #[test]
    fn settlement_is_bounded_when_artifact_state_is_busy() {
        let _guard = process_test_guard();
        let root = tempfile::tempdir().expect("isolated budget");
        let id = format!("job-busy-artifact-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.path().join(format!("{id}.log")), 0, false);
        let artifact = Arc::clone(&entry.artifact);
        let handle = JobWaitHandle {
            owner_session_id: TEST_SESSION_ID.to_string(),
            hub_registry: entry.hub_registry.clone(),
            scope_lifecycle: entry.scope_lifecycle.clone(),
            id: id.clone(),
            settled_snapshot: Arc::clone(&entry.settled_snapshot),
            settled_notify: Arc::clone(&entry.settled_notify),
            cancel_deadline: Arc::clone(&entry.cancel_deadline),
        };
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let artifact_guard = artifact.lock().expect("artifact lock");
        fs4::FileExt::lock(artifact_guard.file.as_ref().expect("live artifact"))
            .expect("reserve artifact for the outstanding writer");
        settle_job_and_enqueue_notice(&id, JobStatus::Exited, Some(0), false);
        let snapshot = settled_snapshot(&handle).expect("terminal snapshot");
        assert_eq!(snapshot.status, "exited");
        assert!(
            snapshot.artifact_truncated,
            "unavailable artifact state must be reported conservatively"
        );
        assert_eq!(
            snapshot.artifact_error.as_deref(),
            Some("artifact state unavailable while snapshotting")
        );
        drop(artifact_guard);
        let budget = u64::try_from(MAX_ARTIFACT_BYTES).expect("artifact cap fits");
        assert!(
            ensure_artifact_budget(root.path(), budget, 2).is_err(),
            "the outstanding writer must keep its reservation after publication"
        );
        assert_eq!(
            Arc::strong_count(&artifact),
            1,
            "settlement must detach the artifact sink so dropping the last writer closes the file"
        );
        drop(artifact);
        // A sibling parallel test thread that called fork() while the artifact
        // fd was open briefly inherits the flock(2) open file description until
        // execve() closes CLOEXEC descriptors. Poll briefly so that OS window
        // clears without weakening the synchronous leak check above.
        let release_deadline = std::time::Instant::now() + Duration::from_millis(500);
        loop {
            match ensure_artifact_budget(root.path(), budget, 2) {
                Ok(()) => break,
                Err(_) if std::time::Instant::now() < release_deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!(
                    "releasing the last writer must admit the next job while history is retained: {error:?}"
                ),
            }
        }
        assert_eq!(
            wait(TEST_SESSION_ID, &id, Duration::ZERO)
                .expect("settled job still visible")
                .artifact_error,
            snapshot.artifact_error
        );

        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[cfg(unix)]
    #[test]
    fn artifact_sink_and_budget_lock_unlock_even_with_duplicated_open_description() {
        let root = tempfile::tempdir().expect("isolated flock dir");

        // Dropping ArtifactSink must explicitly `LOCK_UN` the open file
        // description so a duplicated descriptor (as from a concurrent sibling
        // `fork()` before `execve()`) cannot hold the live-budget reservation.
        let (artifact_path, artifact_file) =
            create_job_artifact(root.path(), "job-dup-unlock").expect("create locked artifact");
        let duplicated_artifact_fd = artifact_file.try_clone().expect("dup artifact fd");
        let sink = ArtifactSink::new(artifact_file, MAX_ARTIFACT_BYTES);
        let artifact_probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&artifact_path)
            .expect("open artifact probe");
        assert!(matches!(
            fs4::FileExt::try_lock(&artifact_probe),
            Err(fs4::TryLockError::WouldBlock)
        ));
        drop(sink);
        fs4::FileExt::try_lock(&artifact_probe)
            .expect("dropping ArtifactSink must unlock even while a dup fd remains open");
        fs4::FileExt::unlock(&artifact_probe).expect("release artifact probe lock");
        drop(duplicated_artifact_fd);

        // Dropping ArtifactBudgetLock must likewise release `.artifact-budget.lock`
        // even while a duplicated descriptor on the same open file description lives.
        let budget_lock =
            acquire_artifact_budget_lock(root.path(), || Ok(())).expect("acquire budget lock");
        let duplicated_budget_fd = budget_lock.0.try_clone().expect("dup budget lock fd");
        let budget_probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(root.path().join(".artifact-budget.lock"))
            .expect("open budget probe");
        assert!(matches!(
            fs4::FileExt::try_lock(&budget_probe),
            Err(fs4::TryLockError::WouldBlock)
        ));
        drop(budget_lock);
        fs4::FileExt::try_lock(&budget_probe)
            .expect("dropping ArtifactBudgetLock must unlock even while a dup fd remains open");
        fs4::FileExt::unlock(&budget_probe).expect("release budget probe lock");
        drop(duplicated_budget_fd);
    }

    #[test]
    fn list_is_bounded_when_artifact_state_is_busy() {
        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-busy-list-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        let artifact = Arc::clone(&entry.artifact);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let artifact_guard = artifact.lock().expect("artifact lock");
        let (listed_tx, listed_rx) = std::sync::mpsc::channel();
        let listing = std::thread::spawn(move || {
            listed_tx
                .send(list(TEST_SESSION_ID))
                .expect("return list result");
        });
        let prompt_result = listed_rx.recv_timeout(Duration::from_secs(2));
        drop(artifact_guard);
        listing.join().expect("listing thread");
        let snapshots = prompt_result
            .expect("list must not wait for a busy artifact")
            .expect("list result");
        let snapshot = snapshots
            .iter()
            .find(|snapshot| snapshot.id == id)
            .expect("busy job remains listed");
        assert!(snapshot.artifact_truncated);
        assert!(snapshot.artifact_error.is_some());

        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[test]
    fn cancellation_refuses_a_reaped_process_identity() {
        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-reaped-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let error = request_cancel(TEST_SESSION_ID, &id)
            .err()
            .expect("reaped process must not be signalled");
        assert!(error.to_string().contains("PI_JOBS_NOT_RUNNING"));
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[test]
    fn settled_job_retention_is_bounded() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut reg = JobRegistry::default();
        for index in 0..(MAX_RETAINED_SETTLED_JOBS_PER_SESSION + 3) {
            let id = format!("job-{index:03}");
            let file =
                std::fs::File::create(temp.path().join(format!("{id}.log"))).expect("artifact");
            let mut artifact = ArtifactSink::new(file, 16);
            artifact.seal();
            reg.jobs.insert(
                id.clone(),
                JobEntry {
                    schema: JOB_SCHEMA,
                    result: None,
                    result_bytes: 0,
                    owner_session_id: TEST_SESSION_ID.to_string(),
                    hub_registry: None,
                    scope_lifecycle: None,
                    delivery: JobDelivery::Background,
                    id,
                    command: "true".to_string(),
                    started_at_ms: i64::try_from(index).expect("index fits"),
                    sequence: u64::try_from(index).expect("index fits"),
                    settled_sequence: Some(u64::try_from(index).expect("index fits")),
                    status: JobStatus::Exited,
                    exit_code: Some(0),
                    pid: None,
                    artifact_path: temp.path().join(format!("job-{index:03}.log")),
                    artifact_cleanup: ArtifactCleanupOutcome {
                        policy: ArtifactRetentionPolicy::Preserve.as_str().to_string(),
                        removed_files: 0,
                        reclaimed_bytes: 0,
                    },
                    tail: Arc::new(Mutex::new(TailBuffer::new(8))),
                    artifact: Arc::new(Mutex::new(artifact)),
                    output_complete: true,
                    cancel_requested: false,
                    process_live: false,
                    settled_snapshot: Arc::new(Mutex::new(None)),
                    settled_notify: Arc::new(Notify::new()),
                    cancel_deadline: Arc::new(CancelDeadline::new()),
                },
            );
        }

        prune_settled_jobs(&mut reg);
        assert_eq!(reg.jobs.len(), MAX_RETAINED_SETTLED_JOBS_PER_SESSION);
        assert!(!reg.jobs.contains_key("job-000"));
        assert!(reg.jobs.contains_key(&format!(
            "job-{:03}",
            MAX_RETAINED_SETTLED_JOBS_PER_SESSION + 2
        )));
    }

    #[test]
    fn settled_job_retention_is_fair_across_sessions() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut reg = JobRegistry::default();
        let owner_a_id = "owner-a-job".to_string();
        let mut owner_a = synthetic_entry(&owner_a_id, temp.path().join("owner-a.log"), 0, false);
        owner_a.owner_session_id = "owner-a".to_string();
        owner_a.status = JobStatus::Exited;
        owner_a.settled_sequence = Some(0);
        reg.jobs.insert(owner_a_id.clone(), owner_a);

        for index in 0..MAX_RETAINED_SETTLED_JOBS_PER_SESSION {
            let id = format!("owner-b-{index:03}");
            let mut entry = synthetic_entry(
                &id,
                temp.path().join(format!("{id}.log")),
                u64::try_from(index + 1).expect("index fits"),
                false,
            );
            entry.owner_session_id = "owner-b".to_string();
            entry.status = JobStatus::Exited;
            entry.settled_sequence = Some(u64::try_from(index + 1).expect("index fits"));
            reg.jobs.insert(id, entry);
        }

        prune_settled_jobs(&mut reg);
        assert!(
            reg.jobs.contains_key(&owner_a_id),
            "one session's retained history must not be evicted by another session's ordinary cap"
        );
    }

    #[test]
    fn settled_job_retention_has_a_process_wide_backstop() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut reg = JobRegistry::default();
        for index in 0..=MAX_TOTAL_RETAINED_SETTLED_JOBS {
            let id = format!("global-owner-job-{index:03}");
            let mut entry = synthetic_entry(
                &id,
                temp.path().join(format!("{id}.log")),
                u64::try_from(index).expect("index fits"),
                false,
            );
            entry.owner_session_id = format!("global-owner-{index:03}");
            entry.status = JobStatus::Exited;
            entry.settled_sequence = Some(u64::try_from(index).expect("index fits"));
            reg.jobs.insert(id, entry);
        }

        prune_settled_jobs(&mut reg);
        assert_eq!(reg.jobs.len(), MAX_TOTAL_RETAINED_SETTLED_JOBS);
        assert!(!reg.jobs.contains_key("global-owner-job-000"));
        assert!(reg.jobs.contains_key(&format!(
            "global-owner-job-{MAX_TOTAL_RETAINED_SETTLED_JOBS:03}"
        )));
    }

    #[test]
    fn host_completion_notice_uses_follow_up_message_shape() {
        let marker = "[background tan tan-1 settled: completed]".to_string();
        let message = completion_notice_message(marker.clone());
        assert!(matches!(
            message,
            Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == marker
        ));
    }

    #[test]
    fn completion_notices_are_drained_only_by_their_owner_session() {
        let owner_a = format!("owner-a-{}", uuid::Uuid::new_v4().simple());
        let owner_b = format!("owner-b-{}", uuid::Uuid::new_v4().simple());
        push_completion_notice(&owner_a, "notice-a").expect("owner-a notice");
        push_completion_notice(&owner_b, "notice-b").expect("owner-b notice");

        let first = take_completion_notices(&owner_a);
        assert_eq!(first.len(), 1);
        assert!(matches!(
            &first[0],
            Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == "notice-a"
        ));
        assert!(
            take_completion_notices(&owner_a).is_empty(),
            "draining one owner must not duplicate its notice"
        );

        let second = take_completion_notices(&owner_b);
        assert_eq!(second.len(), 1);
        assert!(matches!(
            &second[0],
            Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == "notice-b"
        ));
    }

    #[test]
    fn pending_work_tracks_owner_admission_and_undelivered_notices() {
        let owner = format!("pending-work-{}", uuid::Uuid::new_v4().simple());
        let other = format!("pending-work-other-{}", uuid::Uuid::new_v4().simple());
        assert!(!has_pending_work(&owner).expect("idle owner"));
        let admission = capture_session_spawn_generation(&owner).expect("capture admission");
        assert!(has_pending_work(&owner).expect("admitted owner"));
        assert!(!has_pending_work(&other).expect("foreign admission is hidden"));
        drop(admission);
        assert!(!has_pending_work(&owner).expect("admission finished"));

        push_completion_notice(&owner, "retained result").expect("queue completion");
        assert!(has_pending_work(&owner).expect("pending notice"));
        assert!(has_pending_work(&owner).expect("observation does not consume"));
        assert!(!has_pending_work(&other).expect("foreign notice is hidden"));
        assert_eq!(take_completion_notices(&owner).len(), 1);
        assert!(!has_pending_work(&owner).expect("notice delivered"));
        assert!(has_pending_work(" ").is_err());
    }

    #[test]
    fn completion_notice_retention_is_fair_across_sessions() {
        let mut reg = JobRegistry::default();
        enqueue_completion_notice(&mut reg, "owner-a", "owner-a-notice");
        for index in 0..=MAX_COMPLETION_NOTICES_PER_SESSION {
            enqueue_completion_notice(&mut reg, "owner-b", &format!("owner-b-notice-{index}"));
        }

        assert_eq!(
            reg.notices
                .iter()
                .filter(|notice| notice.owner_session_id == "owner-a")
                .count(),
            1,
            "one owner's ordinary cap pressure must not evict another owner"
        );
        assert_eq!(
            reg.notices
                .iter()
                .filter(|notice| notice.owner_session_id == "owner-b")
                .count(),
            MAX_COMPLETION_NOTICES_PER_SESSION
        );
        assert!(
            reg.notices
                .iter()
                .all(|notice| notice.text != "owner-b-notice-0")
        );
    }

    #[test]
    fn completion_notice_retention_has_a_process_wide_backstop() {
        let mut reg = JobRegistry::default();
        for index in 0..=MAX_TOTAL_COMPLETION_NOTICES {
            enqueue_completion_notice(
                &mut reg,
                &format!("owner-{index}"),
                &format!("notice-{index}"),
            );
        }

        assert_eq!(reg.notices.len(), MAX_TOTAL_COMPLETION_NOTICES);
        assert!(reg.notices.iter().all(|notice| notice.text != "notice-0"));
        assert!(
            reg.notices
                .iter()
                .any(|notice| notice.text == format!("notice-{MAX_TOTAL_COMPLETION_NOTICES}"))
        );
    }

    #[test]
    fn restored_completion_notices_preserve_fifo_before_newer_registry_entries() {
        let mut reg = JobRegistry::default();
        enqueue_completion_notice(&mut reg, "owner-a", "newer");
        let restored = ["older-1", "older-2"]
            .into_iter()
            .map(|text| CompletionNotice {
                owner_session_id: "owner-a".to_string(),
                hub_registry: None,
                text: text.to_string(),
            })
            .collect();

        assert_eq!(restore_completion_notices_into(&mut reg, restored), 0);
        assert_eq!(
            reg.notices
                .iter()
                .map(|notice| notice.text.as_str())
                .collect::<Vec<_>>(),
            ["older-1", "older-2", "newer"]
        );
    }

    #[test]
    fn saturated_restore_keeps_the_newest_per_owner_batch() {
        let mut reg = JobRegistry::default();
        for index in
            MAX_COMPLETION_NOTICES_PER_SESSION..MAX_COMPLETION_NOTICES_PER_SESSION.saturating_mul(2)
        {
            enqueue_completion_notice(&mut reg, "owner-a", &format!("notice-{index}"));
        }
        let restored = (0..MAX_COMPLETION_NOTICES_PER_SESSION)
            .map(|index| CompletionNotice {
                owner_session_id: "owner-a".to_string(),
                hub_registry: None,
                text: format!("notice-{index}"),
            })
            .collect();

        assert_eq!(
            restore_completion_notices_into(&mut reg, restored),
            MAX_COMPLETION_NOTICES_PER_SESSION
        );
        assert_eq!(reg.notices.len(), MAX_COMPLETION_NOTICES_PER_SESSION);
        assert_eq!(
            reg.notices.front().map(|notice| notice.text.as_str()),
            Some("notice-64")
        );
        assert_eq!(
            reg.notices.back().map(|notice| notice.text.as_str()),
            Some("notice-127")
        );
    }

    #[test]
    fn host_completion_notice_rejects_empty_owner_without_consuming_capacity() {
        let valid_owner = format!("valid-owner-{}", uuid::Uuid::new_v4().simple());
        for (owner, text) in [("", "empty-owner"), ("   ", "blank-owner")] {
            let error = push_completion_notice(owner, text).expect_err("invalid owner");
            assert!(error.to_string().contains("PI_JOBS_SESSION_UNAVAILABLE"));
            assert!(
                take_completion_notices(owner).is_empty(),
                "an invalid owner must fail before consuming registry capacity"
            );
        }
        push_completion_notice(&valid_owner, "valid-notice").expect("valid notice");

        let notices = take_completion_notices(&valid_owner);
        assert_eq!(notices.len(), 1);
        assert!(matches!(
            &notices[0],
            Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == "valid-notice"
        ));
    }

    #[test]
    fn retained_text_limits_are_utf8_safe_and_explicit() {
        let oversized = "界".repeat(MAX_COMPLETION_NOTICE_BYTES);
        let truncated = truncate_utf8_bytes(&oversized, MAX_COMPLETION_NOTICE_BYTES);
        assert!(truncated.len() <= MAX_COMPLETION_NOTICE_BYTES);
        assert!(truncated.ends_with("\n...[truncated]"));

        let mut reg = JobRegistry::default();
        enqueue_completion_notice(&mut reg, TEST_SESSION_ID, &oversized);
        let retained = reg.notices.pop_front().expect("bounded notice");
        assert!(retained.text.len() <= MAX_COMPLETION_NOTICE_BYTES);
        assert!(retained.text.ends_with("\n...[truncated]"));
    }

    #[test]
    fn same_durable_session_cannot_observe_or_cancel_another_live_parents_native_job() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("native-owner-{}", uuid::Uuid::new_v4().simple());
        let id = format!("job-native-private-{}", uuid::Uuid::new_v4().simple());
        let first_scope = JobSessionScope::fixed(owner.clone());
        let second_scope = JobSessionScope::fixed(owner.clone());
        let first = first_scope.agent_hub_for_session(&owner).unwrap();
        let second = second_scope.agent_hub_for_session(&owner).unwrap();
        let artifact_path = root.join("native-private.log");
        let mut entry = synthetic_entry(&id, artifact_path.clone(), 0, true);
        entry.owner_session_id.clone_from(&owner);
        entry.schema = host_task::TASK_SCHEMA;
        entry.hub_registry = Some(Arc::clone(&first));
        entry.pid = None;
        entry.command = "private native assignment".to_string();
        registry().lock().unwrap().jobs.insert(id.clone(), entry);

        assert_eq!(
            list(&owner).unwrap().len(),
            1,
            "an explicit unscoped host observer retains its durable-owner contract",
        );
        {
            let _foreign = crate::agent_hub::enter_registry(Arc::clone(&second));
            assert!(list(&owner).unwrap().is_empty());
            for error in [
                wait(&owner, &id, Duration::ZERO).expect_err("foreign wait"),
                request_cancel(&owner, &id).err().expect("foreign cancel"),
            ] {
                let rendered = error.to_string();
                assert!(rendered.contains("PI_JOBS_UNKNOWN_ID"));
                assert!(!rendered.contains("private native assignment"));
                assert!(!rendered.contains(&artifact_path.display().to_string()));
            }
        }
        assert!(!registry().lock().unwrap().jobs[&id].cancel_requested);
        let handle = {
            let _owner = crate::agent_hub::enter_registry(Arc::clone(&first));
            assert_eq!(list(&owner).unwrap().len(), 1);
            wait_handle(&owner, &id).unwrap()
        };
        assert!(Arc::ptr_eq(handle.hub_registry.as_ref().unwrap(), &first));
        {
            let _foreign = crate::agent_hub::enter_registry(second);
            assert_eq!(snapshot_now_best_effort(&handle).unwrap().id, id);
        }
        {
            let _owner = crate::agent_hub::enter_registry(first);
            request_cancel(&owner, &id).unwrap();
        }
        assert!(registry().lock().unwrap().jobs[&id].cancel_requested);
        registry().lock().unwrap().jobs.remove(&id);
    }

    #[test]
    fn scope_shutdown_waits_for_the_last_foreground_cleanup_clone_after_scope_drop() {
        let _guard = process_test_guard();
        let scope = JobSessionScope::fixed("retained-foreground-cleanup");
        let invocation = scope.begin_invocation().unwrap();
        let process_owner = invocation.clone();
        let terminal_owner = invocation.clone();
        assert_eq!(
            scope.lifecycle.active_invocations.load(Ordering::Acquire),
            1
        );
        drop(invocation);
        assert_eq!(
            scope.lifecycle.active_invocations.load(Ordering::Acquire),
            1
        );
        let shutdown = scope.begin_shutdown().unwrap();
        let error = scope.begin_invocation().unwrap_err();
        assert!(error.to_string().contains("PI_JOBS_SCOPE_CLOSED"));
        assert_eq!(
            scope.lifecycle.active_invocations.load(Ordering::Acquire),
            1
        );
        drop(scope);
        futures::executor::block_on(async {
            let error = shutdown
                .finish_children(Duration::from_millis(20))
                .await
                .expect_err("retained foreground resources cannot be certified as drained");
            assert!(
                error
                    .to_string()
                    .contains("PI_HUB_SCOPE_SHUTDOWN_INCOMPLETE")
            );
            drop(process_owner);
            let mut finish = Box::pin(shutdown.finish());
            assert!(
                futures::poll!(&mut finish).is_pending(),
                "one resource owner still retains this admission"
            );
            drop(terminal_owner);
            finish.await.unwrap();
        });
    }

    #[test]
    fn unconfirmed_foreground_cleanup_remains_an_error_after_every_owner_drops() {
        let _guard = process_test_guard();
        let scope = JobSessionScope::fixed("uncertain-foreground-cleanup");
        let independent = JobSessionScope::fixed("uncertain-foreground-cleanup");
        let invocation = scope.begin_invocation().unwrap();
        let release_owner = invocation.clone();
        let shutdown = scope.begin_shutdown().unwrap();
        release_owner.mark_unconfirmed();
        drop(invocation);
        drop(release_owner);
        assert_eq!(
            scope.lifecycle.active_invocations.load(Ordering::Acquire),
            0
        );
        futures::executor::block_on(async {
            let error = shutdown.finish().await.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("PI_JOBS_SCOPE_FOREGROUND_UNCONFIRMED")
            );
            let retry = scope.begin_shutdown().unwrap().finish().await.unwrap_err();
            assert!(
                retry
                    .to_string()
                    .contains("PI_JOBS_SCOPE_FOREGROUND_UNCONFIRMED"),
                "retry cannot erase a lost release acknowledgement"
            );
            independent
                .begin_shutdown()
                .unwrap()
                .finish()
                .await
                .unwrap();
        });
    }

    #[test]
    fn scope_shutdown_drops_a_stalled_session_resolver_and_refuses_late_resolution() {
        struct PendingResolver(Arc<std::sync::atomic::AtomicUsize>);

        impl std::future::Future for PendingResolver {
            type Output = Option<String>;

            fn poll(
                self: std::pin::Pin<&mut Self>,
                _cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Self::Output> {
                std::task::Poll::Pending
            }
        }

        impl Drop for PendingResolver {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }

        let _guard = process_test_guard();
        let scope = JobSessionScope::fixed("stalled-scope-resolver");
        let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        scope.bind({
            let started = Arc::clone(&started);
            let dropped = Arc::clone(&dropped);
            Arc::new(move || {
                started.fetch_add(1, Ordering::AcqRel);
                Box::pin(PendingResolver(Arc::clone(&dropped)))
            })
        });
        futures::executor::block_on(async {
            let mut resolution = Box::pin(scope.session_id());
            assert!(futures::poll!(&mut resolution).is_pending());
            assert_eq!(started.load(Ordering::Acquire), 1);
            assert_eq!(dropped.load(Ordering::Acquire), 0);
            drop(scope.begin_shutdown().unwrap());
            let std::task::Poll::Ready(result) = futures::poll!(&mut resolution) else {
                panic!("scope retirement must wake the original pending resolver");
            };
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("PI_JOBS_SCOPE_CLOSED")
            );
            assert_eq!(dropped.load(Ordering::Acquire), 1);
            assert!(scope.session_id().await.is_err());
            assert_eq!(
                started.load(Ordering::Acquire),
                1,
                "late admission must not even start the resolver"
            );
            scope.begin_shutdown().unwrap().finish().await.unwrap();
        });
    }

    #[test]
    fn scope_shutdown_signal_is_permanent_shared_and_independent_of_same_id_peers() {
        let _guard = process_test_guard();
        futures::executor::block_on(async {
            let scope = JobSessionScope::fixed("shared-shutdown-signal");
            let cloned = scope.clone();
            let peer = JobSessionScope::fixed("shared-shutdown-signal");
            let mut first = Box::pin(scope.wait_for_shutdown());
            let mut second = Box::pin(cloned.wait_for_shutdown());
            let mut foreign = Box::pin(peer.wait_for_shutdown());
            assert!(futures::poll!(&mut first).is_pending());
            assert!(futures::poll!(&mut second).is_pending());
            assert!(futures::poll!(&mut foreign).is_pending());
            drop(scope.begin_shutdown().unwrap());
            assert!(futures::poll!(&mut first).is_ready());
            assert!(futures::poll!(&mut second).is_ready());
            assert!(futures::poll!(&mut foreign).is_pending());
            let mut late = Box::pin(cloned.wait_for_shutdown());
            assert!(futures::poll!(&mut late).is_ready());
            scope.begin_shutdown().unwrap().finish().await.unwrap();
        });
    }

    #[test]
    fn scope_shutdown_does_not_block_first_poll_behind_a_busy_child_hub() {
        let _guard = process_test_guard();
        let root = tempfile::tempdir().unwrap();
        let scope = JobSessionScope::fixed("busy-scope-hub");
        let hub = scope.agent_hub_for_session("busy-scope-hub").unwrap();
        let child = {
            let mut hub = hub.lock().unwrap();
            hub.set_dir_for_tests(root.path().to_path_buf());
            hub.register("starting", "not yet owned by a native lease")
                .unwrap()
        };
        futures::executor::block_on(async {
            let finish = {
                let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
                let held = hub.lock().unwrap();
                let shutdown = scope.begin_shutdown().unwrap();
                let mut signal = Box::pin(scope.wait_for_shutdown());
                assert!(
                    std::future::Future::poll(signal.as_mut(), &mut cx).is_ready(),
                    "retirement is visible before the busy hub unlocks"
                );
                assert_eq!(
                    held.get(&child.id).unwrap().status,
                    crate::agent_hub::ChildStatus::Starting
                );
                let mut finish = Box::pin(shutdown.finish());
                assert!(std::future::Future::poll(finish.as_mut(), &mut cx).is_pending());
                finish
            };
            finish.await.unwrap();
        });
        assert_eq!(
            hub.lock().unwrap().get(&child.id).unwrap().status,
            crate::agent_hub::ChildStatus::Cancelled
        );
    }

    #[test]
    fn scope_shutdown_reports_unreaped_native_process_without_losing_pid_authority() {
        let _guard = process_test_guard();
        let root = tempfile::tempdir().unwrap();
        let scope = JobSessionScope::fixed("unreaped-native-process");
        let hub = scope
            .agent_hub_for_session("unreaped-native-process")
            .unwrap();
        let child = {
            let mut hub = hub.lock().unwrap();
            hub.set_dir_for_tests(root.path().to_path_buf());
            let child = hub.register("worker", "pending cleanup").unwrap();
            hub.mark_running(&child.id, 123);
            child
        };
        let shutdown = scope.begin_shutdown().unwrap();
        assert_eq!(hub.lock().unwrap().control_pid(&child.id), Some(123));
        let error =
            futures::executor::block_on(shutdown.finish_children(Duration::from_millis(20)))
                .expect_err("terminal status alone cannot prove process reap");
        assert!(
            error
                .to_string()
                .contains("PI_HUB_SCOPE_SHUTDOWN_INCOMPLETE")
        );
        {
            let mut hub = hub.lock().unwrap();
            assert_eq!(
                hub.get(&child.id).unwrap().status,
                crate::agent_hub::ChildStatus::Cancelled
            );
            assert_eq!(hub.control_pid(&child.id), Some(123));
            assert!(hub.register("late", "must stay fenced").is_err());
            hub.mark_process_reaped(&child.id);
        }
        futures::executor::block_on(shutdown.finish()).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scope_shutdown_fences_shell_spawn_and_publication_even_when_its_token_is_dropped() {
        let _guard = process_test_guard();
        for before_spawn in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let owner = format!("scope-shell-race-{}", uuid::Uuid::new_v4().simple());
            let scope = JobSessionScope::fixed(owner.clone());
            let retained_scope = scope.clone();
            let hub = scope.agent_hub_for_session(&owner).unwrap();
            let pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let close = {
                let scope = scope.clone();
                Arc::new(move || drop(scope.begin_shutdown().unwrap()))
                    as Arc<dyn Fn() + Send + Sync>
            };
            let hooks = SpawnBackgroundTestHooks {
                owner_session_id: Some(owner.clone()),
                before_os_spawn: before_spawn.then(|| Arc::clone(&close)),
                before_registry_publication: (!before_spawn).then(|| {
                    let close = Arc::clone(&close);
                    let pid = Arc::clone(&pid);
                    Arc::new(move |spawned| {
                        pid.store(spawned, Ordering::Release);
                        close();
                    }) as Arc<dyn Fn(u32) + Send + Sync>
                }),
                ..SpawnBackgroundTestHooks::default()
            };
            let hook_guard = install_spawn_background_test_hooks(hooks);
            let error = {
                let _hub = crate::agent_hub::enter_registry(Arc::clone(&hub));
                spawn_background(
                    &owner,
                    root.path(),
                    Some("/bin/sh"),
                    None,
                    "sleep 30",
                    Some(60),
                    Some(root.path()),
                )
                .expect_err("shutdown must win before publication")
            };
            drop(hook_guard);
            assert!(error.to_string().contains("PI_JOBS_SCOPE_CLOSED"));
            assert!(list(&owner).unwrap().is_empty());
            assert!(!has_pending_work(&owner).unwrap());
            assert!(take_completion_notices(&owner).is_empty());
            assert!(retained_scope.agent_hub_for_session(&owner).is_err());
            {
                let _hub = crate::agent_hub::enter_registry(hub);
                assert!(ShellJobAdmission::new(&owner).is_err());
            }
            if let Some(pid) =
                rustix::process::Pid::from_raw(i32::try_from(pid.load(Ordering::Acquire)).unwrap())
            {
                assert!(
                    rustix::process::test_kill_process(pid).is_err(),
                    "a child created before the fence must be reaped before refusal"
                );
            }
            futures::executor::block_on(scope.begin_shutdown().unwrap().finish()).unwrap();

            // The same durable ID is still usable from a different live
            // registry; the permanent fence belongs only to the old scope.
            let peer = JobSessionScope::fixed(owner.clone());
            let peer_hub = peer.agent_hub_for_session(&owner).unwrap();
            let _peer = crate::agent_hub::enter_registry(peer_hub);
            let job = spawn_background(
                &owner,
                root.path(),
                Some("/bin/sh"),
                None,
                "printf independent-peer",
                Some(5),
                Some(root.path()),
            )
            .unwrap();
            let result = wait(&owner, &job.id, Duration::from_secs(10)).unwrap();
            assert_eq!(result.status, "exited");
            assert!(result.output_tail.contains("independent-peer"));
            assert_eq!(take_completion_notices(&owner).len(), 1);
        }
    }

    #[test]
    fn native_completion_restoration_preserves_its_parent_without_a_retained_job_descriptor() {
        let _guard = process_test_guard();
        let owner = format!("native-notice-{}", uuid::Uuid::new_v4().simple());
        let first_scope = JobSessionScope::fixed(owner.clone());
        let second_scope = JobSessionScope::fixed(owner.clone());
        let first = first_scope.agent_hub_for_session(&owner).unwrap();
        let second = second_scope.agent_hub_for_session(&owner).unwrap();
        let error = push_completion_notice_in_hub("replacement-owner", "misrouted result", &first)
            .expect_err("the captured hub belongs to the original durable owner");
        assert!(error.to_string().contains("PI_HUB_SESSION_CHANGED"));
        assert!(take_completion_notices("replacement-owner").is_empty());
        push_completion_notice_in_hub(&owner, "first private result", &first).unwrap();
        assert!(take_owned_completion_notices(&owner, Some(&second)).is_empty());
        let notices = take_owned_completion_notices(&owner, Some(&first));
        assert_eq!(notices.len(), 1);
        {
            let _foreign = crate::agent_hub::enter_registry(Arc::clone(&second));
            restore_completion_notices(
                notices
                    .into_iter()
                    .map(|(hub, message)| (owner.clone(), hub, message))
                    .collect(),
            );
            assert!(take_completion_notices(&owner).is_empty());
        }
        let restored = take_owned_completion_notices(&owner, Some(&first));
        assert_eq!(restored.len(), 1);
        assert!(Arc::ptr_eq(restored[0].0.as_ref().unwrap(), &first));
        assert!(matches!(
            &restored[0].1,
            Message::User(UserMessage {
                content: UserContent::Text(text),
                ..
            }) if text == "first private result"
        ));
    }

    #[test]
    fn native_admission_rejects_a_resolver_switch_before_registering_work() {
        let _guard = process_test_guard();
        let original = format!("native-admission-{}", uuid::Uuid::new_v4().simple());
        let scope = JobSessionScope::fixed(original.clone());
        let hub = scope.agent_hub_for_session(&original).unwrap();
        let _owner = crate::agent_hub::enter_registry(hub);
        let error = admit_owned_task("replacement-session")
            .err()
            .expect("owner mismatch");
        assert!(error.to_string().contains("PI_HUB_SESSION_CHANGED"));
        drop(admit_owned_task(&original).expect("original owner remains valid"));
    }

    #[test]
    fn cross_session_job_ids_fail_closed_without_metadata() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("owner-{}", uuid::Uuid::new_v4().simple());
        let foreign_owner = format!("foreign-{}", uuid::Uuid::new_v4().simple());
        let id = format!("job-private-{}", uuid::Uuid::new_v4().simple());
        let artifact_path = root.join("private-artifact.log");
        let mut entry = synthetic_entry(&id, artifact_path.clone(), 0, false);
        entry.owner_session_id.clone_from(&owner);
        entry.command = "printf private-command".to_string();
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        assert_eq!(list(&owner).expect("owner list").len(), 1);
        assert!(list(&foreign_owner).expect("foreign list").is_empty());
        for error in [
            wait(&foreign_owner, &id, Duration::ZERO).expect_err("foreign wait"),
            request_cancel(&foreign_owner, &id)
                .err()
                .expect("foreign cancel"),
        ] {
            let rendered = error.to_string();
            assert!(rendered.contains("PI_JOBS_UNKNOWN_ID"));
            assert!(!rendered.contains("private-command"));
            assert!(!rendered.contains(&artifact_path.display().to_string()));
        }

        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[test]
    fn spawn_list_wait_cycle() {
        let _guard = process_test_guard();
        let root = temp_root();
        #[cfg(unix)]
        JOB_STREAM_PREPARE_CALLS.store(0, Ordering::Relaxed);
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            "echo job-output-marker",
            Some(30),
            Some(&root),
        )
        .expect("spawn");
        #[cfg(unix)]
        assert_eq!(
            JOB_STREAM_PREPARE_CALLS.load(Ordering::Relaxed),
            2,
            "the production spawn path must make both pipe readers cancellation-aware"
        );
        assert_eq!(snapshot.status, "running");
        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(10)).expect("wait");
        assert_eq!(settled.status, "exited");
        assert_eq!(settled.exit_code, Some(0));
        assert!(settled.output_tail.contains("job-output-marker"));
        assert!(settled.output_complete);
        assert!(!settled.artifact_truncated);
        assert!(settled.artifact_error.is_none());
        assert!(std::path::Path::new(&settled.artifact_path).exists());
        let listed = list(TEST_SESSION_ID).expect("list");
        assert!(listed.iter().any(|job| job.id == settled.id));
        let notices = take_completion_notices(TEST_SESSION_ID);
        assert!(
            notices.iter().any(|message| matches!(
                message,
                Message::User(UserMessage {
                    content: UserContent::Text(text),
                    ..
                }) if text.contains(&settled.id) && text.contains("job-output-marker")
            )),
            "settled publication and its completion notice must be atomic"
        );
    }

    #[test]
    fn background_metadata_excludes_configured_shell_prefix() {
        let _guard = process_test_guard();
        let root = temp_root();
        let prefix_secret = "PI_PRIVATE_PREFIX_MARKER=must-not-leak";
        let user_command = "printf prefix-metadata-ok";
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            Some(prefix_secret),
            user_command,
            Some(30),
            Some(&root),
        )
        .expect("spawn with configured prefix");
        assert_eq!(snapshot.command, user_command);
        assert!(!snapshot.command.contains(prefix_secret));
        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(10))
            .expect("prefixed job settles");
        assert_eq!(settled.command, user_command);
        assert!(!settled.command.contains(prefix_secret));

        let notices = take_completion_notices(TEST_SESSION_ID);
        let rendered = notices
            .iter()
            .filter_map(|message| match message {
                Message::User(UserMessage {
                    content: UserContent::Text(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(rendered.contains(user_command));
        assert!(!rendered.contains(prefix_secret));
    }

    #[test]
    fn background_metadata_bounds_retained_user_command() {
        let _guard = process_test_guard();
        let root = temp_root();
        let user_command = format!(
            "printf retained-command-ok\n# {}",
            "界".repeat(MAX_RETAINED_COMMAND_BYTES / 3 + 100)
        );
        assert!(user_command.len() > MAX_RETAINED_COMMAND_BYTES);

        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            &user_command,
            Some(30),
            Some(&root),
        )
        .expect("spawn with oversized user command");
        assert!(snapshot.command.len() <= MAX_RETAINED_COMMAND_BYTES);
        assert!(snapshot.command.ends_with("\n...[truncated]"));

        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(10))
            .expect("oversized-command job settles");
        assert_eq!(settled.command, snapshot.command);
        assert!(settled.output_tail.contains("retained-command-ok"));
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[test]
    fn settled_waits_accept_extreme_durations_without_overflow() {
        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-huge-wait-{}", uuid::Uuid::new_v4().simple());
        let mut entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        entry.status = JobStatus::Exited;
        entry.exit_code = Some(0);
        entry.output_complete = true;
        let snapshot = JobSnapshot::from_source_best_effort(&JobSnapshotSource::from_entry(&entry));
        *entry
            .settled_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let async_snapshot = runtime
            .block_on(wait_async(TEST_SESSION_ID, &id, Duration::MAX))
            .expect("async settled wait");
        assert_eq!(async_snapshot.status, "exited");
        let sync_snapshot = wait(TEST_SESSION_ID, &id, Duration::MAX).expect("sync settled wait");
        assert_eq!(sync_snapshot.status, "exited");

        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[derive(Default)]
    struct WaitWakeCounter(std::sync::atomic::AtomicUsize);

    impl std::task::Wake for WaitWakeCounter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn wait_test_clock() -> (
        crate::agent_cx::AgentCx,
        Arc<asupersync::time::VirtualClock>,
        asupersync::time::TimerDriverHandle,
    ) {
        use asupersync::time::{TimerDriverHandle, VirtualClock};

        let clock = Arc::new(VirtualClock::starting_at(Time::from_secs(42)));
        let timer = TimerDriverHandle::with_virtual_clock(Arc::clone(&clock));
        let cx = asupersync::Cx::new_with_drivers(
            asupersync::types::RegionId::new_for_test(7, 0),
            asupersync::types::TaskId::new_for_test(9, 0),
            asupersync::Budget::INFINITE,
            None,
            None,
            None,
            Some(timer.clone()),
            None,
        );
        (crate::agent_cx::AgentCx::from_cx(cx), clock, timer)
    }

    #[test]
    fn async_wait_cancellation_wakes_without_job_or_clock_progress() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-cancel-wait-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        let completion = Arc::clone(&entry.settled_snapshot);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let (owner, _clock, timer) = wait_test_clock();
        let wakes = Arc::new(WaitWakeCounter::default());
        let waker = Waker::from(Arc::clone(&wakes));
        let mut task = Context::from_waker(&waker);
        let mut waiting = Box::pin(wait_async(TEST_SESSION_ID, &id, Duration::from_hours(3)));
        {
            let _current = owner.cx().clone().set_current_restricted();
            assert!(waiting.as_mut().poll(&mut task).is_pending());
        }
        assert_eq!(
            wakes.0.load(Ordering::SeqCst),
            0,
            "waiting must not busy-poll"
        );
        let unrelated = crate::agent_cx::AgentCx::for_request();
        let _current = unrelated.cx().clone().set_current_restricted();
        owner.cancel_with(
            asupersync::types::CancelKind::User,
            Some("cancel quiet wait"),
        );
        assert!(
            wakes.0.load(Ordering::SeqCst) > 0,
            "owner cancellation must wake a wait without job output or a timer tick"
        );
        assert_eq!(timer.now(), Time::from_secs(42));
        let Poll::Ready(Err(error)) = waiting.as_mut().poll(&mut task) else {
            panic!("a pending wait must observe its owner's cancellation immediately");
        };
        assert!(error.to_string().contains("PI_JOBS_WAIT_CANCELLED"));
        assert!(!unrelated.is_cancel_requested());
        assert!(completion.lock().expect("completion state").is_none());
        let entry = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id)
            .expect("cancelled observer retains its job");
        assert_eq!(entry.status, JobStatus::Running);
        assert!(
            !entry.cancel_requested,
            "cancelling an observer must not cancel the job"
        );
    }

    #[test]
    fn dropped_async_wait_unregisters_its_cancellation_waker() {
        use std::future::Future;
        use std::task::{Context, Waker};

        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-dropped-wait-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let (owner, _clock, _timer) = wait_test_clock();
        let wakes = Arc::new(WaitWakeCounter::default());
        let waker = Waker::from(Arc::clone(&wakes));
        let mut task = Context::from_waker(&waker);
        let mut waiting = Box::pin(wait_async(TEST_SESSION_ID, &id, Duration::from_hours(3)));
        {
            let _current = owner.cx().clone().set_current_restricted();
            assert!(waiting.as_mut().poll(&mut task).is_pending());
        }
        drop(waiting);
        let before = wakes.0.load(Ordering::SeqCst);
        owner.cancel_with(
            asupersync::types::CancelKind::User,
            Some("after wait was dropped"),
        );
        assert_eq!(
            wakes.0.load(Ordering::SeqCst),
            before,
            "a retired wait must not retain an owner-cancellation registration"
        );
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[test]
    fn overflowing_async_waits_keep_their_owner_clock_and_accept_real_settlement() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};

        let _guard = process_test_guard();
        let root = temp_root();
        for timeout in [
            // Exactly 2^64 nanoseconds formerly wrapped to a zero timeout.
            Duration::from_nanos(u64::MAX) + Duration::from_nanos(1),
            Duration::from_nanos(u64::MAX),
            Duration::MAX,
        ] {
            let id = format!("job-overflow-wait-{}", uuid::Uuid::new_v4().simple());
            let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .jobs
                .insert(id.clone(), entry);

            let (owner, clock, timer) = wait_test_clock();
            let wakes = Arc::new(WaitWakeCounter::default());
            let waker = Waker::from(Arc::clone(&wakes));
            let mut task = Context::from_waker(&waker);
            let mut waiting = Box::pin(wait_async(TEST_SESSION_ID, &id, timeout));
            {
                let _current = owner.cx().clone().set_current_restricted();
                assert!(waiting.as_mut().poll(&mut task).is_pending());
            }

            // Poll migration must not rearm a later timer on the new poller's
            // unrelated clock. Advance only the original owner between polls.
            let (unrelated, _unrelated_clock, _unrelated_timer) = wait_test_clock();
            let _current = unrelated.cx().clone().set_current_restricted();
            for hour in 1..=2 {
                let before = wakes.0.load(Ordering::SeqCst);
                clock.advance_to(Time::from_secs(42 + hour * 3600));
                let _ = timer.process_timers();
                assert!(
                    wakes.0.load(Ordering::SeqCst) > before,
                    "the captured owner's clock must wake every intermediate slice"
                );
                assert!(
                    waiting.as_mut().poll(&mut task).is_pending(),
                    "overflow and intermediate slices must not expire a huge wait"
                );
            }

            settle_job_without_notice(&id, JobStatus::Exited, Some(0), true);
            // A committed result remains authoritative if observer cancellation
            // arrives in the same interval before its next poll.
            owner.cancel_with(
                asupersync::types::CancelKind::User,
                Some("after settlement"),
            );
            let Poll::Ready(Ok(snapshot)) = waiting.as_mut().poll(&mut task) else {
                panic!("real settlement must complete a huge wait despite late cancellation");
            };
            assert_eq!(snapshot.status, "exited");
            assert_eq!(snapshot.exit_code, Some(0));
            registry()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .jobs
                .remove(&id);
        }
    }

    #[test]
    fn async_wait_slices_do_not_become_premature_deadlines() {
        let now = Instant::now();
        let deadline = now.checked_add(Duration::from_hours(3));
        assert_eq!(
            remaining_wait_slice(now, deadline),
            Some(MAX_ASYNC_WAIT_SLICE)
        );
        let after_one_slice = now
            .checked_add(MAX_ASYNC_WAIT_SLICE)
            .expect("one-hour instant");
        assert_eq!(
            remaining_wait_slice(after_one_slice, deadline),
            Some(MAX_ASYNC_WAIT_SLICE),
            "an intermediate timer wake must continue waiting"
        );
        assert_eq!(
            remaining_wait_slice(deadline.expect("representable deadline"), deadline),
            None
        );
        assert_eq!(
            remaining_wait_slice(now, now.checked_add(Duration::MAX)),
            Some(MAX_ASYNC_WAIT_SLICE),
            "an unrepresentable deadline must remain a bounded infinite wait"
        );
    }

    #[test]
    fn async_wait_continues_after_intermediate_timer_slice() {
        let _guard = process_test_guard();
        let root = temp_root();
        let id = format!("job-sliced-wait-{}", uuid::Uuid::new_v4().simple());
        let entry = synthetic_entry(&id, root.join(format!("{id}.log")), 0, false);
        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .insert(id.clone(), entry);

        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let remained_pending = runtime.block_on(async {
            let cx = crate::agent_cx::AgentCx::for_current_or_request();
            let now = cx
                .cx()
                .timer_driver()
                .map_or_else(asupersync::time::wall_now, |timer| timer.now());
            let waiting = wait_async_with_slice(
                TEST_SESSION_ID,
                &id,
                Duration::from_secs(1),
                Duration::from_millis(5),
            )
            .fuse();
            let observation = asupersync::time::sleep(now, Duration::from_millis(30)).fuse();
            futures::pin_mut!(waiting, observation);
            matches!(
                futures::future::select(waiting, observation).await,
                futures::future::Either::Right(((), _))
            )
        });
        assert!(
            remained_pending,
            "an intermediate timer slice must not complete a still-running job wait"
        );

        registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .jobs
            .remove(&id);
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_preserves_the_exit_code_from_a_term_handler() {
        let _guard = process_test_guard();
        let root = temp_root();
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            "trap 'exit 42' TERM; echo handler-ready; while :; do sleep 1; done",
            Some(30),
            Some(&root),
        )
        .expect("spawn shell with a TERM handler");
        wait_for_output(&snapshot.id, "handler-ready", Duration::from_secs(5));
        let cancelled = cancel(TEST_SESSION_ID, &snapshot.id).expect("cancel");
        assert_eq!(cancelled.status, "killed");
        assert_eq!(cancelled.exit_code, Some(42));
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[cfg(unix)]
    #[test]
    fn cancel_kills_running_job() {
        let _guard = process_test_guard();
        let root = temp_root();
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            "trap '' TERM; echo cancel-ready; while :; do sleep 1; done",
            Some(120),
            Some(&root),
        )
        .expect("spawn");
        wait_for_output(&snapshot.id, "cancel-ready", Duration::from_secs(2));
        let started = Instant::now();
        let cancelled = cancel(TEST_SESSION_ID, &snapshot.id).expect("cancel");
        assert_eq!(cancelled.status, "killed");
        assert!(
            started.elapsed() >= TERMINATE_GRACE,
            "TERM-ignoring job must reach KILL escalation"
        );
        assert!(cancelled.output_complete);
        #[cfg(unix)]
        assert!(!process_exists(snapshot.pid.expect("pid")));
        // Drain the completion notice (pushed asynchronously by the monitor
        // thread) so it cannot leak into concurrently running agent-loop
        // tests through the process-global follow-up queue.
        for _ in 0..200 {
            let drained = take_completion_notices(TEST_SESSION_ID);
            if drained.iter().any(|message| {
                matches!(
                    message,
                    Message::User(UserMessage {
                        content: UserContent::Text(text),
                        ..
                    }) if text.contains(&snapshot.id)
                )
            }) {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::too_many_lines)]
    fn assert_escaped_child_cleanup(root_ignores_term: bool, timeout: bool) {
        struct CancelJobOnDrop(String);

        impl Drop for CancelJobOnDrop {
            fn drop(&mut self) {
                let _ = cancel(TEST_SESSION_ID, &self.0);
                let _ = wait(TEST_SESSION_ID, &self.0, Duration::from_secs(6));
                let _ = take_completion_notices(TEST_SESSION_ID);
            }
        }

        let _guard = process_test_guard();
        let root = temp_root();
        let parent_script = root.join("cancellation-parent.sh");
        let child_script = root.join("cancellation-escaped-child.sh");
        let descendant_pid_path = root.join("cancellation-descendant.pid");
        std::fs::write(
            &parent_script,
            "#!/bin/sh\nif [ \"$3\" = ignore ]; then trap '' TERM; fi\nsetsid /bin/sh \"$1\" \"$2\" &\nwait\n",
        )
        .expect("parent fixture");
        std::fs::write(
            &child_script,
            "#!/bin/sh\ntrap '' TERM\nprintf '%s' \"$$\" > \"$1\"\nprintf 'escaped-stdout-ready\\n'\nprintf 'escaped-stderr-ready\\n' >&2\nexec /bin/sleep 300\n",
        )
        .expect("escaped child fixture");
        // exec replaces the jobs shell's EXIT/wait wrapper, so the default
        // TERM case really reaps the root before its escaped child exits.
        let command = format!(
            "exec /bin/sh '{}' '{}' '{}' {}",
            parent_script.display(),
            child_script.display(),
            descendant_pid_path.display(),
            if root_ignores_term { "ignore" } else { "exit" },
        );
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            Some("/bin/sh"),
            None,
            &command,
            Some(if timeout { 10 } else { 120 }),
            Some(&root),
        )
        .expect("spawn escaped child fixture");
        // Arm cleanup before readiness can fail; the timeout leaves a margin
        // beyond both bounded readiness waits below.
        let _job_cleanup = CancelJobOnDrop(snapshot.id.clone());
        wait_for_output(&snapshot.id, "escaped-stdout-ready", Duration::from_secs(2));
        wait_for_output(&snapshot.id, "escaped-stderr-ready", Duration::from_secs(2));
        let descendant_pid = std::fs::read_to_string(&descendant_pid_path)
            .expect("escaped child pid")
            .parse::<u32>()
            .expect("numeric escaped child pid");
        // This independent cleanup stays armed until after the assertions and
        // retains birth/pidfd identity instead of a potentially reused PID.
        let _descendant_cleanup = crate::tools::ProcessTreeCleanup::capture(Some(descendant_pid));
        let root_pid = snapshot.pid.expect("live root pid");
        let stat = std::fs::read_to_string(format!("/proc/{descendant_pid}/stat"))
            .expect("live escaped child");
        let fields: Vec<_> = stat
            .rsplit_once(')')
            .expect("process stat comm")
            .1
            .split_whitespace()
            .collect();
        assert_eq!(fields[1], root_pid.to_string(), "child must still be owned");
        assert_eq!(
            fields[2],
            descendant_pid.to_string(),
            "the child must have escaped the root's process group"
        );

        let settled = if timeout {
            wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(15)).expect("timeout settles")
        } else {
            cancel(TEST_SESSION_ID, &snapshot.id).expect("cancellation settles")
        };
        let _ = take_completion_notices(TEST_SESSION_ID);
        let deadline = Instant::now() + Duration::from_secs(2);
        let descendant_running = loop {
            let running = match std::fs::read_to_string(format!("/proc/{descendant_pid}/stat")) {
                Ok(stat) => {
                    let state = stat
                        .rsplit_once(')')
                        .and_then(|(_, fields)| fields.split_whitespace().next())
                        .expect("valid process state");
                    !matches!(state, "Z" | "X")
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => panic!("inspect escaped child: {error}"),
            };
            if !running || Instant::now() >= deadline {
                break running;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        // A dead grandchild may remain as PID 1's zombie in a container. It
        // cannot execute or retain pipes; our direct child must be reaped.
        assert!(!descendant_running, "escaped TERM-ignoring child survived");
        assert!(
            !Path::new(&format!("/proc/{root_pid}")).exists(),
            "the monitor must reap its root"
        );
        assert_eq!(settled.status, if timeout { "timedOut" } else { "killed" });
        assert!(
            settled.output_complete,
            "both inherited output pipes must reach EOF before settlement"
        );
        assert_eq!(JOB_PUMP_THREADS_IN_FLIGHT.load(Ordering::Acquire), 0);
        let artifact = std::fs::read_to_string(&settled.artifact_path).expect("job output");
        assert!(artifact.contains("escaped-stdout-ready"));
        assert!(artifact.contains("escaped-stderr-ready"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cancel_reaps_escaped_child_after_root_exits_on_term() {
        assert_escaped_child_cleanup(false, false);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cancel_kills_escaped_child_when_root_ignores_term() {
        assert_escaped_child_cleanup(true, false);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn timeout_reaps_escaped_child_after_root_exits_on_term() {
        assert_escaped_child_cleanup(false, true);
    }

    #[cfg(unix)]
    #[test]
    fn background_child_cleanup_preserves_an_already_reaped_exit_status() {
        let _guard = process_test_guard();
        let mut command = std::process::Command::new("/bin/sh");
        command.args(["-c", "exit 37"]);
        crate::tools::isolate_command_process_group(&mut command);
        let child = crate::tools::spawn_command_with_job_discipline(&mut command)
            .expect("spawn completed child");
        let mut child = BackgroundChild::new(child);
        let deadline = Instant::now() + Duration::from_secs(2);
        while child.try_wait().expect("poll child").is_none() {
            assert!(Instant::now() < deadline, "child did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(child.kill_and_wait(), Some(37));
        assert_eq!(child.id(), None);
        assert_eq!(child.kill_and_wait(), None);
    }

    #[test]
    fn wait_rejects_unknown_id() {
        let err = wait(
            TEST_SESSION_ID,
            "job-does-not-exist",
            Duration::from_millis(10),
        )
        .unwrap_err();
        assert!(err.to_string().contains("PI_JOBS_UNKNOWN_ID"));
    }

    #[test]
    fn artifact_creation_failure_happens_before_process_spawn() {
        let _guard = process_test_guard();
        let root = temp_root();
        std::fs::write(root.join("jobs"), "not a directory").expect("conflicting jobs path");
        let marker = root.join("spawned-marker");
        let command = format!("printf ran > '{}'", marker.display());

        let err = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            &command,
            Some(30),
            Some(&root),
        )
        .expect_err("artifact creation must fail");
        assert!(
            err.to_string()
                .contains("Failed to create jobs artifact dir")
        );
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            !marker.exists(),
            "process must not spawn before artifact setup"
        );
        assert_eq!(registry().lock().expect("registry").starting_jobs, 0);
    }

    #[cfg(unix)]
    #[test]
    fn timeout_remains_running_until_term_ignoring_process_is_reaped() {
        let _guard = process_test_guard();
        let root = temp_root();
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            "trap '' TERM; echo timeout-ready; while :; do sleep 1; done",
            Some(1),
            Some(&root),
        )
        .expect("spawn");
        wait_for_output(&snapshot.id, "timeout-ready", Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(1200));
        let during_grace =
            wait(TEST_SESSION_ID, &snapshot.id, Duration::ZERO).expect("snapshot during grace");
        assert_eq!(during_grace.status, "running");

        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(8))
            .expect("timed out job settles");
        assert_eq!(settled.status, "timedOut");
        assert!(settled.output_complete);
        #[cfg(unix)]
        assert!(!process_exists(snapshot.pid.expect("pid")));
    }

    #[cfg(unix)]
    #[test]
    fn natural_root_exit_reaps_a_descendant_holding_output_pipes() {
        let _guard = process_test_guard();
        let root = temp_root();
        let descendant_pid_path = root.join("descendant.pid");
        let command = format!(
            "(sleep 300 & printf '%s' \"$!\" > '{}') &",
            descendant_pid_path.display()
        );
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            &command,
            Some(30),
            Some(&root),
        )
        .expect("spawn descendant fixture");
        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(10))
            .expect("root and descendant settle");
        assert_eq!(settled.status, "exited");
        assert!(
            settled.output_complete,
            "descendant pipe holders must be reaped before settlement"
        );

        let descendant_pid = std::fs::read_to_string(&descendant_pid_path)
            .expect("descendant pid fixture")
            .parse::<u32>()
            .expect("numeric descendant pid");
        for _ in 0..100 {
            if !process_exists(descendant_pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !process_exists(descendant_pid),
            "descendant {descendant_pid} survived natural root exit"
        );
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[test]
    fn monitor_panic_settles_the_published_job_and_wakes_waiters() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("monitor-panic-{}", uuid::Uuid::new_v4().simple());
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            panic_monitor_after_start: true,
            ..SpawnBackgroundTestHooks::default()
        });

        let snapshot = spawn_background(
            &owner,
            &root,
            None,
            None,
            "sleep 300",
            Some(300),
            Some(&root),
        )
        .expect("monitor thread creation succeeds before injected panic");
        let settled = wait(&owner, &snapshot.id, Duration::from_secs(5))
            .expect("monitor panic publishes terminal snapshot");
        assert_eq!(settled.status, JobStatus::Failed.as_str());
        assert_eq!(settled.pid, None);
        assert!(!settled.output_complete);
        #[cfg(unix)]
        assert_eq!(JOB_PUMP_THREADS_IN_FLIGHT.load(Ordering::Acquire), 0);
        assert_eq!(take_completion_notices(&owner).len(), 1);
        assert!(take_completion_notices(&owner).is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn monitor_spawn_failure_joins_pumps_even_with_an_escaped_writer() {
        struct KillPidOnDrop(u32);

        impl Drop for KillPidOnDrop {
            fn drop(&mut self) {
                let _ = std::process::Command::new("/bin/kill")
                    .args(["-KILL", &self.0.to_string()])
                    .status();
            }
        }

        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("monitor-spawn-fail-{}", uuid::Uuid::new_v4().simple());
        let descendant_pid_path = root.join("monitor-spawn-fail-descendant.pid");
        let script = root.join("monitor-spawn-fail-escape.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\n/bin/sh -c 'printf \"%s\" \"$$\" > \"$1\"; exec /bin/sleep 300' child \"$1\" &\n",
        )
        .expect("escaped descriptor fixture");
        let hook_pid_path = descendant_pid_path.clone();
        let pumps_observed = Arc::new(AtomicBool::new(false));
        let hook_pumps_observed = Arc::clone(&pumps_observed);
        let captured_wait = Arc::new(Mutex::new(None));
        let hook_captured_wait = Arc::clone(&captured_wait);
        let hook_owner = owner.clone();
        let publication_gate = Arc::new(SpawnHookGate::default());
        let hook_publication_gate = Arc::clone(&publication_gate);
        let _hooks = install_spawn_background_test_hooks(SpawnBackgroundTestHooks {
            owner_session_id: Some(owner.clone()),
            before_registry_publication: Some(Arc::new(move |_| {
                let deadline = Instant::now() + Duration::from_secs(2);
                while Instant::now() < deadline {
                    if hook_pid_path.exists()
                        && JOB_PUMP_THREADS_IN_FLIGHT.load(Ordering::Acquire) == 2
                    {
                        hook_pumps_observed.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })),
            after_registry_publication: Some(Arc::new(move |id| {
                *hook_captured_wait
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(wait_handle(&hook_owner, id).expect("published wait handle"));
                hook_publication_gate.enter_and_wait();
            })),
            fail_monitor_spawn: true,
            ..SpawnBackgroundTestHooks::default()
        });
        let command = format!(
            "setsid /bin/sh '{}' '{}' &",
            script.display(),
            descendant_pid_path.display()
        );

        let spawn_owner = owner.clone();
        let spawn_root = root.clone();
        let spawn = std::thread::spawn(move || {
            spawn_background(
                &spawn_owner,
                &spawn_root,
                None,
                None,
                &command,
                Some(300),
                Some(&spawn_root),
            )
        });
        publication_gate.wait_until_entered();
        let descendant_pid = std::fs::read_to_string(&descendant_pid_path)
            .expect("escaped descendant pid")
            .parse::<u32>()
            .expect("numeric escaped descendant pid");
        let descendant_cleanup = KillPidOnDrop(descendant_pid);
        let captured_wait = captured_wait
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .expect("publication hook captures a wait handle");
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("waiter runtime");
        let failed_snapshot = runtime.block_on(async {
            let notification = captured_wait
                .settled_notify
                .wait_until(|| settled_snapshot(&captured_wait).is_some())
                .fuse();
            futures::pin_mut!(notification);
            assert!(
                futures::poll!(notification.as_mut()).is_pending(),
                "waiter must be registered before monitor creation fails"
            );
            publication_gate.release();
            let now = asupersync::time::wall_now();
            let timeout = asupersync::time::sleep(now, Duration::from_secs(5)).fuse();
            futures::pin_mut!(timeout);
            match futures::future::select(notification, timeout).await {
                futures::future::Either::Left(((), _)) => settled_snapshot(&captured_wait)
                    .expect("notification publishes the failed snapshot"),
                futures::future::Either::Right(((), _)) => {
                    panic!("monitor-spawn failure did not wake the registered waiter")
                }
            }
        });
        let error = spawn
            .join()
            .expect("monitor-failure spawn thread")
            .expect_err("monitor creation failure must reject the background job");
        publication_gate.assert_not_timed_out();

        assert!(error.to_string().contains("Failed to start job monitor"));
        assert!(
            pumps_observed.load(Ordering::Acquire),
            "both pump workers must be live before monitor creation fails"
        );
        assert_eq!(JOB_PUMP_THREADS_IN_FLIGHT.load(Ordering::Acquire), 0);
        assert_eq!(failed_snapshot.status, JobStatus::Failed.as_str());
        assert!(!failed_snapshot.output_complete);
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            reg.jobs.values().all(|job| job.owner_session_id != owner),
            "a rejected monitor handoff must remove its published registry entry"
        );
        drop(reg);
        assert!(take_completion_notices(&owner).is_empty());

        let artifacts = std::fs::read_dir(root.join("jobs"))
            .expect("jobs artifact directory")
            .filter_map(std::result::Result::ok)
            .filter(|entry| is_managed_job_artifact_name(&entry.file_name()))
            .collect::<Vec<_>>();
        assert_eq!(artifacts.len(), 1);
        let artifact = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(artifacts[0].path())
            .expect("rejected job artifact remains inspectable");
        // flock belongs to the open file description, so a child that another
        // test thread forked while the artifact was open shares the lock until
        // its exec closes the descriptor. Only a lock that outlives that is
        // a leak.
        let started = Instant::now();
        while let Err(error) = fs4::FileExt::try_lock(&artifact) {
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "rejected job artifact lock must be released: {error:?}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        fs4::FileExt::unlock(&artifact).expect("release test artifact lock");

        drop(descendant_cleanup);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn escaped_descriptor_holder_cannot_outlive_its_pump_worker() {
        struct KillPidOnDrop(u32);

        impl Drop for KillPidOnDrop {
            fn drop(&mut self) {
                let _ = std::process::Command::new("/bin/kill")
                    .args(["-KILL", &self.0.to_string()])
                    .status();
            }
        }

        let _guard = process_test_guard();
        let root = temp_root();
        let descendant_pid_path = root.join("escaped-descendant.pid");
        let late_write_trigger = root.join("escaped-descendant-write-now");
        let script = root.join("escape-pipes.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\n/bin/sh -c 'printf \"%s\" \"$$\" > \"$1\"; while [ ! -e \"$2\" ]; do /bin/sleep 0.05; done; printf \"%s\" \"late-output-marker\"; exec /bin/sleep 300' child \"$1\" \"$2\" &\n",
        )
        .expect("escaped descriptor fixture");
        let command = format!(
            "setsid /bin/sh '{}' '{}' '{}' &",
            script.display(),
            descendant_pid_path.display(),
            late_write_trigger.display()
        );
        let snapshot = spawn_background(
            TEST_SESSION_ID,
            &root,
            None,
            None,
            &command,
            Some(30),
            Some(&root),
        )
        .expect("spawn escaped descriptor fixture");
        wait_for_path(&descendant_pid_path, Duration::from_secs(2));
        let descendant_pid = std::fs::read_to_string(&descendant_pid_path)
            .expect("escaped descendant pid")
            .parse::<u32>()
            .expect("numeric escaped descendant pid");
        let descendant_cleanup = KillPidOnDrop(descendant_pid);

        let started = Instant::now();
        let settled = wait(TEST_SESSION_ID, &snapshot.id, Duration::from_secs(10))
            .expect("escaped descriptor job settles");
        assert_eq!(settled.status, "exited");
        assert!(
            !settled.output_complete,
            "the escaped writer prevents natural EOF and must be reported"
        );
        assert!(
            started.elapsed() < OUTPUT_DRAIN_GRACE + Duration::from_secs(2),
            "pump cancellation must remain bounded"
        );
        assert_eq!(
            JOB_PUMP_THREADS_IN_FLIGHT.load(Ordering::Acquire),
            0,
            "terminal publication must not leave detached pipe workers"
        );
        let artifact_before =
            std::fs::read(&settled.artifact_path).expect("read artifact at terminal publication");
        std::fs::write(&late_write_trigger, b"").expect("release escaped late writer");
        std::thread::sleep(Duration::from_millis(200));
        let after_late_write = wait(TEST_SESSION_ID, &snapshot.id, Duration::ZERO)
            .expect("terminal snapshot remains queryable");
        assert_eq!(after_late_write.output_tail, settled.output_tail);
        assert_eq!(
            std::fs::read(&settled.artifact_path).expect("re-read terminal artifact"),
            artifact_before,
            "an escaped writer cannot mutate the artifact after terminal publication"
        );

        drop(descendant_cleanup);
        for _ in 0..100 {
            if !process_exists(descendant_pid) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !process_exists(descendant_pid),
            "escaped descriptor fixture {descendant_pid} survived explicit cleanup"
        );
        let _ = take_completion_notices(TEST_SESSION_ID);
    }

    #[test]
    #[allow(clippy::significant_drop_tightening)] // `job` borrows from the registry guard
    fn promotion_bounds_a_terminal_snapshot_prepared_while_foreground() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("snapshot-race-{}", uuid::Uuid::new_v4().simple());
        let id = format!("prepared-{}", uuid::Uuid::new_v4().simple());
        let mut entry = synthetic_entry(&id, root.join("prepared.log"), 0, false);
        entry.owner_session_id.clone_from(&owner);
        entry.delivery = JobDelivery::Foreground;
        entry.tail = Arc::new(Mutex::new(TailBuffer::new(
            crate::tools::DEFAULT_MAX_BYTES.saturating_mul(2),
        )));
        entry
            .tail
            .lock()
            .expect("foreground tail")
            .push(&vec![b'x'; 100_000]);
        let mut source = JobSnapshotSource::from_entry(&entry);
        source.status = JobStatus::Exited;
        source.exit_code = Some(0);
        source.pid = None;
        source.output_complete = true;
        // This is the monitor's already-prepared snapshot. It must retain
        // the inline tail until publication observes the final delivery mode.
        let prepared = JobSnapshot::from_source_best_effort(&source);
        assert_eq!(prepared.output_tail.len(), 100_000);
        registry()
            .lock()
            .expect("insert synthetic command")
            .jobs
            .insert(id.clone(), entry);
        let foreground = ForegroundJob {
            handle: wait_handle(&owner, &id).expect("foreground handle"),
            armed: true,
        };
        let promoted = match foreground.promote().expect("promote prepared command") {
            ForegroundPromotion::Background(snapshot) => snapshot,
            ForegroundPromotion::Completed(_) => panic!("terminal publication has not happened"),
        };
        assert_eq!(promoted.output_tail.len(), OUTPUT_TAIL_BYTES);
        assert_eq!(promoted.output_bytes, 100_000);
        assert!(promoted.tail_truncated);
        {
            let mut reg = registry().lock().expect("publish prepared snapshot");
            let job = reg.jobs.get_mut(&id).expect("promoted command");
            assert_eq!(
                job.tail.lock().expect("promoted tail").cap,
                OUTPUT_TAIL_BYTES
            );
            // Force the exact interleaving: prepare foreground snapshot,
            // promote, then use the production terminal-publication function.
            record_job_settlement(job, JobStatus::Exited, Some(0), true, 0, prepared);
        }
        let waited = wait(&owner, &id, Duration::ZERO).expect("stable wait snapshot");
        let listed = list(&owner).expect("stable list snapshot");
        assert_eq!(listed.len(), 1);
        for snapshot in [&waited, &listed[0]] {
            assert_eq!(snapshot.status, "exited");
            assert_eq!(snapshot.output_tail.len(), OUTPUT_TAIL_BYTES);
            assert_eq!(snapshot.output_bytes, 100_000);
            assert_eq!(snapshot.output_lines, 1);
            assert!(snapshot.tail_truncated);
        }
        registry()
            .lock()
            .expect("release synthetic command")
            .jobs
            .remove(&id);
    }

    #[test]
    fn owner_shutdown_prevents_foreground_promotion_and_its_completion_notice() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("closing-foreground-{}", uuid::Uuid::new_v4().simple());
        let id = format!("job-{}", uuid::Uuid::new_v4().simple());
        let mut entry = synthetic_entry(&id, root.join("closing.log"), 0, true);
        entry.owner_session_id.clone_from(&owner);
        entry.delivery = JobDelivery::Foreground;
        registry()
            .lock()
            .expect("registry")
            .jobs
            .insert(id.clone(), entry);
        let foreground = ForegroundJob {
            handle: wait_handle(&owner, &id).expect("foreground handle"),
            armed: true,
        };

        let closing = SessionShutdownAttempt::begin(&owner).expect("fence the owner");
        let Err(error) = foreground.promote() else {
            panic!("closing owner transferred a foreground job to background delivery");
        };
        assert!(error.to_string().contains("PI_JOBS_SESSION_CLOSING"));
        settle_job_and_enqueue_notice(&id, JobStatus::Killed, None, true);
        assert!(list(&owner).expect("session jobs").is_empty());
        assert!(take_completion_notices(&owner).is_empty());
        assert!(!registry().lock().expect("registry").jobs.contains_key(&id));
        closing.finish_success().expect("release owner fence");
    }

    #[test]
    fn completed_foreground_command_wins_promotion_without_a_notice() {
        let _guard = process_test_guard();
        let root = temp_root();
        let owner = format!("completed-foreground-{}", uuid::Uuid::new_v4().simple());
        let foreground = futures::executor::block_on(spawn_foreground(
            &owner,
            &root,
            None,
            None,
            "printf done",
            Some(10),
            Some(&root),
            None,
        ))
        .expect("spawn foreground command");
        let id = foreground.handle.id.clone();
        let settled = wait_with_handle(&foreground.handle, Duration::from_secs(10))
            .expect("foreground completion");
        assert_eq!(settled.status, "exited");
        assert_eq!(settled.output_tail, "done");
        assert_eq!(settled.output_bytes, 4);
        assert_eq!(settled.output_lines, 1);
        assert!(!settled.tail_truncated);
        assert!(list(&owner).expect("hidden foreground list").is_empty());
        assert!(take_completion_notices(&owner).is_empty());
        let closing = SessionShutdownAttempt::begin(&owner).expect("fence after completion");
        match foreground.promote().expect("resolve completion race") {
            ForegroundPromotion::Completed(snapshot) => {
                assert_eq!(snapshot.id, id);
                assert_eq!(snapshot.exit_code, Some(0));
            }
            ForegroundPromotion::Background(_) => {
                panic!("an already settled foreground command must remain inline");
            }
        }
        assert!(
            !registry().lock().expect("registry").jobs.contains_key(&id),
            "consuming inline completion releases its registry metadata"
        );
        assert!(take_completion_notices(&owner).is_empty());
        closing.finish_success().expect("release owner fence");
    }

    #[test]
    fn concurrent_spawns_respect_capacity() {
        let _guard = process_test_guard();
        let root = temp_root();
        let barrier = Arc::new(std::sync::Barrier::new(MAX_CONCURRENT_JOBS + 2));
        let mut callers = Vec::new();
        for _ in 0..=MAX_CONCURRENT_JOBS {
            let caller_root = root.clone();
            let caller_barrier = Arc::clone(&barrier);
            callers.push(std::thread::spawn(move || {
                caller_barrier.wait();
                spawn_background(
                    TEST_SESSION_ID,
                    &caller_root,
                    None,
                    None,
                    "sleep 60",
                    Some(120),
                    Some(&caller_root),
                )
            }));
        }
        barrier.wait();
        let results: Vec<_> = callers
            .into_iter()
            .map(|caller| caller.join().expect("spawn caller"))
            .collect();
        let succeeded: Vec<_> = results
            .iter()
            .filter_map(|result| result.as_ref().ok())
            .collect();
        let rejected: Vec<_> = results
            .iter()
            .filter_map(|result| result.as_ref().err())
            .collect();
        assert_eq!(succeeded.len(), MAX_CONCURRENT_JOBS);
        assert_eq!(rejected.len(), 1);
        assert!(rejected[0].to_string().contains("PI_JOBS_AT_CAPACITY"));

        for snapshot in succeeded {
            cancel(TEST_SESSION_ID, &snapshot.id).expect("cleanup capacity test job");
        }
    }
}

//! Bounded native work for the callback forms of PBKDF2 and scrypt.
//!
//! Each request owns copied input, one result slot, and an admission permit.
//! Running workers retain their permits when the realm retires or stops polling;
//! neither polling nor retirement waits for unfinished threads. RustCrypto's KDF
//! calls are not preemptible: cancellation prevents queued work from starting and
//! discards results, while an already running call finishes its finite, admission-
//! bounded computation. The deadline bounds admission and result delivery, not the
//! wall time of an in-progress native call.

use super::{
    KDF_MAX_OUTPUT_BYTES, KDF_MAX_PBKDF2_ITERATIONS, KDF_MAX_SCRYPT_LOG_N,
    KDF_MAX_SCRYPT_MEM_BYTES, KDF_MAX_SCRYPT_P, KDF_MAX_SCRYPT_R, ScryptParams, Sha256,
    hex_lower, pbkdf2_hmac, scrypt,
};
use rquickjs::prelude::Func;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_INPUT_BYTES: usize = 1_048_576;
const MAX_DIGEST_BYTES: usize = 64;
const MAX_RUNTIME_JOBS: usize = 16;
const MAX_PROCESS_JOBS: usize = 64;
const MAX_RUNTIME_WORKERS: usize = 2;
const MAX_PROCESS_WORKERS: usize = 8;
const MAX_LIFETIME: Duration = Duration::from_secs(30);
const MAX_JS_JOB_ID: u64 = 9_007_199_254_740_991;
// Count PRF rounds and repeated input hash blocks together. Independent limits
// on iterations, salt, and output alone permit their product to grow too large.
const MAX_PBKDF2_WORK: u64 = 4_000_000;

static PROCESS_JOBS: AtomicUsize = AtomicUsize::new(0);
static PROCESS_WORKERS: AtomicUsize = AtomicUsize::new(0);

type NativeResult<T> = Result<T, &'static str>;
type Outcome = NativeResult<Vec<u8>>;
type Work = Box<dyn FnOnce() -> Outcome + Send>;

#[derive(Default)]
struct RuntimeCounts {
    jobs: AtomicUsize,
    workers: AtomicUsize,
}

fn reserve(counter: &AtomicUsize, limit: usize) -> bool {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
            (value < limit).then_some(value + 1)
        })
        .is_ok()
}

struct JobPermit(Arc<RuntimeCounts>);

impl JobPermit {
    fn acquire(counts: &Arc<RuntimeCounts>) -> NativeResult<Arc<Self>> {
        if !reserve(&counts.jobs, MAX_RUNTIME_JOBS) {
            return Err("Asynchronous crypto runtime pending-job limit reached");
        }
        if !reserve(&PROCESS_JOBS, MAX_PROCESS_JOBS) {
            counts.jobs.fetch_sub(1, Ordering::AcqRel);
            return Err("Asynchronous crypto process pending-job limit reached");
        }
        Ok(Arc::new(Self(Arc::clone(counts))))
    }
}

impl Drop for JobPermit {
    fn drop(&mut self) {
        self.0.jobs.fetch_sub(1, Ordering::AcqRel);
        PROCESS_JOBS.fetch_sub(1, Ordering::AcqRel);
    }
}

struct WorkerPermit(Arc<RuntimeCounts>);

impl WorkerPermit {
    fn acquire(counts: &Arc<RuntimeCounts>) -> Option<Self> {
        if !reserve(&counts.workers, MAX_RUNTIME_WORKERS) {
            return None;
        }
        if !reserve(&PROCESS_WORKERS, MAX_PROCESS_WORKERS) {
            counts.workers.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self(Arc::clone(counts)))
    }
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.workers.fetch_sub(1, Ordering::AcqRel);
        PROCESS_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Control {
    cancelled: AtomicBool,
    deadline: Instant,
}

impl Control {
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            deadline: Instant::now() + MAX_LIFETIME,
        }
    }

    fn stop_reason(&self) -> Option<&'static str> {
        if self.cancelled.load(Ordering::Acquire) {
            Some("Asynchronous crypto derivation cancelled")
        } else if Instant::now() >= self.deadline {
            Some("Asynchronous crypto derivation deadline elapsed")
        } else {
            None
        }
    }
}

enum JobState {
    Queued(Option<Work>),
    Running {
        response: mpsc::Receiver<Outcome>,
        thread: Option<JoinHandle<()>>,
    },
}

struct Job {
    control: Arc<Control>,
    permit: Arc<JobPermit>,
    state: JobState,
}

impl Job {
    fn poll(&mut self, counts: &Arc<RuntimeCounts>) -> Option<Outcome> {
        if let Some(reason) = self.control.stop_reason() {
            return Some(Err(reason));
        }
        if let JobState::Queued(work) = &mut self.state {
            let worker_permit = WorkerPermit::acquire(counts)?;
            let Some(work) = work.take() else {
                return Some(Err("Asynchronous crypto request has no work"));
            };
            let control = Arc::clone(&self.control);
            let job_permit = Arc::clone(&self.permit);
            let (reply, response) = mpsc::sync_channel(1);
            let thread = std::thread::Builder::new()
                .name("pijs-crypto".to_string())
                .spawn(move || {
                    let _worker_permit = worker_permit;
                    let _job_permit = job_permit;
                    let mut result = if let Some(reason) = control.stop_reason() {
                        Err(reason)
                    } else {
                        work()
                    };
                    if let Some(reason) = control.stop_reason() {
                        result = Err(reason);
                    }
                    let _ = reply.send(result);
                });
            let Ok(thread) = thread else {
                return Some(Err("Cannot start asynchronous crypto worker"));
            };
            self.state = JobState::Running {
                response,
                thread: Some(thread),
            };
        }
        let JobState::Running { response, .. } = &self.state else {
            return None;
        };
        match response.try_recv() {
            Ok(result) => Some(result),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err("Asynchronous crypto worker terminated"))
            }
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.control.cancelled.store(true, Ordering::Release);
        if let JobState::Running { thread, .. } = &mut self.state
            && let Some(thread) = thread.take()
            && thread.is_finished()
        {
            let _ = thread.join();
        }
        // Dropping an unfinished JoinHandle detaches it; its thread still owns
        // both permits, so retirement cannot admit an unbounded replacement wave.
    }
}

/// Resources owned by one QuickJS realm, also bounded across the process.
#[derive(Default)]
pub(crate) struct AsyncCryptoRuntime {
    retired: bool,
    next_id: u64,
    counts: Arc<RuntimeCounts>,
    jobs: BTreeMap<u64, Job>,
}

impl AsyncCryptoRuntime {
    fn submit(&mut self, work: Work) -> NativeResult<u64> {
        if self.retired {
            return Err("Asynchronous crypto runtime is retired");
        }
        let id = self
            .next_id
            .checked_add(1)
            .filter(|id| *id <= MAX_JS_JOB_ID)
            .ok_or("Asynchronous crypto request identifiers exhausted")?;
        let permit = JobPermit::acquire(&self.counts)?;
        self.next_id = id;
        self.jobs.insert(
            id,
            Job {
                control: Arc::new(Control::new()),
                permit,
                state: JobState::Queued(Some(work)),
            },
        );
        Ok(id)
    }

    fn poll(&mut self, id: u64) -> NativeResult<Option<String>> {
        if self.retired {
            // A quarantined realm may be pumped for unrelated cleanup. Tell the
            // private callback capability to stop without running guest callbacks.
            return Ok(Some(serde_json::json!({ "retired": true }).to_string()));
        }
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or("Unknown or completed asynchronous crypto request")?;
        let Some(result) = job.poll(&self.counts) else {
            return Ok(None);
        };
        self.jobs.remove(&id);
        // Consume the record before exposing a result. Even a caller that polls
        // again or throws while handling a result cannot receive a second one.
        Ok(Some(match result {
            Ok(value) => serde_json::json!({ "value": hex_lower(&value) }).to_string(),
            Err(error) => serde_json::json!({ "error": error }).to_string(),
        }))
    }

    fn cancel(&mut self, id: u64) -> bool {
        self.jobs.remove(&id).is_some()
    }

    pub(crate) fn retire(&mut self) {
        self.retired = true;
        self.jobs.clear();
    }
}

impl Drop for AsyncCryptoRuntime {
    fn drop(&mut self) {
        self.retire();
    }
}

fn check_input_lengths(password: usize, salt: usize) -> NativeResult<()> {
    if password
        .checked_add(salt)
        .is_none_or(|bytes| bytes > MAX_INPUT_BYTES)
    {
        Err("Asynchronous crypto inputs exceed the 1 MiB limit")
    } else {
        Ok(())
    }
}

fn check_output_length(keylen: usize) -> NativeResult<()> {
    if keylen == 0 || keylen > KDF_MAX_OUTPUT_BYTES {
        Err("Asynchronous crypto key length must be between 1 and 1048576 bytes")
    } else {
        Ok(())
    }
}

fn check_pbkdf2(
    password_len: usize,
    salt_len: usize,
    iterations: u32,
    keylen: usize,
    digest: &str,
) -> NativeResult<()> {
    check_input_lengths(password_len, salt_len)?;
    check_output_length(keylen)?;
    if iterations == 0 || iterations > KDF_MAX_PBKDF2_ITERATIONS {
        return Err("PBKDF2 iterations must be between 1 and 1000000");
    }
    if digest.len() > MAX_DIGEST_BYTES {
        return Err("PBKDF2 digest name exceeds its limit");
    }
    let (digest_bytes, block_bytes) = match digest {
        "sha512" => (64, 128),
        "sha256" => (32, 64),
        "sha1" => (20, 64),
        // Unknown algorithms fail in the worker and use conservative bounds here.
        _ => (16, 64),
    };
    let output_blocks = (keylen as u64).div_ceil(digest_bytes);
    let salt_blocks = (salt_len as u64).div_ceil(block_bytes);
    let password_blocks = (password_len as u64).div_ceil(block_bytes);
    let work = output_blocks
        .checked_mul(u64::from(iterations) + salt_blocks)
        .and_then(|work| work.checked_add(password_blocks))
        .ok_or("PBKDF2 work exceeds its limit")?;
    if work > MAX_PBKDF2_WORK {
        return Err("PBKDF2 combined iterations, key length and input cost exceed the work limit");
    }
    Ok(())
}

fn check_scrypt(
    password_len: usize,
    salt_len: usize,
    keylen: usize,
    log_n: u8,
    r: u32,
    p: u32,
) -> NativeResult<()> {
    check_input_lengths(password_len, salt_len)?;
    check_output_length(keylen)?;
    if log_n == 0 || log_n > KDF_MAX_SCRYPT_LOG_N {
        return Err("scrypt log2(N) must be between 1 and 20");
    }
    if r == 0 || r > KDF_MAX_SCRYPT_R || p == 0 || p > KDF_MAX_SCRYPT_P {
        return Err("scrypt r/p must be between 1 and 16");
    }
    let n = 1_u64 << log_n;
    let memory_cost = 128 * u64::from(r) * n * u64::from(p);
    if memory_cost > KDF_MAX_SCRYPT_MEM_BYTES as u64 {
        return Err("scrypt parameters exceed the 32 MiB memory/work limit");
    }
    let intermediate_bytes = 128 * u64::from(r) * u64::from(p);
    let initial_work = intermediate_bytes.div_ceil(32) * (1 + (salt_len as u64).div_ceil(64));
    let final_work = (keylen as u64).div_ceil(32) * (1 + intermediate_bytes.div_ceil(64));
    let work = initial_work + final_work + 2 * (password_len as u64).div_ceil(64);
    if work > MAX_PBKDF2_WORK {
        return Err("scrypt combined output and input cost exceed the work limit");
    }
    ScryptParams::new(log_n, r, p).map_err(|_| "Invalid scrypt parameters")?;
    Ok(())
}

fn derive_pbkdf2(
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    keylen: usize,
    digest: &str,
) -> Outcome {
    let mut output = vec![0; keylen];
    match digest {
        "sha256" => pbkdf2_hmac::<Sha256>(password, salt, iterations, &mut output),
        "sha512" => pbkdf2_hmac::<sha2::Sha512>(password, salt, iterations, &mut output),
        "sha1" => pbkdf2_hmac::<sha1::Sha1>(password, salt, iterations, &mut output),
        "md5" => pbkdf2_hmac::<md5::Md5>(password, salt, iterations, &mut output),
        _ => return Err("Unsupported PBKDF2 digest"),
    }
    Ok(output)
}

fn derive_scrypt(
    password: &[u8],
    salt: &[u8],
    keylen: usize,
    log_n: u8,
    r: u32,
    p: u32,
) -> Outcome {
    let params = ScryptParams::new(log_n, r, p).map_err(|_| "Invalid scrypt parameters")?;
    let mut output = vec![0; keylen];
    scrypt(password, salt, &params, &mut output).map_err(|_| "scrypt derivation failed")?;
    Ok(output)
}

fn js_error(message: &'static str) -> rquickjs::Error {
    rquickjs::Error::new_into_js_message("crypto", "asynchronous derivation", message)
}

/// Install request bridges for one realm. No QuickJS values cross worker threads.
pub(crate) fn register_async_crypto_hostcalls(
    global: &rquickjs::Object<'_>,
    state: Rc<RefCell<AsyncCryptoRuntime>>,
) -> rquickjs::Result<()> {
    global.set(
        "__pi_crypto_pbkdf2_async_native",
        Func::from({
            let state = Rc::clone(&state);
            move |password: rquickjs::TypedArray<'_, u8>,
                  salt: rquickjs::TypedArray<'_, u8>,
                  iterations: u32,
                  keylen: usize,
                  digest: String|
                  -> rquickjs::Result<u64> {
                let password = password
                    .as_bytes()
                    .ok_or_else(|| js_error("Detached password buffer"))?;
                let salt = salt
                    .as_bytes()
                    .ok_or_else(|| js_error("Detached salt buffer"))?;
                check_pbkdf2(password.len(), salt.len(), iterations, keylen, &digest)
                    .map_err(js_error)?;
                let password = password.to_vec();
                let salt = salt.to_vec();
                state
                    .borrow_mut()
                    .submit(Box::new(move || {
                        derive_pbkdf2(&password, &salt, iterations, keylen, &digest)
                    }))
                    .map_err(js_error)
            }
        }),
    )?;
    global.set(
        "__pi_crypto_scrypt_async_native",
        Func::from({
            let state = Rc::clone(&state);
            move |password: rquickjs::TypedArray<'_, u8>,
                  salt: rquickjs::TypedArray<'_, u8>,
                  keylen: usize,
                  log_n: u8,
                  r: u32,
                  p: u32|
                  -> rquickjs::Result<u64> {
                let password = password
                    .as_bytes()
                    .ok_or_else(|| js_error("Detached password buffer"))?;
                let salt = salt
                    .as_bytes()
                    .ok_or_else(|| js_error("Detached salt buffer"))?;
                check_scrypt(password.len(), salt.len(), keylen, log_n, r, p).map_err(js_error)?;
                let password = password.to_vec();
                let salt = salt.to_vec();
                state
                    .borrow_mut()
                    .submit(Box::new(move || {
                        derive_scrypt(&password, &salt, keylen, log_n, r, p)
                    }))
                    .map_err(js_error)
            }
        }),
    )?;
    global.set(
        "__pi_crypto_kdf_cancel_native",
        Func::from({
            let state = Rc::clone(&state);
            move |id: u64| state.borrow_mut().cancel(id)
        }),
    )?;
    global.set(
        "__pi_crypto_kdf_poll_native",
        Func::from(move |id: u64| -> rquickjs::Result<Option<String>> {
            state.borrow_mut().poll(id).map_err(js_error)
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // These tests share the actual process admission counters. Serializing their
    // requests avoids treating another test's deliberate saturation as a failure.
    static RUNTIME_TEST_LOCK: Mutex<()> = Mutex::new(());
    const TEST_WAIT: Duration = Duration::from_secs(5);

    fn complete(runtime: &mut AsyncCryptoRuntime, id: u64) -> serde_json::Value {
        let deadline = Instant::now() + TEST_WAIT;
        loop {
            if let Some(result) = runtime.poll(id).expect("poll admitted request") {
                return serde_json::from_str(&result).expect("terminal result is JSON");
            }
            assert!(Instant::now() < deadline, "native request did not complete");
            std::thread::yield_now();
        }
    }

    #[test]
    fn combined_work_limits_reject_products_of_individually_valid_inputs() {
        assert!(check_pbkdf2(8, 4, 1_000_000, 32, "sha256").is_ok());
        assert!(check_pbkdf2(8, 4, 1_000_000, KDF_MAX_OUTPUT_BYTES, "sha256").is_err());
        assert!(check_pbkdf2(0, MAX_INPUT_BYTES, 1, KDF_MAX_OUTPUT_BYTES, "sha256").is_err());
        assert!(check_input_lengths(MAX_INPUT_BYTES, 0).is_ok());
        assert!(check_input_lengths(MAX_INPUT_BYTES, 1).is_err());
        assert!(check_input_lengths(usize::MAX, 1).is_err());
        assert!(check_pbkdf2(8, 4, 0, 32, "sha256").is_err());
        assert!(check_pbkdf2(8, 4, 1, 0, "sha256").is_err());

        assert!(check_scrypt(8, 4, 32, 14, 8, 1).is_ok());
        assert!(check_scrypt(8, 4, 32, 20, 16, 16).is_err());
        // Small ROMix parameters alone do not bound the PBKDF2 salt/output product.
        assert!(check_scrypt(0, MAX_INPUT_BYTES, KDF_MAX_OUTPUT_BYTES, 1, 16, 16).is_err());
        assert!(check_scrypt(0, 0, KDF_MAX_OUTPUT_BYTES, 1, 1, 1).is_ok());
    }

    #[test]
    fn unpolled_jobs_are_bounded_and_retirement_discards_the_queue() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let mut runtime = AsyncCryptoRuntime::default();
        let counts = Arc::clone(&runtime.counts);
        let called = Arc::new(AtomicBool::new(false));
        let mut first_id = None;
        for _ in 0..MAX_RUNTIME_JOBS {
            let called = Arc::clone(&called);
            let id = runtime
                .submit(Box::new(move || {
                    called.store(true, Ordering::Release);
                    Ok(Vec::new())
                }))
                .expect("request within pending limit");
            first_id.get_or_insert(id);
        }
        assert_eq!(counts.jobs.load(Ordering::Acquire), MAX_RUNTIME_JOBS);
        assert!(runtime.submit(Box::new(|| Ok(Vec::new()))).is_err());
        runtime.retire();
        assert_eq!(counts.jobs.load(Ordering::Acquire), 0);
        assert!(!called.load(Ordering::Acquire));
        assert!(runtime.submit(Box::new(|| Ok(Vec::new()))).is_err());
        assert_eq!(complete(&mut runtime, first_id.unwrap())["retired"], true);
    }

    #[test]
    fn real_derivations_and_computation_errors_have_one_terminal_result() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let mut runtime = AsyncCryptoRuntime::default();
        let pbkdf2_id = runtime
            .submit(Box::new(|| {
                derive_pbkdf2(b"password", b"salt", 1, 16, "sha256")
            }))
            .expect("admit PBKDF2");
        assert_eq!(
            complete(&mut runtime, pbkdf2_id)["value"],
            "120fb6cffcf8b32c43e7225256c4f837"
        );
        assert!(runtime.poll(pbkdf2_id).is_err());

        let scrypt_id = runtime
            .submit(Box::new(|| derive_scrypt(b"password", b"salt", 16, 4, 8, 1)))
            .expect("admit scrypt");
        assert_eq!(
            complete(&mut runtime, scrypt_id)["value"],
            "f876178f94837d8721ec9d794a5e6232"
        );
        assert!(runtime.poll(scrypt_id).is_err());

        let error_id = runtime
            .submit(Box::new(|| {
                derive_pbkdf2(b"password", b"salt", 1, 16, "shake128")
            }))
            .expect("admit computation failure");
        assert_eq!(
            complete(&mut runtime, error_id)["error"],
            "Unsupported PBKDF2 digest"
        );
        assert!(runtime.poll(error_id).is_err());
    }

    #[test]
    fn queued_cancellation_and_expired_deadlines_prevent_computation() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let mut runtime = AsyncCryptoRuntime::default();
        let called = Arc::new(AtomicBool::new(false));
        let cancelled_id = runtime
            .submit(Box::new({
                let called = Arc::clone(&called);
                move || {
                    called.store(true, Ordering::Release);
                    Ok(Vec::new())
                }
            }))
            .expect("admit cancelled request");
        assert!(runtime.cancel(cancelled_id));
        assert!(!runtime.cancel(cancelled_id));
        assert!(runtime.poll(cancelled_id).is_err());

        let expired_id = runtime
            .submit(Box::new({
                let called = Arc::clone(&called);
                move || {
                    called.store(true, Ordering::Release);
                    Ok(Vec::new())
                }
            }))
            .expect("admit deadline request");
        // Set an already elapsed deadline before the first poll; no timing race
        // or claimed crypto performance determines this cancellation test.
        let job = runtime.jobs.get_mut(&expired_id).unwrap();
        Arc::get_mut(&mut job.control).unwrap().deadline = Instant::now();
        assert_eq!(
            complete(&mut runtime, expired_id)["error"],
            "Asynchronous crypto derivation deadline elapsed"
        );
        assert!(runtime.poll(expired_id).is_err());
        assert!(!called.load(Ordering::Acquire));
        assert_eq!(runtime.counts.jobs.load(Ordering::Acquire), 0);
        assert_eq!(runtime.counts.workers.load(Ordering::Acquire), 0);
    }

    struct ReleaseWorker(Option<mpsc::Sender<()>>);

    impl ReleaseWorker {
        fn release(&mut self) {
            if let Some(release) = self.0.take() {
                let _ = release.send(());
            }
        }
    }

    impl Drop for ReleaseWorker {
        fn drop(&mut self) {
            self.release();
        }
    }

    fn start_blocked_job(runtime: &mut AsyncCryptoRuntime) -> (u64, ReleaseWorker) {
        let (entered, started) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let release = ReleaseWorker(Some(release));
        // This injected closure coordinates real native worker threads. It is a
        // lifecycle test, not cryptographic evidence; the vectors above use KDFs.
        let id = runtime
            .submit(Box::new(move || {
                entered.send(()).map_err(|_| "Test observer dropped")?;
                resume
                    .recv_timeout(TEST_WAIT * 3)
                    .map_err(|_| "Test worker was not released")?;
                Ok(Vec::new())
            }))
            .expect("admit blocked worker");
        let deadline = Instant::now() + TEST_WAIT;
        loop {
            assert!(runtime.poll(id).expect("start native worker").is_none());
            if started.try_recv().is_ok() {
                return (id, release);
            }
            assert!(Instant::now() < deadline, "native worker did not start");
            std::thread::yield_now();
        }
    }

    #[test]
    fn cancellation_and_retirement_retain_permits_until_workers_exit() {
        let _guard = RUNTIME_TEST_LOCK.lock().expect("runtime test lock");
        let mut runtime = AsyncCryptoRuntime::default();
        let counts = Arc::clone(&runtime.counts);
        let (first_id, mut first_release) = start_blocked_job(&mut runtime);
        let (_, mut second_release) = start_blocked_job(&mut runtime);
        let third_started = Arc::new(AtomicBool::new(false));
        let third_id = runtime
            .submit(Box::new({
                let third_started = Arc::clone(&third_started);
                move || {
                    third_started.store(true, Ordering::Release);
                    Ok(Vec::new())
                }
            }))
            .expect("admit queued third job");
        assert!(runtime.poll(third_id).unwrap().is_none());
        assert!(runtime.cancel(first_id));
        // Removing a record must not free a worker slot that is still executing.
        assert!(runtime.poll(third_id).unwrap().is_none());
        assert!(!third_started.load(Ordering::Acquire));
        assert_eq!(counts.workers.load(Ordering::Acquire), 2);
        assert_eq!(counts.jobs.load(Ordering::Acquire), 3);

        let (retired, retirement) = mpsc::channel();
        let retirement_thread = std::thread::spawn(move || {
            runtime.retire();
            let _ = retired.send(runtime);
        });
        let mut runtime = retirement
            .recv_timeout(TEST_WAIT)
            .expect("retirement must not join blocked workers");
        retirement_thread.join().expect("retirement returned");
        assert_eq!(counts.workers.load(Ordering::Acquire), 2);
        assert_eq!(counts.jobs.load(Ordering::Acquire), 2);
        assert!(!third_started.load(Ordering::Acquire));
        assert_eq!(complete(&mut runtime, third_id)["retired"], true);

        first_release.release();
        second_release.release();
        let deadline = Instant::now() + TEST_WAIT;
        while counts.workers.load(Ordering::Acquire) != 0
            || counts.jobs.load(Ordering::Acquire) != 0
        {
            assert!(Instant::now() < deadline, "worker permits were not released");
            std::thread::yield_now();
        }
    }
}

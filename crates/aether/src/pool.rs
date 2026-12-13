//! A persistent thread pool with pinned workers, for splitting one op
//! (a GEMV, a GEMM) across cores.
//!
//! Decode runs hundreds of small ops per token, each only microseconds long,
//! so the cost of handing work to threads must be far below a microsecond.
//! Spawning threads per op (or even a mutex + condition variable) costs
//! several microseconds. This pool keeps its workers alive and pinned, and
//! hands out work through two counters:
//!
//! - `epoch`: the caller publishes a job, then increments `epoch`. Each
//!   worker remembers the last epoch it ran; a new value means "new job".
//! - `done`: each worker increments it when its share is finished; the
//!   caller waits until all `n - 1` workers have reported.
//!
//! Waiting is spin-then-park: a worker first busy-polls `epoch` (a new job
//! usually arrives within microseconds during decode), and only after
//! `SPIN` polls does it `park()` (sleep in the kernel until `unpark`). The
//! calling thread does share 0 of every job itself, so `n` threads means the
//! caller plus `n - 1` workers.
//!
//! The counters live on separate 64-byte cache lines: a line written by one
//! core and polled by others moves between their caches on every write
//! ("false sharing" when unrelated data shares it).

use crate::sys::affinity;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

/// Polls before a waiting worker parks: ~2.8 ms on this phone's cores
/// (`spin_loop` is an `isb`, ~14 ns). A parked worker takes long to wake
/// (the core may have gone to a deep idle state), and decode leaves gaps of
/// a few hundred microseconds when another thread preempts one of ours:
/// with 20 000 polls (0.28 ms) workers parked tens to hundreds of times per
/// 128 tokens, with 200 000 almost never (results/phase-6.md, "Decode:
/// workers falling asleep").
const SPIN: u32 = 200_000;

/// Opt-in timing of the pool (`AETHER_POOL_PROFILE`): where a decode's wall
/// time goes on the calling thread (its share of each job, waiting for the
/// workers, its own work between jobs, blocked on flash) and on the workers
/// (computing, getting to a job, idle). A measurement aid: off, it costs one
/// relaxed load a job.
pub mod profile {
    use std::panic::Location;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    pub(super) const SHARES: usize = 16;
    /// Job wall time buckets (publish to the last share done): below 10, 30,
    /// 100, 300 µs, and the rest.
    const EDGES_US: [u64; 4] = [10, 30, 100, 300];

    static ON: AtomicBool = AtomicBool::new(false);
    static BASE: OnceLock<Instant> = OnceLock::new();
    static START: AtomicU64 = AtomicU64::new(0);
    pub(super) static PUBLISHED: AtomicU64 = AtomicU64::new(0);
    static THREADS: AtomicU64 = AtomicU64::new(1);
    static JOBS: AtomicU64 = AtomicU64::new(0);
    static OWN: AtomicU64 = AtomicU64::new(0);
    static WAIT: AtomicU64 = AtomicU64::new(0);
    static FLASH: AtomicU64 = AtomicU64::new(0);
    static BUSY: [AtomicU64; SHARES] = [const { AtomicU64::new(0) }; SHARES];
    static LATE: [AtomicU64; SHARES] = [const { AtomicU64::new(0) }; SHARES];
    static PARKS: [AtomicU64; SHARES] = [const { AtomicU64::new(0) }; SHARES];
    static BUCKET_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    static BUCKET_T: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    /// Whether the pool is being timed: `AETHER_POOL_PROFILE` set, and a
    /// window opened by [`start`].
    #[inline]
    pub fn on() -> bool {
        ON.load(Relaxed)
    }

    /// Nanoseconds since the first call in this process.
    #[inline]
    pub fn now() -> u64 {
        BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }

    fn all() -> impl Iterator<Item = &'static AtomicU64> {
        [&JOBS, &OWN, &WAIT, &FLASH].into_iter().chain(BUSY.iter()).chain(LATE.iter()).chain(PARKS.iter()).chain(BUCKET_N.iter()).chain(BUCKET_T.iter())
    }

    /// Opens a window (zeroing the counters) if `AETHER_POOL_PROFILE` is set.
    pub fn start() {
        if std::env::var_os("AETHER_POOL_PROFILE").is_none() {
            return;
        }
        all().for_each(|c| c.store(0, Relaxed));
        SITES.lock().unwrap_or_else(|e| e.into_inner()).clear();
        SPANS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        LAST_FLASH.store(0, Relaxed);
        let t = now();
        LAST_END.store(t, Relaxed);
        START.store(t, Relaxed);
        ON.store(true, Relaxed);
    }

    /// Per call site (the source line that issued the job): jobs, the
    /// caller's share, its wait for the workers, and the caller's own time
    /// since the previous job ended (flash waits taken out).
    #[derive(Default, Clone, Copy)]
    struct Site {
        jobs: u64,
        own: u64,
        wait: u64,
        gap: u64,
    }
    thread_local! {
        static HINT: std::cell::Cell<Option<&'static Location<'static>>> = const { std::cell::Cell::new(None) };
    }

    /// Clears the call site set by [`scope`] when dropped.
    pub struct Scope(bool);

    impl Drop for Scope {
        fn drop(&mut self) {
            if self.0 {
                HINT.with(|h| h.set(None));
            }
        }
    }

    /// Makes the jobs issued until the guard drops count for the caller's
    /// call site (outermost scope wins): for kernels that issue their jobs
    /// from closures, where `#[track_caller]` does not reach.
    #[track_caller]
    #[inline]
    pub fn scope() -> Scope {
        if !on() {
            return Scope(false);
        }
        let at = Location::caller();
        Scope(HINT.with(|h| {
            h.get().is_none() && {
                h.set(Some(at));
                true
            }
        }))
    }

    pub(super) fn site(own: &'static Location<'static>) -> &'static Location<'static> {
        HINT.with(|h| h.get()).unwrap_or(own)
    }

    static SITES: Mutex<Vec<(&'static Location<'static>, Site)>> = Mutex::new(Vec::new());
    static LAST_END: AtomicU64 = AtomicU64::new(0);
    static LAST_FLASH: AtomicU64 = AtomicU64::new(0);

    pub(super) fn job(at: &'static Location<'static>, threads: usize, t0: u64, own: u64, wait: u64, wall: u64) {
        let flash = FLASH.load(Relaxed);
        let gap = t0.saturating_sub(LAST_END.load(Relaxed)).saturating_sub(flash - LAST_FLASH.load(Relaxed));
        LAST_END.store(t0 + wall, Relaxed);
        LAST_FLASH.store(flash, Relaxed);
        {
            let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
            let i = match sites.iter().position(|(l, _)| *l == at) {
                Some(i) => i,
                None => {
                    sites.push((at, Site::default()));
                    sites.len() - 1
                }
            };
            let s = &mut sites[i].1;
            s.jobs += 1;
            s.own += own;
            s.wait += wait;
            s.gap += gap;
        }
        THREADS.store(threads as u64, Relaxed);
        JOBS.fetch_add(1, Relaxed);
        OWN.fetch_add(own, Relaxed);
        WAIT.fetch_add(wait, Relaxed);
        let b = EDGES_US.iter().position(|&e| wall < e * 1000).unwrap_or(EDGES_US.len());
        BUCKET_N[b].fetch_add(1, Relaxed);
        BUCKET_T[b].fetch_add(wall, Relaxed);
    }

    pub(super) fn worker(share: usize, late: u64, busy: u64) {
        LATE[share.min(SHARES - 1)].fetch_add(late, Relaxed);
        BUSY[share.min(SHARES - 1)].fetch_add(busy, Relaxed);
    }

    pub(super) fn parked(share: usize) {
        PARKS[share.min(SHARES - 1)].fetch_add(1, Relaxed);
    }

    static SPANS: Mutex<Vec<(&'static str, u64, u64)>> = Mutex::new(Vec::new());

    /// Adds the time until the guard drops to the span `name` (the calling
    /// thread's serial steps, for the report).
    pub struct Span(&'static str, u64);

    impl Drop for Span {
        fn drop(&mut self) {
            let ns = now() - self.1;
            let mut v = SPANS.lock().unwrap_or_else(|e| e.into_inner());
            match v.iter_mut().find(|e| e.0 == self.0) {
                Some(e) => {
                    e.1 += ns;
                    e.2 += 1;
                }
                None => v.push((self.0, ns, 1)),
            }
        }
    }

    /// A [`Span`] if the pool is being timed.
    #[inline]
    pub fn span(name: &'static str) -> Option<Span> {
        on().then(|| Span(name, now()))
    }

    /// Adds `ns` to the named span, for time measured somewhere other than
    /// a guard's scope (a kernel's worker-side loop): reported beside the
    /// spans as `name`, once per call. Does nothing when not timing.
    pub fn record(name: &'static str, ns: u64) {
        if !on() || ns == 0 {
            return;
        }
        let mut v = SPANS.lock().unwrap_or_else(|e| e.into_inner());
        match v.iter_mut().find(|e| e.0 == name) {
            Some(e) => {
                e.1 += ns;
                e.2 += 1;
            }
            None => v.push((name, ns, 1)),
        }
    }

    /// The calling thread was blocked `ns` waiting for something other than
    /// the pool (an expert read from flash).
    pub fn blocked(ns: u64) {
        FLASH.fetch_add(ns, Relaxed);
    }

    /// Closes the window and prints its breakdown to stderr, per `tokens`.
    pub fn report(what: &str, tokens: usize) {
        if !ON.swap(false, Relaxed) {
            return;
        }
        let wall = now() - START.load(Relaxed);
        let n = tokens.max(1) as f64;
        let ms = |ns: u64| ns as f64 / 1e6 / n;
        let (jobs, own, wait, flash) = (JOBS.load(Relaxed), OWN.load(Relaxed), WAIT.load(Relaxed), FLASH.load(Relaxed));
        let serial = wall.saturating_sub(own + wait + flash);
        eprintln!(
            "pool profile, {what}: {tokens} tokens, {:.2} ms a token, {:.0} jobs a token ({:.1} µs a job on average)",
            ms(wall),
            jobs as f64 / n,
            (own + wait) as f64 / 1e3 / jobs.max(1) as f64
        );
        eprintln!(
            "  calling thread a token: its share of jobs {:.2} ms, waiting for workers {:.2} ms, between jobs {:.2} ms, blocked on flash {:.2} ms",
            ms(own),
            ms(wait),
            ms(serial),
            ms(flash)
        );
        for w in 1..(THREADS.load(Relaxed) as usize).min(SHARES) {
            let (busy, late) = (BUSY[w].load(Relaxed), LATE[w].load(Relaxed));
            eprintln!(
                "  worker {w} a token: computing {:.2} ms, getting to its jobs {:.2} ms ({:.2} µs a job), idle {:.2} ms, parked {} times",
                ms(busy),
                ms(late),
                late as f64 / 1e3 / jobs.max(1) as f64,
                ms(wall.saturating_sub(busy + late)),
                PARKS[w].load(Relaxed)
            );
        }
        let names = ["< 10 µs", "10-30 µs", "30-100 µs", "100-300 µs", ">= 300 µs"];
        let line: Vec<String> =
            (0..5).map(|b| format!("{} {:.0} jobs {:.2} ms", names[b], BUCKET_N[b].load(Relaxed) as f64 / n, ms(BUCKET_T[b].load(Relaxed)))).collect();
        eprintln!("  jobs a token by length: {}", line.join(", "));
        let spans = SPANS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if !spans.is_empty() {
            let line: Vec<String> = spans.iter().map(|(name, ns, k)| format!("{name} {:.3} ms ({:.0}x)", ms(*ns), *k as f64 / n)).collect();
            eprintln!("  caller's serial spans, a token: {}", line.join(", "));
        }
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        sites.sort_by_key(|(_, s)| std::cmp::Reverse(s.wait + s.gap));
        eprintln!("  by call site, a token: jobs, caller's share ms, waiting for workers ms, caller's own work before the job ms");
        for (at, s) in sites.iter().take(24) {
            eprintln!("    {:>6.1} {:>7.3} {:>7.3} {:>7.3}  {}:{}", s.jobs as f64 / n, ms(s.own), ms(s.wait), ms(s.gap), at.file(), at.line());
        }
    }
}

/// Whether callers that block on something other than the pool tell its
/// workers to [`ThreadPool::rest`]: `AETHER_POOL_REST=1`, off by default.
/// The workers otherwise spin through a MiniCPM5 token's flash waits (33 ms
/// of 79 at a 2 GB expert cache). Measured on the phone (855 tokens at 2 GB):
/// 7-14 % less CPU time and 2-4 C cooler, but decode ~5 % slower, since
/// waking the parked workers after each wait costs more than the cooler
/// clocks give back (plans/minicpm5-moe.md, fix 3). For battery over speed.
pub fn rest_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AETHER_POOL_REST").is_ok_and(|v| v == "1"))
}

/// A raw pointer that may be shared between the pool's threads, for jobs in
/// which each thread writes its own disjoint part of one buffer (rows of a
/// matmul output, heads of an attention output). Whoever turns it back into
/// a slice promises that no two threads touch the same elements.
#[derive(Clone, Copy)]
pub struct SharedOut(pub *mut f32);

// SAFETY: only used to hand threads disjoint parts of a buffer (see above).
unsafe impl Send for SharedOut {}
unsafe impl Sync for SharedOut {}

impl SharedOut {
    /// A method (not `.0`) so closures capture the whole `Sync` wrapper,
    /// not just its raw-pointer field, which is not `Sync`.
    pub fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// Pads a value to its own 64-byte cache line.
#[repr(align(64))]
struct Line<T>(T);

/// The job: a reference to the caller's closure, erased to a raw pointer so
/// it can sit in an atomic. Valid only between publication and the moment
/// the caller has seen every worker finish (see `run`).
type Job = dyn Fn(usize, usize) + Sync;

struct Shared {
    epoch: Line<AtomicU64>,
    done: Line<AtomicUsize>,
    stop: Line<AtomicBool>,
    /// Set by [`ThreadPool::rest`]: waiting workers park now instead of
    /// spinning; cleared by the next job.
    rest: Line<AtomicBool>,
    /// Set while a job runs: the pool has one job slot, so a second caller
    /// at the same time is a bug, caught here instead of racing.
    busy: AtomicBool,
    /// Points at a `&Job` living on the caller's stack during `run`.
    job: Line<AtomicPtr<&'static Job>>,
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    cores: Vec<usize>,
}

impl ThreadPool {
    /// One thread per entry of `cores`, each pinned to that core. The
    /// calling thread becomes share 0 and is pinned to the **fastest** of
    /// the cores (highest maximum clock): it also runs everything between
    /// parallel ops (attention bookkeeping, norms, sampling), so on a phone
    /// with prime and performance cores it must not land on a slow one.
    pub fn new(cores: &[usize]) -> std::io::Result<ThreadPool> {
        assert!(!cores.is_empty(), "a pool needs at least one core");
        let mut cores = cores.to_vec();
        // Stable: equal-speed cores keep the order they were given in.
        cores.sort_by_key(|&c| std::cmp::Reverse(crate::sys::sysfs::cpu_max_freq_khz(c).unwrap_or(0)));
        let cores = &cores[..];
        // As in `worker`: a refused pin (an Android app in the background
        // cpuset may not use the cores it asked for) leaves the thread
        // unpinned, slower but correct, instead of failing the model load.
        let _ = affinity::pin_current_thread(&cores[..1]);
        let shared = Arc::new(Shared {
            epoch: Line(AtomicU64::new(0)),
            done: Line(AtomicUsize::new(0)),
            stop: Line(AtomicBool::new(false)),
            rest: Line(AtomicBool::new(false)),
            busy: AtomicBool::new(false),
            job: Line(AtomicPtr::new(std::ptr::null_mut())),
        });
        let n = cores.len();
        let workers = cores[1..]
            .iter()
            .enumerate()
            .map(|(k, &core)| {
                let shared = shared.clone();
                thread::Builder::new().name(format!("aether-w{}", k + 1)).spawn(move || worker(shared, k + 1, n, core))
            })
            .collect::<std::io::Result<_>>()?;
        Ok(ThreadPool { shared, workers, cores: cores.to_vec() })
    }

    /// Threads taking part in every job, the caller included.
    pub fn threads(&self) -> usize {
        self.cores.len()
    }

    pub fn cores(&self) -> &[usize] {
        &self.cores
    }

    /// Runs `f(share, n)` once for every `share` in `0..n`, in parallel, and
    /// returns when all have finished. Share 0 runs on the calling thread.
    #[track_caller]
    pub fn run<'a>(&self, f: &'a (dyn Fn(usize, usize) + Sync + 'a)) {
        let n = self.threads();
        if n == 1 {
            return f(0, 1);
        }
        let s = &*self.shared;
        assert!(s.busy.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok(), "ThreadPool::run called from two threads at once");
        // SAFETY (lifetime erasure): workers only dereference `job` after
        // seeing the new epoch and before incrementing `done`, and this
        // function does not return until `done == n - 1`; so the reference
        // never outlives `f`.
        let job = unsafe { std::mem::transmute::<&'a (dyn Fn(usize, usize) + Sync + 'a), &'static Job>(f) };
        s.job.0.store(&job as *const &Job as *mut &Job, Ordering::Relaxed);
        s.done.0.store(0, Ordering::Relaxed);
        s.rest.0.store(false, Ordering::Relaxed);
        let prof = profile::on();
        let t0 = if prof { profile::now() } else { 0 };
        if prof {
            profile::PUBLISHED.store(t0, Ordering::Relaxed);
        }
        // Release: the job pointer and the reset counter become visible to
        // any worker that observes the new epoch with Acquire.
        s.epoch.0.fetch_add(1, Ordering::Release);
        for w in &self.workers {
            w.thread().unpark(); // no system call unless that worker is asleep
        }
        f(0, n);
        let t1 = if prof { profile::now() } else { 0 };
        let mut spins = 0u32;
        while s.done.0.load(Ordering::Acquire) != n - 1 {
            spins += 1;
            if spins < SPIN {
                std::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        if prof {
            let t2 = profile::now();
            profile::job(profile::site(std::panic::Location::caller()), n, t0, t1 - t0, t2 - t1, t2 - t0);
        }
        s.busy.store(false, Ordering::Release);
    }

    /// Tells the waiting workers to park now rather than spin until
    /// [`SPIN`] runs out: for a caller about to block for long (an expert
    /// read from flash) with no job to give them. The next job wakes them
    /// (a parked worker takes longer to start). Only with
    /// `AETHER_POOL_REST=1` (see [`rest_enabled`]).
    pub fn rest(&self) {
        self.shared.rest.0.store(true, Ordering::Relaxed);
    }

    /// Splits `0..len` into one contiguous range per thread, each a multiple
    /// of `align` long (except the last), and runs `f(range)` on them in
    /// parallel. Ranges may be empty when `len` is small.
    #[track_caller]
    pub fn for_ranges(&self, len: usize, align: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        self.run(&|share, n| {
            let r = split(len, align, share, n);
            if !r.is_empty() {
                f(r);
            }
        });
    }
}

impl ThreadPool {
    /// Runs `f` on blocks of `block` items covering `0..len`, handed out
    /// one at a time from a shared counter: a thread that finishes early
    /// takes the next block. On a phone with fast and slow cores this
    /// matters — an even split makes every fast core wait for the slowest
    /// one at the end of every op, while dynamic blocks let the fast cores
    /// simply do more of them. Which thread computes a block does not change
    /// the block's result.
    #[track_caller]
    pub fn for_blocks(&self, len: usize, block: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        let next = AtomicUsize::new(0);
        self.run(&|_, _| {
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                let start = b * block;
                if start >= len {
                    break;
                }
                f(start..(start + block).min(len));
            }
        });
    }
}

/// Block size for [`ThreadPool::for_blocks`] over `len` rows: about eight
/// blocks per thread (few counter operations, room to rebalance), in whole
/// multiples of `align`.
pub fn block_size(len: usize, threads: usize, align: usize) -> usize {
    (len / (threads * 8)).div_ceil(align).max(1) * align
}

/// Runs `f(i, piece)` on every `chunk`-long piece `i` of `data`, split
/// across `pool` in [`ThreadPool::for_blocks`] blocks (on this thread when
/// `pool` is `None` or has one thread). For per-row work between matmuls
/// (norms, RoPE, SwiGLU, quantizing activations) that would otherwise run
/// on the calling thread while the workers wait. Each piece is computed as
/// it would be alone, so the result does not depend on the split.
#[track_caller]
pub fn par_chunks_mut<T: Send>(pool: Option<&ThreadPool>, data: &mut [T], chunk: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    assert!(chunk > 0 && data.len().is_multiple_of(chunk), "data must be whole pieces");
    let n = data.len() / chunk;
    let Some(p) = pool.filter(|p| p.threads() > 1 && n > 1) else {
        data.chunks_exact_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
        return;
    };
    struct Base<T>(*mut T);
    // SAFETY: only used to hand threads disjoint pieces of `data` (below),
    // whose elements may be sent between threads (T: Send).
    unsafe impl<T: Send> Sync for Base<T> {}
    impl<T> Base<T> {
        // A method, so closures capture the Sync wrapper, not the field.
        fn get(&self) -> *mut T {
            self.0
        }
    }
    let base = Base(data.as_mut_ptr());
    p.for_blocks(n, block_size(n, p.threads(), 1), &|r| {
        for i in r {
            // SAFETY: piece i lies inside `data` (n whole pieces) and
            // for_blocks hands each index to exactly one thread.
            let piece = unsafe { std::slice::from_raw_parts_mut(base.get().add(i * chunk), chunk) };
            f(i, piece);
        }
    });
}

/// Share `share` of `n` of `0..len`, in blocks of `align`: blocks are dealt
/// out evenly, the first `blocks % n` shares getting one extra block.
pub fn split(len: usize, align: usize, share: usize, n: usize) -> std::ops::Range<usize> {
    let blocks = len.div_ceil(align);
    let (base, extra) = (blocks / n, blocks % n);
    let start_block = share * base + share.min(extra);
    let my_blocks = base + usize::from(share < extra);
    (start_block * align).min(len)..((start_block + my_blocks) * align).min(len)
}

fn worker(s: Arc<Shared>, share: usize, n: usize, core: usize) {
    // A failed pin (e.g. core offline) leaves the worker unpinned: slower,
    // still correct.
    let _ = affinity::pin_current_thread(&[core]);
    let mut seen = 0u64;
    loop {
        // Spin, then park, until the epoch moves or the pool shuts down.
        let mut spins = 0u32;
        let epoch = loop {
            let e = s.epoch.0.load(Ordering::Acquire);
            if e != seen || s.stop.0.load(Ordering::Acquire) {
                break e;
            }
            spins += 1;
            if spins < SPIN && !s.rest.0.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            } else {
                // `unpark` before `park` is remembered, so a job published
                // between the check above and this call is not missed.
                if profile::on() {
                    profile::parked(share);
                }
                thread::park();
            }
        };
        if s.stop.0.load(Ordering::Acquire) {
            return;
        }
        seen = epoch;
        // SAFETY: the epoch moved, so `job` points at the caller's `&Job`,
        // which stays alive until this worker increments `done` below.
        let f: &Job = unsafe { *s.job.0.load(Ordering::Relaxed) };
        if profile::on() {
            let t0 = profile::now();
            f(share, n);
            let late = t0.saturating_sub(profile::PUBLISHED.load(Ordering::Relaxed));
            profile::worker(share, late, profile::now() - t0);
        } else {
            f(share, n);
        }
        s.done.0.fetch_add(1, Ordering::Release);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.0.store(true, Ordering::Release);
        for w in self.workers.drain(..) {
            w.thread().unpark();
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cores(n: usize) -> Vec<usize> {
        affinity::online_cpus().unwrap().into_iter().take(n).collect()
    }

    /// Dynamic blocks cover every item exactly once, across many jobs.
    #[test]
    fn dynamic_blocks_cover_everything_once() {
        thread::spawn(|| {
            let pool = ThreadPool::new(&cores(4)).unwrap();
            for len in [0, 1, 15, 16, 17, 1000, 4865] {
                let seen: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                pool.for_blocks(len, block_size(len, 4, 16), &|r| r.for_each(|i| _ = seen[i].fetch_add(1, Ordering::Relaxed)));
                assert!(seen.iter().all(|c| c.load(Ordering::Relaxed) == 1), "len {len}");
            }
        })
        .join()
        .unwrap();
    }

    /// A core the kernel refuses (here one that does not exist; on Android,
    /// one outside a background app's cpuset) leaves threads unpinned
    /// instead of failing: the pool still runs every share.
    #[test]
    fn a_refused_pin_still_runs() {
        thread::spawn(|| {
            assert!(affinity::pin_current_thread(&[1000]).is_err(), "core 1000 should be refused");
            let pool = ThreadPool::new(&[1000, 1001]).unwrap();
            let ran: Vec<AtomicUsize> = (0..2).map(|_| AtomicUsize::new(0)).collect();
            pool.run(&|share, n| {
                assert_eq!(n, 2);
                ran[share].fetch_add(1, Ordering::Relaxed);
            });
            assert!(ran.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn split_covers_everything_once() {
        for (len, align, n) in [(100, 4, 3), (7, 4, 4), (0, 4, 2), (1000, 16, 8), (64, 16, 8)] {
            let mut seen = vec![0u8; len];
            for share in 0..n {
                let r = split(len, align, share, n);
                // Starts on a block boundary; only the range ending at `len`
                // may be shorter than a whole number of blocks.
                if !r.is_empty() {
                    assert_eq!(r.start % align, 0, "{len} {align} {n}");
                    assert!(r.len().is_multiple_of(align) || r.end == len, "{len} {align} {n}");
                }
                for i in r {
                    seen[i] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "{len} {align} {n}");
        }
    }

    /// Every share runs exactly once per job, over many consecutive jobs
    /// (the epoch handshake must not skip or repeat one).
    #[test]
    fn every_share_runs_once_per_job() {
        // Run in a thread: the pool pins its caller.
        thread::spawn(|| {
            let pool = ThreadPool::new(&cores(4)).unwrap();
            let n = pool.threads();
            let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..2000 {
                pool.run(&|share, total| {
                    assert_eq!(total, n);
                    counts[share].fetch_add(1, Ordering::Relaxed);
                });
            }
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 2000));
        })
        .join()
        .unwrap();
    }

    /// Workers that went to sleep (park) wake up for the next job.
    #[test]
    fn parked_workers_wake_up() {
        thread::spawn(|| {
            let pool = ThreadPool::new(&cores(3)).unwrap();
            let hits = AtomicUsize::new(0);
            pool.run(&|_, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            thread::sleep(std::time::Duration::from_millis(200)); // long enough to park
            pool.run(&|_, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(hits.load(Ordering::Relaxed), 2 * pool.threads());
        })
        .join()
        .unwrap();
    }

    /// Workers told to rest park at once, and every job after still runs
    /// each share once, whether it comes before or after they parked.
    #[test]
    fn rested_workers_wake_up() {
        thread::spawn(|| {
            let pool = ThreadPool::new(&cores(3)).unwrap();
            let hits = AtomicUsize::new(0);
            for pause in [0, 1, 20] {
                pool.run(&|_, _| {
                    hits.fetch_add(1, Ordering::Relaxed);
                });
                pool.rest();
                thread::sleep(std::time::Duration::from_millis(pause));
            }
            pool.run(&|_, _| {
                hits.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(hits.load(Ordering::Relaxed), 4 * pool.threads());
        })
        .join()
        .unwrap();
    }
}

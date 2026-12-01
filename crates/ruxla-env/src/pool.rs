//! A pool of worker threads for [`VecEnv`](crate::VecEnv), with low-latency
//! synchronization.
//!
//! A vectorized environment runs one short parallel job per step (a few
//! microseconds to a millisecond). General-purpose pools put idle threads to
//! sleep, and waking them for every step costs more than the step itself on
//! some systems. Here the workers spin for a while after each job, waiting
//! for the next one, and sleep only when no job comes for
//! [`SPIN_TIME`]; the caller works on the job too.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long an idle worker spins before it sleeps.
const SPIN_TIME: Duration = Duration::from_micros(500);

/// The stack of a worker thread: compiled environments keep their arrays
/// on the stack, and the dense ones (Pgx's shogi, imported, computes `[810, 81]`
/// boards for its legal actions) need more than the default 2 MiB. Only
/// the pages used are committed.
const WORKER_STACK: usize = 32 << 20;

/// A value on its own cache line, so that threads spinning on one counter do
/// not slow down threads updating another (false sharing).
#[repr(align(128))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// A job: a function of the chunk index, valid while [`Pool::run`] runs.
type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// Incremented for every job; workers wait for it to change.
    epoch: Padded<AtomicUsize>,
    /// The current job, or null between jobs.
    job: UnsafeCell<Option<Job>>,
    /// Whether `job` holds a job (written after `job`, with release order).
    has_job: AtomicBool,
    next_chunk: Padded<AtomicUsize>,
    num_chunks: AtomicUsize,
    done_chunks: Padded<AtomicUsize>,
    /// Workers between taking the job and finishing with it.
    active: Padded<AtomicUsize>,
    /// For each worker, whether it is asleep (or about to sleep).
    sleeping: Vec<Padded<AtomicBool>>,
    stop: AtomicBool,
}

// SAFETY: `job` is written only by `Pool::run` while no worker reads it
// (`has_job` is false and `active` is zero), and read by workers only after
// observing `has_job` with acquire order; the job itself is `Sync`.
unsafe impl Sync for Shared {}
// SAFETY: as above; the raw pointer is only dereferenced under that
// protocol.
unsafe impl Send for Shared {}

/// A pool of worker threads that run jobs split into chunks.
pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Vec<(JoinHandle<()>, Thread)>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("workers", &self.threads.len())
            .finish_non_exhaustive()
    }
}

impl Pool {
    /// Creates a pool with `workers` threads besides the caller.
    pub(crate) fn new(workers: usize) -> Self {
        let shared = Arc::new(Shared {
            epoch: Padded(AtomicUsize::new(0)),
            job: UnsafeCell::new(None),
            has_job: AtomicBool::new(false),
            next_chunk: Padded(AtomicUsize::new(0)),
            num_chunks: AtomicUsize::new(0),
            done_chunks: Padded(AtomicUsize::new(0)),
            active: Padded(AtomicUsize::new(0)),
            sleeping: (0..workers)
                .map(|_| Padded(AtomicBool::new(false)))
                .collect(),
            stop: AtomicBool::new(false),
        });
        let threads = (0..workers)
            .map(|i| {
                let shared = shared.clone();
                let handle = std::thread::Builder::new()
                    .name(format!("ruxla-vec-env-{i}"))
                    .stack_size(WORKER_STACK)
                    .spawn(move || worker(&shared, i))
                    .expect("failed to spawn a worker thread");
                let thread = handle.thread().clone();
                (handle, thread)
            })
            .collect();
        Self { shared, threads }
    }

    /// The number of threads that run jobs, the caller included.
    pub(crate) fn num_threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// Runs `f(chunk)` for every chunk in `0..num_chunks` on the workers and
    /// the caller, and returns when all are done.
    pub(crate) fn run(&self, num_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if num_chunks == 0 {
            return;
        }
        if num_chunks == 1 || self.threads.is_empty() {
            (0..num_chunks).for_each(f);
            return;
        }
        let s = &*self.shared;
        s.done_chunks.store(0, Ordering::SeqCst);
        s.next_chunk.store(0, Ordering::SeqCst);
        s.num_chunks.store(num_chunks, Ordering::SeqCst);
        // SAFETY: no worker reads `job` now: `has_job` is false and the
        // previous `run` waited for `active` to reach zero. The pointer is
        // used only until this function returns (see below), while `f` is
        // borrowed.
        unsafe {
            *s.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f));
        }
        s.has_job.store(true, Ordering::SeqCst);
        s.epoch.fetch_add(1, Ordering::SeqCst);
        for (i, (_, thread)) in self.threads.iter().enumerate() {
            if s.sleeping[i].swap(false, Ordering::SeqCst) {
                thread.unpark();
            }
        }
        work(s, f);
        while s.done_chunks.load(Ordering::SeqCst) < num_chunks {
            std::hint::spin_loop();
        }
        // No worker may take the job from now on, and the ones that took it
        // are waited for, so `f` is not used after this function returns.
        s.has_job.store(false, Ordering::SeqCst);
        while s.active.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        for (handle, thread) in self.threads.drain(..) {
            thread.unpark();
            let _ = handle.join();
        }
    }
}

/// Takes chunks of the current job until none is left.
fn work(s: &Shared, f: &(dyn Fn(usize) + Sync)) {
    let n = s.num_chunks.load(Ordering::SeqCst);
    loop {
        let c = s.next_chunk.fetch_add(1, Ordering::SeqCst);
        if c >= n {
            return;
        }
        f(c);
        s.done_chunks.fetch_add(1, Ordering::SeqCst);
    }
}

fn worker(s: &Shared, index: usize) {
    let mut seen = s.epoch.load(Ordering::SeqCst);
    loop {
        // Wait for a new job: spin, then sleep.
        let start = Instant::now();
        let mut spins = 0u32;
        // A worker that starts late may first read the epoch after the pool
        // was dropped, so it checks `stop` while it waits.
        let idle =
            |s: &Shared| s.epoch.load(Ordering::SeqCst) == seen && !s.stop.load(Ordering::SeqCst);
        while idle(s) {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) && start.elapsed() > SPIN_TIME {
                s.sleeping[index].store(true, Ordering::SeqCst);
                if idle(s) {
                    std::thread::park();
                }
                s.sleeping[index].store(false, Ordering::SeqCst);
            }
        }
        seen = s.epoch.load(Ordering::SeqCst);
        if s.stop.load(Ordering::SeqCst) {
            return;
        }
        s.active.fetch_add(1, Ordering::SeqCst);
        if s.has_job.load(Ordering::SeqCst) {
            // SAFETY: `has_job` was true after `active` was incremented, so
            // `run` has not cleared the job and waits for `active` to drop
            // before returning; `f` is alive until then.
            let job = unsafe { *s.job.get() };
            if let Some(job) = job {
                // SAFETY: as above.
                let f = unsafe { &*job };
                work(s, f);
            }
        }
        s.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_chunk_once() {
        let pool = Pool::new(3);
        for n in [0, 1, 2, 7, 100] {
            let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..50 {
                pool.run(n, &|c| {
                    counts[c].fetch_add(1, Ordering::Relaxed);
                });
            }
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 50));
        }
    }

    /// Workers that start after the pool is dropped still stop.
    #[test]
    fn pools_are_created_and_dropped_repeatedly() {
        for _ in 0..2000 {
            let pool = Pool::new(3);
            pool.run(4, &|_| {});
        }
    }

    #[test]
    fn workers_wake_after_sleeping() {
        let pool = Pool::new(2);
        let total = AtomicUsize::new(0);
        for _ in 0..3 {
            std::thread::sleep(SPIN_TIME * 4);
            pool.run(8, &|_| {
                total.fetch_add(1, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 24);
    }
}

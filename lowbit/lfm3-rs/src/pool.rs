//! Persistent worker pool tuned for decode: one dispatch per fused group of matvecs (~100 per token),
//! so the cost that matters is wake-up latency. Workers spin briefly, then yield, then sleep on a condvar.
//!
//! Knobs (env): LFM3_SPIN = spin iterations before yielding (default 200000; 0 on oversubscribed nodes),
//! LFM3_PIN=0 disables pinning worker i to the i-th CPU of the process affinity mask (on by default).
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type Job = dyn Fn(usize, usize) + Sync;

struct Inner {
    gen: AtomicUsize,
    pending: AtomicUsize,
    job: UnsafeCell<Option<*const Job>>,
    stop: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    spin: usize,
}
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct Pool {
    pub n: usize,
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
}

fn affinity_cpus() -> Vec<usize> {
    #[cfg(all(target_os = "linux", not(target_arch = "wasm32")))]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            return (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect();
        }
    }
    vec![]
}

fn pin_to(cpu: usize) {
    #[cfg(all(target_os = "linux", not(target_arch = "wasm32")))]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    #[cfg(not(all(target_os = "linux", not(target_arch = "wasm32"))))]
    let _ = cpu;
}

impl Pool {
    pub fn new(n: usize) -> Self {
        let n = n.max(1);
        let spin = std::env::var("LFM3_SPIN").ok().and_then(|s| s.parse().ok()).unwrap_or(200_000);
        let inner = Arc::new(Inner {
            gen: AtomicUsize::new(0), pending: AtomicUsize::new(0), job: UnsafeCell::new(None),
            stop: AtomicBool::new(false), sleepers: AtomicUsize::new(0), lock: Mutex::new(()), cv: Condvar::new(), spin,
        });
        // pinned by default (NUMA placement relies on it); LFM3_PIN=0 to let the OS schedule
        let pin = std::env::var("LFM3_PIN").map(|v| v != "0").unwrap_or(true);
        let cpus = if pin { affinity_cpus() } else { vec![] };
        if pin && cpus.len() >= n { pin_to(cpus[0]); }
        let mut handles = vec![];
        for t in 1..n {
            let inner = inner.clone();
            let cpu = cpus.get(t).copied();
            handles.push(std::thread::spawn(move || {
                if let Some(c) = cpu { pin_to(c); }
                worker(inner, t, n)
            }));
        }
        Pool { n, inner, handles }
    }

    /// Run f(thread_id, n_threads) on every thread (caller is thread 0); returns when all are done.
    pub fn run<F: Fn(usize, usize) + Sync>(&self, f: F) {
        if self.n == 1 { f(0, 1); return; }
        let fref: &(dyn Fn(usize, usize) + Sync) = &f;
        // SAFETY: the job pointer is only dereferenced until `pending` reaches 0, which we wait for below.
        let fptr: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), &'static Job>(fref) };
        let inner = &*self.inner;
        unsafe { *inner.job.get() = Some(fptr); }
        inner.pending.store(self.n - 1, Release);
        inner.gen.fetch_add(1, Release);
        if inner.sleepers.load(Acquire) > 0 { let _g = inner.lock.lock().unwrap(); inner.cv.notify_all(); }
        f(0, self.n);
        while inner.pending.load(Acquire) != 0 { std::hint::spin_loop(); }
        unsafe { *inner.job.get() = None; }
    }
}

fn worker(inner: Arc<Inner>, tid: usize, n: usize) {
    let mut seen = 0usize;
    loop {
        // wait for a new generation
        let mut spins = 0usize;
        let mut yield_start: Option<Instant> = None;
        loop {
            let g = inner.gen.load(Acquire);
            if g != seen { seen = g; break; }
            if inner.stop.load(Relaxed) { return; }
            if spins < inner.spin { spins += 1; std::hint::spin_loop(); continue; }
            let t0 = *yield_start.get_or_insert_with(Instant::now);
            if t0.elapsed() < Duration::from_millis(5) { std::thread::yield_now(); continue; }
            let guard = inner.lock.lock().unwrap();
            inner.sleepers.fetch_add(1, AcqRel);
            if inner.gen.load(Acquire) == seen && !inner.stop.load(Relaxed) {
                let _ = inner.cv.wait_timeout(guard, Duration::from_millis(50)).unwrap();
            }
            inner.sleepers.fetch_sub(1, AcqRel);
        }
        let job = unsafe { (*inner.job.get()).unwrap() };
        unsafe { (*job)(tid, n) };
        inner.pending.fetch_sub(1, AcqRel);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.stop.store(true, Relaxed);
        { let _g = self.inner.lock.lock().unwrap(); self.inner.cv.notify_all(); }
        for h in self.handles.drain(..) { let _ = h.join(); }
    }
}

//! Repeated parallel sweeps without putting threads to sleep in between.
//!
//! A Runge-Kutta stage on a small mesh takes tens of microseconds. Starting a parallel loop for each
//! one lets idle threads fall asleep, and waking them costs as much as the stage itself, or many
//! times more in a virtual machine. Here the threads join once and stay for a whole batch of sweeps.

use std::hint;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// Busy-wait iterations before a waiting thread offers its core to others. Short, because the thread
/// it waits for may be the one that needs a core.
const SPINS_BEFORE_YIELD: u32 = 1 << 7;

/// Tells the other threads to stop waiting if this one unwinds.
struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Threads worth using for sweeps on the current Rayon pool.
///
/// Every sweep waits for its slowest thread, so the whole team stalls when the system needs one of
/// its cores. A pool that covers all hardware threads therefore leaves an eighth of them free.
pub(crate) fn max_threads() -> usize {
    let hardware = thread::available_parallelism().map_or(usize::MAX, usize::from);
    rayon::current_num_threads().min(hardware - hardware / 8)
}

/// One thread's share of the blocks. Its own cache line, since that thread updates it all the time.
#[repr(align(128))]
struct Share {
    first_block: usize,
    len: usize,
    /// Blocks claimed so far over all sweeps, in order.
    claimed: AtomicUsize,
}

impl Share {
    /// Claims the next block of `sweep`, unless they are all taken.
    fn claim(&self, sweep: usize) -> Option<usize> {
        let end = (sweep + 1) * self.len;
        let mut claimed = self.claimed.load(Ordering::Relaxed);
        loop {
            if claimed >= end {
                return None;
            }
            match self.claimed.compare_exchange_weak(
                claimed,
                claimed + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => claimed = current,
            }
        }
        Some(self.first_block + claimed - sweep * self.len)
    }
}

/// Calls `work(state, sweep, block)` once for every pair, on up to `threads` threads of the current
/// Rayon pool, each with its own `init()` state. The blocks of one sweep run concurrently.
///
/// Each thread works on the same share of the blocks in every sweep, which keeps their data in its
/// cache, and then helps the others.
///
/// A sweep starts only after all blocks of the previous one have returned, and their memory writes
/// are visible to it. Callers may rely on this for memory safety.
pub(crate) fn run_sweeps<S>(
    threads: usize,
    n_sweeps: usize,
    n_blocks: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize, usize) + Sync,
) {
    let shares: Vec<Share> = (0..threads)
        .map(|k| {
            let first_block = k * n_blocks / threads;
            Share {
                first_block,
                len: (k + 1) * n_blocks / threads - first_block,
                claimed: AtomicUsize::new(0),
            }
        })
        .collect();
    let joined = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    let participate = || {
        let _guard = AbortOnPanic(&aborted);
        let mut state = init();
        let own = joined.fetch_add(1, Ordering::Relaxed);
        for sweep in 0..n_sweeps {
            for share in shares[own..].iter().chain(&shares[..own]) {
                while let Some(block) = share.claim(sweep) {
                    work(&mut state, sweep, block);
                    finished.fetch_add(1, Ordering::Release);
                }
            }
            // Only claimed blocks are left, and running threads hold those, so late or missing
            // threads block nobody. `Acquire` pairs with the `Release` of every finished block.
            let mut spins = 0;
            while finished.load(Ordering::Acquire) < (sweep + 1) * n_blocks {
                if aborted.load(Ordering::Relaxed) {
                    return;
                }
                if spins < SPINS_BEFORE_YIELD {
                    spins += 1;
                    hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    };

    if threads <= 1 {
        participate();
    } else {
        rayon::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(|_| participate());
            }
            participate();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn test_sweeps_run_in_order_and_every_block_once() {
        for (threads, n_blocks) in [(1, 3), (4, 1), (4, 7), (16, 50), (64, 5)] {
            let n_sweeps = 200;
            let calls: Vec<_> = (0..n_blocks).map(|_| AtomicUsize::new(0)).collect();
            run_sweeps(
                threads,
                n_sweeps,
                n_blocks,
                || (),
                |(), sweep, block| {
                    // Every block has seen exactly the previous sweeps, so none ran early or twice.
                    assert_eq!(calls[block].fetch_add(1, Ordering::Relaxed), sweep);
                    for other in &calls {
                        let seen = other.load(Ordering::Relaxed);
                        assert!(seen == sweep || seen == sweep + 1);
                    }
                },
            );
            assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) == n_sweeps));
        }
    }

    #[test]
    fn test_a_panic_reaches_the_caller() {
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_sweeps(
                4,
                100,
                8,
                || (),
                |(), sweep, block| {
                    assert!((sweep, block) != (3, 5), "expected failure");
                },
            );
        }));
        assert!(result.is_err());
    }
}

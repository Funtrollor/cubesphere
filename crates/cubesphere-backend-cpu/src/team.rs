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

/// Calls `work(state, sweep, block)` once for every pair, on up to `threads` threads of the current
/// Rayon pool, each with its own `init()` state. The blocks of one sweep run concurrently.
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
    // Ticket `sweep * n_blocks + block` stands for one call. A thread holding a ticket waits only
    // for earlier tickets, which running threads hold, so late or missing threads block nobody.
    let next_ticket = AtomicUsize::new(0);
    let finished = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    let participate = || {
        let _guard = AbortOnPanic(&aborted);
        let mut state = init();
        loop {
            let ticket = next_ticket.fetch_add(1, Ordering::Relaxed);
            let (sweep, block) = (ticket / n_blocks, ticket % n_blocks);
            if sweep >= n_sweeps {
                return;
            }
            let mut spins = 0;
            // `Acquire` pairs with the `Release` below, for every block of the previous sweep.
            while finished.load(Ordering::Acquire) < sweep * n_blocks {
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
            work(&mut state, sweep, block);
            finished.fetch_add(1, Ordering::Release);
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
        for (threads, n_blocks) in [(1, 3), (4, 1), (4, 7), (16, 50)] {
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

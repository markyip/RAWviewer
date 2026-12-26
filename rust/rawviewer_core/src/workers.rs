//! Helper threads for `scope` (lib.rs).
//!
//! `run_with(helpers, work)` calls `work` on the calling thread and on up to
//! `helpers` others, and returns when every one of them has finished with it.
//! Everywhere but on Windows the helpers are started for the call. Starting
//! seven threads takes a few hundred microseconds on Windows, and one redraw
//! asks about a hundred times, so there they stay and wait for the next call.

#[cfg(not(windows))]
pub fn run_with(helpers: usize, work: &(dyn Fn() + Sync)) {
    use std::thread;
    thread::scope(|threads| {
        for _ in 0..helpers {
            if thread::Builder::new().spawn_scoped(threads, work).is_err() {
                break;
            }
        }
        work();
    });
}

#[cfg(windows)]
pub use waiting::run_with;

#[cfg(windows)]
mod waiting {
    use std::collections::VecDeque;
    use std::sync::{Condvar, Mutex, MutexGuard};
    use std::thread;

    /// More than one call wants, so that two pictures at once each get help.
    const MOST: usize = 16;

    /// One call of `run_with`. It lives on that call's stack; the queue and
    /// the helpers only touch it before the call returns.
    struct Call {
        work: *const (dyn Fn() + Sync),
        /// Helpers still welcome, and helpers at work. Guarded by `QUEUE`.
        wanted: usize,
        busy: usize,
        done: Condvar,
    }

    struct Queue {
        calls: VecDeque<*mut Call>,
        threads: usize,
        idle: usize,
    }
    // The pointers are used under the lock, or while `busy` keeps the call alive.
    unsafe impl Send for Queue {}

    static QUEUE: Mutex<Queue> =
        Mutex::new(Queue { calls: VecDeque::new(), threads: 0, idle: 0 });
    static WAKE: Condvar = Condvar::new();

    fn queue() -> MutexGuard<'static, Queue> {
        QUEUE.lock().unwrap_or_else(|broken| broken.into_inner())
    }

    fn wait<'a>(on: &Condvar, guard: MutexGuard<'a, Queue>) -> MutexGuard<'a, Queue> {
        on.wait(guard).unwrap_or_else(|broken| broken.into_inner())
    }

    pub fn run_with(helpers: usize, work: &(dyn Fn() + Sync)) {
        if helpers == 0 {
            return work();
        }
        // Only the lifetime is dropped: this call outlives every use of it.
        let work_ptr: *const (dyn Fn() + Sync) =
            unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(work) };
        let mut call = Call { work: work_ptr, wanted: helpers, busy: 0, done: Condvar::new() };
        let at: *mut Call = &mut call;
        // Ends the call even if `work` panics: nobody may use it afterwards.
        struct Finish(*mut Call);
        impl Drop for Finish {
            fn drop(&mut self) {
                let mut queue = queue();
                queue.calls.retain(|&call| call != self.0);
                while unsafe { (*self.0).busy } > 0 {
                    queue = wait(unsafe { &(*self.0).done }, queue);
                }
            }
        }
        let start = {
            let mut queue = queue();
            queue.calls.push_back(at);
            let start = helpers.saturating_sub(queue.idle).min(MOST - queue.threads.min(MOST));
            queue.threads += start;
            start
        };
        let _finish = Finish(at);
        for _ in 0..start {
            if thread::Builder::new().name("rawviewer-core".into()).spawn(help).is_err() {
                queue().threads -= 1;
            }
        }
        for _ in 0..helpers {
            WAKE.notify_one();
        }
        work();
    }

    fn help() {
        let mut queue = queue();
        loop {
            let Some(&call) = queue.calls.front() else {
                queue.idle += 1;
                queue = wait(&WAKE, queue);
                queue.idle -= 1;
                continue;
            };
            let work = unsafe {
                (*call).busy += 1;
                (*call).wanted -= 1;
                if (*call).wanted == 0 {
                    queue.calls.pop_front();
                }
                (*call).work
            };
            drop(queue);
            unsafe { (*work)() };
            queue = self::queue();
            unsafe {
                (*call).busy -= 1;
                if (*call).busy == 0 {
                    (*call).done.notify_one();
                }
            }
        }
    }
}

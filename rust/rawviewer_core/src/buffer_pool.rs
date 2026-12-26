//! Reuses picture-sized buffers on Windows.
//!
//! Windows gives every large block back to the system when it is freed, and
//! hands out the next one as untouched pages. Each page then costs a page
//! fault and a clear on first use, on the thread that happens to touch it.
//! One Adjust redraw at 2560 px went through 1.5 to 1.9 GB of such pages.
//!
//! Here a freed block waits in a short list for the next request of about its
//! size. The list has a byte limit, blocks nobody asked for in a while are
//! returned by a small helper thread, and `rv_pool_trim` returns them at once.
//!
//! Two users: this library's own large `Vec`s (through the global allocator)
//! and NumPy arrays, by the `PyDataMem_Handler` that `rv_pool_numpy_handler`
//! describes (see src/buffer_pool.py). Other systems keep their allocator:
//! nothing in here runs there and `rv_pool_numpy_handler` returns null.
use std::ffi::c_void;

/// Counters for tests and logging, in the order `rv_pool_stats` writes them.
pub const STATS: usize = 5;

#[cfg(windows)]
mod windows {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::ffi::c_void;
    use std::ptr::{copy_nonoverlapping, null_mut, write_bytes};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    /// Smaller requests go to the normal heap, which reuses them well.
    const LARGE: usize = 64 * 1024;
    /// Windows places blocks on 64 KB borders, so nothing is gained below that.
    const GRAIN: usize = 64 * 1024;
    /// In front of the bytes handed out; keeps them on a cache line border.
    const HEADER: usize = 64;
    /// The list never grows past this, so keeping it allocates nothing.
    const MAX_BLOCKS: usize = 512;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(at: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(at: *mut c_void, size: usize, kind: u32) -> i32;
    }

    /// Size of the whole block (header included); 0 for one from the heap.
    #[repr(C)]
    struct Header {
        block: usize,
        bytes: usize,
    }

    struct Idle {
        base: usize,
        size: usize,
        since: Instant,
    }

    struct List {
        blocks: Vec<Idle>,
        bytes: usize,
    }

    static LIST: Mutex<List> = Mutex::new(List { blocks: Vec::new(), bytes: 0 });
    static LIMIT: AtomicUsize = AtomicUsize::new(256 << 20);
    static KEEP_MS: AtomicU64 = AtomicU64::new(20_000);
    static CLEANER: AtomicBool = AtomicBool::new(false);
    static REUSED: AtomicU64 = AtomicU64::new(0);
    static FRESH: AtomicU64 = AtomicU64::new(0);
    static IN_USE: AtomicUsize = AtomicUsize::new(0);

    fn list() -> MutexGuard<'static, List> {
        LIST.lock().unwrap_or_else(|broken| broken.into_inner())
    }

    impl List {
        fn take(&mut self, at: usize) -> Idle {
            let block = self.blocks.remove(at);
            self.bytes -= block.size;
            block
        }
    }

    unsafe fn give_back(base: usize) {
        VirtualFree(base as *mut c_void, 0, 0x8000); // MEM_RELEASE
    }

    /// Return the oldest blocks while `stop` says there are too many.
    unsafe fn shrink(stop: impl Fn(&List) -> bool) {
        loop {
            let block = {
                let mut list = list();
                if list.blocks.is_empty() || stop(&list) {
                    return;
                }
                list.take(0)
            };
            give_back(block.base);
        }
    }

    /// A block of at least `size` bytes, and whether its bytes are all zero.
    unsafe fn acquire(size: usize) -> Option<(usize, usize, bool)> {
        let size = size.checked_add(GRAIN - 1)? / GRAIN * GRAIN;
        let found = {
            let mut list = list();
            let mut best: Option<(usize, usize)> = None;
            // Newest first: its pages are the likeliest to be in the cache.
            for (at, block) in list.blocks.iter().enumerate().rev() {
                if block.size >= size
                    && block.size <= size + size / 4
                    && best.is_none_or(|(_, least)| block.size < least)
                {
                    best = Some((at, block.size));
                }
            }
            best.map(|(at, _)| list.take(at))
        };
        if let Some(block) = found {
            REUSED.fetch_add(1, Relaxed);
            IN_USE.fetch_add(block.size, Relaxed);
            return Some((block.base, block.size, false));
        }
        let mut base = VirtualAlloc(null_mut(), size, 0x3000, 4); // reserve + commit, read/write
        if base.is_null() {
            // Out of memory while blocks sit idle here: return them and retry.
            shrink(|_| false);
            base = VirtualAlloc(null_mut(), size, 0x3000, 4);
        }
        if base.is_null() {
            return None;
        }
        FRESH.fetch_add(1, Relaxed);
        IN_USE.fetch_add(size, Relaxed);
        Some((base as usize, size, true))
    }

    unsafe fn release(base: usize, size: usize) {
        IN_USE.fetch_sub(size, Relaxed);
        let limit = LIMIT.load(Relaxed);
        if size > limit {
            return give_back(base);
        }
        {
            let mut list = list();
            if list.blocks.capacity() == 0 {
                list.blocks.reserve_exact(MAX_BLOCKS);
            }
            list.blocks.push(Idle { base, size, since: Instant::now() });
            list.bytes += size;
        }
        shrink(|list| list.bytes <= limit && list.blocks.len() < MAX_BLOCKS);
        if !CLEANER.swap(true, Relaxed) && std::thread::Builder::new().spawn(clean).is_err() {
            CLEANER.store(false, Relaxed);
        }
    }

    /// Returns blocks nobody asked for in a while; ends once there are none.
    fn clean() {
        loop {
            let keep = Duration::from_millis(KEEP_MS.load(Relaxed));
            std::thread::sleep((keep / 4).clamp(Duration::from_millis(20), Duration::from_secs(2)));
            unsafe { shrink(|list| list.blocks[0].since.elapsed() < keep) };
            let list = list();
            if list.blocks.is_empty() {
                CLEANER.store(false, Relaxed);
                return;
            }
        }
    }

    unsafe fn allocate(bytes: usize, zeroed: bool) -> *mut u8 {
        let Some(total) = bytes.checked_add(HEADER) else {
            return null_mut();
        };
        let (base, block) = if total < LARGE {
            let layout = Layout::from_size_align_unchecked(total, 16);
            let base = if zeroed { System.alloc_zeroed(layout) } else { System.alloc(layout) };
            if base.is_null() {
                return base;
            }
            (base, 0)
        } else {
            let Some((base, block, clean)) = acquire(total) else {
                return null_mut();
            };
            if zeroed && !clean {
                write_bytes((base as *mut u8).add(HEADER), 0, bytes);
            }
            (base as *mut u8, block)
        };
        (base as *mut Header).write(Header { block, bytes });
        base.add(HEADER)
    }

    unsafe fn free(at: *mut u8) {
        if at.is_null() {
            return;
        }
        let base = at.sub(HEADER);
        let Header { block, bytes } = (base as *const Header).read();
        if block == 0 {
            System.dealloc(base, Layout::from_size_align_unchecked(bytes + HEADER, 16));
        } else {
            release(base as usize, block);
        }
    }

    /// Large blocks of this library itself come from the same list.
    pub struct Pooled;

    fn pooled(layout: &Layout) -> bool {
        layout.size() >= LARGE && layout.align() <= HEADER
    }

    unsafe impl GlobalAlloc for Pooled {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if pooled(&layout) {
                allocate(layout.size(), false)
            } else {
                System.alloc(layout)
            }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if pooled(&layout) {
                allocate(layout.size(), true)
            } else {
                System.alloc_zeroed(layout)
            }
        }

        unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
            if pooled(&layout) {
                free(at)
            } else {
                System.dealloc(at, layout)
            }
        }
    }

    // NumPy's `PyDataMem_Handler`, version 1 (numpy/ndarraytypes.h).
    #[repr(C)]
    pub struct Handler {
        name: [u8; 127],
        version: u8,
        ctx: *mut c_void,
        malloc: unsafe extern "C" fn(*mut c_void, usize) -> *mut u8,
        calloc: unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut u8,
        realloc: unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> *mut u8,
        free: unsafe extern "C" fn(*mut c_void, *mut u8, usize),
    }
    unsafe impl Sync for Handler {}

    const fn name() -> [u8; 127] {
        let (from, mut to, mut i) = (b"rawviewer_pool", [0u8; 127], 0);
        while i < from.len() {
            to[i] = from[i];
            i += 1;
        }
        to
    }

    pub static HANDLER: Handler = Handler {
        name: name(),
        version: 1,
        ctx: null_mut(),
        malloc: np_malloc,
        calloc: np_calloc,
        realloc: np_realloc,
        free: np_free,
    };

    unsafe extern "C" fn np_malloc(_: *mut c_void, bytes: usize) -> *mut u8 {
        allocate(bytes, false)
    }

    unsafe extern "C" fn np_calloc(_: *mut c_void, count: usize, each: usize) -> *mut u8 {
        count.checked_mul(each).map_or(null_mut(), |bytes| allocate(bytes, true))
    }

    unsafe extern "C" fn np_realloc(_: *mut c_void, at: *mut u8, bytes: usize) -> *mut u8 {
        let new = allocate(bytes, false);
        if !new.is_null() && !at.is_null() {
            let old = (at.sub(HEADER) as *const Header).read().bytes;
            copy_nonoverlapping(at, new, old.min(bytes));
            free(at);
        }
        new
    }

    // NumPy's own idea of the size is ignored: a reshaped array can differ.
    unsafe extern "C" fn np_free(_: *mut c_void, at: *mut u8, _: usize) {
        free(at)
    }

    pub fn configure(limit: usize, keep_ms: u64) {
        LIMIT.store(limit, Relaxed);
        KEEP_MS.store(keep_ms, Relaxed);
        unsafe { shrink(|list| list.bytes <= limit) };
    }

    pub fn trim(keep: usize) {
        unsafe { shrink(|list| list.bytes <= keep) };
    }

    pub fn stats() -> [u64; super::STATS] {
        let list = list();
        [
            list.bytes as u64,
            list.blocks.len() as u64,
            IN_USE.load(Relaxed) as u64,
            REUSED.load(Relaxed),
            FRESH.load(Relaxed),
        ]
    }
}

#[cfg(windows)]
#[global_allocator]
static ALLOCATOR: windows::Pooled = windows::Pooled;

/// The `PyDataMem_Handler` to hand to NumPy, or null where the system
/// allocator already keeps large blocks. Lives as long as the library.
#[no_mangle]
pub extern "C" fn rv_pool_numpy_handler() -> *const c_void {
    #[cfg(windows)]
    return &windows::HANDLER as *const _ as *const c_void;
    #[cfg(not(windows))]
    std::ptr::null()
}

/// Most idle bytes to keep, and for how long. 0 bytes keeps nothing.
#[no_mangle]
pub extern "C" fn rv_pool_configure(limit: u64, keep_ms: u64) {
    #[cfg(windows)]
    windows::configure(limit as usize, keep_ms);
    #[cfg(not(windows))]
    let _ = (limit, keep_ms);
}

/// Return idle blocks to the system until at most `keep` bytes are left.
#[no_mangle]
pub extern "C" fn rv_pool_trim(keep: u64) {
    #[cfg(windows)]
    windows::trim(keep as usize);
    #[cfg(not(windows))]
    let _ = keep;
}

/// Idle bytes, idle blocks, bytes in use, blocks reused, blocks newly made.
///
/// # Safety
/// `out` has room for 5 u64.
#[no_mangle]
pub unsafe extern "C" fn rv_pool_stats(out: *mut u64) {
    #[cfg(windows)]
    let stats = windows::stats();
    #[cfg(not(windows))]
    let stats = [0u64; STATS];
    if !out.is_null() {
        std::ptr::copy_nonoverlapping(stats.as_ptr(), out, STATS);
    }
}

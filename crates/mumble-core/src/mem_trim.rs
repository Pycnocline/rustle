#[cfg(windows)]
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::time::Instant;

/// Immediately compacts the process heap and trims the working set on Windows.
/// No-op on non-Windows targets.
pub fn trim_process_memory_now() {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Memory::{GetProcessHeap, HEAP_FLAGS, HeapCompact};
        use windows::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
        let heap = GetProcessHeap();
        if let Ok(h) = heap {
            let _ = HeapCompact(h, HEAP_FLAGS(0));
        }
        let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}

/// Throttled wrapper around [`trim_process_memory_now`] that coalesces back-to-back calls
/// within 2,000 ms to avoid unnecessary page-fault churn.
pub fn trim_process_memory() {
    #[cfg(windows)]
    {
        const MIN_INTERVAL_MS: u64 = 2_000;
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);

        let now_ms = EPOCH
            .get_or_init(Instant::now)
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        // Offset by +1 so initial 0 means "never trimmed".
        let stamp = now_ms.saturating_add(1);
        let prev = LAST_TRIM_MS.load(Ordering::Acquire);
        if prev != 0 && stamp.saturating_sub(prev) < MIN_INTERVAL_MS {
            return;
        }
        if LAST_TRIM_MS
            .compare_exchange(prev, stamp, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            trim_process_memory_now();
        }
    }
}

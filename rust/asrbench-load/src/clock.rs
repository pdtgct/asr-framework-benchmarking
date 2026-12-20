//! The client monotonic clock and wall-clock markers.
//!
//! Outcome times must be on the clock Python's `time.monotonic()` reads,
//! because the runner takes each trial's span on that clock and reducers
//! subtract outcome times from it. That clock is `CLOCK_MONOTONIC` on Linux
//! and `CLOCK_UPTIME_RAW` (`mach_absolute_time`) on macOS. The Python adapter
//! checks the match at start-up by bracketing [`now_s`] between two of its
//! own readings.

/// Name of the clock [`now_s`] reads, sent in the `hello` reply.
#[cfg(target_os = "macos")]
pub const CLOCK_NAME: &str = "CLOCK_UPTIME_RAW";
#[cfg(not(target_os = "macos"))]
pub const CLOCK_NAME: &str = "CLOCK_MONOTONIC";

#[cfg(target_os = "macos")]
const CLOCK_ID: libc::clockid_t = libc::CLOCK_UPTIME_RAW;
#[cfg(not(target_os = "macos"))]
const CLOCK_ID: libc::clockid_t = libc::CLOCK_MONOTONIC;

/// Seconds on the client monotonic clock.
pub fn now_s() -> f64 {
    let mut spec = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `spec` is a valid, writable timespec and CLOCK_ID is a clock
    // every supported platform provides.
    let rc = unsafe { libc::clock_gettime(CLOCK_ID, &mut spec) };
    assert_eq!(rc, 0, "clock_gettime({CLOCK_NAME}) failed");
    spec.tv_sec as f64 + spec.tv_nsec as f64 / 1e9
}

/// Sleep until `target_s` on the client monotonic clock. Returns at once
/// when the target has passed.
pub async fn sleep_until_s(target_s: f64) {
    let wait = target_s - now_s();
    if wait > 0.0 {
        tokio::time::sleep(std::time::Duration::from_secs_f64(wait)).await;
    }
}

/// An RFC 3339 UTC marker, in the shape of `asrbench.clock.utc_timestamp`.
/// A marker, never a duration.
pub fn utc_timestamp() -> String {
    let format = time::macros::format_description!(
        "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:6]Z"
    );
    time::OffsetDateTime::now_utc()
        .format(&format)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn now_is_monotonic() {
        let a = now_s();
        let b = now_s();
        assert!(b >= a);
    }

    #[test]
    fn marker_has_utc_suffix() {
        let marker = utc_timestamp();
        assert!(marker.ends_with('Z'), "{marker}");
        assert_eq!(marker.len(), "2026-12-20T15:04:05.123456Z".len());
    }
}

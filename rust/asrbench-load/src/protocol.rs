//! The JSON-lines protocol between the Python adapter
//! (`asrbench.adapters.lane_engine`) and this program, and the two record
//! shapes it carries. Field names are those of `asrbench.outcome`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 2 adds `session_ack` and `session_ack_grace_s` to `session`: an engine
/// that speaks 1 would ignore them. 3 adds `transport`, `end_signal_delay_ms`,
/// `stream_start_s`, the Riva request fields, the scheduled times and the
/// text-event trace.
pub const PROTOCOL: u32 = 3;

/// Clock constants, verbatim from `asrbench.outcome`.
pub const NATIVE_LATENCY_CLOCK: &str =
    "client_monotonic/first_audio_append_to_nonempty_transcription_delta";
pub const RESPONSE_LATENCY_CLOCK: &str =
    "client_monotonic/latest_audio_append_to_nonempty_transcription_delta";
pub const FINALIZATION_CLOCK: &str =
    "client_monotonic/last_audio_sample_sent_to_final_result_received";
/// `asrbench.outcome.END_SIGNAL_CLOCK`: from the end signal
/// (`input_audio_buffer.commit {final: true}`, or the gRPC half-close) to the
/// last transcript event (`transcription.done`, or the stream's last response).
pub const END_SIGNAL_CLOCK: &str = "client_monotonic/end_signal_sent_to_last_transcript_event";
/// `asrbench.definitions.RIVA_PACING_SCHEDULE`: the schedule name the
/// engine writes under `protocol_extras.pacing_schedule`.
pub const PACING_SCHEDULE: &str = "absolute_from_stream_start";

/// The `SessionRequest` fields this engine reads. Others are accepted and
/// ignored here; the runner refuses options this transport does not send.
#[derive(Debug, Clone, Deserialize)]
pub struct SessionRequest {
    pub endpoint_url: String,
    pub model: String,
    pub clip_path: String,
    pub label: String,
    pub chunk_ms: u32,
    pub cadence_ms: Option<u32>,
    pub timeout_s: f64,
    pub lifecycle: String,
    pub pace: bool,
    #[serde(default = "streaming")]
    pub workload_mode: String,
    #[serde(default = "wideband")]
    pub sample_rate_hertz: u32,
    /// `updated` waits for `session.updated`; `none` streams once no
    /// `error` arrived within `session_ack_grace_s`.
    #[serde(default = "ack_updated")]
    pub session_ack: String,
    #[serde(default = "ack_grace")]
    pub session_ack_grace_s: f64,
    /// `realtime-ws` or `riva-grpc`.
    #[serde(default = "realtime_ws")]
    pub transport: String,
    /// When set, the end signal goes this long after the last chunk's send,
    /// and the final latency is on [`END_SIGNAL_CLOCK`].
    #[serde(default)]
    pub end_signal_delay_ms: Option<u32>,
    /// When set, the scheduled stream start on the client clock: chunk `i`
    /// is due at `stream_start_s + i * chunk_ms` plus its own duration. The
    /// runner places it on the lane's grid of ticks.
    #[serde(default)]
    pub stream_start_s: Option<f64>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "yes")]
    pub interim_results: bool,
    #[serde(default)]
    pub punctuation: bool,
}

fn realtime_ws() -> String {
    "realtime-ws".into()
}

fn yes() -> bool {
    true
}

fn ack_updated() -> String {
    "updated".into()
}

fn ack_grace() -> f64 {
    1.0
}

fn streaming() -> String {
    "streaming".into()
}

fn wideband() -> u32 {
    16_000
}

/// One line from the Python adapter.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Inbound {
    Hello {
        protocol: u32,
    },
    Session {
        request: Box<SessionRequest>,
        #[serde(default)]
        barrier: bool,
    },
    Release {
        label: String,
        #[serde(default)]
        markers: Map<String, Value>,
    },
    BarrierTimeout {
        label: String,
    },
    Cancel {
        label: String,
        #[serde(default)]
        reason: String,
    },
    Shutdown,
}

/// What one session was observed to do: every `SessionOutcome` field.
#[derive(Debug, Clone, Serialize, Default)]
pub struct SessionOutcome {
    pub label: String,
    pub lifecycle: String,
    pub clip_name: String,
    pub chunk_ms: u32,
    pub audio_duration_s: f64,
    pub connected: bool,
    pub configured: bool,
    pub interim_count: u64,
    pub transcript: Option<String>,
    pub protocol_errors: Vec<Value>,
    pub ttfs_s: Option<f64>,
    pub final_latency_s: Option<f64>,
    pub response_latencies_s: Vec<f64>,
    pub latency_clock: String,
    pub response_latency_clock: String,
    pub protocol_extras: Map<String, Value>,
    pub interim_texts: Option<Vec<String>>,
    pub timed_out: bool,
    pub error_code: Option<String>,
    pub terminal_status: String,
    pub error_detail: Option<String>,
    pub final_latency_clock: String,
    pub entry_index: Option<u64>,
    pub cadence_ms: Option<u32>,
    pub lookahead_frames: Option<u32>,
    pub first_audio_sent_s: Option<f64>,
    pub last_audio_sent_s: Option<f64>,
    pub final_received_s: Option<f64>,
    pub audio_progress: Option<Vec<Value>>,
    pub word_timings: Option<Vec<Value>>,
    pub chunk_send_times_s: Option<Vec<f64>>,
    pub response_receive_times_s: Option<Vec<f64>>,
    pub response_final_flags: Option<Vec<bool>>,
    pub audio_clock_origin_s: Option<f64>,
    pub end_signal_sent_s: Option<f64>,
    /// When each chunk and the end signal were due. Delays count from these.
    pub chunk_scheduled_times_s: Option<Vec<f64>>,
    pub end_signal_scheduled_s: Option<f64>,
    /// Arrival of each event after which the stream's cumulative text is
    /// longer, and that cumulative text.
    pub text_event_times_s: Option<Vec<f64>>,
    pub text_event_texts: Option<Vec<String>>,
}

impl SessionOutcome {
    /// Copy timeout and exception residue onto the typed fields, as the
    /// Python adapter's `_mirror_failure` does.
    pub fn mirror_failure(&mut self) {
        if self.protocol_extras.get("timed_out") == Some(&Value::Bool(true)) {
            self.timed_out = true;
        }
        if let Some(Value::String(detail)) = self.protocol_extras.get("exception") {
            self.error_detail = Some(detail.clone());
        }
    }

    pub fn has_marker(&self, name: &str) -> bool {
        matches!(
            self.protocol_extras.get("markers"),
            Some(Value::Object(map)) if map.contains_key(name)
        )
    }

    pub fn marker(&mut self, name: &str, value: Value) {
        let markers = self
            .protocol_extras
            .entry("markers")
            .or_insert_with(|| Value::Object(Map::new()));
        if let Value::Object(map) = markers {
            map.insert(name.to_string(), value);
        }
    }
}

/// One line to the Python adapter.
pub fn hello_reply(clock: &str, now_s: f64) -> Value {
    serde_json::json!({
        "op": "hello",
        "protocol": PROTOCOL,
        "clock": clock,
        "now_s": now_s,
        "version": env!("CARGO_PKG_VERSION"),
    })
}

pub fn admitted(label: &str) -> Value {
    serde_json::json!({"op": "admitted", "label": label})
}

pub fn outcome_line(outcome: &SessionOutcome) -> Value {
    serde_json::json!({"op": "outcome", "outcome": outcome})
}

pub fn error_line(label: Option<&str>, detail: &str) -> Value {
    serde_json::json!({"op": "error", "label": label, "detail": detail})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_session_line() {
        let line = r#"{"op":"session","barrier":true,"request":{"endpoint_url":"ws://h/v1/realtime","model":"m","clip_path":"/c.wav","label":"t0-lane0-i0","chunk_ms":160,"cadence_ms":null,"timeout_s":30,"lifecycle":"full","pace":true,"language":null}}"#;
        match serde_json::from_str::<Inbound>(line).unwrap() {
            Inbound::Session { request, barrier } => {
                assert!(barrier);
                assert_eq!(request.chunk_ms, 160);
                assert_eq!(request.sample_rate_hertz, 16_000);
                assert_eq!(request.cadence_ms, None);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn mirrors_failure() {
        let mut outcome = SessionOutcome::default();
        outcome
            .protocol_extras
            .insert("timed_out".into(), Value::Bool(true));
        outcome
            .protocol_extras
            .insert("exception".into(), Value::String("TimeoutError: x".into()));
        outcome.mirror_failure();
        assert!(outcome.timed_out);
        assert_eq!(outcome.error_detail.as_deref(), Some("TimeoutError: x"));
    }
}

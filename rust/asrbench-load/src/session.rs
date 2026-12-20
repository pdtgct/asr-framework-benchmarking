//! One `/v1/realtime` session, lifecycle `full`, as
//! `asrbench.adapters.realtime_ws.RealtimeWebSocketAdapter` drives it:
//!
//! ```text
//! C->S  session.update            {model[, cadence]}
//! S->C  session.created, session.updated
//!       (cohort barrier: `admitted` to Python, wait for `release`)
//! C->S  input_audio_buffer.commit {final: false}   starts generation
//! C->S  input_audio_buffer.append {audio: b64}     paced PCM16
//! C->S  input_audio_buffer.commit {final: true}    closes audio
//! S->C  transcription.delta, transcription.done, error
//! ```
//!
//! Pacing differs on purpose: chunk i is sent no earlier than stream start
//! plus i times `chunk_ms` plus the duration of chunk i (the `riva-grpc`
//! schedule), so a late wake-up does not delay every later chunk.

use std::path::Path;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;

use crate::audio;
use crate::clock::{now_s, sleep_until_s, utc_timestamp};
use crate::protocol::{
    FINALIZATION_CLOCK, NATIVE_LATENCY_CLOCK, PACING_SCHEDULE, RESPONSE_LATENCY_CLOCK,
    SessionOutcome, SessionRequest, admitted,
};

/// Python's reply to `admitted`.
pub type Release = Map<String, Value>;

/// Why a session ended early, at the adapter's request.
#[derive(Debug, Clone)]
pub enum Stop {
    /// `CohortBarrier.wait` timed out.
    BarrierTimeout,
    /// The runner cancelled the session, or the engine is shutting down.
    Cancel(String),
}

#[derive(Default)]
struct Shared {
    outcome: SessionOutcome,
    first_append_at: Option<f64>,
    latest_append_at: Option<f64>,
    final_commit_at: Option<f64>,
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Flags {
    updated: bool,
    handshake_complete: bool,
    done: bool,
}

struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Drive one session and return what was observed. Never fails: every
/// failure is recorded on the outcome, so it stays in the denominator.
pub async fn run(
    request: SessionRequest,
    barrier: bool,
    lines: mpsc::UnboundedSender<Value>,
    release: oneshot::Receiver<Release>,
    mut stop: mpsc::UnboundedReceiver<Stop>,
) -> SessionOutcome {
    let clip_name = Path::new(&request.clip_path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let shared = Arc::new(Mutex::new(Shared {
        outcome: SessionOutcome {
            label: request.label.clone(),
            lifecycle: request.lifecycle.clone(),
            clip_name,
            chunk_ms: request.chunk_ms,
            latency_clock: NATIVE_LATENCY_CLOCK.into(),
            response_latency_clock: RESPONSE_LATENCY_CLOCK.into(),
            ..Default::default()
        },
        ..Default::default()
    }));

    let refusal = if request.lifecycle != "full" {
        Some(format!(
            "lane engine supports lifecycle full only, not {:?}",
            request.lifecycle
        ))
    } else if request.workload_mode != "streaming" {
        Some(format!(
            "lane engine supports workload_mode streaming only, not {:?}",
            request.workload_mode
        ))
    } else {
        None
    };
    if let Some(detail) = refusal {
        let mut shared = shared.lock().unwrap();
        shared.outcome.protocol_extras.insert(
            "exception".into(),
            Value::String(format!("ConfigError: {detail}")),
        );
        shared.outcome.mirror_failure();
        return shared.outcome.clone();
    }

    let result = tokio::select! {
        result = drive(&request, barrier, &shared, &lines, release) => Ok(result),
        Some(reason) = stop.recv() => Err(reason),
    };
    let mut guard = shared.lock().unwrap();
    let outcome = &mut guard.outcome;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(detail)) => {
            outcome
                .protocol_extras
                .insert("exception".into(), Value::String(detail));
        }
        Err(Stop::BarrierTimeout) => {
            outcome
                .protocol_extras
                .insert("timed_out".into(), Value::Bool(true));
            outcome.protocol_extras.insert(
                "exception".into(),
                Value::String("TimeoutError: cohort barrier".into()),
            );
        }
        Err(Stop::Cancel(reason)) => {
            outcome
                .protocol_extras
                .insert("cancelled".into(), Value::String(reason.clone()));
            outcome.protocol_extras.insert(
                "exception".into(),
                Value::String(format!("CancelledError: {reason}")),
            );
        }
    }
    outcome.mirror_failure();
    outcome.clone()
}

async fn drive(
    request: &SessionRequest,
    barrier: bool,
    shared: &Arc<Mutex<Shared>>,
    lines: &mpsc::UnboundedSender<Value>,
    release: oneshot::Receiver<Release>,
) -> Result<(), String> {
    let pcm = audio::read_pcm16(Path::new(&request.clip_path), request.sample_rate_hertz)
        .map_err(|e| format!("SystemExit: {e}"))?;
    shared.lock().unwrap().outcome.audio_duration_s =
        audio::seconds(pcm.len(), request.sample_rate_hertz);
    let frames = audio::chunk_pcm16(&pcm, request.chunk_ms, request.sample_rate_hertz);

    let (ws, _) = tokio_tungstenite::connect_async(request.endpoint_url.as_str())
        .await
        .map_err(|e| format!("WebSocketError: {e}"))?;
    let (mut sink, mut stream) = ws.split();
    let (flags_tx, mut flags) = watch::channel(Flags::default());

    let reader_shared = shared.clone();
    let reader = AbortOnDrop(tokio::spawn(async move {
        while let Some(message) = stream.next().await {
            let arrival = now_s();
            let Ok(Message::Text(text)) = message else {
                if message.is_err() {
                    break;
                }
                continue;
            };
            let Ok(event) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let mut state = reader_shared.lock().unwrap();
            match event.get("type").and_then(Value::as_str) {
                Some("session.created") => state.outcome.connected = true,
                Some("session.updated") => {
                    state.outcome.configured = true;
                    state
                        .outcome
                        .marker("session_updated_at", Value::String(utc_timestamp()));
                    flags_tx.send_modify(|f| {
                        f.updated = true;
                        f.handshake_complete = true;
                    });
                }
                Some("transcription.delta") => {
                    state.outcome.interim_count += 1;
                    let nonempty =
                        matches!(event.get("delta"), Some(Value::String(d)) if !d.is_empty());
                    if nonempty {
                        if state.outcome.ttfs_s.is_none() {
                            if let Some(first) = state.first_append_at {
                                state.outcome.ttfs_s = Some(arrival - first);
                            }
                        }
                        if let Some(latest) = state.latest_append_at {
                            state.outcome.response_latencies_s.push(arrival - latest);
                        }
                    }
                }
                Some("transcription.done") => {
                    state.outcome.transcript = match event.get("text") {
                        None => Some(String::new()),
                        Some(Value::String(t)) => Some(t.clone()),
                        Some(Value::Null) => None,
                        Some(other) => Some(other.to_string()),
                    };
                    state.outcome.protocol_extras.insert(
                        "usage".into(),
                        event.get("usage").cloned().unwrap_or(Value::Null),
                    );
                    state.outcome.final_received_s = Some(arrival);
                    let origin = state.outcome.last_audio_sent_s.or(state.final_commit_at);
                    if let Some(origin) = origin {
                        state.outcome.final_latency_s = Some(arrival - origin);
                        state.outcome.final_latency_clock = FINALIZATION_CLOCK.into();
                    }
                    break;
                }
                Some("error") => {
                    state.outcome.protocol_errors.push(event.clone());
                    if !flags_tx.borrow().updated {
                        flags_tx.send_modify(|f| f.handshake_complete = true);
                    }
                }
                _ => {}
            }
        }
        let mut state = reader_shared.lock().unwrap();
        let updated = flags_tx.borrow().updated;
        if !updated
            && state.outcome.protocol_errors.is_empty()
            && !state.outcome.protocol_extras.contains_key("exception")
        {
            state.outcome.protocol_extras.insert(
                "exception".into(),
                Value::String("WebSocket closed before session.updated".into()),
            );
        }
        flags_tx.send_modify(|f| {
            f.handshake_complete = true;
            f.done = true;
        });
    }));

    let mut update = json!({"type": "session.update", "model": request.model});
    if let Some(cadence) = request.cadence_ms {
        update["cadence"] = Value::String(format!("{cadence}ms"));
    }
    send(&mut sink, &update).await?;

    let timeout = std::time::Duration::from_secs_f64(request.timeout_s);
    if tokio::time::timeout(timeout, flags.wait_for(|f| f.handshake_complete))
        .await
        .is_err()
    {
        let mut state = shared.lock().unwrap();
        state
            .outcome
            .protocol_extras
            .insert("timed_out".into(), Value::Bool(true));
        state.outcome.protocol_extras.insert(
            "exception".into(),
            Value::String("TimeoutError: session.updated was not received".into()),
        );
    }
    if !flags.borrow().updated {
        drop(reader);
        return Ok(());
    }

    if barrier {
        let _ = lines.send(admitted(&request.label));
        // A barrier timeout arrives as `Stop::BarrierTimeout`, which `run`
        // selects on.
        let markers = release
            .await
            .map_err(|_| "RuntimeError: release channel closed".to_string())?;
        let mut state = shared.lock().unwrap();
        for (key, value) in markers {
            state.outcome.marker(&key, value);
        }
    }

    // The non-final commit is what starts generation.
    send(
        &mut sink,
        &json!({"type": "input_audio_buffer.commit", "final": false}),
    )
    .await?;

    let start = now_s();
    {
        let mut state = shared.lock().unwrap();
        state.outcome.audio_clock_origin_s = Some(start);
        state.outcome.chunk_send_times_s = Some(Vec::with_capacity(frames.len()));
        if request.pace {
            state.outcome.protocol_extras.insert(
                "pacing_schedule".into(),
                Value::String(PACING_SCHEDULE.into()),
            );
        }
    }
    let mut scheduled_ms = 0.0_f64;
    let mut streamed = true;
    for frame in &frames {
        if request.pace {
            let frame_ms = audio::seconds(frame.len(), request.sample_rate_hertz) * 1000.0;
            sleep_until_s(start + (scheduled_ms + frame_ms) / 1000.0).await;
            scheduled_ms += request.chunk_ms as f64;
        }
        if flags.borrow().done {
            streamed = false;
            break;
        }
        let sent = now_s();
        {
            let mut state = shared.lock().unwrap();
            if state.first_append_at.is_none() {
                state.first_append_at = Some(sent);
                state.outcome.first_audio_sent_s = Some(sent);
                state
                    .outcome
                    .marker("first_audio_at", Value::String(utc_timestamp()));
            }
            state.latest_append_at = Some(sent);
            state.outcome.last_audio_sent_s = Some(sent);
            if let Some(times) = state.outcome.chunk_send_times_s.as_mut() {
                times.push(sent);
            }
        }
        let payload = json!({
            "type": "input_audio_buffer.append",
            "audio": base64::engine::general_purpose::STANDARD.encode(frame),
        });
        send(&mut sink, &payload).await?;
    }

    if streamed {
        shared.lock().unwrap().final_commit_at = Some(now_s());
        send(
            &mut sink,
            &json!({"type": "input_audio_buffer.commit", "final": true}),
        )
        .await?;
        if tokio::time::timeout(timeout, flags.wait_for(|f| f.done))
            .await
            .is_err()
        {
            shared
                .lock()
                .unwrap()
                .outcome
                .protocol_extras
                .insert("timed_out".into(), Value::Bool(true));
        }
    }
    drop(reader);
    let _ = sink.close().await;
    Ok(())
}

async fn send<S>(sink: &mut S, payload: &Value) -> Result<(), String>
where
    S: SinkExt<Message> + Unpin,
    S::Error: std::fmt::Display,
{
    sink.send(Message::Text(payload.to_string().into()))
        .await
        .map_err(|e| format!("WebSocketError: {e}"))
}

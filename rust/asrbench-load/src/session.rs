//! One `/v1/realtime` session, lifecycle `full`, as
//! `asrbench.adapters.realtime_ws.RealtimeWebSocketAdapter` drives it:
//!
//! ```text
//! C->S  session.update            {model[, language][, cadence]}
//! S->C  session.created, session.updated
//!       (cohort barrier: `admitted` to Python, wait for `release`)
//! C->S  input_audio_buffer.commit {final: false}   starts generation
//! C->S  input_audio_buffer.append {audio: b64}     paced PCM16
//! C->S  input_audio_buffer.commit {final: true}    closes audio
//! S->C  transcription.delta, transcription.done, error
//! ```
//!
//! Pacing follows `REALTIME_PACING_SCHEDULE_DEFINITION` in
//! `asrbench.definitions`, which both realtime-ws clients share.
//!
//! Known divergences from the aiohttp client, none reachable from a
//! conforming server: a text frame that is not JSON is skipped here where
//! the aiohttp reader stops, and a non-string `text` is stored as its JSON
//! rendering where the aiohttp client stores the object.

use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use futures_util::stream::SplitSink;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Map, Value, json};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::audio;
use crate::clock::{now_s, sleep_until_s, utc_timestamp};
use crate::protocol::{
    END_SIGNAL_CLOCK, FINALIZATION_CLOCK, NATIVE_LATENCY_CLOCK, PACING_SCHEDULE,
    RESPONSE_LATENCY_CLOCK, SessionOutcome, SessionRequest, admitted,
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
    final_commit_at: Option<f64>,
    /// The concatenated deltas so far.
    text: String,
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Flags {
    updated: bool,
    handshake_complete: bool,
    done: bool,
}

type Sink = SplitSink<WebSocketStream<MaybeTlsStream<TcpStream>>, Message>;

/// The socket's two halves. `run` tears them down on every path, so a
/// session's socket is closed before its outcome is published.
#[derive(Default)]
struct Socket {
    sink: Option<Sink>,
    reader: Option<ReaderTask>,
    /// The TCP socket's descriptor, valid while either half is alive.
    fd: Option<RawFd>,
}

/// The socket's reader task, aborted when dropped, so that no path leaves it
/// holding the stream half of a socket this session no longer owns.
struct ReaderTask(JoinHandle<()>);

impl Drop for ReaderTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

type SharedSocket = Arc<tokio::sync::Mutex<Socket>>;

/// Bound on sending a Close frame while tearing a session down.
const CLOSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// Python truthiness of a JSON value, as `realtime_ws.py` tests `delta`.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// When a chunk `frame_ms` long, scheduled `scheduled_ms` after stream start,
/// may be sent.
pub fn pace_target(start_s: f64, scheduled_ms: f64, frame_ms: f64) -> f64 {
    start_s + (scheduled_ms + frame_ms) / 1000.0
}

/// The length a frame is paced at. On a scheduled start (the grid) every
/// chunk, a short last one included, takes one tick, so chunk `i` is due at
/// `start + (i + 1) * chunk_ms`; otherwise a frame takes its audio length.
pub fn frame_ms(request: &SessionRequest, frame: &[u8]) -> f64 {
    if request.stream_start_s.is_some() {
        request.chunk_ms as f64
    } else {
        audio::seconds(frame.len(), request.sample_rate_hertz) * 1000.0
    }
}

/// The scheduled stream start: `stream_start_s` when the request sets one,
/// after sleeping until it, else now.
pub async fn stream_start(request: &SessionRequest) -> f64 {
    match request.stream_start_s {
        Some(start) => {
            sleep_until_s(start).await;
            start
        }
        None => now_s(),
    }
}

/// When a request sets `end_signal_delay_ms`, sleep until the end signal is
/// due, that long after the last chunk was due, and return that moment.
pub async fn end_signal_wait(request: &SessionRequest, last_due_s: Option<f64>) -> Option<f64> {
    let (Some(delay), Some(last)) = (request.end_signal_delay_ms, last_due_s) else {
        return None;
    };
    let due = last + delay as f64 / 1000.0;
    sleep_until_s(due).await;
    Some(due)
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
            // Recorded from the start: an empty list is a session with no
            // text, which a missing list (an older client) is not.
            text_event_times_s: Some(Vec::new()),
            text_event_texts: Some(Vec::new()),
            ..Default::default()
        },
        ..Default::default()
    }));

    let refusal = if request.sample_rate_hertz != 16_000 {
        // The realtime dialect has no field that declares the rate.
        Some(format!(
            "realtime-ws sends only 16000 Hz, not {}",
            request.sample_rate_hertz
        ))
    } else if request.lifecycle != "full" {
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

    let socket = SharedSocket::default();
    let result = tokio::select! {
        biased;
        result = drive(&request, barrier, &shared, &lines, release, &socket) => Ok(result),
        Some(reason) = stop.recv() => Err(reason),
    };
    // `drive` is dropped by now. Send a Close frame, then join the reader,
    // before the outcome leaves this function.
    let (sink, reader, fd) = {
        let mut socket = socket.lock().await;
        (socket.sink.take(), socket.reader.take(), socket.fd.take())
    };
    if let Some(mut sink) = sink {
        // Code 1000 (normal closure), as aiohttp's client sends.
        let frame = CloseFrame {
            code: CloseCode::Normal,
            reason: "".into(),
        };
        let close = async {
            sink.send(Message::Close(Some(frame))).await?;
            sink.close().await
        };
        let failure = match tokio::time::timeout(CLOSE_TIMEOUT, close).await {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(format!("WebSocketError: {error}")),
            Err(_) => Some(format!("TimeoutError: after {CLOSE_TIMEOUT:?}")),
        };
        // A Close frame fails or times out when the send buffer is full. A
        // plain close would queue the FIN behind the buffered audio, so the
        // server could still be reading this stream after the lane's next
        // session opens. A zero linger makes the drop below send a reset,
        // which the server sees without first reading the buffered audio.
        if let Some(mut detail) = failure {
            match fd {
                Some(fd) => {
                    if let Err(error) = reset_on_close(fd) {
                        detail.push_str(&format!("; linger reset failed: {error}"));
                    }
                }
                None => detail.push_str("; no TCP descriptor for a linger reset"),
            }
            shared
                .lock()
                .unwrap()
                .outcome
                .protocol_extras
                .insert("close_frame_error".into(), Value::String(detail));
        }
    }
    if let Some(mut reader) = reader {
        reader.0.abort();
        let _ = (&mut reader.0).await;
    }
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
    socket: &SharedSocket,
) -> Result<(), String> {
    let pcm = audio::read_pcm16(Path::new(&request.clip_path), request.sample_rate_hertz)
        .map_err(|e| format!("SystemExit: {e}"))?;
    shared.lock().unwrap().outcome.audio_duration_s =
        audio::seconds(pcm.len(), request.sample_rate_hertz);
    let frames = audio::chunk_pcm16(&pcm, request.chunk_ms, request.sample_rate_hertz);

    let (ws, _) = tokio_tungstenite::connect_async(request.endpoint_url.as_str())
        .await
        .map_err(|e| format!("WebSocketError: {e}"))?;
    let fd = match ws.get_ref() {
        MaybeTlsStream::Plain(tcp) => Some(tcp.as_raw_fd()),
        // A TLS stream (wss://, not yet enabled) must expose its inner
        // TcpStream's descriptor here, or the linger reset is skipped.
        _ => None,
    };
    let (sink, mut stream) = ws.split();
    let (flags_tx, mut flags) = watch::channel(Flags::default());

    let reader_shared = shared.clone();
    let reader = tokio::spawn(async move {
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
                    if let Some(Value::String(delta)) = event.get("delta") {
                        if !delta.is_empty() {
                            state.text.push_str(delta);
                            let text = state.text.clone();
                            state
                                .outcome
                                .text_event_times_s
                                .get_or_insert_with(Vec::new)
                                .push(arrival);
                            state
                                .outcome
                                .text_event_texts
                                .get_or_insert_with(Vec::new)
                                .push(text);
                        }
                    }
                    if truthy(event.get("delta")) {
                        // The sender can stamp a later chunk between this
                        // arrival and the lock: read only sends at or before
                        // the arrival, so no latency is negative.
                        let sends = state.outcome.chunk_send_times_s.as_deref().unwrap_or(&[]);
                        let first = sends.first().copied().filter(|t| *t <= arrival);
                        let latest = sends.iter().rev().copied().find(|t| *t <= arrival);
                        if state.outcome.ttfs_s.is_none() {
                            if let Some(first) = first {
                                state.outcome.ttfs_s = Some(arrival - first);
                            }
                        }
                        if let Some(latest) = latest {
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
                    // The last event is a text event when it changes the
                    // text that the deltas built.
                    if let Some(done) = state.outcome.transcript.clone() {
                        if done != state.text {
                            state.text = done.clone();
                            state
                                .outcome
                                .text_event_times_s
                                .get_or_insert_with(Vec::new)
                                .push(arrival);
                            state
                                .outcome
                                .text_event_texts
                                .get_or_insert_with(Vec::new)
                                .push(done);
                        }
                    }
                    if let Some(origin) = state.outcome.end_signal_scheduled_s {
                        state.outcome.final_latency_s = Some(arrival - origin);
                        state.outcome.final_latency_clock = END_SIGNAL_CLOCK.into();
                    } else if let Some(origin) =
                        state.outcome.last_audio_sent_s.or(state.final_commit_at)
                    {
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
                    if state.outcome.has_marker("session_update_assumed_at")
                        && state.outcome.interim_count == 0
                    {
                        // An error after an assumed update and before any
                        // delta withdraws it. The first rejection keeps its
                        // time.
                        state.outcome.configured = false;
                        if !state
                            .outcome
                            .has_marker("session_update_rejected_after_grace_at")
                        {
                            state.outcome.marker(
                                "session_update_rejected_after_grace_at",
                                Value::String(utc_timestamp()),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        let mut state = reader_shared.lock().unwrap();
        // `configured` is set by `session.updated`, or when `session_ack`
        // `none` assumed the update after its grace.
        let configured = state.outcome.configured;
        if !configured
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
    });
    // One guard stores both halves: a stop that wins at this await drops
    // them together, and dropping `ReaderTask` aborts the reader.
    let reader = ReaderTask(reader);
    {
        let mut socket = socket.lock().await;
        socket.sink = Some(sink);
        socket.reader = Some(reader);
        socket.fd = fd;
    }

    send(socket, &session_update(request)).await?;

    let ack_none = request.session_ack == "none";
    let mut assumed = false;
    let timeout = std::time::Duration::from_secs_f64(request.timeout_s);
    // Under `none` the handshake waits only the grace; the final still
    // waits `timeout_s`.
    let handshake_timeout = if ack_none {
        std::time::Duration::from_secs_f64(request.session_ack_grace_s)
    } else {
        timeout
    };
    if tokio::time::timeout(handshake_timeout, flags.wait_for(|f| f.handshake_complete))
        .await
        .is_err()
    {
        let mut state = shared.lock().unwrap();
        // Recheck under the lock: an error or a close that the reader
        // recorded after the timeout fired is a rejection, not silence.
        let silent = !flags.borrow().handshake_complete
            && state.outcome.protocol_errors.is_empty()
            && !state.outcome.protocol_extras.contains_key("exception");
        if ack_none && !silent {
            // The failure path below returns without streaming.
        } else if ack_none {
            // No rejection within the grace: the server took the update.
            // Admission is inferred, not reported.
            state.outcome.configured = true;
            state
                .outcome
                .marker("session_update_assumed_at", Value::String(utc_timestamp()));
            assumed = true;
        } else if !flags.borrow().updated {
            // A `session.updated` that lands after the timeout fired is an
            // acceptance, not a timeout.
            state
                .outcome
                .protocol_extras
                .insert("timed_out".into(), Value::Bool(true));
            state.outcome.protocol_extras.insert(
                "exception".into(),
                Value::String("TimeoutError: session.updated was not received".into()),
            );
            // Return under the lock: a `session.updated` the reader sets
            // after this must not start a timed-out session.
            return Ok(());
        }
    }
    if !(flags.borrow().updated || assumed) {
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
    if !shared.lock().unwrap().outcome.configured {
        // A late rejection withdrew the assumed update while the session
        // waited: do not start streaming.
        return Ok(());
    }

    // A lane with a phase waits for its next tick before the start commit,
    // so the commit and the first chunk stay together.
    let phased_start = match request.stream_start_s {
        Some(_) => Some(stream_start(request).await),
        None => None,
    };
    // The non-final commit is what starts generation.
    send(
        socket,
        &json!({"type": "input_audio_buffer.commit", "final": false}),
    )
    .await?;

    let start = phased_start.unwrap_or_else(now_s);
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
    // A writer task sends what the timer loop queues, in order, so a slow
    // socket delays the bytes but never the next chunk's timer, as the gRPC
    // request stream does.
    let (queue, mut queued) = mpsc::unbounded_channel::<Value>();
    let writer_socket = socket.clone();
    let writer = tokio::spawn(async move {
        while let Some(payload) = queued.recv().await {
            send(&writer_socket, &payload).await?;
        }
        Ok::<(), String>(())
    });
    // Aborts the writer if this future is dropped (a stop) before it is
    // joined below.
    struct Writer(Option<JoinHandle<Result<(), String>>>);
    impl Drop for Writer {
        fn drop(&mut self) {
            if let Some(handle) = self.0.take() {
                handle.abort();
            }
        }
    }
    let mut writer = Writer(Some(writer));
    let mut scheduled_ms = 0.0_f64;
    let mut streamed = true;
    for frame in &frames {
        let due = if request.pace {
            let due = pace_target(start, scheduled_ms, frame_ms(request, frame));
            sleep_until_s(due).await;
            scheduled_ms += request.chunk_ms as f64;
            Some(due)
        } else {
            None
        };
        if flags.borrow().done {
            streamed = false;
            break;
        }
        let sent = now_s();
        {
            let mut state = shared.lock().unwrap();
            if state.outcome.first_audio_sent_s.is_none() {
                state.outcome.first_audio_sent_s = Some(sent);
                state
                    .outcome
                    .marker("first_audio_at", Value::String(utc_timestamp()));
            }
            state.outcome.last_audio_sent_s = Some(sent);
            if let Some(times) = state.outcome.chunk_send_times_s.as_mut() {
                times.push(sent);
            }
            state
                .outcome
                .chunk_scheduled_times_s
                .get_or_insert_with(Vec::new)
                .push(due.unwrap_or(sent));
        }
        let payload = json!({
            "type": "input_audio_buffer.append",
            "audio": base64::engine::general_purpose::STANDARD.encode(frame),
        });
        if queue.send(payload).is_err() {
            // The writer failed; its error is returned below.
            streamed = false;
            break;
        }
    }

    if streamed {
        if request.end_signal_delay_ms.is_some() {
            let last = shared
                .lock()
                .unwrap()
                .outcome
                .chunk_scheduled_times_s
                .as_ref()
                .and_then(|t| t.last().copied());
            let due = end_signal_wait(request, last).await;
            // Stamped before the send can yield, as the first chunk is.
            let mut state = shared.lock().unwrap();
            state.outcome.end_signal_sent_s = Some(now_s());
            state.outcome.end_signal_scheduled_s = due.or(state.outcome.end_signal_sent_s);
        }
        shared.lock().unwrap().final_commit_at = Some(now_s());
        let _ = queue.send(json!({"type": "input_audio_buffer.commit", "final": true}));
    }
    drop(queue);
    // Await through the guard, so a stop during the wait still aborts the
    // writer and releases the socket.
    let joined = writer.0.as_mut().expect("the writer is joined once").await;
    writer.0 = None;
    match joined {
        Ok(result) => result?,
        Err(error) => return Err(format!("RuntimeError: writer task: {error}")),
    }
    if streamed
        && tokio::time::timeout(timeout, flags.wait_for(|f| f.done))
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
    Ok(())
}

/// The `session.update` message: the model, the workload's language when
/// it has one (the server otherwise detects it), and the cadence.
fn session_update(request: &SessionRequest) -> Value {
    let mut update = json!({"type": "session.update", "model": request.model});
    if let Some(language) = request.language.as_deref().filter(|l| !l.is_empty()) {
        update["language"] = Value::String(language.to_owned());
    }
    if let Some(cadence) = request.cadence_ms {
        update["cadence"] = Value::String(format!("{cadence}ms"));
    }
    update
}

async fn send(socket: &SharedSocket, payload: &Value) -> Result<(), String> {
    let mut socket = socket.lock().await;
    let sink = socket
        .sink
        .as_mut()
        .ok_or_else(|| "WebSocketError: socket closed".to_string())?;
    sink.send(Message::Text(payload.to_string().into()))
        .await
        .map_err(|e| format!("WebSocketError: {e}"))
}

/// Set a zero linger on `fd`, so that closing it sends a reset instead of
/// queueing a FIN behind unsent data. The caller still owns `fd`.
fn reset_on_close(fd: RawFd) -> std::io::Result<()> {
    let linger = libc::linger {
        l_onoff: 1,
        l_linger: 0,
    };
    // SAFETY: `fd` is an open socket owned by a live half of this session's
    // stream, and `linger` outlives the call.
    let status = unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_LINGER,
            (&linger as *const libc::linger).cast(),
            std::mem::size_of::<libc::linger>() as libc::socklen_t,
        )
    };
    if status == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pace_target_follows_the_absolute_schedule() {
        // 80 ms chunks; the last chunk is 50 ms long.
        let mut scheduled = 0.0;
        let mut targets = Vec::new();
        for frame_ms in [80.0, 80.0, 50.0] {
            targets.push(pace_target(10.0, scheduled, frame_ms));
            scheduled += 80.0;
        }
        for (got, want) in targets.iter().zip([10.08, 10.16, 10.21]) {
            assert!((got - want).abs() < 1e-9, "{got} != {want}");
        }
    }

    #[test]
    fn session_update_carries_the_language_when_there_is_one() {
        let line = r#"{"endpoint_url":"ws://h/v1/realtime","model":"m","clip_path":"/c.wav","label":"t0-lane0-i0","chunk_ms":160,"cadence_ms":null,"timeout_s":30,"lifecycle":"full","pace":true,"language":"en"}"#;
        let mut request: SessionRequest = serde_json::from_str(line).unwrap();
        assert_eq!(
            session_update(&request),
            json!({"type": "session.update", "model": "m", "language": "en"})
        );
        request.language = None;
        assert_eq!(
            session_update(&request),
            json!({"type": "session.update", "model": "m"})
        );
        request.language = Some(String::new());
        assert_eq!(
            session_update(&request),
            json!({"type": "session.update", "model": "m"})
        );
    }

    #[test]
    fn truthiness_matches_python() {
        assert!(!truthy(None));
        assert!(!truthy(Some(&json!(""))));
        assert!(truthy(Some(&json!("a"))));
        assert!(!truthy(Some(&json!(0))));
        assert!(truthy(Some(&json!([1]))));
    }
}

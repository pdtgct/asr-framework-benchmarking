//! One Riva `StreamingRecognize` session, as
//! `asrbench.adapters.riva_grpc.RivaGrpcAdapter` drives it, over the public
//! Riva definitions (`riva/proto`, from `nvidia-riva/common`):
//!
//! ```text
//! C->S  StreamingRecognizeRequest {streaming_config}
//!       (cohort barrier: `admitted` to Python, wait for `release`)
//! C->S  StreamingRecognizeRequest {audio_content}   paced PCM16
//! C->S  half-close                                  the end signal
//! S->C  StreamingRecognizeResponse ...              until the stream ends
//! ```
//!
//! Pacing, the phase tick and the end-signal wait are those of the
//! `realtime-ws` session ([`crate::session`]), so both routes run one
//! schedule. Endpointing is not requested: the request carries no
//! `endpointing_config`, and the outcome counts finals that arrive before
//! the end signal (`protocol_extras.finals_before_end_signal`).

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

use crate::audio;
use crate::clock::{now_s, sleep_until_s, utc_timestamp};
use crate::protocol::{
    END_SIGNAL_CLOCK, FINALIZATION_CLOCK, NATIVE_LATENCY_CLOCK, PACING_SCHEDULE,
    RESPONSE_LATENCY_CLOCK, SessionOutcome, SessionRequest, admitted,
};
use crate::session::{Release, Stop, end_signal_wait, frame_ms, pace_target, stream_start};

pub mod pb {
    tonic::include_proto!("nvidia.riva");
    pub mod asr {
        tonic::include_proto!("nvidia.riva.asr");
    }
}

use pb::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use pb::asr::streaming_recognize_request::StreamingRequest;
use pb::asr::{
    RecognitionConfig, StreamingRecognitionConfig, StreamingRecognizeRequest,
    StreamingRecognizeResponse,
};

/// gRPC status codes that mean the lane never opened, as `riva_grpc.py`
/// classifies them before any audio was sent.
const LANE_CODES: [tonic::Code; 3] = [
    tonic::Code::Unavailable,
    tonic::Code::Unauthenticated,
    tonic::Code::PermissionDenied,
];

#[derive(Default)]
struct State {
    outcome: SessionOutcome,
    /// Final transcripts so far, concatenated with no separator.
    finals: String,
    /// The cumulative text of the last text event.
    last_text: String,
    /// The latest response's arrival.
    last_response_s: Option<f64>,
    finals_before_end_signal: u64,
    /// The call's task while it runs, so that every exit, a runner
    /// cancellation included, can abort it and wait until it is gone.
    call: Option<tokio::task::JoinHandle<()>>,
}

/// Abort the call's task, if one is left, and wait until it has let go of
/// the response stream. If this wait is itself cancelled, the guard puts
/// the handle back, so the next exit still finds the call and joins it.
async fn join_call(state: &Arc<Mutex<State>>) {
    struct Joining<'a> {
        state: &'a Arc<Mutex<State>>,
        call: Option<tokio::task::JoinHandle<()>>,
    }
    impl Drop for Joining<'_> {
        fn drop(&mut self) {
            if let Some(call) = self.call.take() {
                self.state.lock().unwrap().call = Some(call);
            }
        }
    }
    let call = state.lock().unwrap().call.take();
    let mut joining = Joining { state, call };
    if let Some(call) = joining.call.as_mut() {
        call.abort();
        let _ = call.await;
    }
    joining.call = None;
}

/// The next representable time after `last`, so that a response read at
/// the same clock reading as the one before it still gets a later time.
fn next_time(last: f64) -> f64 {
    if last.is_finite() && last >= 0.0 {
        f64::from_bits(last.to_bits() + 1)
    } else {
        last + 1e-9
    }
}

/// The gRPC target: `host:port` gets `http://`, as `grpc.aio.insecure_channel`
/// takes a bare target.
pub fn target_uri(endpoint: &str) -> String {
    if endpoint.contains("://") {
        endpoint.to_string()
    } else {
        format!("http://{endpoint}")
    }
}

/// The status name `grpc` uses, such as `DEADLINE_EXCEEDED`.
fn code_name(code: tonic::Code) -> String {
    let words = format!("{code:?}");
    let mut name = String::new();
    for (i, ch) in words.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            name.push('_');
        }
        name.push(ch.to_ascii_uppercase());
    }
    name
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
    let state = Arc::new(Mutex::new(State {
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
            final_latency_clock: FINALIZATION_CLOCK.into(),
            interim_texts: Some(Vec::new()),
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
            "lane engine riva-grpc supports workload_mode streaming only, not {:?}",
            request.workload_mode
        ))
    } else {
        None
    };
    if let Some(detail) = refusal {
        let mut state = state.lock().unwrap();
        state.outcome.terminal_status = "errored".into();
        state.outcome.protocol_extras.insert(
            "exception".into(),
            Value::String(format!("ConfigError: {detail}")),
        );
        state.outcome.mirror_failure();
        return state.outcome.clone();
    }

    let result = tokio::select! {
        biased;
        result = drive(&request, barrier, &state, &lines, release) => Ok(result),
        Some(reason) = stop.recv() => Err(reason),
    };
    // `drive` is dropped with its request stream; abort the response task
    // and wait for it, which cancels the call (an RST_STREAM on the HTTP/2
    // connection) before the outcome is published.
    join_call(&state).await;
    let mut guard = state.lock().unwrap();
    let finals_before = guard.finals_before_end_signal;
    let outcome = &mut guard.outcome;
    if outcome.end_signal_sent_s.is_some() || finals_before > 0 {
        outcome
            .protocol_extras
            .insert("finals_before_end_signal".into(), json!(finals_before));
    }
    match result {
        Ok(Ok(())) => {}
        Ok(Err(detail)) => {
            outcome
                .protocol_extras
                .insert("exception".into(), Value::String(detail));
            if outcome.terminal_status.is_empty() {
                outcome.terminal_status = "errored".into();
            }
        }
        Err(Stop::BarrierTimeout) => {
            outcome.timed_out = true;
            outcome.terminal_status = "timed_out".into();
            outcome.error_code = Some("DEADLINE_EXCEEDED".into());
            outcome.error_detail = Some("TimeoutError: cohort barrier".into());
        }
        Err(Stop::Cancel(reason)) => {
            outcome
                .protocol_extras
                .insert("cancelled".into(), Value::String(reason.clone()));
            outcome.protocol_extras.insert(
                "exception".into(),
                Value::String(format!("CancelledError: {reason}")),
            );
            if outcome.terminal_status.is_empty() {
                outcome.terminal_status = "errored".into();
            }
        }
    }
    outcome.mirror_failure();
    outcome.clone()
}

fn recognition_config(request: &SessionRequest) -> StreamingRecognitionConfig {
    StreamingRecognitionConfig {
        config: Some(RecognitionConfig {
            encoding: pb::AudioEncoding::LinearPcm as i32,
            sample_rate_hertz: request.sample_rate_hertz as i32,
            language_code: request.language.clone().unwrap_or_default(),
            max_alternatives: 1,
            audio_channel_count: 1,
            enable_automatic_punctuation: request.punctuation,
            model: request.model.clone(),
            ..Default::default()
        }),
        interim_results: request.interim_results,
    }
}

async fn drive(
    request: &SessionRequest,
    barrier: bool,
    state: &Arc<Mutex<State>>,
    lines: &mpsc::UnboundedSender<Value>,
    release: oneshot::Receiver<Release>,
) -> Result<(), String> {
    let pcm = audio::read_pcm16(Path::new(&request.clip_path), request.sample_rate_hertz)
        .map_err(|e| format!("SystemExit: {e}"))?;
    let frames = audio::chunk_pcm16(&pcm, request.chunk_ms, request.sample_rate_hertz);
    let audio_s = audio::seconds(pcm.len(), request.sample_rate_hertz);
    {
        let mut state = state.lock().unwrap();
        state.outcome.audio_duration_s = audio_s;
        state.outcome.chunk_send_times_s = Some(Vec::with_capacity(frames.len()));
        state.outcome.response_receive_times_s = Some(Vec::new());
        state.outcome.response_final_flags = Some(Vec::new());
        state.outcome.protocol_extras.insert(
            "recognition_request".into(),
            json!({
                "rpc": "StreamingRecognize",
                "language_code": request.language,
                "model": request.model,
                "sample_rate_hertz": request.sample_rate_hertz,
                "encoding": "LINEAR_PCM",
                "audio_channel_count": 1,
                "max_alternatives": 1,
                "enable_automatic_punctuation": request.punctuation,
                "interim_results": request.interim_results,
                "endpointing_config": null,
            }),
        );
        if request.pace {
            state.outcome.protocol_extras.insert(
                "pacing_schedule".into(),
                Value::String(PACING_SCHEDULE.into()),
            );
        }
    }

    let endpoint = tonic::transport::Endpoint::from_shared(target_uri(&request.endpoint_url))
        .map_err(|e| format!("ConfigError: {e}"))?
        .tcp_nodelay(true);
    let channel = match endpoint.connect().await {
        Ok(channel) => channel,
        Err(error) => {
            lane_unavailable(state, "UNAVAILABLE", &error.to_string());
            return Ok(());
        }
    };
    let mut client = RivaSpeechRecognitionClient::new(channel);

    // On the grid the call opens and its config goes one tick before the
    // first chunk, as the WebSocket route sends its start commit; the
    // connection itself may be ready earlier.
    let early_start = match request.stream_start_s {
        Some(_) => Some(stream_start(request).await),
        None => None,
    };

    // The request stream: the config, then each chunk; dropping the sender
    // half-closes it.
    let (tx, rx) = mpsc::channel::<StreamingRecognizeRequest>(frames.len() + 1);
    tx.send(StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(recognition_config(
            request,
        ))),
        ..Default::default()
    })
    .await
    .map_err(|_| "RuntimeError: request stream closed".to_string())?;

    // The call runs in its own task, so the sender never waits on response
    // headers and the receiver stamps every response as it arrives.
    let reader_state = state.clone();
    let (ended_tx, mut ended) = tokio::sync::watch::channel(false);
    let call = tokio::spawn(async move {
        let mut stream = match client.streaming_recognize(ReceiverStream::new(rx)).await {
            Ok(response) => response.into_inner(),
            Err(status) => {
                fail_stream(&reader_state, &status);
                let _ = ended_tx.send(true);
                return;
            }
        };
        loop {
            match stream.message().await {
                Ok(Some(response)) => consume(&reader_state, &response, now_s()),
                Ok(None) => break,
                Err(status) => {
                    fail_stream(&reader_state, &status);
                    break;
                }
            }
        }
        let _ = ended_tx.send(true);
    });
    state.lock().unwrap().call = Some(call);

    if barrier {
        let _ = lines.send(admitted(&request.label));
        let markers = release
            .await
            .map_err(|_| "RuntimeError: release channel closed".to_string())?;
        let mut state = state.lock().unwrap();
        for (key, value) in markers {
            state.outcome.marker(&key, value);
        }
    }

    let start = match early_start {
        Some(start) => start,
        None => stream_start(request).await,
    };
    state.lock().unwrap().outcome.audio_clock_origin_s = Some(start);
    let mut scheduled_ms = 0.0_f64;
    for frame in &frames {
        let due = if request.pace {
            let due = pace_target(start, scheduled_ms, frame_ms(request, frame));
            sleep_until_s(due).await;
            scheduled_ms += request.chunk_ms as f64;
            Some(due)
        } else {
            None
        };
        if *ended.borrow() {
            break;
        }
        let sent = now_s();
        {
            let mut state = state.lock().unwrap();
            let outcome = &mut state.outcome;
            if outcome.first_audio_sent_s.is_none() {
                outcome.first_audio_sent_s = Some(sent);
                outcome.marker("first_audio_at", Value::String(utc_timestamp()));
            }
            outcome.last_audio_sent_s = Some(sent);
            if let Some(times) = outcome.chunk_send_times_s.as_mut() {
                times.push(sent);
            }
            outcome
                .chunk_scheduled_times_s
                .get_or_insert_with(Vec::new)
                .push(due.unwrap_or(sent));
        }
        if tx
            .send(StreamingRecognizeRequest {
                streaming_request: Some(StreamingRequest::AudioContent(frame.to_vec())),
                ..Default::default()
            })
            .await
            .is_err()
        {
            break;
        }
    }

    if !*ended.borrow() {
        let last = state
            .lock()
            .unwrap()
            .outcome
            .chunk_scheduled_times_s
            .as_ref()
            .and_then(|t| t.last().copied());
        if let Some(due) = end_signal_wait(request, last).await {
            let mut state = state.lock().unwrap();
            state.outcome.end_signal_sent_s = Some(now_s());
            state.outcome.end_signal_scheduled_s = Some(due);
        }
    }
    // The half-close.
    drop(tx);

    let timeout = std::time::Duration::from_secs_f64(request.timeout_s);
    if tokio::time::timeout(timeout, ended.wait_for(|e| *e))
        .await
        .is_err()
    {
        {
            let mut state = state.lock().unwrap();
            state.outcome.timed_out = true;
            state.outcome.terminal_status = "timed_out".into();
            state.outcome.error_code = Some("DEADLINE_EXCEEDED".into());
            state.outcome.error_detail = Some("TimeoutError: final result".into());
            if request.end_signal_delay_ms.is_some() {
                // An early final's time is on another clock.
                state.outcome.final_latency_s = None;
                state.outcome.final_latency_clock = END_SIGNAL_CLOCK.into();
            }
        }
        // Cancel the call and wait until its reader has let go of the
        // stream before the outcome is published.
        join_call(state).await;
        return Ok(());
    }
    // The reader has ended; this only reaps its task.
    join_call(state).await;

    let mut state = state.lock().unwrap();
    if let (Some(end), Some(last)) = (state.outcome.end_signal_scheduled_s, state.last_response_s) {
        if last >= end {
            state.outcome.final_latency_s = Some(last - end);
            state.outcome.final_latency_clock = END_SIGNAL_CLOCK.into();
        } else {
            // No response after the end signal: nothing to time.
            state.outcome.final_latency_s = None;
            state.outcome.final_latency_clock = END_SIGNAL_CLOCK.into();
            state
                .outcome
                .protocol_extras
                .insert("no_response_after_end_signal".into(), Value::Bool(true));
        }
    }
    let outcome = &mut state.outcome;
    outcome.connected = true;
    outcome.configured = true;
    if outcome.terminal_status.is_empty() {
        outcome.terminal_status = if outcome.transcript.is_some() {
            "completed".into()
        } else {
            "errored".into()
        };
        if outcome.transcript.is_none() {
            outcome.error_detail = Some("stream ended without a final".into());
        }
    }
    Ok(())
}

/// Map one response onto the outcome, as `riva_grpc._consume` does, and
/// record a text event when the cumulative text (finals so far, then this
/// response's interims) changed.
fn consume(state: &Arc<Mutex<State>>, response: &StreamingRecognizeResponse, now: f64) {
    let mut state = state.lock().unwrap();
    // Response times stay strictly increasing, so a text event names its
    // response by time alone.
    let now = match state.last_response_s {
        Some(last) if now <= last => next_time(last),
        _ => now,
    };
    state.last_response_s = Some(now);
    let any_final = response.results.iter().any(|r| r.is_final);
    let end_signal = state.outcome.end_signal_sent_s;
    {
        let outcome = &mut state.outcome;
        outcome.connected = true;
        outcome.configured = true;
        if let Some(times) = outcome.response_receive_times_s.as_mut() {
            times.push(now);
        }
        if let Some(flags) = outcome.response_final_flags.as_mut() {
            flags.push(any_final);
        }
    }
    let mut interim = String::new();
    let mut saw_interim = false;
    for result in &response.results {
        let text = result
            .alternatives
            .first()
            .map(|a| a.transcript.as_str())
            .unwrap_or("");
        if result.is_final {
            state.finals.push_str(text);
            let finals = state.finals.clone();
            if end_signal.is_none() {
                state.finals_before_end_signal += 1;
            }
            let outcome = &mut state.outcome;
            outcome.transcript = Some(finals);
            outcome.final_received_s = Some(now);
            if end_signal.is_none() {
                if let Some(latest) = outcome.last_audio_sent_s {
                    if now >= latest {
                        outcome
                            .protocol_extras
                            .entry("first_final_s")
                            .or_insert(json!(now - latest));
                        outcome.final_latency_s = Some(now - latest);
                        outcome.final_latency_clock = FINALIZATION_CLOCK.into();
                    }
                }
            }
            continue;
        }
        saw_interim = true;
        interim.push_str(text);
    }
    let cumulative = format!("{}{}", state.finals, interim);
    if cumulative != state.last_text {
        state.last_text = cumulative.clone();
        let outcome = &mut state.outcome;
        outcome
            .text_event_times_s
            .get_or_insert_with(Vec::new)
            .push(now);
        outcome
            .text_event_texts
            .get_or_insert_with(Vec::new)
            .push(cumulative);
    }
    if !saw_interim {
        return;
    }
    let outcome = &mut state.outcome;
    if let Some(texts) = outcome.interim_texts.as_mut() {
        texts.push(interim.clone());
    }
    outcome.interim_count += 1;
    if interim.is_empty() {
        return;
    }
    if outcome.ttfs_s.is_none() {
        if let Some(first) = outcome.first_audio_sent_s {
            outcome.ttfs_s = Some(now - first);
        }
    }
    if let Some(latest) = outcome.last_audio_sent_s {
        outcome.response_latencies_s.push(now - latest);
    }
}

fn fail_stream(state: &Arc<Mutex<State>>, status: &tonic::Status) {
    let name = code_name(status.code());
    let detail = if status.message().is_empty() {
        name.clone()
    } else {
        status.message().to_string()
    };
    let audio_started = state.lock().unwrap().outcome.first_audio_sent_s.is_some();
    if status.code() == tonic::Code::DeadlineExceeded && audio_started {
        let mut state = state.lock().unwrap();
        state.outcome.timed_out = true;
        state.outcome.terminal_status = "timed_out".into();
        state.outcome.error_code = Some(name);
        state.outcome.error_detail = Some(detail);
        return;
    }
    if !audio_started && LANE_CODES.contains(&status.code()) {
        lane_unavailable(state, &name, &detail);
        return;
    }
    let mut state = state.lock().unwrap();
    let outcome = &mut state.outcome;
    outcome.terminal_status = "errored".into();
    outcome.error_code = Some(name.clone());
    outcome.error_detail = Some(detail.clone());
    outcome
        .protocol_errors
        .push(json!({"code": name, "detail": detail}));
}

/// An unopened lane, as `riva_grpc._mark_lane_unavailable` records it.
fn lane_unavailable(state: &Arc<Mutex<State>>, code: &str, detail: &str) {
    let mut state = state.lock().unwrap();
    let outcome = &mut state.outcome;
    outcome.terminal_status = "lane_unavailable".into();
    outcome.configured = false;
    outcome.ttfs_s = None;
    outcome.final_latency_s = None;
    outcome.response_latencies_s = Vec::new();
    outcome.first_audio_sent_s = None;
    outcome.last_audio_sent_s = None;
    outcome.final_received_s = None;
    outcome.chunk_send_times_s = None;
    outcome.response_receive_times_s = None;
    outcome.response_final_flags = None;
    outcome.audio_clock_origin_s = None;
    outcome.timed_out = false;
    outcome.error_code = Some(code.into());
    outcome.error_detail = Some(detail.into());
    outcome
        .protocol_errors
        .push(json!({"code": code, "detail": detail}));
}

#[cfg(test)]
mod tests {
    use super::*;
    use pb::asr::{SpeechRecognitionAlternative, StreamingRecognitionResult};

    #[test]
    fn next_time_is_later_at_long_uptime() {
        for last in [0.0, 1.5, 2f64.powi(24), 2f64.powi(30)] {
            assert!(next_time(last) > last);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_cancelled_join_leaves_the_call_for_the_next_exit() {
        let state = Arc::new(Mutex::new(State::default()));
        // A blocking task ignores abort, so the join has to wait for it.
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let call = tokio::task::spawn_blocking(move || {
            started_tx.send(()).unwrap();
            let _ = rx.recv();
        });
        // Abort cancels a blocking task that has not started; wait until it has.
        started_rx.recv().unwrap();
        state.lock().unwrap().call = Some(call);
        let cancelled =
            tokio::time::timeout(std::time::Duration::from_millis(20), join_call(&state)).await;
        assert!(cancelled.is_err());
        assert!(state.lock().unwrap().call.is_some());
        tx.send(()).unwrap();
        join_call(&state).await;
        assert!(state.lock().unwrap().call.is_none());
    }

    fn response(results: &[(&str, bool)]) -> StreamingRecognizeResponse {
        StreamingRecognizeResponse {
            results: results
                .iter()
                .map(|(text, is_final)| StreamingRecognitionResult {
                    alternatives: vec![SpeechRecognitionAlternative {
                        transcript: text.to_string(),
                        ..Default::default()
                    }],
                    is_final: *is_final,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn text_events_count_changes_only() {
        let state = Arc::new(Mutex::new(State::default()));
        consume(&state, &response(&[]), 1.0);
        consume(&state, &response(&[("the", false)]), 2.0);
        consume(&state, &response(&[("the", false)]), 3.0);
        consume(&state, &response(&[("the bat", false)]), 4.0);
        // A correction of the same length is an event.
        consume(&state, &response(&[("the cat", false)]), 5.0);
        consume(&state, &response(&[("the cat ", true)]), 6.0);
        consume(&state, &response(&[("sat", false)]), 7.0);
        let state = state.lock().unwrap();
        assert_eq!(
            state.outcome.text_event_times_s.as_deref(),
            Some(&[2.0, 4.0, 5.0, 6.0, 7.0][..])
        );
        assert_eq!(
            state
                .outcome
                .text_event_texts
                .as_ref()
                .unwrap()
                .last()
                .unwrap(),
            "the cat sat"
        );
        assert_eq!(state.outcome.transcript.as_deref(), Some("the cat "));
        assert_eq!(state.finals_before_end_signal, 1);
        assert_eq!(state.outcome.response_receive_times_s, None);
    }

    #[test]
    fn code_names_match_grpc() {
        assert_eq!(
            code_name(tonic::Code::DeadlineExceeded),
            "DEADLINE_EXCEEDED"
        );
        assert_eq!(code_name(tonic::Code::Unavailable), "UNAVAILABLE");
    }

    #[test]
    fn bare_target_gets_a_scheme() {
        assert_eq!(target_uri("h:50051"), "http://h:50051");
        assert_eq!(target_uri("http://h:1"), "http://h:1");
    }
}

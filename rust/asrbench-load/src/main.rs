//! `asrbench-load`: runs asrbench streaming sessions for the Python runner.
//!
//! Reads one JSON object per line on standard input and writes one per line
//! on standard output; `docs/lane-engine.md` defines the protocol. Each
//! session is one tokio task. Diagnostics go to standard error.

mod audio;
mod clock;
mod protocol;
mod riva;
mod session;

use std::collections::HashMap;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinSet;

use protocol::{Inbound, PROTOCOL};

struct Controls {
    release: Option<oneshot::Sender<session::Release>>,
    stop: mpsc::UnboundedSender<session::Stop>,
}

#[tokio::main]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("asrbench-load {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let (lines_tx, mut lines_rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(line) = lines_rx.recv().await {
            let mut bytes = line.to_string().into_bytes();
            bytes.push(b'\n');
            if stdout.write_all(&bytes).await.is_err() || stdout.flush().await.is_err() {
                break;
            }
        }
    });

    let mut controls: HashMap<String, Controls> = HashMap::new();
    let mut sessions = JoinSet::new();
    // A session task that panics publishes nothing; this map names its label
    // so the loop can retire its controls and answer it with `error`.
    let mut task_labels: HashMap<tokio::task::Id, String> = HashMap::new();
    // A session publishes its outcome through this loop, which retires the
    // session's controls first: a later line for that label finds nothing.
    let (finished_tx, mut finished_rx) =
        mpsc::unbounded_channel::<(String, protocol::SessionOutcome)>();
    let mut input = BufReader::new(tokio::io::stdin()).lines();
    let mut greeted = false;

    loop {
        tokio::select! {
            Some((label, outcome)) = finished_rx.recv() => {
                controls.remove(&label);
                let _ = lines_tx.send(protocol::outcome_line(&outcome));
            }
            Some(joined) = sessions.join_next_with_id(), if !sessions.is_empty() => {
                reap(joined, &mut task_labels, &mut controls, &lines_tx);
            }
            line = input.next_line() => {
                let line = match line {
                    Ok(Some(line)) => line,
                    // End of input is a shutdown: finish open sessions.
                    Ok(None) | Err(_) => break,
                };
                if line.trim().is_empty() {
                    continue;
                }
                let message = match serde_json::from_str::<Inbound>(&line) {
                    Ok(message) => message,
                    Err(error) => {
                        // Name the session when the line names one, so the
                        // adapter fails that session instead of waiting.
                        let label = serde_json::from_str::<Value>(&line).ok().and_then(|v| {
                            v.pointer("/request/label").and_then(Value::as_str).map(str::to_string)
                        });
                        let _ = lines_tx.send(protocol::error_line(
                            label.as_deref(),
                            &format!("unreadable line: {error}"),
                        ));
                        continue;
                    }
                };
                match message {
                    Inbound::Hello { protocol } => {
                        if protocol != PROTOCOL {
                            let _ = lines_tx.send(protocol::error_line(None, &format!(
                                "protocol {protocol} requested; this engine speaks {PROTOCOL}"
                            )));
                            break;
                        }
                        greeted = true;
                        let _ = lines_tx.send(protocol::hello_reply(clock::CLOCK_NAME, clock::now_s()));
                    }
                    Inbound::Session { request, barrier } => {
                        if !greeted {
                            let _ = lines_tx.send(protocol::error_line(
                                Some(&request.label),
                                "session before hello",
                            ));
                            continue;
                        }
                        if controls.contains_key(&request.label) {
                            let _ = lines_tx.send(protocol::error_line(
                                Some(&request.label),
                                "duplicate open label",
                            ));
                            continue;
                        }
                        let (release_tx, release_rx) = oneshot::channel();
                        let (stop_tx, stop_rx) = mpsc::unbounded_channel();
                        let label = request.label.clone();
                        controls.insert(label.clone(), Controls { release: Some(release_tx), stop: stop_tx });
                        let lines = lines_tx.clone();
                        let finished = finished_tx.clone();
                        let task_label = label.clone();
                        let handle = sessions.spawn(async move {
                            let request = *request;
                            let outcome = if request.transport == "riva-grpc" {
                                riva::run(request, barrier, lines, release_rx, stop_rx).await
                            } else {
                                session::run(request, barrier, lines, release_rx, stop_rx).await
                            };
                            let _ = finished.send((label, outcome));
                        });
                        task_labels.insert(handle.id(), task_label);
                    }
                    Inbound::Release { label, markers } => {
                        if let Some(release) = controls.get_mut(&label).and_then(|c| c.release.take()) {
                            let _ = release.send(markers);
                        }
                    }
                    Inbound::BarrierTimeout { label } => {
                        if let Some(control) = controls.get(&label) {
                            let _ = control.stop.send(session::Stop::BarrierTimeout);
                        }
                    }
                    Inbound::Cancel { label, reason } => {
                        if let Some(control) = controls.get(&label) {
                            let _ = control.stop.send(session::Stop::Cancel(reason));
                        }
                    }
                    Inbound::Shutdown => break,
                }
            }
        }
    }

    // Shutdown, or the adapter went away: no load continues. Controls stay
    // alive until every session has published, so a session waiting on its
    // release sees the cancel, not a closed channel.
    for control in controls.values() {
        let _ = control.stop.send(session::Stop::Cancel("shutdown".into()));
    }
    drop(finished_tx);
    while !sessions.is_empty() || !finished_rx.is_empty() {
        tokio::select! {
            Some((label, outcome)) = finished_rx.recv() => {
                controls.remove(&label);
                let _ = lines_tx.send(protocol::outcome_line(&outcome));
            }
            joined = sessions.join_next_with_id(), if !sessions.is_empty() => {
                match joined {
                    Some(joined) => reap(joined, &mut task_labels, &mut controls, &lines_tx),
                    None => break,
                }
            }
        }
    }
    while let Ok((_, outcome)) = finished_rx.try_recv() {
        let _ = lines_tx.send(protocol::outcome_line(&outcome));
    }
    drop(controls);
    drop(lines_tx);
    let _ = writer.await;
}

/// Retire a finished session task. A task that panicked published no
/// outcome, so its label is answered with `error`, which fails that session.
fn reap(
    joined: Result<(tokio::task::Id, ()), tokio::task::JoinError>,
    task_labels: &mut HashMap<tokio::task::Id, String>,
    controls: &mut HashMap<String, Controls>,
    lines_tx: &mpsc::UnboundedSender<Value>,
) {
    match joined {
        Ok((id, ())) => {
            task_labels.remove(&id);
        }
        Err(error) => {
            if let Some(label) = task_labels.remove(&error.id()) {
                if controls.remove(&label).is_some() {
                    let detail = format!("session task failed: {error}");
                    let _ = lines_tx.send(protocol::error_line(Some(&label), &detail));
                }
            }
        }
    }
}

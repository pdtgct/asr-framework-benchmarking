//! `asrbench-load`: runs asrbench streaming sessions for the Python runner.
//!
//! Reads one JSON object per line on standard input and writes one per line
//! on standard output; `docs/lane-engine.md` defines the protocol. Each
//! session is one tokio task. Diagnostics go to standard error.

mod audio;
mod clock;
mod protocol;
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
    let (finished_tx, mut finished_rx) = mpsc::unbounded_channel::<String>();
    let mut input = BufReader::new(tokio::io::stdin()).lines();
    let mut greeted = false;

    loop {
        tokio::select! {
            Some(label) = finished_rx.recv() => {
                controls.remove(&label);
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
                        let _ = lines_tx.send(protocol::error_line(&format!("unreadable line: {error}")));
                        continue;
                    }
                };
                match message {
                    Inbound::Hello { protocol } => {
                        if protocol != PROTOCOL {
                            let _ = lines_tx.send(protocol::error_line(&format!(
                                "protocol {protocol} requested; this engine speaks {PROTOCOL}"
                            )));
                            break;
                        }
                        greeted = true;
                        let _ = lines_tx.send(protocol::hello_reply(clock::CLOCK_NAME, clock::now_s()));
                    }
                    Inbound::Session { request, barrier } => {
                        if !greeted {
                            let _ = lines_tx.send(protocol::error_line("session before hello"));
                            continue;
                        }
                        if controls.contains_key(&request.label) {
                            let _ = lines_tx.send(protocol::error_line(&format!(
                                "duplicate open label {}", request.label
                            )));
                            continue;
                        }
                        let (release_tx, release_rx) = oneshot::channel();
                        let (stop_tx, stop_rx) = mpsc::unbounded_channel();
                        let label = request.label.clone();
                        controls.insert(label.clone(), Controls { release: Some(release_tx), stop: stop_tx });
                        let lines = lines_tx.clone();
                        let finished = finished_tx.clone();
                        sessions.spawn(async move {
                            let outcome = session::run(request, barrier, lines.clone(), release_rx, stop_rx).await;
                            let _ = lines.send(protocol::outcome_line(&outcome));
                            let _ = finished.send(label);
                        });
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

    // Shutdown, or the adapter went away: no load continues.
    for (_, control) in controls.drain() {
        let _ = control.stop.send(session::Stop::Cancel("shutdown".into()));
    }
    while sessions.join_next().await.is_some() {}
    drop(lines_tx);
    let _ = writer.await;
}

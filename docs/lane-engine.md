# Lane engine

Status: implemented for `realtime-ws` (`rust/asrbench-load`,
`src/asrbench/adapters/lane_engine.py`, `tests/test_lane_engine.py`) and, with protocol 3,
for `riva-grpc` (`rust/asrbench-load/src/riva.rs`, `tests/test_grid_schedule.py`). Protocol
3 adds the grid schedule's request fields (`transport`, `stream_start_s`,
`end_signal_delay_ms`) and its trace; `docs/runbooks/two-route-measure.md` describes their
use. The design was
revised after its first review (two reviewers, both REQUEST CHANGES; every finding is
applied below). This page states what the lane engine is, the protocol
between it and the Python runner, the measurement changes that ship with it, and what must
hold before a receipt it produced is trusted.

## What it is

`asrbench-load` is a Rust program under `rust/` that runs streaming sessions for the
Python runner on the same host. It reads `SessionRequest` records on standard input and
writes `SessionOutcome` records on standard output, one JSON object per line. One
`asrbench-load` process serves a whole run. Each session is one tokio task; the Python
process exchanges two lines per session (four with a cohort barrier) and does no
per-chunk work.

The Python adapter `asrbench.adapters.lane_engine` starts the process, writes requests,
and returns outcomes to `runner.run_benchmark`. The receipt, the reducers, the comparison
and the reporters keep one implementation, in Python. The adapter imports only the
standard library (`asyncio` subprocesses), so `tests/test_core_boundary.py` needs no new
extra.

The first transport is `realtime-ws`, the dialect in `asrbench.adapters.realtime_ws`,
lifecycle `full`, workload mode `streaming`, 16 kHz audio only (the dialect has no field
that declares the sample rate). The engine refuses
any other lifecycle or mode in the session's outcome; the adapter declares
`supported_workload_options` and `supported_sample_rates` as the `aiohttp` adapter does,
so the runner refuses unsent options before any session starts.

## Rationale

Pete asked for the benchmark in Rust (2026-12-20). The session loop is where a client can
distort what it measures: a late wake-up delays a chunk, and a busy event loop delays a
response timestamp. Whether the Python client distorts at 128 sessions is not measured,
because the `aiohttp` adapter records no send trace. Both clients now record one (see
"Measurement changes"), so pacing fidelity measures the distortion instead of asserting
it, and the engine gives headroom beyond 128 sessions at 80 ms chunks. Metric
definitions, percentiles and WER stay in Python: a second implementation of a reducer
would give a metric two definitions (`AGENTS.md`, "Metric definitions live in code").

## Selection

`target.transport` is `realtime-ws`. `transport_options.client` picks the client:
`aiohttp` (the default) or `lane-engine`. `transport_options.lane_engine_bin` names the
binary; the default is `asrbench-load` on `PATH`. The binary path is a local choice and
is not replayed from a receipt. The receipt records the adapter as `realtime-ws` or
`realtime-ws/lane-engine`; both clients implement one protocol, one pacing schedule and
one set of clock definitions, so the adapter stays recorded, not hashed
(`fingerprint.py`), and `transport_options` stay warn-only.

`transport_options.session_ack` says how both clients learn that `session.update` was
accepted. `updated` (the default) waits up to `timeout_s` for `session.updated`, which
vLLM-Omni sends. vLLM core's `/v1/realtime` sends `session.created` on connect and answers
`session.update` only with an `error` on rejection, so against core use `none`: the client
streams once no `error` arrived within `session_ack_grace_s` (default 1 s), sets
`configured`, and records the `session_update_assumed_at` marker. Admission is then
inferred, not reported by the server. An `error` that arrives after the grace and before
the first `transcription.delta` withdraws it: the client clears `configured`, records
`session_update_rejected_after_grace_at` with the first such error's time, and does not
start streaming if it has not started. An `error` after the first delta leaves
`configured` set, as it does under `updated`.
Both options are checked when the adapter is built, at the start of a run.

`load_adapter` builds both clients, so `asrbench run` drives `realtime-ws` from the
command line. For `aiohttp` it opens and owns a `ClientSession` and closes it in `aclose`.

## Protocol

Every line is one JSON object with an `op` field. Times are seconds on the client
monotonic clock.

| Direction | `op` | Fields | Meaning |
|---|---|---|---|
| adapter to engine | `hello` | `protocol: 3` | First line |
| engine to adapter | `hello` | `protocol`, `clock`, `now_s`, `version` | Reply |
| adapter to engine | `session` | `request` (every `SessionRequest` field), `barrier` | Start one session |
| engine to adapter | `admitted` | `label` | `session.updated` arrived; only when `barrier` is true |
| adapter to engine | `release` | `label`, `markers` | `CohortBarrier.wait` returned |
| adapter to engine | `barrier_timeout` | `label` | `CohortBarrier.wait` raised `TimeoutError` |
| adapter to engine | `cancel` | `label`, `reason` | The runner cancelled the session |
| engine to adapter | `outcome` | `outcome` (every `SessionOutcome` field) | The session ended; exactly one per `session` |
| engine to adapter | `error` | `detail` | A line the engine could not act on |
| adapter to engine | `shutdown` | none | Cancel every open session, emit their outcomes, exit |

Dispatch rules:

- One adapter task reads standard output continuously and never awaits a barrier. On
  `admitted` it starts a separate task that awaits `admission_barrier.wait(label)` and
  writes `release` or `barrier_timeout`. One lock serializes writes to standard input.
- The engine refuses a `session` whose label is open and answers it with `error`.
- `cancel` and `barrier_timeout` end the session in any state: before admission, during
  the barrier wait, while streaming, or while waiting for the final. The engine closes
  the socket and emits the session's `outcome`.
- When the runner cancels `adapter.run` (the hang guard in `runner._session`), the
  adapter writes `cancel`, waits up to `CANCEL_ACK_TIMEOUT_S` (5 s) for that label's
  `outcome`, discards it, and re-raises the cancellation. One bound covers writing
  `cancel` and the wait. If the pipe stays full and `cancel` cannot be written within the
  bound, the adapter fails every waiting session and kills the engine, because the
  session would otherwise run on while the lane is reused. The next session on
  that lane therefore starts only after the engine sent a Close frame (code 1000) on the previous socket, or after
  `CANCEL_ACK_TIMEOUT_S`.
- An `outcome` for a label with no waiting `run` is counted in the adapter's
  `stray_outcomes` and never matched to another session.

## Failure modes

- **Start-up.** `run_benchmark` awaits the adapter's optional `start()` before the first
  trial. `start()` launches the engine with standard error inherited, takes
  `t0 = time.monotonic()`, writes `hello`, reads the reply within `HELLO_TIMEOUT_S` (10 s), takes `t1`, and
  raises `ConfigError` unless the protocol matches, `clock` is the clock named below, and
  `t0 <= now_s <= t1`. A refused start refuses the run; it does not produce failed
  sessions.
- **Engine exit.** When standard output reaches end of file, the adapter waits up to
  `EXIT_AFTER_EOF_S` (1 s) for the exit code. Every waiting `run` then returns an
  `errored` outcome whose `error_detail` carries the exit code, or says that the engine is
  still running, in which case the adapter kills it. Every later `run` does the same
  without writing.
- **Session task failure.** A session task that panics publishes no outcome; the engine
  answers its label with `error`, which fails that session. Closing that session's socket
  is best effort and may follow the `error` line.
- **Close frame.** The engine bounds the Close frame by 1 s. Sending it fails when the
  socket's send buffer is full; a plain close would then queue the FIN behind the buffered
  audio, and the server could read this stream after the lane's next session opened.
  The engine therefore sets a zero linger on the socket before dropping it, so the drop
  sends a reset instead of a FIN; the server sees it without first reading the buffered
  audio, though the engine cannot know when it arrives. The outcome's `protocol_extras`
  carries `close_frame_error`, which also records a failed linger reset. The outcome is
  not withheld.
- **Python exit.** End of file on the engine's standard input is `shutdown`: the engine
  cancels every open session, so no load continues against the server.
- **Close.** `aclose` writes `shutdown` within `SHUTDOWN_WRITE_TIMEOUT_S` (2 s), waits up
  to `CLOSE_TIMEOUT_S` (10 s) for the process to exit, then kills it and reaps it.

## Clock

The engine stamps every outcome time with `clock_gettime` on the clock CPython's
`time.monotonic()` reads: `CLOCK_MONOTONIC` on Linux and `CLOCK_UPTIME_RAW`
(`mach_absolute_time`) on macOS. Rust's `Instant` serves only for sleeps. The bracket
check at start-up proves the offset is smaller than one pipe round trip; that suffices
because both processes read the same clock. The adapter records
`time.get_clock_info("monotonic").implementation` and the engine's `clock` in the
outcome's `protocol_extras.lane_engine`.

## Measurement changes

These ship in the same change and apply to both clients.

1. **One pacing schedule.** The `aiohttp` adapter slept `chunk_ms` after every append,
   the last one included, before the final commit, so every `final_latency_s` it measured
   included one client sleep. Both clients now pace on the absolute schedule `riva-grpc`
   uses: stream start is taken after the start commit; chunk *i* is sent no earlier than
   stream start plus *i* times `chunk_ms` plus the duration of chunk *i*; the final
   commit is sent immediately after the last chunk. Both write
   `protocol_extras.pacing_schedule = "absolute_from_stream_start"` when paced. The
   schedule is emitted as `REALTIME_PACING_SCHEDULE_DEFINITION`.
2. **Send trace.** Both clients record `audio_clock_origin_s` (stream start) and
   `chunk_send_times_s`, including the partial trace of a session that ended early, so
   `pacing_fidelity` is measured for `realtime-ws`.
3. **Session interval.** The runner stamps `runner_started_s` before it calls
   `adapter.run` and `runner_ended_s` after it returns or fails, on every session,
   timeouts included.
4. **Achieved concurrency.** A new reducer reports, per trial, the number of open
   sessions over the measured trial window `[span_start, span_end)`. A session is open on
   the half-open interval `[runner_started_s, runner_ended_s)`; an end and a start at the
   same instant count the end first. It reports the time-weighted mean (summed open time
   divided by the window), the peak, the fraction of the window with all lanes open, and
   the count of sessions without an interval. Its clock and definition are emitted as
   `ACHIEVED_CONCURRENCY_CLOCK` and `ACHIEVED_CONCURRENCY_DEFINITION`.

Items 1 and 3 change what a receipt measures: `MEASUREMENT_SEMANTICS_VERSION` and
`SCHEMA_VERSION` advance, so `compare` refuses a pre-change `realtime-ws` receipt against
a post-change one instead of comparing them silently. A consumer of the old schema must
re-run its baseline.

## Acceptance

1. **Default tier, no binary needed.** The `aiohttp` adapter's new pacing and send trace,
   the runner's interval stamps and the achieved-concurrency reducer are tested against
   the existing in-process scripted server on the loopback interface.
2. **Engine tier (CI job that builds the binary; skipped, and says so, without it).** The
   scripted server serves the same sessions to both clients. Per session label: equal
   transcript, outcome accounting, protocol errors and outcome flags; times equal within a
   tolerance; equal wire order of client messages. Cases: a clip whose last chunk is
   short, 8 kHz input (refused by both clients), many concurrent admissions through the barrier, a barrier timeout,
   a `session.updated` timeout, a protocol error before `session.updated`, a socket closed
   by the server, a hang-guard cancel mid-stream (the server sees the socket close before
   the lane's next session opens), an engine killed mid-session (every lane gets an
   outcome promptly), and `shutdown` with open sessions. One case paces 256 lanes against
   the scripted server and requires `pacing_fidelity` to be `paced`.
3. **Rust tests.** `cargo test` covers WAV reading, chunking, the protocol parser and the
   pacing schedule without a network.
4. **Live agreement.** Against one real server, three trials per client, interleaved
   (aiohttp, engine, aiohttp, engine, aiohttp, engine), same workload: equal final
   transcripts per clip, equal outcome accounting, both clients' `pacing_fidelity`
   `paced`, and the difference of mean final-latency p50 smaller than the larger of the
   two clients' trial ranges.

## Future roadmap

| Item | Trigger | Shape |
|---|---|---|
| Offered load (roadmap step 4) | Closed-loop checkpoints are in use | Request rate and burstiness scheduled in the engine |
| Other `realtime-ws` lifecycles | A server cleanup question needs them at scale | Port `disconnect`, `abort`, `late-start`, `no-start-commit` |
| Engine binary digest in the receipt | A receipt field for client identity | Recorded beside the adapter name |
| `wss://` endpoints | A target behind TLS | rustls in the engine, `tls_verify` honoured as `riva-grpc` does |

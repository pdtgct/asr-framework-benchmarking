# Two-route measure: Riva gRPC against realtime WebSocket

This runbook measures one server on two routes, `/v1/realtime` (`realtime-ws`) and Riva
`StreamingRecognize` (`riva-grpc`), with one client, one schedule and one pair of latency
definitions. The lane engine (`rust/asrbench-load`) runs both routes. The Python runner
schedules the sessions, and `asrbench.grid` computes the measures.

## What it measures

| Measure | Starts | Stops | Constant |
|---|---|---|---|
| Final latency | when the end signal was due, 160 ms after the last chunk was due | `transcription.done` (WebSocket); the stream's last response (Riva) | `asrbench.grid.FINAL_LATENCY_DEFINITION` |
| Text delay | when chunk *i* was due | the first event whose cumulative text begins with the text map's entry for chunk *i* | `asrbench.grid.TEXT_DELAY_DEFINITION` |
| First-pass accuracy | each manifest row's first play | its final transcript, scored against the row's reference | `asrbench.grid.FIRST_PASS_DEFINITION` |

The end signal is `input_audio_buffer.commit` with `final: true` on WebSocket and the
client's half-close on Riva. On WebSocket the client sends `input_audio_buffer.commit` with
`final: false` before the first chunk, which starts transcription. Riva requests interim
results and carries no `endpointing_config`. Turn endpointing off on the server, and check
`protocol_extras.finals_before_end_signal`, which must be 0. Riva also requests automatic
punctuation: without it the frontend strips punctuation and case from streamed text, and
the WebSocket text no longer begins with the map's entries. A text map records its
manifest's digest, and `grid-measure` refuses a map from another manifest.

Both measures count from due times, not send times. The client records each chunk's due
time (`chunk_scheduled_times_s`) and send time (`chunk_send_times_s`). Their difference is
the client's timer lateness, which voids a window when its p99 is above 5 ms.

## The schedule

`GRID_SCHEDULE_DEFINITION` states it in full. In short:

- Each of the 256 lanes sends 160 ms chunks on its own grid of ticks, with a phase drawn
  from `phase_seed` plus the trial index, and keeps that phase.
- Lane *k* plays clips *k*, *k* + 256, *k* + 512, and so on.
- A lane's next session sends its first chunk four ticks after the end signal was due. If
  the previous session has not ended by one tick before that, the lane waits, and the
  client counts a late restart.
- Each trial is one window: 15 s of ramp, 60 s that count, and 10 s more at full load. Two
  trials give two windows with two seeds.

## Prepare

1. Build the engine with `cargo build --release` in `rust/`, and put
   `rust/target/release/asrbench-load` on `PATH` or name it in
   `transport_options.lane_engine_bin`.
2. Build the corpus: the first 600 utterances of LibriSpeech `test-clean`, in speaker,
   chapter and utterance order.

   ```
   asrbench corpus librispeech --root <LibriSpeech dir> --split test-clean \
       --limit 600 --out-dir corpus/librispeech-test-clean-first600
   ```

3. Start the server with the comparison's engine options. On WebSocket, the client uses
   `session_ack: none` with a 50 ms grace, because core's `/v1/realtime` does not send
   `session.updated`.

## Run

One server, two windows, per command:

```
asrbench run --preset presets/two-route-websocket.json --endpoint-url ws://HOST:8000/v1/realtime --out ws-s1.json
asrbench run --preset presets/two-route-riva.json --endpoint-url HOST:50051 --out riva-s1.json
```

Use `--lanes N` for another stream count, and `--manifest PATH` for another corpus. The
receipt records the workload, the target and its declared server options, the client host,
and every session's trace.

## Text map

The map gives, for each clip, the normalized cumulative text after each chunk that made it
longer than the response before; a change of case or punctuation, a retraction, or growth
back into the last entry's text adds no entry. Text that arrives after the end signal was
sent, or in a response after the last audio message, completes no chunk and gives no entry;
the final latency measures it; the map's `dropped` counts the growth left out by each rule.
The map records `map_version` (2), and a measure refuses a map of another version: rebuild an
older map from its map pass. A map pass and every measured receipt must
declare the checkpoint and the plugin build (`--engine-version`); a receipt that declares
none binds nothing and is refused. It
comes only from Riva, where response *i* answers audio message *i*, from one pass of the
600 clips at 32 sessions off the grid schedule:

```
asrbench run --preset presets/riva-text-map.json --endpoint-url HOST:50051 --out map-pass.json
asrbench text-map map-pass.json --out text-map.json
```

`asrbench.grid.window_measures` refuses a receipt that is not on the grid schedule, so the
map pass gives no window figure. The map belongs to one plugin build and serves both
routes. It records the manifest digest, checkpoint, `chunk_ms`, precision and the declared
engine version, and `grid-measure` refuses a receipt that differs in any of them, an
undeclared one included. Pass the same `--engine-version` (the plugin build) to the map
pass and to every run on both routes.

Both WebSocket clients send the workload's `language` in `session.update`; without it the
server detects the language itself. The WebSocket preset says `en` and the Riva presets
`en-US`.

To see whether the WebSocket route's text differs from the map without load, play the 600
clips once at 32 sessions on WebSocket and compare it with the map:

```
asrbench run --preset presets/websocket-text-check.json --endpoint-url ws://HOST:8000/v1/realtime --out ws-32.json
asrbench text-check ws-32.json --map text-map.json --out ws-32.text-check.json
```

`text-check` reads each clip's first play only (a failed first play is counted apart). It
counts entries, matched entries, entries that no event matches (`differing`, with
`differing_share` of all entries) and matched entries whose first match came a whole chunk
or more after the chunk's scheduled send time (`chunk_late`, with `chunk_late_share` of
matched entries), the clips of each, and `first_pass`. `investigate` names each share above
its limit (1 % differing, 0.5 % chunk-late). It refuses a first play that records no text
events or no scheduled time for a mapped chunk.

## Measure

```
asrbench grid-measure ws-s1.json --map text-map.json --out ws-s1.grid.json
asrbench repeatability ws-s1.json ws-s2.json ws-s3.json ws-s4.json --map text-map.json
```

`grid-measure` gives, per window, the final latency and text delay p50 and p99 (nearest
rank, with a failed session or a missing final counted as slowest), and
the window's health: timer lateness, offered load (chunks sent against the chunks the
schedule without late restarts puts in the window), late restarts, sessions that sent no
audio, failed sessions, finals before the end signal, and the mean and minimum of live
sessions. Each outcome records its planned first chunk and chunk count, so a session that
failed keeps its due times. A window is void (`health.void`) when the lateness p99 is above
5 ms; only the client's timer voids a window, and a window that sent no chunk has no
lateness sample and is not void. It fails (`health.fail`) when the offered load
is below 98 %, a session failed, its last event came more than 10 s after its end
signal was due, or a final came before the end signal. Only Riva can report an early final:
on WebSocket the final is `transcription.done`, which follows the end signal. Text is
compared after the measure's normalization: lower case, letters, digits and apostrophes
only, single spaces.

A text entry takes the first of these cases: the session failed or did not send the chunk
(slowest); an event of the session matches (the delay to the first matching event,
negative if it came before the due time, slowest above 10 s); or no event of the
session matches, and the entry **differs**, whatever the arrival times. On Riva a
differing entry runs from the response to its chunk to the first response whose text (that
of the latest text event at or before it) is at least as long as the entry's, else to the
last response, and a chunk without a response counts as slowest; on WebSocket it counts
as faster than all others. Each window reports
`text_differing` and `text_differing_sessions`, `text_matched` and `text_chunk_late`
(matched a whole tick or more after the chunk was due), and `text_p99_strict_s`, the p99 with every
differing entry counted as slowest. If more than 1 % of the WebSocket entries differ in the
repeatability check, or more than 0.5 % of the matched WebSocket entries come a chunk
late, find the cause before the comparison's plan is frozen. Per receipt it also gives
`first_pass`: the pooled word error rate over each manifest row's first play, rows whose
first play had no transcript, and how many later plays of a row gave a different
normalized transcript than its first.

`repeatability` takes one receipt per server of one configuration and refuses receipts
with different comparison keys. A server's value is the mean of its two windows'
quantiles. It reports each figure's window differences, their median as a fraction of the
route's mean, the standard deviation *s* between servers, and the servers per route that
the comparison needs (`asrbench.grid.servers_needed`). Its `text` pools the windows' text
counts into `differing_share` and `chunk_late_share`, with `investigate` naming each share
above its limit; it is unavailable without the map. `repeatable` and `n` stay null
while a figure is missing (no map yet) or infinite, or a window is void or failed. `asrbench.grid.pass_rule` applies the
comparison's rule to two routes' server values. It takes bare values: the caller checks
window health first, and applies the rule a second time with Riva's `text_p99_strict_s` to
say whether counting differing entries as slowest would change the verdict.

## CPU check without a GPU

`scripts/synthetic_manifest.py` writes 600 clips of low-level noise with durations near
LibriSpeech's. Use them only against a stand-in engine. On 2026-12-24, against the vLLM
stand-in engine with the Python frontend on an arm64 laptop container, both routes ran 256
lanes with no failed session, a timer lateness p99 of 2.2 to 2.3 ms, and the engine
process at 0.07 to 0.10 of a core. Python's Riva frontend at that revision failed sessions
whose last chunk was shorter than 80 ms with `abnormal_end`, with this client and with
`asrbench.adapters.riva_grpc` alike; `--tail-ms 120` avoids that for the client check.

## Future roadmap

| Item | Trigger | Shape |
|---|---|---|
| Server settings captured from the server | A server that reports its options | Record them beside the declared options |
| Engine binary digest | A receipt field for client identity | Recorded beside the adapter name |
| Offered-load modes | Roadmap step 4 | Request rate and burstiness in the engine |

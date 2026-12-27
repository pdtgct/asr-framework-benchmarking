# Design

The architecture of record. What the pieces are, what each owns, and which
boundaries are load-bearing.

## Purpose

Compare containerized ASR servers through their **public protocols**. The framework
depends on no model code, no inference engine, no Kubernetes, no cloud provider, and
no profiler. If a server speaks the protocol, it can be measured; if it does not, no
amount of privileged access to its internals would make the comparison fair.

That constraint is the design. Everything below follows from it.

## Source-grounded conventions

The structure is modeled on vLLM's serving benchmark, checked against vLLM
`702f4814fe54fabff350d43cb753ae3e47c0c276` — particularly
`vllm/benchmarks/serve.py` and `vllm/benchmarks/lib/endpoint_request_func.py`, where
transport adapters return a common request result and the runner owns offered load,
concurrency, warmup, percentiles, raw-result persistence, and SLO-based goodput — and
against vLLM-Omni `00f1abd192643ed0878b190f4ffb26d16c02d2e7`, where modality-specific
metrics extend the common serving benchmark rather than creating a second
orchestration system. `RequestFuncOutput` there already carries an audio-duration
field, so upstream has begun extending that shape for audio; mirroring it is what
makes this read as native to a vLLM maintainer.

Streaming methodology follows
[NVIDIA's published ASR benchmark](https://docs.nvidia.com/nim/speech/latest/reference/performances/asr/performance.html):
real-time pacing with equal client and server chunk duration, three iterations per
stream over a public LibriSpeech clip, a fivefold concatenation for unpaced offline
maximum throughput, throughput as audio duration over computation time, and
three-trial averaging with variability-aware rounding.

A vendor's reported response latency and this project's TTFS are **different
metrics**. Compatibility output may carry both; it must never relabel one as the
other.

## Architecture

```text
deployment provider (optional, out of process)
        |
        v
workload spec -> runner -> transport adapter -> public server protocol
                    |              |
                    v              v
              raw outcomes <- protocol timestamps
                    |
                    v
              metric reducers -> receipt -> JSON / TSV / console reporters
                    |
                    +---- optional profiler evidence attachment
```

Four owners, and the separations between them are what keep results comparable:

- The **workload** owns what work is offered. It is serializable and fingerprinted.
- The **adapter** owns protocol mechanics and timestamps. Nothing else.
- The **runner** owns concurrency, arrivals, warmup, and trials.
- The **reducers and reporters** own interpretation, and are pure projections of the
  raw outcomes the receipt already contains.

### Workload specification

One serializable workload owns streaming or offline mode; public clip identity and
digest; real-time pacing, chunk duration, and requested service cadence as three
distinct values; fixed parallel streams, a finite request rate, or an explicit
arrival trace; per-lane iterations, warmup, trial count, timeout, and random seed;
language, punctuation, diarization, interim-result, and transcript-output policy; and
a homogeneous or mixed-cadence population vector.

The workload fingerprint **excludes observation tools and includes everything that
can change the work offered to the server**. That line is the whole point of the
fingerprint: attaching a profiler must not change the identity of the workload, and
changing the chunk size must.

### Transport adapters

An adapter takes a `SessionRequest` and returns a `SessionOutcome`. It never learns
what workload it is part of, how many lanes are running, or how its result will be
reduced.

Every adapter returns the same outcome shape: connection, configuration, and
admission states; first-sample send time; first non-empty partial time; response
latencies; final time; audio duration; transcript; public error code; timeout; and
terminal status. Protocol-specific residue travels in a named extras field rather
than widening the common shape — a WebSocket dialect must not become the framework's
vocabulary.

Adapter diagnostics are bounded lifecycle edges, never per-chunk log spam.

Implemented adapters: the mock, the vLLM realtime WebSocket dialect (`realtime-ws`),
NVIDIA Riva public gRPC (`riva-grpc`), and the NIM transcription WebSocket
(`nim-realtime`, `/v1/realtime?intent=transcription`). `nim-realtime` is not the
vLLM dialect. `riva-grpc` covers both Riva calls: `StreamingRecognize`, and in offline mode one
unary `Recognize` per session. The offline HTTP adapter (`http-transcription`, needs the `http`
extra) posts one multipart file per session to an OpenAI-style transcription route. It is offline
only, and its timing, barrier and error classes follow the unary `Recognize` so the two offline
transports report comparable RTFx, latency per file and WER. See [`offline-http.md`](offline-http.md).

### Runner

The runner owns lane concurrency and arrivals: closed-loop lanes with three
sequential iterations per stream for vendor-comparable cells; request-rate and
maximum-concurrency sweeps for vLLM-comparable cells; a start barrier so paired
control and profile runs begin together; warmup excluded from measured denominators;
three-trial orchestration with the raw trials retained; and fail-closed timeouts with
complete failure accounting.

Deployment providers — local process, Docker, Kubernetes, a cloud GPU host — may
start, update, probe, and stop targets, but **the measurement core does not import
them**. A benchmark can always target an already-running endpoint.

### Metrics and pass semantics

See [`metrics.md`](metrics.md) for the definitions. Two structural rules live here:

**Percentiles are conditional on outcomes that possess the measure.** A session that
never produced a first partial has no TTFS; it is not a fast session and it is not an
absent one. So a cell passes only through an explicit **conjunction** — admission
fraction, first-partial presence, latency SLO, and sustainability together — and
failures stay in every population denominator. Without this, survivorship makes an
overloaded server look fast.

**Accuracy is orthogonal to performance.** Transcript quality is a reducer over the
same outcomes, never inferred from timing and never traded against it in a single
score.

### Receipt and reporters

The receipt is JSON, authoritative, and one per run. Schema
`asrbench-receipt/9` and measurement semantics `7`. Schema 9 adds one emitted
definition, `HTTP_OFFLINE_TRANSCRIPTION_DEFINITION`, and changes no field, so a
schema 8 receipt holds the same numbers under the same definitions; `compare`
still refuses the pair, because the schema version is part of the comparison
key. Schema 6 adds the
Riva compat intermediate/final split, `n_trailing_extra_ignored`, and a
measured `pacing_fidelity` block (it leaves the `unavailable` list), and
records `response_final_flags` on each outcome. It also records NIM
identity (`target.nim_profile_id`, `nim_model_url`, `nim_tags_selector`)
under `identity.recorded.nim`, beside the key and not hashed; a schema 6
receipt written before those fields reads them as null. Schema 6 also
adds, from the measurement review, `chunk_latency_s` (per-chunk coverage
latency, `CHUNK_LATENCY_DEFINITION`, with its `coverage_source`),
`server_audio_rtfx` for offline cells (`SERVER_AUDIO_RTFX_DEFINITION`),
`audio_clock_origin_s` on each outcome (`AUDIO_CLOCK_ORIGIN_DEFINITION`),
an `audio_clock_origin` source count on frontier lag, word latency, and
pacing fidelity, and `tolerance_s` on pacing fidelity. Semantics 6 also
anchors frontier lag and word latency on audio t=0 rather than
first-audio-sent (which under pacing is one chunk later and read
minus chunk_ms), scores every chunk against that origin in pacing
fidelity with a max(5 ms, 5% of chunk) tolerance and an `unpaced` class,
and marks `riva_client_compat_s` `not_applicable` when the cell is not
paced, as NVIDIA's client prints latency only under
`--simulate_realtime`. A corpus run adds
`workload.manifest` and `workload.audio_condition` to the resolved config,
`dataset.manifest` (clip set, references, digest) and `dataset.audio_condition`
to the dataset block, and `wer.corpus` (pooled corpus WER, per-clip rows,
`complete`, `balanced`) to each WER block; a single-clip native receipt is
unchanged apart from the two null-default config fields, and its workload
fingerprint is unchanged. Semantics 6 accepts a
trailing extra Riva response, qualifies streaming RTFx by pacing
fidelity, and paces riva-grpc on an absolute schedule; a consumer of
semantics 5 must re-run. Schema 5 records the
adapter with the transport instead of hashing it. Semantics 3 keeps a
failed or timed-out session out of E2E RTFx and reads finalization as
final-receive minus last-audio-sent when both stamps exist. Semantics 4
also keeps a session that did not complete out of the finalization
percentiles. A consumer of schema 3, schema 4, or semantics 1, 2, or 3
must re-run. The receipt carries
the schema version; the complete raw per-session outcomes; workload and
observation fingerprints; the
exact clock definitions as emitted constants; server, model, software, and hardware
identity; attempted and successful audio denominators; trial identity with raw trial
aggregates beside the cross-trial summary; and public dataset attribution with clip
digests.

Reporters are projections only — a vLLM-shaped JSON and console summary, a
vendor-comparable TSV for homogeneous cells, a compact evidence card. A reporter that
cannot be regenerated from the receipt is a bug in the receipt.

Profiler integrations are plugins. Missing profiler support must not prevent a
protocol benchmark, and profiler-derived values never replace client-visible metrics.

## Comparability

Two receipts are comparable only when their **comparison key** matches. The key
hashes four hard components:

```
comparison_key = sha256(workload_fingerprint ‖ target_identity
                        ‖ software_identity ‖ hardware_identity)
```

Hard target identity is the checkpoint: id, revision, and source. It is not
`target.model` and not `server_version`. The comparison axis is the engine.
Engine name, engine version, transport, server version, and the adapter
name are recorded beside the key, and a mismatch does not refuse.
Precision is recorded under the NVIDIA names and is not a key.
`channel_options` — keepalive and maximum message size — are warn-only,
as are `target.model`, `transport_options`, batch size, `max_num_seqs`,
CUDA, torch, driver, and client location. Hard software identity is the
normalization policy, the corpus normalizer when it is not the default
`en_cardinals_v1`, the percentile method, `SCHEMA_VERSION`, and
`MEASUREMENT_SEMANTICS_VERSION`. The adapter is not part of it. A
non-mock transport requires a checkpoint id. A source other than
`unverified` also requires a revision.
Hard hardware identity is GPU name, count, and memory, plus
`gpu_identity_source`: `server_declared` when the target spec names a server
GPU, otherwise `client_probe` from nvidia-smi. Those two sources are not mixed.

The workload fingerprint refuses on chunk size, NVIDIA right-context `r`
(`att_context_right`), lookahead frame count, cadence, and the decode
features: language, punctuation, diarization, interim results, decoder,
language model, and word time offsets. Warn-only fields are stored and listed
on a mismatch, and they do not refuse. Git commit is read from asrbench's own
checkout. `docs/receipt-schema.md` quotes `COMPARISON_KEY_DEFINITION`,
`WARN_ONLY_COMPARISON_DEFINITION`, and `PRECISION_RECORD_DEFINITION`.

Comparison refuses when a hard field differs and names that field. Forcing a
comparison requires an explicit reason, recorded only when the result is
forced. A reason with no hard mismatch is not recorded. A silent
cross-hardware or cross-model delta is worse than no delta.

## Configuration

Three specs, separated by their fingerprint semantics rather than by subject matter:

| Spec | Owns | Fingerprinted | In receipt |
|---|---|---|---|
| Workload | Everything that changes offered work | Yes | Yes |
| Target | Endpoint, transport kind, model name, auth variable *name*, TLS | No — changes no offered work | Yes, as identity |
| Run | Output paths, verbosity, plugin toggles | No | Observation fingerprint only |

Resolution order is dataclass defaults, then preset file, then `ASRBENCH_*`
environment, then CLI flags, resolved once into a frozen configuration.

**Secrets are environment-only.** Configuration carries a variable *name*; the receipt
records the name and whether it was set, never a value.

The acceptance property is reproduction: re-running from a receipt must reconstruct a
resolved configuration equal to the one that receipt embeds, modulo output paths. If
that holds, the resolved configuration is necessarily complete and there is no hidden
ambient state. It is a test, not a style rule.

## Decisions and alternatives

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Adapter interface shape | Mirror vLLM's request-in / result-out protocol | Bespoke streaming-first interface | Transplantability upstream, and a maintainer recognizes it on sight |
| Core dependencies | None; transports are extras | Depend on one HTTP/WS client | A benchmark that cannot install cannot be reproduced |
| Result storage | Receipt file, derived index | Database | No service to stand up before a first measurement |
| Cross-run comparison | Refuse on key mismatch | Warn and proceed | A silent invalid delta is the failure mode that matters |
| Protocol residue | Named extras field | Widen the common outcome | Prevents one protocol's dialect becoming the vocabulary |
| Trials | Raw trials retained beside the summary | Summary only | Dispersion is a result, not a rounding detail |

# Receipt schema

Generated from `asrbench.schema_doc`. Do not edit by hand.
Regenerate with `uv run python -m asrbench.schema_doc`.

Schema version: `asrbench-receipt/9`

Clock and definition strings below are the constants the receipt
writes. Where `docs/metrics.md` and a constant disagree, the
constant is the measurement and this file is what a consumer should
quote.

A field rendered as `null` is always present. Empty lists are
rendered as `list`. The mock preset carries no GPU, so GPU identity
fields are null in this shape.

## Comparison key

Components, in order, joined by U+001F and hashed:
workload fingerprint, target identity, software identity,
hardware identity.

Not in the hard comparison key.

Record-only. Shown side by side. A mismatch does not warn
and does not refuse:

- `identity.recorded.adapter`
- `identity.recorded.comparison_axis`
- `identity.recorded.engine.name`
- `identity.recorded.engine.version`
- `identity.recorded.engine.transport`
- `identity.recorded.server_version`
- `identity.recorded.nim.profile_id`
- `identity.recorded.nim.model_url`
- `identity.recorded.nim.tags_selector`
- `identity.recorded.precision`
- `identity.recorded.tf32`

Warn-only and other exclusions. Warn-only fields are still
compared and reported; a mismatch does not refuse:

- `run_id`
- `started_at`
- `finished_at`
- `run.output_path`
- `dataset.materialized_path`
- `workload.lookahead_ms_label`
- `workload.population.lookahead_ms_label`
- `workload.clip.path`
- `workload.clip.licence`
- `workload.clip.attribution`
- `workload.clip.note`
- `workload.iterations_per_stream`
- `workload.correctness_streams`
- `workload.performance_streams`
- `run.emit_tsv`
- `identity.warn.driver_version`
- `identity.warn.python_version`
- `identity.warn.git_commit`
- `identity.warn.git_dirty`
- `identity.warn.endpoint_url`
- `identity.warn.tls_verify`
- `identity.warn.auth_env`
- `identity.warn.package_version`
- `identity.warn.lookahead_identity_policy`
- `identity.warn.cpu_model`
- `identity.warn.logical_cpu_count`
- `identity.warn.system`
- `identity.warn.architecture`
- `identity.warn.hostname`
- `identity.warn.probe_status`
- `identity.warn.channel_options`
- `identity.warn.model`
- `identity.warn.transport_options`
- `identity.warn.batch_size`
- `identity.warn.max_num_seqs`
- `identity.warn.gpu_memory_utilization`
- `identity.warn.cuda_version`
- `identity.warn.torch_version`
- `identity.warn.client_location`
- `probe.hardware.gpu_uuids`
- `probe.hardware.collected_at`
- `secrets.set`
- `raw outcomes and trial aggregates`

## Emitted constants

| Name | Value |
| --- | --- |
| `ACHIEVED_CONCURRENCY_CLOCK` | client_monotonic/runner_session_interval |
| `ACHIEVED_CONCURRENCY_DEFINITION` | Open sessions over the measured trial window [span start, span end), warmup excluded. A session is open on the half-open interval [runner_started_s, runner_ended_s): from just before the runner calls the adapter to just after the adapter returns or fails, so a timed-out or errored session holds its interval like any other. An end and a start at the same instant count the end first. mean is the summed open time inside the window divided by the window; peak is the largest open count; full_fraction is the fraction of the window with at least lanes sessions open. A session without both stamps, or whose end precedes its start, is counted in n_without_interval and contributes nothing. |
| `ACHIEVED_CONCURRENCY_POOLED_REASON` | window_is_per_trial |
| `ACHIEVED_CONCURRENCY_UNAVAILABLE_REASON` | no_trial_window |
| `AGGREGATE_RTFX_CLOCK` | client_monotonic/benchmark_wall_span |
| `AGGREGATE_RTFX_DEFINITION` | Sum of offered audio seconds over every measured session, including sessions that produced no transcript, divided by the benchmark wall span from the first stream start to the last stream finish. Under real-time pacing this tracks stream count: a concurrency measure, not a speedup. successful_audio_s is reported beside the ratio. streaming_rtfx is the productive-audio ratio on the cell span and is not this number. |
| `AUDIO_CLOCK_ORIGIN_DEFINITION` | Audio t=0 on the client monotonic clock: audio offset a was capturable at origin + a. riva-grpc records its pacing schedule origin (schedule_origin). An outcome without one derives it: a paced session uses first-audio-sent minus the first chunk's duration, since a paced chunk is sent once it could have been captured (first_send_minus_first_chunk); an unpaced session uses first-audio-sent (first_send). Frontier lag, word latency, and pacing fidelity all use it, and each block counts which source every session used. |
| `AUDIO_CONDITION_DEFINITION` | native sends each clip as staged, 16 kHz PCM16. telephony_8k low-passes at 3.8 kHz, decimates to 8 kHz, and sends 8 kHz PCM16 with sample_rate_hertz 8000. telephony_8k_in_16k applies the same decimation, interpolates back to 16 kHz with the same filter, and sends 16 kHz PCM16: narrowband content at the wideband rate, for a server that accepts only 16 kHz. The filter is named by dataset.audio_condition.resampler. Clip and manifest digests name the source audio; the condition and the sent rate are separate workload identity, so 8 kHz and 16 kHz receipts of the same clips share a source digest and differ in fingerprint. |
| `AUDIO_CONDITION_NATIVE` | native |
| `AUDIO_CONDITION_TELEPHONY_8K` | telephony_8k |
| `AUDIO_CONDITION_TELEPHONY_8K_IN_16K` | telephony_8k_in_16k |
| `AUDIO_DENOMINATOR_DEFINITION` | attempted_audio_s sums clip duration over every measured session, including failures. successful_audio_s sums clip duration over productive sessions only. Both are reported. |
| `CER_DEFINITION` | Character error rate under the same named normalization policy as the accompanying WER, over the normalized utterance text. Not interchangeable across policies. |
| `CHECKPOINT_SOURCE_HUGGINGFACE` | huggingface |
| `CHECKPOINT_SOURCE_NGC` | ngc |
| `CHECKPOINT_SOURCE_UNVERIFIED` | unverified |
| `CHUNK_LATENCY_AUDIO_PROCESSED_SLACK_S` | 0.01 |
| `CHUNK_LATENCY_BURST_GAP_S` | 0.002 |
| `CHUNK_LATENCY_CLOCK` | client_monotonic/first_covering_response_minus_chunk_send |
| `CHUNK_LATENCY_DEFINITION` | Per-chunk coverage latency. For chunk i with send time s_i and cumulative audio end E_i, the receive time of the first response j with r_j >= s_i whose covered audio a_j >= E_i, minus s_i. Population is chunks, as NVIDIA's. a_j is the response's audio_processed when the session's audio_processed is trusted: present on every non-final response, never decreasing, and never more than CHUNK_LATENCY_AUDIO_PROCESSED_SLACK_S beyond the audio sent by then (coverage_source audio_processed). Otherwise a_j is the send watermark, E_k of the last chunk sent by r_j (coverage_source send_watermark), a lower bound. On a server that answers chunk i before chunk i + 1 is sent it equals riva_client_compat_s pair for pair; on other servers it shows the server's own buffering, and a duplicate or back-to-back response cannot move it because the first covering response wins. availability is measured for audio_processed coverage, measured_lower_bound when any session used the watermark, and final_only when every measured session sent finals only (interim_results off on a server that does not answer per chunk): then no number is published, because the degenerate value would be about half the clip. A chunk no response covered is counted, not sampled. A session that sent chunks and got no response is counted as no_responses, its chunks as uncovered, and is not a coverage source. Unpaced, chunk_latency_s is not_applicable (pacing_disabled), as riva_client_compat_s is. n_responses, n_bursts (consecutive responses under CHUNK_LATENCY_BURST_GAP_S apart), and n_text_repeats (consecutive identical interim texts) are diagnostics. Not finalization_s. |
| `CHUNK_LATENCY_FINAL_FLAGS_INFERRED` | When an outcome carries no response_final_flags (receipts before schema 6), a session with no interim at all is taken to have sent finals only; otherwise every response, the real final included, is taken as non-final, so n_chunks_covered_by_final reads 0 for those sessions. |
| `CHUNK_LATENCY_FINAL_ONLY_REASON` | server_sent_finals_only |
| `CHUNK_LATENCY_LABEL` | per-chunk coverage latency |
| `CHUNK_LATENCY_NO_RESPONSES_REASON` | sessions_without_responses |
| `CHUNK_LATENCY_UNAVAILABLE_REASON` | chunk_or_response_times_absent |
| `CLIENT_LOCATION_LOOPBACK` | loopback |
| `CLIENT_LOCATION_SAME_REGION` | same-region |
| `CLIENT_LOCATION_WAN` | wan |
| `CLIP_ASSIGNMENT_DEFINITION` | round_robin: with a corpus manifest, the session on lane l at iteration i of its phase plays manifest clip (i * lanes + l) mod clip_count. Concurrent sessions play different clips, every trial replays the same assignment, and every clip is played only when lanes * iterations >= clip_count; wer.corpus.complete records it. |
| `CLIP_ASSIGNMENT_ROUND_ROBIN` | round_robin |
| `COMPARISON_AXIS` | engine |
| `COMPARISON_KEY_DEFINITION` | sha256 of the canonical JSON texts of the workload fingerprint, the hard target identity, the hard software identity, and the hard hardware identity, in that order, joined by U+001F. The hard target identity is the checkpoint id, revision, and source. It is not target.model and not server_version. The comparison axis is engine: engine name, engine version, transport, and server_version are recorded beside the key and a mismatch does not refuse. The adapter name is recorded with the transport and is not hard software identity. chunk_ms, att_context_right, lookahead frame count, and cadence are inside the workload fingerprint. The millisecond label is not. Decode features in that fingerprint are language, punctuation, diarization, interim_results, decoder, language_model, and enable_word_time_offsets. word_time_offsets_sent is true only when that flag is set and the transport sends word offsets, so a declaration the adapter does not send does not match a run that sent them. Hard software identity includes normalization policy, percentile method, SCHEMA_VERSION, and MEASUREMENT_SEMANTICS_VERSION. Precision is recorded and is not this key. Warn-only mismatches are listed and do not refuse. |
| `COMPLETION_FRACTION_DEFINITION` | Fraction of measured sessions that completed. A named policy a preset may select in place of the steady-interval condition. It is not that condition. |
| `CORPUS_NORMALIZATION_DEFINITION` | corpus_reference applies full normalization: case-fold, strip control tags, strip punctuation, normalize English cardinals (en_cardinals_v1, 0 through 999, including the 'and' form), and collapse whitespace. |
| `CORPUS_NORMALIZER_DEFINITION` | Under corpus_reference, pass_policy.corpus_normalizer names the text normalizer applied to reference and hypothesis alike. en_cardinals_v1 is the built-in stdlib normalizer described by CORPUS_NORMALIZATION_DEFINITION; English only. open_asr_english_v1 is the Open ASR Leaderboard EnglishTextNormalizer (Whisper-derived: fillers, spelling variants, numbers, currencies, ordinals), vendored at OPEN_ASR_NORMALIZER_COMMIT; English only. open_asr_multilingual_v1 dispatches as the leaderboard's scorer does: English to that normalizer, any other language to MultilingualNormalizer(remove_diacritics=False) with lang set to the workload language's primary subtag (digits to words via num2words), then normalize_compound_pairs on each reference/hypothesis pair. Angle and square bracket tags are stripped first, as en_cardinals_v1 does. kaldialign merge_compounds is not replicated, and the leaderboard's Chinese and Armenian normalizers are not vendored, so zh and hy take the basic multilingual path; wer.normalizer.parity says which. The open_asr normalizers need the asrbench[wer-multilingual] extra. WER is comparable only between receipts with the same policy and the same normalizer. |
| `CORPUS_NORMALIZER_EN_CARDINALS` | en_cardinals_v1 |
| `CORPUS_NORMALIZER_OPEN_ASR_ENGLISH` | open_asr_english_v1 |
| `CORPUS_NORMALIZER_OPEN_ASR_MULTILINGUAL` | open_asr_multilingual_v1 |
| `CORPUS_WER_DEFINITION` | Corpus WER: total edits (substitutions + alignment deletions + insertions + deletions_from_missing_transcript) over total reference words, pooled over every measured session of every clip. A long clip weighs by its words, as the Open ASR Leaderboard and NVIDIA's published accuracy tables reduce a test set. Equal to micro_wer. Only a complete run (every clip scored) and a balanced one (every clip played equally often) is the test-set number. |
| `DEFAULT_CORPUS_NORMALIZER` | en_cardinals_v1 |
| `DEFAULT_LOOKAHEAD_IDENTITY_POLICY` | client_declared |
| `DEFAULT_NORMALIZATION_POLICY` | engine_vs_own_oracle |
| `DEFAULT_PERCENTILE_METHOD` | numpy_linear |
| `DEFAULT_SUSTAINABILITY_POLICY` | steady_interval |
| `DIGEST_COVERS_PCM16` | pcm16_payload |
| `E2E_RTFX_CLOCK` | client_monotonic/first_audio_sent_to_final_received |
| `E2E_RTFX_DEFINITION` | Per measured session, offered audio seconds divided by the client-monotonic interval from the first audio sample sent to the final result received. Real-time pacing caps this near 1. Read it as kept up, not as speed. A session that did not complete, including a timeout, a protocol error, or an early final on a failed stream, stays in n_total and contributes no ratio. A completed session missing either timestamp stays in n_total and is absent from n_with_measure. Not streaming_rtfx and not a vendor per-chunk latency. |
| `EMISSION_LAG_CLOCK` | client_monotonic/word_audio_end_to_first_appearance |
| `EMISSION_LAG_DEFINITION` | A word's audio ending to that word's first appearance in any output. Requires construction-time ground truth: silence of an exact frame count between known utterances. Not inferred by a forced aligner or a voice-activity detector. |
| `EMISSION_LAG_UNAVAILABLE_REASON` | no_construction_ground_truth |
| `FINALIZATION_CLOCK` | client_monotonic/last_audio_sample_sent_to_final_result_received |
| `FINALIZATION_DEFINITION` | Seconds from the last audio sample sent to the final result received, on the client monotonic clock. A session with a delayed end signal (end_signal_delay_ms) instead counts from when its end signal was due to its last transcript event, and its clock names that origin. A session that did not complete stays in n_total and contributes no sample. A negative on a completed session is kept. Not NVIDIA's "final latency" column: riva_streaming_asr_client pairs response i with chunk i and drops the trailing final, so its final column is riva_client_compat_final_s, never this metric. |
| `FRONTIER_DEFINITION` | Accuracy against measured latency, one point per receipt, identified by lookahead frame count and the cadence that sets it. The millisecond label is carried beside the point and is not the identity. Latency is pooled TTFS p50 and accuracy is pooled micro WER, each under the clock and normalization policy the receipt already names. The Pareto edge is the set of points with no other point both faster and more accurate. A dominated point is a finding, not a pass failure. Cross-cadence transcript agreement is not computed. Points are grouped by comparison identity with lookahead frame count and cadence removed, so a lookahead sweep that also changes cadence is one series, and different hardware or checkpoints are not drawn on one edge. |
| `FRONTIER_LAG_CLOCK` | client_monotonic/response_receive_minus_audio_processed |
| `FRONTIER_LAG_DEFINITION` | For each audio_processed sample, client-monotonic receive time minus the sum of the audio clock origin and audio_processed at that sample. The origin is audio t=0 on the client clock (AUDIO_CLOCK_ORIGIN_DEFINITION), not first-audio-sent, which under real-time pacing is one chunk later and would bias every sample by minus chunk_ms. Negatives are kept. Invalid when audio_processed decreases on that stream. Unavailable when audio_processed or the audio clock origin is absent. An invalid or absent session stays in n_total and contributes no sample. Not response latency and not the Riva client compat statistic. |
| `FRONTIER_LAG_INVALID_REASON` | audio_processed_decreased |
| `FRONTIER_LAG_UNAVAILABLE_REASON` | audio_processed_or_audio_clock_origin_absent |
| `FRONTIER_RTFX_CLOCK` | client_monotonic/audio_processed_delta_over_receive_delta |
| `FRONTIER_RTFX_DEFINITION` | Per consecutive audio_processed samples on one stream, the increase in audio_processed divided by the client-monotonic receive interval. Independent of how the transcript is segmented. Invalid when audio_processed decreases on that stream. Unavailable when the transport did not report audio_processed. An invalid or absent session stays in n_total and contributes no ratio. |
| `FRONTIER_RTFX_INVALID_REASON` | audio_processed_decreased |
| `FRONTIER_RTFX_UNAVAILABLE_REASON` | audio_processed_absent |
| `GOODPUT_DEFINITION` | Measured sessions that simultaneously were admitted, produced a first partial, met the named latency SLO on that session's own samples, completed, and — when a reference was declared — scored within the accuracy tolerance, divided by the measured cell wall span in seconds. Not computed while the sustainability policy is unevaluable, so a missing steady interval cannot become a goodput. |
| `GPU_IDENTITY_CLIENT_PROBE` | client_probe |
| `GPU_IDENTITY_SERVER_DECLARED` | server_declared |
| `GRID_SCHEDULE_DEFINITION` | Lane engine only. Each lane has a grid of ticks chunk_ms apart, starting one second after the trial starts plus the lane's phase: a draw from [0, chunk_ms) seeded by phase_seed plus the trial index, or 0 for every lane when phase_seed is null. A session's chunk i is due at its stream start plus (i + 1) times chunk_ms, on a tick, a short last chunk included; the stream opens (the start commit, or the gRPC call and its config) at the stream start, one tick before the first chunk; the end signal is due end_signal_delay_ms after the last chunk was due. Each outcome records its planned first chunk and chunk count, so a session that failed keeps its due times. The next session of the lane is due to send its first chunk on the first tick at least restart_gap_ticks ticks after the end signal was due. If the previous session's adapter call has not returned by one tick before that, the lane waits for it and the first chunk goes on the first tick at least one tick after it returned: a late restart, counted on the session that follows. Lane k plays clips k, k plus lanes, and so on; the trial's record lists each clip's chunk count. A lane starts no session whose first chunk would be due after ramp_s plus window_s plus tail_s from the grid's start. Delays count from when the chunk or end signal was due; the window [ramp_s, ramp_s plus window_s) from the grid's start counts a final by its end signal's due time and a text by its chunk's due time. |
| `HARDWARE_IDENTITY_DEFINITION` | The hard hardware identity is gpu_name, gpu_count, gpu_memory_mib, and gpu_identity_source. Those GPU fields are the server declaration when the target spec carries one, otherwise the client nvidia-smi probe, and gpu_identity_source says which. Driver version, client CPU, host, and probe status are warn-only and are not this identity. The run does not require a GPU. |
| `HARDWARE_PROBE_NVIDIA_SMI` | nvidia-smi |
| `HTTP_OFFLINE_TRANSCRIPTION_DEFINITION` | In offline mode http-transcription posts the whole clip as one multipart WAV file to an OpenAI-style transcription route and reads one JSON body (response_format json, stream false). The clock starts when the request is handed to the HTTP client, after the clip is read and the lane barrier, and stops when the response body has been read. First and last audio sent are both that start, so finalization_s is the request latency, as for the riva-grpc offline Recognize, and TTFS is empty. Lanes are requests kept in flight. The span of aggregate_rtfx also covers each lane's first TCP connect, because one connection pool serves the run and a lane's first request opens its connection; later requests reuse it. A refusal such as 429 or 503, an error body, a redirect, a lost connection, a timeout and a body without text each leave the session in the denominators as an errored or timed-out session, with the HTTP status, if there was one, on its protocol error; an empty text is a completed session with an empty transcript. Word offsets and word_latency_s are not applicable. The server's usage seconds are an integer and are kept as server_usage_audio_s residue only. |
| `INTERIM_CADENCE_CLOCK` | client_monotonic/inter_interim_arrival_interval |
| `INTERIM_CADENCE_DEFINITION` | Distribution of inter-interim arrival intervals against the configured cadence. Unavailable until outcomes carry interim arrival timestamps. |
| `INTERIM_CADENCE_UNAVAILABLE_REASON` | interim_arrival_timestamps_not_in_outcome |
| `LAG_EXCESS_DEFINITION` | Emission lag minus the cadence's theoretical floor: what the implementation costs above what the configuration costs. Unavailable when emission lag is unavailable. Raw emission lag is not compared across cadences. |
| `LAG_EXCESS_UNAVAILABLE_REASON` | emission_lag_unavailable |
| `LANE_UNAVAILABLE_DEFINITION` | A session whose adapter set terminal_status to lane_unavailable: an entitled lane this process could not open. The session stays in the population. It is not a crash of the run. |
| `LATENCY_METRIC_FINALIZATION` | finalization |
| `LATENCY_METRIC_FRONTIER_LAG` | frontier_lag |
| `LATENCY_METRIC_RESPONSE` | response_latency |
| `LATENCY_METRIC_TTFS` | ttfs |
| `LOOKAHEAD_IDENTITY_CLIENT_DECLARED` | client_declared |
| `LOOKAHEAD_IDENTITY_DEFINITION` | An operating point is identified by lookahead frame count. The millisecond label is carried beside it and is not identity, because vendors disagree on that convention by one frame. Policy client_declared uses the frame count the workload requested. Policy server_reported_when_present uses a server-reported frame count when an outcome carries one; none do yet, so the client count is used and server_reported_lookahead_frames is null. The policy name is warn-only until an adapter reports a frame count, so naming the unused policy does not refuse a comparison. |
| `LOOKAHEAD_IDENTITY_SERVER_REPORTED` | server_reported_when_present |
| `MANIFEST_DIGEST_DEFINITION` | sha256 over canonical JSON of the manifest schema, its language, and per clip in manifest order the clip id, the sha256 of its PCM16 payload, and the sha256 of its UTF-8 reference text. Paths, notes, and provenance are not covered. Part of the workload fingerprint: a changed clip, a changed reference, or a reordered manifest is different offered work. |
| `MEASUREMENT_SEMANTICS_VERSION` | 7 |
| `MODE_IS_OFFLINE_REASON` | mode_is_offline |
| `MODE_OFFLINE` | offline |
| `MODE_STREAMING` | streaming |
| `NATIVE_LATENCY_CLOCK` | client_monotonic/first_audio_append_to_nonempty_transcription_delta |
| `NORMALIZATION_CORPUS_REFERENCE` | corpus_reference |
| `NORMALIZATION_ENGINE_VS_OWN_ORACLE` | engine_vs_own_oracle |
| `NVIDIA_OFFLINE_ROW_DEFINITION` | One row per offline receipt in NVIDIA's offline table layout: parallel requests (lanes) and throughput, the trial mean of aggregate_rtfx. throughput_rtfx_server is the trial mean of server_audio_rtfx, riva_asr_client's own numerator, and throughput_server_gap flags a mismatch above 0.5%. Latency columns are finalization_s in milliseconds, the request latency riva_asr_client prints; latency_source says asrbench_only because NVIDIA's offline tables have no latency columns. Comparable (throughput only) when every request completed in every trial and percentile_method is floor_index; riva_asr_client prints no throughput when any request failed. |
| `NVIDIA_STREAMING_ROW_DEFINITION` | One row per receipt in NVIDIA's ASR NIM streaming table layout. Latency avg, p50, p90, p95, and p99 are milliseconds, each the mean over trials of the per-trial value, as NVIDIA averages three runs; the *_std columns are the sample standard deviation over trials. latency_source names what filled them: riva_compat (riva_client_compat_s, NVIDIA's recv[i] - send[i]) when every trial measured it; otherwise chunk_coverage/audio_processed or chunk_coverage/send_watermark (chunk_latency_s, a lower bound) when the server is not one response per chunk; n/a when the server sent finals only. Throughput is the trial mean of aggregate_rtfx, offered audio over the trial wall span. comparable is true only when latency_source is riva_compat or chunk_coverage/audio_processed on every trial, percentile_method is floor_index, pacing_validity is paced, interim_results and enable_word_time_offsets are off, and iterations per lane is at least 3 (NVIDIA runs exactly 3; more changes the sample size); not_comparable lists each gate that failed. chunk_coverage/audio_processed counts as comparable though NVIDIA's own client would print nothing for such a server; it equals recv[i] - send[i] where that exists. A trial where any session sent chunks and got no response is not measured. final_avg_ms is NVIDIA's final split (riva_client_compat_final_s); finalization_p50_ms beside it is asrbench's last-audio-to-final and is not that column. |
| `NVIDIA_TRIAL_STD_DEFINITION` | Sample standard deviation (n - 1) of the per-trial values a column averages. Null with fewer than two trials. NVIDIA rounds by it, so it is needed to judge whether two rows match. |
| `OFFLINE_RTFX_DEFINITION` | Successfully transcribed audio seconds divided by the wall-clock span of an unpaced offline cell. A throughput ratio. Not interchangeable with streaming RTFX. A streaming cell with pacing disabled is not this measure. |
| `OPEN_ASR_NORMALIZER_COMMIT` | c21a412f2dd7cbe3af658d69fbf3d0dd536a264e |
| `ORACLE_NORMALIZATION_DEFINITION` | engine_vs_own_oracle compares raw text after whitespace tokenization only. No case-folding, no punctuation stripping, no tag stripping, and no number normalization. |
| `OUTCOME_ACCOUNTING_DEFINITION` | Counts over every measured session. attempted is the population. admitted is configured. completed is a terminal transcript without timeout or protocol error, including an empty transcript. productive is completed with a non-empty transcript. timed-out and errored are mutually exclusive, and a timeout wins when both signals are present. no-first-partial overlaps those buckets. lane_unavailable counts sessions the adapter labeled as an entitled lane this process could not open. Warmup sessions are excluded from attempted and recorded as warmup_excluded. |
| `PACING_FIDELITY_CLOCK` | client_monotonic/intended_vs_actual_chunk_send |
| `PACING_FIDELITY_DEFINITION` | Per paced session with a client send trace, the lag of chunk i is its send time minus (audio clock origin + E_i), where E_i is the cumulative audio end of chunk i, min(audio duration, (i + 1) * chunk_ms). Every chunk is scored, the shorter last chunk included. The origin is the recorded schedule origin, so a late first chunk is visible; see AUDIO_CLOCK_ORIGIN_DEFINITION for outcomes that did not record one. Positive is late. Lags from every measured session are pooled. max_session_lag_s is the largest lag in any session. A validity check on every other latency in the cell, not a performance number. A session without a send trace stays in n_total and contributes no lag. |
| `PACING_FIDELITY_NOT_PACED_REASON` | pacing_disabled |
| `PACING_FIDELITY_TOLERANCE_DEFINITION` | A paced cell is paced when every measured lag is at most max(5 ms, 5% of chunk_ms), against latencies of a few to a few hundred milliseconds. Up to one chunk_ms it is pacing_lagged. Beyond one chunk it is unpaced: the client fell behind real time, so throughput and latency describe the client as well as the server. Only paced feeds a comparable NVIDIA row. |
| `PACING_FIDELITY_TOLERANCE_FLOOR_S` | 0.005 |
| `PACING_FIDELITY_TOLERANCE_FRACTION` | 0.05 |
| `PACING_FIDELITY_UNAVAILABLE_REASON` | client_send_trace_not_in_outcome |
| `PASS_CONJUNCTION_DEFINITION` | A cell passes only when every clause passes on that cell: admission fraction, first-partial presence, the latency SLO at the declared percentile of the named latency metric, the named sustainability policy, and accuracy within tolerance under the named normalization policy. The named latency metric is ttfs, response_latency, finalization, or frontier_lag. TTFS stays selectable and is secondary. The headline latency measures are finalization and frontier lag. An unevaluable clause fails the conjunction. The report names the clause. Cross-cadence transcript agreement is not a clause. |
| `PERCENTILE_FLOOR_INDEX_DEFINITION` | floor_index: zero-based index = min(floor(q / 100 * n), n - 1) into the sorted sample. Empty input is absent, not zero. Named for a table placed next to Riva's published percentiles. Not the default. |
| `PERCENTILE_LINEAR_DEFINITION` | numpy_linear, Hyndman-Fan type 7, the NumPy default percentile: rank = (n - 1) * (q / 100), linearly interpolated between the closest order statistics. q is in [0, 100]. Empty input is absent, not zero. nearest_rank and floor_index are the named alternatives. |
| `PERCENTILE_METHOD_FLOOR_INDEX` | floor_index |
| `PERCENTILE_METHOD_NEAREST_RANK` | nearest_rank |
| `PERCENTILE_METHOD_NUMPY_LINEAR` | numpy_linear |
| `PERCENTILE_NEAREST_RANK_DEFINITION` | nearest_rank: 1-based rank = max(1, ceil(q / 100 * n)), clamped to n. Empty input is absent, not zero. Named alternative to numpy_linear. Not the default. |
| `PER_CLIP_MEAN_WER_DEFINITION` | Secondary. Each clip's WER pooled over its own sessions, then the unweighted mean over clips with a defined rate. A one-word clip weighs as much as a thousand-word clip, so this is not the published corpus number; it shows whether a few clips carry the errors. |
| `PER_UTTERANCE_WER_DEFINITION` | Distribution of per-utterance word error rates under the named policy. The micro-average is a separate number. A mean of rates hides a catastrophic utterance, so both are reported. Utterances without a defined rate stay in n_total. |
| `POPULATION_DEFINITION` | n_with_measure counts outcomes, or samples where the metric says so, that possess the measure. n_total counts the measured population, including failures. Percentiles are conditional on n_with_measure. An empty sample is an absent percentile, not zero. Neither count is omitted. |
| `PRECISION_RECORD_DEFINITION` | precision is recorded under the NVIDIA names FP32, FP16, FP8, and INT8, joined with + when mixed, plus an optional tf32 flag. It is shown beside a comparison and is not a comparison key. No further precision rule is applied. |
| `PREFIX_VIOLATION_DEFINITION` | Count of prefix checks that fail, with no normalization. Each recorded interim is checked against the next interim, and each recorded interim is checked against the final. One interim can contribute twice. An interim count without interim text is not this measure. |
| `PRODUCTIVE_DEFINITION` | A measured session that was configured, received a non-empty final transcript, and was not timed out and not errored. |
| `REALTIME_PACING_SCHEDULE` | absolute_from_stream_start |
| `REALTIME_PACING_SCHEDULE_DEFINITION` | realtime-ws paces against an absolute schedule from stream start, with either client: stream start is taken after the cohort barrier release and, for lifecycles that send the start commit first (full, disconnect, abort), after that commit; chunk i is sent no earlier than stream start plus i times chunk_ms plus the duration of chunk i; the final commit is sent immediately after the last chunk. Before measurement semantics 7 the aiohttp client slept chunk_ms after every chunk, the last included, so its finalization included one client sleep. |
| `RESPONSE_LATENCY_CLOCK` | client_monotonic/latest_audio_append_to_nonempty_transcription_delta |
| `RESPONSE_LATENCY_DEFINITION` | Seconds from the most recent audio transmitted to each non-empty interim, on one client monotonic clock. One sample per response, not per stream. Not TTFS. Client and server clocks are never subtracted. |
| `REVISION_RATE_DEFINITION` | Revised whitespace tokens divided by newly emitted whitespace tokens. The first interim contributes every token; each later interim contributes only tokens past the common token prefix of the previous interim. A revised token falls outside the common token prefix of the following interim, or of the final for the last interim. Not a word error rate. Cross-cadence transcript agreement is not this metric and is not a pass condition. |
| `RIVA_CLIENT_COMPAT_CLOCK` | client_monotonic/response_i_minus_chunk_i |
| `RIVA_CLIENT_COMPAT_DEFINITION` | Labelled Riva client compat only. Receive time of response i minus send time of chunk i, for every chunk i. Valid when the response count equals the chunk count or the chunk count plus one; the trailing extra response is ignored, as riva_streaming_asr_client does. Any other count makes the session, and so the statistic, invalid. An adapter may omit a protocol event from those lists before pairing. Not applicable when the workload is not paced: riva_streaming_asr_client prints latency only under --simulate_realtime. Not a headline. Not frontier lag, not finalization, and not TTFS. |
| `RIVA_CLIENT_COMPAT_INVALID_REASON` | response_count_not_chunks_or_chunks_plus_one |
| `RIVA_CLIENT_COMPAT_LABEL` | Riva client compat |
| `RIVA_CLIENT_COMPAT_NOT_PACED_REASON` | pacing_disabled |
| `RIVA_CLIENT_COMPAT_SPLIT_DEFINITION` | The riva_client_compat_s pairs, split by whether response i carried a result with is_final true (final) or not (intermediate), as riva_streaming_asr_client splits its intermediate and final latency lists. Same validity as the pooled statistic. Unavailable when the adapter did not record one final flag per response. The final side is NVIDIA's "final latency" by code, not finalization_s: when the final rides the trailing extra response it is ignored, as the client ignores it, so this side often holds no real final. finalization_s (last audio sent to final) is the asrbench measure of finalization and is never substituted here. |
| `RIVA_CLIENT_COMPAT_SPLIT_UNAVAILABLE_REASON` | response_final_flags_absent |
| `RIVA_CLIENT_COMPAT_UNAVAILABLE_REASON` | chunk_or_response_times_absent |
| `RIVA_OFFLINE_RECOGNIZE_DEFINITION` | In offline mode riva-grpc sends the whole clip in one unary Recognize, as riva_asr_client does. First and last audio sent are both the call start and the final is the response, so finalization_s is that client's per-request latency and TTFS is empty. Lanes are requests kept in flight. aggregate_rtfx is offered audio over the trial span, the analogue of the client's throughput RTFX, biased low: the asrbench span also covers each session's channel open and GetRivaSpeechRecognitionConfig call and the lane barrier, which riva_asr_client does once before its timer starts. offline_rtfx counts productive audio only. word_latency_s is not_applicable offline. The client sums the server's audio_processed; asrbench uses the clip duration, keeps the server value as server_audio_processed_s residue, and reports server_audio_rtfx beside it (SERVER_AUDIO_RTFX_DEFINITION). |
| `RIVA_PACING_SCHEDULE` | absolute_from_stream_start |
| `RIVA_PACING_SCHEDULE_DEFINITION` | riva-grpc paces against an absolute schedule from stream start, as riva_streaming_asr_client does: chunk i is sent no earlier than stream start plus i times chunk_ms plus the duration of chunk i, so audio is never sent before it would have been recorded and a late wake-up does not delay every later chunk. Here stream start is taken after the config write and the cohort barrier release, not before the config write as in the NVIDIA client, so chunk 0 waits its own duration from that point. |
| `RTFX_VALIDITY_NOT_APPLICABLE` | not_this_mode |
| `RTFX_VALIDITY_PACED` | paced |
| `RTFX_VALIDITY_PACING_DISABLED` | pacing_disabled |
| `RTFX_VALIDITY_PACING_LAGGED` | pacing_lagged |
| `RTFX_VALIDITY_SIMULATED` | simulated |
| `RTFX_VALIDITY_UNPACED` | unpaced |
| `RTFX_VALIDITY_UNQUALIFIED` | pacing_fidelity_unavailable |
| `RUNNER_HANG_GUARD_DEFINITION` | The runner hang guard waits the handshake bound, plus one timeout_s for the cohort barrier, plus one timeout_s for the final, plus the clip duration when pacing, plus 0.25 seconds. The handshake bound is timeout_s, or the larger of timeout_s and session_ack_grace_s when realtime-ws runs with session_ack none. realtime-ws may spend the handshake bound waiting for session.updated or a rejection and timeout_s again waiting for the final, and a peer may spend timeout_s at the barrier on the slowest handshake. The adapter owns each timeout_s and may return a partial outcome. The guard replaces the outcome only when the adapter does not return. |
| `SCHEMA_VERSION` | asrbench-receipt/9 |
| `SDI_DEFINITION` | Alignment substitutions, deletions, and insertions counted separately from deletions_from_missing_transcript. The backtrace is deterministic: on a cost tie it prefers a substitution, then a deletion, then an insertion. |
| `SERVER_AUDIO_RTFX_CLOCK` | client_monotonic/benchmark_wall_span |
| `SERVER_AUDIO_RTFX_DEFINITION` | Offline only. Sum over completed requests of the server's audio_processed on the last result of each response, divided by the benchmark wall span: riva_asr_client's throughput numerator. gap_vs_clip is server audio over completed clip audio minus one. mismatch is true when the absolute gap exceeds SERVER_AUDIO_RTFX_MISMATCH_TOLERANCE, meaning the server counted a different amount of audio than the clip holds. Unavailable when a completed request carried no audio_processed. Not applicable in streaming mode. |
| `SERVER_AUDIO_RTFX_MISMATCH_TOLERANCE` | 0.005 |
| `SERVER_AUDIO_RTFX_UNAVAILABLE_REASON` | server_audio_processed_absent |
| `STEADY_INTERVAL_DEFINITION` | Sustainability over a declared steady interval of the cell. Unevaluable until outcomes carry that interval. Fail-closed: the clause does not pass. |
| `STEADY_INTERVAL_UNAVAILABLE_REASON` | steady_interval_not_in_outcome |
| `STREAMING_RTFX_CLOCK` | client_monotonic/cell_wall_span |
| `STREAMING_RTFX_DEFINITION` | Successfully transcribed audio seconds divided by the wall-clock span of the measured cell, warmup excluded from the span. Under real-time pacing this tracks stream count: it is a concurrency measure, not a speedup and not an inference-speed number. The numerator is productive audio only. Without a client send trace the ratio is unqualified, because pacing fidelity is what says the client actually paced. |
| `SUSTAINABILITY_COMPLETION_FRACTION` | completion_fraction |
| `SUSTAINABILITY_STEADY_INTERVAL` | steady_interval |
| `SUSTAINED_STREAMS_DEFINITION` | Largest offered concurrency at which the full pass conjunction still holds. One cell reports its offered lanes and whether its conjunction passed. It does not invent a sweep maximum. A sweep projection may take the maximum passing lanes across receipts that share an operating point aside from lane count. |
| `SUSTAINED_STREAMS_UNAVAILABLE_REASON` | single_cell_cannot_identify_the_largest_passing_concurrency |
| `TTFS_CLOCK` | client_monotonic/first_audio_append_to_nonempty_transcription_delta |
| `TTFS_DEFINITION` | Seconds from the first audio sample transmitted to the first non-empty partial, on one client monotonic clock. Connection, configuration, and admission wait are not included. Under riva-grpc real-time pacing the first chunk is sent one chunk after the schedule origin, once that chunk could have been captured, so TTFS starts after that wait, as riva_streaming_asr_client's first send does. A session with no non-empty partial stays in n_total and is absent from n_with_measure. This is not a vendor response latency and not vLLM TTFT. |
| `VLLM_FORMAT_NOTE` | Shaped like a vLLM serving-benchmark summary so a serving engineer can read the counts. ttfs_s is this project's time to first non-empty partial. response_latency_s is per response. e2e_rtfx is offered audio divided by first-audio-to-final. None of these is vLLM TTFT, and none is a vendor per-chunk latency. riva_client_compat_s is the labelled chunk-i/response-i Riva client compat statistic and is not a headline. |
| `WARN_ONLY_COMPARISON_DEFINITION` | Warn-only mismatches are recorded and do not refuse: target.model, transport_options, batch_size, max_num_seqs, gpu_memory_utilization, CUDA version, torch version, GPU driver version, client_location, Python version, asrbench git commit and dirty bit, endpoint_url, tls_verify, auth_env, package version, lookahead identity policy, client CPU, host, probe status, and channel_options. channel_options are keepalive and maximum message size. A checkpoint whose source is unverified is flagged and does not by itself refuse when the declared checkpoint matches. |
| `WER_DEFINITION` | Word error rate (substitutions + alignment deletions + insertions + deletions_from_missing_transcript) / reference words, micro-averaged, under the named normalization policy. A session with a reference and no transcript stays in the denominator as deletions_from_missing_transcript and is not an alignment deletion. n_failed counts those sessions. A received empty transcript is an empty hypothesis and its deletions are alignment deletions. A session with no reference stays in n_total and is absent from n_with_measure. Undefined when the reference-word denominator is zero and any edit remains. |
| `WORD_LATENCY_CLOCK` | client_monotonic/final_receive_minus_word_end |
| `WORD_LATENCY_DEFINITION` | Client-monotonic time of the final that carried the word, minus the audio clock origin (AUDIO_CLOCK_ORIGIN_DEFINITION) plus word.end_time in seconds on the paced audio clock. Requires enable_word_time_offsets. Negatives are kept. Unavailable when word end times were not recorded. Not applicable in offline mode: there is no paced audio clock. |
| `WORD_LATENCY_UNAVAILABLE_REASON` | word_time_offsets_not_recorded |

## Mock preset receipt shape

Types are taken from one run of `presets/mock-streaming.json`
with injected hardware and a scripted cell span. A repeated
object is named once and then cited by path.

- `schema_version`: string
- `run_id`: string
- `started_at`: string
- `finished_at`: string
- `definitions`: object of emitted constants quoted above
- `resolved_config`: object
  - `workload`: object
    - `clip`: object
      - `id`: string
      - `generator`: string
      - `duration_s`: float
      - `sample_rate`: int
      - `digest`: string
      - `path`: null
      - `licence`: string
      - `attribution`: string
      - `note`: string
    - `reference_transcript`: string
    - `manifest`: object
      - `path`: null
      - `id`: null
      - `digest`: null
      - `language`: null
      - `clip_count`: null
      - `total_duration_s`: null
      - `assignment`: string
    - `audio_condition`: string
    - `mode`: string
    - `pacing`: bool
    - `chunk_ms`: int
    - `cadence_ms`: int
    - `lookahead_frames`: int
    - `lookahead_ms_label`: float
    - `att_context_right`: null
    - `lanes`: int
    - `rate_rps`: null
    - `iterations`: int
    - `warmup`: int
    - `trials`: int
    - `timeout_s`: float
    - `seed`: int
    - `language`: string
    - `punctuation`: bool
    - `diarization`: bool
    - `interim_results`: bool
    - `decoder`: null
    - `language_model`: null
    - `enable_word_time_offsets`: bool
    - `transcript_policy`: string
    - `population`: list[object]
      - item: object
        - `lanes`: int
        - `cadence_ms`: int
        - `lookahead_frames`: int
        - `lookahead_ms_label`: float
        - `att_context_right`: null
    - `iterations_per_stream`: null
    - `correctness_streams`: list
    - `performance_streams`: list
    - `end_signal_delay_ms`: null
    - `restart_gap_ticks`: null
    - `phase_seed`: null
    - `ramp_s`: null
    - `window_s`: null
    - `tail_s`: null
  - `target`: object
    - `endpoint_url`: string
    - `transport`: string
    - `model`: string
    - `auth_env`: string
    - `tls_verify`: bool
    - `transport_options`: object
      - `interim_every_chunks`: int
      - `transcript`: string
    - `channel_options`: object
    - `server_version`: null
    - `server_gpu_name`: null
    - `server_gpu_count`: null
    - `server_gpu_memory_mib`: null
    - `server_driver_version`: null
    - `checkpoint_id`: null
    - `checkpoint_revision`: null
    - `checkpoint_source`: string
    - `engine_name`: null
    - `engine_version`: null
    - `nim_profile_id`: null
    - `nim_model_url`: null
    - `nim_tags_selector`: null
    - `precision`: null
    - `tf32`: null
    - `batch_size`: null
    - `max_num_seqs`: null
    - `gpu_memory_utilization`: null
    - `cuda_version`: null
    - `torch_version`: null
    - `client_location`: null
  - `run`: object
    - `output_path`: string
    - `verbosity`: int
    - `profiler`: null
    - `percentile_method`: string
    - `lookahead_identity_policy`: string
    - `pass_policy`: object
      - `admission_fraction_min`: float
      - `first_partial_presence_min`: float
      - `latency_metric`: string
      - `latency_percentile`: float
      - `latency_slo_s`: float
      - `sustainability_policy`: string
      - `sustainability_min`: float
      - `accuracy_tolerance`: float
      - `normalization_policy`: string
      - `corpus_normalizer`: string
    - `emit_tsv`: bool
- `reproduction`: object
  - `overrides`: list
- `secrets`: list[object]
  - item: object
    - `name`: string
    - `set`: bool
- `fingerprints`: object
  - `workload`: string
  - `observation`: string
- `identity`: object
  - `target`: object
    - `checkpoint`: object
      - `id`: null
      - `revision`: null
      - `source`: string
  - `software`: object
    - `measurement_semantics_version`: string
    - `normalization_policy`: string
    - `package`: string
    - `percentile_method`: string
    - `schema_version`: string
  - `hardware`: object
    - `gpu_count`: null
    - `gpu_identity_source`: string
    - `gpu_memory_mib`: null
    - `gpu_name`: null
  - `warn`: object
    - `architecture`: string
    - `auth_env`: string
    - `cpu_model`: string
    - `driver_version`: null
    - `driver_version_source`: string
    - `endpoint_url`: string
    - `git_commit`: string
    - `git_dirty`: bool
    - `hostname`: string
    - `lookahead_identity_policy`: string
    - `logical_cpu_count`: int
    - `package_version`: string
    - `batch_size`: null
    - `channel_options`: object
    - `client_location`: null
    - `cuda_version`: null
    - `gpu_memory_utilization`: null
    - `max_num_seqs`: null
    - `model`: string
    - `probe_status`: string
    - `torch_version`: null
    - `transport_options`: object
      - `interim_every_chunks`: int
      - `transcript`: string
    - `python_version`: string
    - `system`: string
    - `tls_verify`: bool
  - `recorded`: object
    - `adapter`: string
    - `comparison_axis`: string
    - `engine`: object
      - `name`: null
      - `transport`: string
      - `version`: null
    - `nim`: object
      - `model_url`: null
      - `profile_id`: null
      - `tags_selector`: null
    - `precision`: null
    - `server_version`: null
    - `tf32`: null
- `probe`: object
  - `hardware`: object
    - `architecture`: string
    - `collected_at`: string
    - `cpu_model`: string
    - `driver_version`: null
    - `gpu_count`: null
    - `gpu_memory_mib`: null
    - `gpu_name`: null
    - `gpu_uuids`: list
    - `hostname`: string
    - `logical_cpu_count`: int
    - `probe_name`: string
    - `probe_status`: string
    - `system`: string
  - `software`: object
    - `git_available`: bool
    - `git_commit`: string
    - `git_dirty`: bool
- `comparison_key`: string
- `dataset`: object
  - `clip_id`: string
  - `clip_digest`: string
  - `digest_covers`: string
  - `generator`: string
  - `duration_s`: float
  - `sample_rate`: int
  - `licence`: string
  - `attribution`: string
  - `note`: string
  - `materialized_path`: string
  - `reference_transcript`: string
- `audio_denominators`: object
  - `definition`: string
  - `attempted_audio_s`: float
  - `successful_audio_s`: float
  - `warmup_excluded_sessions`: int
- `lookahead`: object
  - `policy`: string
  - `frames`: int
  - `att_context_right`: null
  - `frames_source`: string
  - `millisecond_label`: float
  - `server_reported_frames`: null
  - `definition`: string
- `trials`: list[object]
  - item: object
    - `trial_index`: int
    - `warmup_excluded`: int
    - `cell_wall_span_s`: float
    - `cell_window_s`: null
    - `outcomes`: list[object]
      - item: object
        - `label`: string
        - `lifecycle`: string
        - `clip_name`: string
        - `chunk_ms`: int
        - `audio_duration_s`: float
        - `connected`: bool
        - `configured`: bool
        - `interim_count`: int
        - `transcript`: string
        - `protocol_errors`: list
        - `ttfs_s`: float
        - `final_latency_s`: float
        - `response_latencies_s`: list[float]
        - `latency_clock`: string
        - `response_latency_clock`: string
        - `protocol_extras`: object
          - `adapter`: string
          - `markers`: object
            - `cohort_label`: string
        - `interim_texts`: list[string]
        - `timed_out`: bool
        - `error_code`: null
        - `terminal_status`: string
        - `error_detail`: null
        - `final_latency_clock`: string
        - `entry_index`: int
        - `cadence_ms`: int
        - `lookahead_frames`: int
        - `first_audio_sent_s`: float
        - `last_audio_sent_s`: float
        - `final_received_s`: float
        - `audio_progress`: null
        - `word_timings`: null
        - `chunk_send_times_s`: null
        - `response_receive_times_s`: null
        - `response_final_flags`: null
        - `audio_clock_origin_s`: null
        - `runner_started_s`: null
        - `runner_ended_s`: null
        - `chunk_scheduled_times_s`: null
        - `end_signal_scheduled_s`: null
        - `end_signal_sent_s`: null
        - `text_event_times_s`: null
        - `text_event_texts`: null
    - `warmup_outcomes`: list[object] (same item shape as outcomes)
    - `reduction`: object
      - `counts`: object
        - `definition`: string
        - `attempted`: int
        - `admitted`: int
        - `completed`: int
        - `productive`: int
        - `errored`: int
        - `timed_out`: int
        - `no_first_partial`: int
        - `lane_unavailable`: int
        - `warmup_excluded`: int
      - `ttfs_s`: object
        - `name`: string
        - `clock`: string
        - `clock_attribution`: string
        - `clock_matches_native`: bool
        - `definition`: string
        - `unit`: string
        - `percentile_method`: string
        - `availability`: string
        - `mean`: float
        - `minimum`: float
        - `maximum`: float
        - `p50`: float
        - `p90`: float
        - `p95`: float
        - `p99`: float
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `population_definition`: string
      - `response_latency_s`: same shape as `trials[].reduction.ttfs_s`
      - `finalization_s`: same shape as `trials[].reduction.ttfs_s`
      - `e2e_rtfx`: same shape as `trials[].reduction.ttfs_s`
      - `frontier_rtfx`: object
        - `name`: string
        - `clock`: string
        - `definition`: string
        - `percentile_method`: string
        - `availability`: string
        - `reason`: string
        - `unit`: string
        - `mean`: null
        - `minimum`: null
        - `maximum`: null
        - `p50`: null
        - `p90`: null
        - `p95`: null
        - `p99`: null
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `n_invalid_sessions`: int
        - `n_unavailable_sessions`: int
        - `population_definition`: string
        - `published`: bool
      - `frontier_lag_s`: object
        - `name`: string
        - `clock`: string
        - `clock_attribution`: string
        - `clock_matches_native`: bool
        - `definition`: string
        - `unit`: string
        - `percentile_method`: string
        - `availability`: string
        - `reason`: string
        - `mean`: null
        - `minimum`: null
        - `maximum`: null
        - `p50`: null
        - `p90`: null
        - `p95`: null
        - `p99`: null
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `n_unavailable_sessions`: int
        - `population_definition`: string
        - `audio_clock_origin`: object
          - `first_send_minus_first_chunk`: int
        - `audio_clock_origin_definition`: string
      - `word_latency_s`: same shape as `trials[].reduction.frontier_lag_s`
      - `aggregate_rtfx`: object
        - `name`: string
        - `availability`: string
        - `reason`: null
        - `value`: float
        - `offered_audio_s`: float
        - `successful_audio_s`: float
        - `benchmark_span_s`: float
        - `clock`: string
        - `definition`: string
      - `riva_client_compat_s`: object
        - `name`: string
        - `label`: string
        - `clock`: string
        - `definition`: string
        - `percentile_method`: string
        - `availability`: string
        - `reason`: string
        - `unit`: string
        - `mean`: null
        - `minimum`: null
        - `maximum`: null
        - `p50`: null
        - `p90`: null
        - `p95`: null
        - `p99`: null
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `n_invalid_sessions`: int
        - `n_unavailable_sessions`: int
        - `n_trailing_extra_ignored`: int
        - `population_definition`: string
      - `riva_client_compat_intermediate_s`: same shape as `trials[].reduction.riva_client_compat_s`
      - `riva_client_compat_final_s`: same shape as `trials[].reduction.riva_client_compat_s`
      - `chunk_latency_s`: object
        - `name`: string
        - `label`: string
        - `clock`: string
        - `definition`: string
        - `percentile_method`: string
        - `availability`: string
        - `reason`: string
        - `coverage_source`: null
        - `unit`: string
        - `mean`: null
        - `minimum`: null
        - `maximum`: null
        - `p50`: null
        - `p90`: null
        - `p95`: null
        - `p99`: null
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `n_sessions_by_coverage`: object
          - `audio_processed`: int
          - `send_watermark`: int
          - `final_only`: int
          - `no_responses`: int
          - `unavailable`: int
        - `n_chunks`: int
        - `n_chunks_uncovered`: int
        - `n_chunks_covered_by_final`: int
        - `n_responses`: int
        - `n_bursts`: int
        - `n_text_repeats`: int
        - `n_sessions_final_flags_inferred`: int
        - `final_flags_inferred_definition`: string
        - `population_definition`: string
      - `server_audio_rtfx`: object
        - `name`: string
        - `clock`: string
        - `definition`: string
        - `availability`: string
        - `reason`: string
        - `value`: null
        - `server_audio_s`: null
        - `clip_audio_s`: null
        - `gap_vs_clip`: null
        - `mismatch`: null
        - `mismatch_tolerance`: float
        - `n_completed`: int
        - `n_without_server_audio`: int
        - `benchmark_span_s`: float
      - `pacing_fidelity`: object
        - `name`: string
        - `availability`: string
        - `reason`: string
        - `validity`: string
        - `clock`: string
        - `definition`: string
        - `tolerance_definition`: string
        - `tolerance_s`: null
        - `audio_clock_origin`: object
          - `first_send_minus_first_chunk`: int
        - `percentile_method`: string
        - `unit`: string
        - `lag_s`: object
          - `mean`: null
          - `minimum`: null
          - `maximum`: null
          - `p50`: null
          - `p90`: null
          - `p95`: null
          - `p99`: null
        - `max_session_lag_s`: null
        - `n_with_measure`: int
        - `n_total`: int
        - `n_samples`: int
        - `population_definition`: string
      - `achieved_concurrency`: object
        - `name`: string
        - `clock`: string
        - `definition`: string
        - `offered_lanes`: int
        - `window_s`: null
        - `mean`: null
        - `peak`: null
        - `full_fraction`: null
        - `n_with_interval`: int
        - `n_without_interval`: int
        - `n_total`: int
        - `population_definition`: string
        - `availability`: string
        - `reason`: string
      - `wer`: object
        - `policy`: string
        - `definition`: string
        - `normalization_definition`: string
        - `availability`: string
        - `reason`: null
        - `micro_wer`: float
        - `micro_cer`: float
        - `cer_definition`: string
        - `sdi_definition`: string
        - `substitutions`: int
        - `deletions`: int
        - `deletions_from_missing_transcript`: int
        - `n_failed`: int
        - `chars_from_missing_transcript`: int
        - `insertions`: int
        - `reference_tokens`: int
        - `hypothesis_tokens`: int
        - `reference_chars`: int
        - `n_with_measure`: int
        - `n_total`: int
        - `per_utterance_wer`: object
          - `name`: string
          - `definition`: string
          - `percentile_method`: string
          - `availability`: string
          - `mean`: float
          - `p50`: float
          - `p90`: float
          - `p95`: float
          - `p99`: float
          - `n_with_measure`: int
          - `n_total`: int
          - `population_definition`: string
        - `utterances`: list[object]
          - item: object
            - `label`: string
            - `scored`: bool
            - `reason`: null
            - `wer`: float
            - `cer`: float
            - `substitutions`: int
            - `deletions`: int
            - `insertions`: int
            - `reference_tokens`: int
            - `deletions_from_missing_transcript`: int
      - `streaming_rtfx`: object
        - `name`: string
        - `availability`: string
        - `reason`: null
        - `value`: float
        - `successful_audio_s`: float
        - `attempted_audio_s`: float
        - `cell_wall_span_s`: float
        - `span_pooling`: string
        - `clock`: string
        - `definition`: string
        - `pacing`: bool
        - `validity`: string
      - `offline_rtfx`: object
        - `name`: string
        - `availability`: string
        - `reason`: string
        - `value`: null
        - `successful_audio_s`: float
        - `attempted_audio_s`: float
        - `cell_wall_span_s`: float
        - `span_pooling`: string
        - `clock`: string
        - `definition`: string
        - `pacing`: bool
        - `validity`: string
      - `stability`: object
        - `prefix_violations`: object
          - `availability`: string
          - `reason`: null
          - `count`: int
          - `pairs_checked`: int
          - `final_checked`: bool
          - `definition`: string
        - `revision_rate`: object
          - `availability`: string
          - `reason`: null
          - `rate`: float
          - `revised_tokens`: int
          - `emitted_tokens`: int
          - `definition`: string
      - `goodput`: object
        - `name`: string
        - `definition`: string
        - `n_total`: int
        - `cell_wall_span_s`: float
        - `availability`: string
        - `reason`: null
        - `streams_meeting_slo`: int
        - `per_second`: float
      - `sustained_streams_at_slo`: object
        - `name`: string
        - `availability`: string
        - `reason`: string
        - `definition`: string
        - `offered_lanes`: int
        - `cell_conjunction_passed`: bool
        - `clock`: string
      - `unavailable`: list[object]
        - item: object
          - `name`: string
          - `availability`: string
          - `reason`: string
          - `clock`: string
          - `definition`: string
      - `conjunction`: object
        - `definition`: string
        - `passed`: bool
        - `failed_clauses`: list
        - `unevaluable_clauses`: list
        - `clauses`: list[object]
          - item: object
            - `name`: string
            - `status`: string
            - `observed`: float
            - `threshold`: float
            - `detail`: string
      - `audio`: object
        - `definition`: string
        - `attempted_audio_s`: float
        - `successful_audio_s`: float
        - `productive_definition`: string
- `summary`: object
  - `n_trials`: int
  - `conjunction_passed`: bool
  - `failed_clauses`: list
  - `unevaluable_clauses`: list
  - `across_trials`: object
    - `ttfs_p50_s`: object
      - `values`: list[float]
      - `mean`: float
      - `minimum`: float
      - `maximum`: float
      - `n_trials`: int
      - `n_trials_with_measure`: int
    - `ttfs_p99_s`: same shape as `summary.across_trials.ttfs_p50_s`
    - `response_latency_p50_s`: same shape as `summary.across_trials.ttfs_p50_s`
    - `response_latency_p99_s`: same shape as `summary.across_trials.ttfs_p50_s`
    - `finalization_p50_s`: same shape as `summary.across_trials.ttfs_p50_s`
    - `chunk_latency_p50_s`: object
      - `values`: list[null]
      - `mean`: null
      - `minimum`: null
      - `maximum`: null
      - `n_trials`: int
      - `n_trials_with_measure`: int
    - `chunk_latency_p99_s`: same shape as `summary.across_trials.chunk_latency_p50_s`
    - `e2e_rtfx_mean`: same shape as `summary.across_trials.ttfs_p50_s`
    - `aggregate_rtfx`: same shape as `summary.across_trials.ttfs_p50_s`
    - `micro_wer`: same shape as `summary.across_trials.ttfs_p50_s`
    - `streaming_rtfx`: same shape as `summary.across_trials.ttfs_p50_s`
    - `offline_rtfx`: same shape as `summary.across_trials.chunk_latency_p50_s`
    - `goodput_per_second`: same shape as `summary.across_trials.ttfs_p50_s`
    - `achieved_concurrency_mean`: same shape as `summary.across_trials.chunk_latency_p50_s`
  - `pooled`: same shape as `trials[].reduction`

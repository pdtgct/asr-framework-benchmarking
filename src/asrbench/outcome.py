"""The request and outcome shapes every transport adapter speaks.

These mirror vLLM's ``RequestFuncInput`` / ``RequestFuncOutput`` pair
(``vllm/benchmarks/lib/endpoint_request_func.py``): one frozen description
of the work offered, one mutable record of what was observed. Adapters own
the protocol; everything downstream of an adapter sees only these two.

Every duration here is **seconds**, and every latency is client-observed on
a monotonic clock. The clock a value was taken on travels with the outcome
in :attr:`SessionOutcome.latency_clock` and
:attr:`SessionOutcome.response_latency_clock` rather than being implied by
the field name, so two receipts measured differently cannot be pooled by
accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

#: Interval from the first audio sample transmitted to the first non-empty
#: interim response. The name is emitted into every artifact.
NATIVE_LATENCY_CLOCK = (
    "client_monotonic/first_audio_append_to_nonempty_transcription_delta"
)
#: Interval from the most recent audio transmitted to each non-empty interim
#: response. Distinct from the above, and not interchangeable with a
#: server-reported response latency.
RESPONSE_LATENCY_CLOCK = (
    "client_monotonic/latest_audio_append_to_nonempty_transcription_delta"
)
#: Interval from the last audio sample sent to the final result received.
FINALIZATION_CLOCK = (
    "client_monotonic/last_audio_sample_sent_to_final_result_received"
)
#: Interval from when the end signal was due to the last transcript event:
#: ``input_audio_buffer.commit {final: true}`` to ``transcription.done`` on
#: ``realtime-ws``, the half-close to the stream's last response on
#: ``riva-grpc``. The end signal is due ``end_signal_delay_ms`` after the
#: last chunk was due. Only the lane engine records it.
END_SIGNAL_CLOCK = "client_monotonic/end_signal_sent_to_last_transcript_event"


class AudioProgressSample(TypedDict):
    """One ``audio_processed`` observation on the client clock.

    Times are seconds. ``received_s`` and ``audio_sent_s`` share the
    client's monotonic clock. ``audio_sent_s`` is the audio duration
    sent by the time the response arrived, not a wall time.
    """

    audio_processed_s: float
    received_s: float
    audio_sent_s: float


class WordTimingSample(TypedDict):
    """One word end on the audio clock and the final that carried it.

    ``end_time_s`` is seconds from the start of the audio.
    ``final_received_s`` is client-monotonic.
    """

    end_time_s: float
    final_received_s: float


@dataclass(frozen=True)
class SessionRequest:
    """One streaming session's offered work, complete and ambient-free.

    Every field an adapter needs is present here; an adapter that reaches
    for process state, environment, or a parsed CLI namespace has escaped
    the contract and makes the run unreproducible from its receipt.
    """

    #: Fully-qualified transport endpoint, e.g. ``ws://host:port/v1/realtime``.
    endpoint_url: str
    #: Model name offered to the server at session configuration.
    model: str
    #: Source clip; mono PCM16 at :attr:`sample_rate_hertz`.
    clip_path: Path
    #: Identifies this session among its concurrent peers.
    label: str
    #: Audio carried per transmitted piece.
    chunk_ms: int
    #: Requested server emission cadence; ``None`` leaves the server default.
    cadence_ms: int | None
    #: Bound on both session configuration and transcript completion.
    timeout_s: float
    #: Realtime WebSocket lifecycle probe, such as ``full``. Not a workload
    #: knob and not :attr:`workload_mode`. See the module note in
    #: ``asrbench.adapters.realtime_ws``. gRPC does not read it.
    lifecycle: str
    #: Transmit in real time (one ``chunk_ms`` of audio per ``chunk_ms``)
    #: rather than as fast as the transport accepts.
    pace: bool
    #: Language requested from the server. ``None`` means unspecified.
    language: str | None = None
    #: Ask the server to punctuate.
    punctuation: bool = False
    #: Ask the server to diarize.
    diarization: bool = False
    #: Ask the server for interim hypotheses.
    interim_results: bool = True
    #: Ask the server for word end offsets. A workload comparison key.
    enable_word_time_offsets: bool = False
    #: Transcript shape requested from the server.
    transcript_policy: str = "final-and-interims"
    #: Client-declared lookahead for this session, in frames.
    lookahead_frames: int | None = None
    #: Workload mode, ``streaming`` or ``offline``. Distinct from
    #: :attr:`lifecycle`, which is the realtime lifecycle probe.
    workload_mode: str = "streaming"
    #: Rate of ``clip_path`` and of the audio on the wire. The adapter
    #: declares it to the server; it never resamples.
    sample_rate_hertz: int = 16_000
    #: When set, the end signal is due this long after the last chunk was
    #: due, and the final latency is on :data:`END_SIGNAL_CLOCK`.
    end_signal_delay_ms: int | None = None
    #: When set, the scheduled stream start on the client monotonic clock:
    #: chunk ``i`` is due at this time plus ``i * chunk_ms`` plus its own
    #: duration. The runner places it on the lane's grid of ticks.
    stream_start_s: float | None = None


@dataclass
class SessionOutcome:
    """What one streaming session was observed to do.

    Mutable because an adapter fills it in as events arrive. Anything the
    adapter observed that this shape does not name goes in
    :attr:`protocol_extras` rather than being dropped — a protocol residue
    that is not represented here cannot be recovered later.
    """

    #: Echoed from the request so an outcome is self-identifying.
    label: str
    #: Realtime lifecycle probe echoed from the request, not workload mode.
    lifecycle: str
    clip_name: str
    chunk_ms: int
    #: Duration of the source clip, not of the session.
    audio_duration_s: float

    #: The server acknowledged that the session exists.
    connected: bool = False
    #: The server accepted the session configuration. For protocols that
    #: gate admission on configuration, this is the admission boundary.
    configured: bool = False
    #: Every interim response observed, including empty ones. Empty interims
    #: are excluded from :attr:`response_latencies_s` but counted here.
    interim_count: int = 0
    #: The final transcript; ``None`` when none was ever received, which is
    #: distinct from a received-but-empty transcript.
    transcript: str | None = None
    #: Protocol-level errors reported by the server, verbatim.
    protocol_errors: list[dict[str, Any]] = field(default_factory=list)

    #: Time to first speech, on :data:`NATIVE_LATENCY_CLOCK`.
    ttfs_s: float | None = None
    #: Final commit to completed transcript.
    final_latency_s: float | None = None
    #: Per-interim latency, on :data:`RESPONSE_LATENCY_CLOCK`.
    response_latencies_s: list[float] = field(default_factory=list)
    latency_clock: str = ""
    response_latency_clock: str = ""

    #: Protocol-specific residue, in observation order.
    protocol_extras: dict[str, Any] = field(default_factory=dict)

    #: Cumulative interim hypotheses in arrival order. ``None`` means the
    #: adapter did not record them — distinct from an empty list, which
    #: means it recorded that no interim text was emitted. Prefix
    #: violations cannot be computed from :attr:`interim_count` alone.
    interim_texts: list[str] | None = None
    #: Set when the adapter itself decided the session timed out. Reducers
    #: read this field. A protocol that also stores the flag under
    #: ``protocol_extras`` must copy it here; the extra is residue.
    timed_out: bool = False
    #: Public protocol error code, when the server named one.
    error_code: str | None = None
    #: Adapter-supplied terminal label, such as ``lane_unavailable``.
    #: Outcome accounting is derived from the fields above; this label is
    #: recorded, and a count is taken when it says the lane was unavailable.
    terminal_status: str = ""
    #: Exception or timeout text. Reducers read this field. Protocol
    #: residue may still echo it under ``protocol_extras``.
    error_detail: str | None = None
    #: Clock for :attr:`final_latency_s`. Empty means the adapter did not
    #: name one; reducers then attribute :data:`FINALIZATION_CLOCK` and
    #: say they did so.
    final_latency_clock: str = ""
    #: Index into the workload population. The runner writes it. ``None``
    #: means the outcome was not produced by the runner.
    entry_index: int | None = None
    #: Cadence of that population entry, in milliseconds.
    cadence_ms: int | None = None
    #: Lookahead frame count of that population entry.
    lookahead_frames: int | None = None
    #: Client-monotonic time of the first audio sample sent.
    first_audio_sent_s: float | None = None
    #: Client-monotonic time of the last audio sample sent.
    last_audio_sent_s: float | None = None
    #: Client-monotonic time of the final result.
    final_received_s: float | None = None
    #: ``audio_processed`` samples in arrival order. ``None`` means the
    #: transport did not report the field. An empty list means it
    #: reported no samples.
    audio_progress: list[AudioProgressSample] | None = None
    #: Word end times. ``None`` means offsets were not recorded.
    word_timings: list[WordTimingSample] | None = None
    #: Client-monotonic send time of each audio chunk, in send order.
    chunk_send_times_s: list[float] | None = None
    #: Client-monotonic receive time of each streaming response.
    response_receive_times_s: list[float] | None = None
    #: One flag per entry of :attr:`response_receive_times_s`: whether
    #: that response carried a result with ``is_final`` true. ``None``
    #: means the adapter did not record it.
    response_final_flags: list[bool] | None = None
    #: Client-monotonic wall time of audio t=0: the paced schedule's
    #: origin, so audio offset ``a`` was capturable at origin + ``a``.
    #: ``None`` means the adapter did not record it; reducers then derive
    #: one and name the derivation. See
    #: :data:`asrbench.definitions.AUDIO_CLOCK_ORIGIN_DEFINITION`.
    audio_clock_origin_s: float | None = None
    #: Client-monotonic time just before the runner called the adapter.
    #: The runner writes it. ``None`` means the runner did not.
    runner_started_s: float | None = None
    #: Client-monotonic time just after the adapter returned or failed.
    runner_ended_s: float | None = None
    #: When each chunk was due, in send order. Delays count from these.
    chunk_scheduled_times_s: list[float] | None = None
    #: When the end signal was due, and when it was sent.
    end_signal_scheduled_s: float | None = None
    end_signal_sent_s: float | None = None
    #: Arrival of each event after which the stream's cumulative text is
    #: longer, and that cumulative text.
    text_event_times_s: list[float] | None = None
    text_event_texts: list[str] | None = None

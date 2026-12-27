"""Offline HTTP transcription against a scripted in-process server.

No network beyond the loopback interface and no secret. Needs the ``http``
extra for the client and the fake server.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("aiohttp")

import aiohttp

from asrbench.adapters import http_transcription
from asrbench.adapters.http_transcription import (
    HttpTranscriptionAdapter,
    status_name,
)
from asrbench.canonical import sha256_bytes
from asrbench.clips import pcm16_wav, silence_pcm16
from asrbench.config import ConfigError, resolve
from asrbench.identity import (
    FixedProbe,
    GitState,
    HardwareRecord,
    collect_hardware,
)
from asrbench.manifest import write_manifest
from asrbench.outcome import (
    FINALIZATION_CLOCK,
    SessionOutcome,
    SessionRequest,
)
from asrbench.runner import AdvancingClock, CohortBarrier, run_benchmark
from asrbench.spec import ResolvedConfig, TargetSpec
from tests.corpus_fixtures import tone_pcm, write_wav
from tests.http_fake import CORE_PATH, FRONTEND_PATH, FakeTranscription

_TOKEN_ENV = "ASRBENCH_TEST_HTTP_TOKEN"


def _wav(tmp_path: Path, duration_s: float, name: str = "clip.wav") -> Path:
    path = tmp_path / name
    path.write_bytes(pcm16_wav(silence_pcm16(duration_s)))
    return path


def _request(path: Path, **overrides: object) -> SessionRequest:
    values: dict[str, object] = {
        "endpoint_url": "http://127.0.0.1:9",
        "model": "ok",
        "clip_path": path,
        "label": "s",
        "chunk_ms": 160,
        "cadence_ms": None,
        "timeout_s": 5.0,
        "lifecycle": "full",
        "pace": False,
        "language": "en",
        "punctuation": False,
        "diarization": False,
        "interim_results": True,
        "workload_mode": "offline",
    }
    values.update(overrides)
    return SessionRequest(**values)  # type: ignore[arg-type]


def _target(origin: str, **options: object) -> TargetSpec:
    return TargetSpec(
        endpoint_url=origin,
        transport="http-transcription",
        model="ok",
        transport_options=options,
    )


async def _one(
    fake: FakeTranscription,
    tmp_path: Path,
    *,
    model: str = "ok",
    path: str = CORE_PATH,
    **overrides: object,
) -> SessionOutcome:
    origin = await fake.start()
    adapter = HttpTranscriptionAdapter.from_target(_target(origin, path=path))
    try:
        return await adapter.run(
            _request(_wav(tmp_path, 0.5), model=model, **overrides)
        )
    finally:
        await adapter.aclose()
        await fake.stop()


def _run(fake: FakeTranscription, tmp_path: Path, **kw: Any) -> SessionOutcome:
    return asyncio.run(_one(fake, tmp_path, **kw))


@pytest.mark.parametrize("path", [CORE_PATH, FRONTEND_PATH])
def test_a_clip_is_posted_as_one_multipart_file(
    tmp_path: Path, path: str
) -> None:
    fake = FakeTranscription(text="hello world")
    outcome = _run(fake, tmp_path, path=path)
    assert len(fake.requests) == 1
    sent = fake.requests[0]
    assert sent.path == path
    assert sent.fields == {
        "model": "ok",
        "language": "en",
        "response_format": "json",
        "stream": "false",
    }
    assert sent.file_name == "clip.wav"
    assert sent.file_type == "audio/wav"
    assert sent.wav_seconds() == pytest.approx(0.5)
    assert sent.accept == "application/json"
    assert sent.authorization is None
    assert outcome.terminal_status == "completed"
    assert outcome.transcript == "hello world"
    assert outcome.connected and outcome.configured
    assert outcome.audio_duration_s == 0.5
    assert outcome.error_code is None and not outcome.timed_out


def test_offline_timing_matches_the_unary_recognize_shape(
    tmp_path: Path,
) -> None:
    outcome = _run(FakeTranscription(), tmp_path)
    # First and last audio sent are the request start; the final is the
    # response; TTFS stays empty and there are no interims.
    assert outcome.first_audio_sent_s == outcome.last_audio_sent_s
    assert outcome.first_audio_sent_s is not None
    assert outcome.final_received_s is not None
    assert outcome.final_latency_s == pytest.approx(
        outcome.final_received_s - outcome.first_audio_sent_s
    )
    assert outcome.final_latency_s is not None
    assert outcome.final_latency_s > 0.0
    assert outcome.final_latency_clock == FINALIZATION_CLOCK
    assert outcome.ttfs_s is None
    assert outcome.interim_texts == []
    assert outcome.response_latencies_s == []
    assert outcome.protocol_extras["server_usage_audio_s"] == 3.0
    echo = outcome.protocol_extras["recognition_request"]
    assert echo["path"] == CORE_PATH and echo["stream"] is False


def test_streaming_mode_is_refused_without_a_request(tmp_path: Path) -> None:
    fake = FakeTranscription()
    outcome = _run(fake, tmp_path, workload_mode="streaming")
    assert fake.requests == []
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == "UNSUPPORTED"
    assert outcome.final_latency_s is None


@pytest.mark.parametrize(
    ("model", "code", "status"),
    [
        ("refuse-429", "RESOURCE_EXHAUSTED", 429),
        ("refuse-503", "UNAVAILABLE", 503),
        ("plain-500", "INTERNAL", 500),
    ],
)
def test_a_refusal_is_an_errored_session_that_stays_counted(
    tmp_path: Path, model: str, code: str, status: int
) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model=model)
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == code
    assert outcome.transcript is None
    assert outcome.final_latency_s is None
    assert outcome.connected and not outcome.configured
    assert outcome.protocol_errors[0]["http_status"] == status
    assert outcome.protocol_errors[0]["code"] == code


def test_an_error_body_is_kept_verbatim(tmp_path: Path) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="error-body")
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == "INVALID_ARGUMENT"
    assert outcome.error_detail == "language 'xx' is not supported"
    assert outcome.protocol_errors == [
        {
            "code": "INVALID_ARGUMENT",
            "detail": "language 'xx' is not supported",
            "http_status": 400,
        }
    ]


def test_a_non_json_error_body_is_kept_as_text(tmp_path: Path) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="plain-500")
    assert outcome.error_detail == "boom"


def test_a_slow_server_is_a_timeout(tmp_path: Path) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="slow", timeout_s=0.3)
    assert outcome.terminal_status == "timed_out"
    assert outcome.timed_out is True
    assert outcome.error_code == "DEADLINE_EXCEEDED"
    assert outcome.transcript is None
    assert outcome.final_latency_s is None


def test_a_gateway_deadline_is_a_timeout(tmp_path: Path) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="gateway")
    assert outcome.terminal_status == "timed_out"
    assert outcome.timed_out is True
    assert outcome.protocol_errors[0]["http_status"] == 504


def test_an_empty_transcript_is_a_completed_session(tmp_path: Path) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="empty")
    assert outcome.terminal_status == "completed"
    assert outcome.transcript == ""
    assert outcome.configured
    assert outcome.final_latency_s is not None


@pytest.mark.parametrize("model", ["bad-json", "no-text"])
def test_a_body_without_text_is_a_session_error(
    tmp_path: Path, model: str
) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model=model)
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == "MALFORMED_RESPONSE"
    assert outcome.transcript is None
    assert outcome.final_latency_s is None


def test_an_authentication_refusal_is_an_unopened_lane(
    tmp_path: Path,
) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model="unauthorized")
    assert outcome.terminal_status == "lane_unavailable"
    assert outcome.error_code == "UNAUTHENTICATED"
    assert outcome.configured is False
    assert outcome.final_latency_s is None
    assert outcome.first_audio_sent_s is None


def test_an_unreachable_server_is_an_unopened_lane(tmp_path: Path) -> None:
    async def run() -> SessionOutcome:
        fake = FakeTranscription()
        origin = await fake.start()
        await fake.stop()
        adapter = HttpTranscriptionAdapter.from_target(_target(origin))
        try:
            return await adapter.run(_request(_wav(tmp_path, 0.2)))
        finally:
            await adapter.aclose()

    outcome = asyncio.run(run())
    assert outcome.terminal_status == "lane_unavailable"
    assert outcome.error_code == "UNAVAILABLE"
    assert outcome.connected is False
    assert outcome.final_latency_s is None


@pytest.mark.parametrize("model", ["drop", "truncate"])
def test_a_connection_lost_after_it_opened_is_a_session_error(
    tmp_path: Path, model: str
) -> None:
    outcome = _run(FakeTranscription(), tmp_path, model=model)
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == "UNAVAILABLE"
    assert outcome.connected is True
    assert outcome.first_audio_sent_s is not None
    assert outcome.transcript is None
    assert outcome.final_latency_s is None


def test_a_redirect_is_not_followed(tmp_path: Path) -> None:
    fake = FakeTranscription()
    outcome = _run(fake, tmp_path, model="redirect")
    assert [seen.path for seen in fake.requests] == [CORE_PATH]
    assert outcome.terminal_status == "errored"
    assert outcome.error_code == "UNKNOWN"
    assert outcome.protocol_errors[0]["http_status"] == 307


def test_preparing_a_clip_does_not_hold_up_another_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = http_transcription._read_wav
    slow = threading.Event()

    def read(request: SessionRequest) -> tuple[int, io.BytesIO]:
        if request.label == "slow":
            assert slow.wait(5.0)
        return real(request)

    monkeypatch.setattr(http_transcription, "_read_wav", read)

    async def run() -> tuple[SessionOutcome, SessionOutcome]:
        fake = FakeTranscription()
        origin = await fake.start()
        adapter = HttpTranscriptionAdapter.from_target(_target(origin))
        clip = _wav(tmp_path, 0.2)
        try:
            waiting = asyncio.create_task(
                adapter.run(_request(clip, label="slow"))
            )
            await asyncio.sleep(0)
            # Completes while the other clip is still being read.
            first = await asyncio.wait_for(adapter.run(_request(clip)), 4.0)
            slow.set()
            return first, await waiting
        finally:
            slow.set()
            await adapter.aclose()
            await fake.stop()

    first, second = asyncio.run(run())
    assert first.terminal_status == second.terminal_status == "completed"


def test_building_the_request_does_not_copy_the_file(tmp_path: Path) -> None:
    request = _request(_wav(tmp_path, 60.0))
    _, wav = http_transcription._read_wav(request)
    before = sys.getsizeof(wav)
    adapter = HttpTranscriptionAdapter.from_target(_target("http://h:1"))
    form = adapter._body(aiohttp, request, wav)
    payload = form()
    # The file is already in the buffer that is sent, before the clock.
    assert payload.size is not None and payload.size > 60 * 32_000
    assert before > 60 * 32_000
    assert sys.getsizeof(wav) == before


def test_the_barrier_releases_before_the_request(tmp_path: Path) -> None:
    async def run() -> tuple[list[SessionOutcome], FakeTranscription]:
        fake = FakeTranscription()
        origin = await fake.start()
        adapter = HttpTranscriptionAdapter.from_target(_target(origin))
        barrier = CohortBarrier(3, timeout_s=5.0)
        try:
            outcomes = await asyncio.gather(
                *(
                    adapter.run(
                        _request(_wav(tmp_path, 0.2), label=f"s{index}"),
                        admission_barrier=barrier,
                    )
                    for index in range(3)
                )
            )
        finally:
            await adapter.aclose()
            await fake.stop()
        return list(outcomes), fake

    outcomes, fake = asyncio.run(run())
    assert len(fake.requests) == 3
    assert all(o.protocol_extras["markers"] for o in outcomes)
    assert all(o.terminal_status == "completed" for o in outcomes)


def test_a_missed_barrier_is_a_timeout_with_no_request(tmp_path: Path) -> None:
    async def run() -> tuple[SessionOutcome, FakeTranscription]:
        fake = FakeTranscription()
        origin = await fake.start()
        adapter = HttpTranscriptionAdapter.from_target(_target(origin))
        try:
            outcome = await adapter.run(
                _request(_wav(tmp_path, 0.2)),
                admission_barrier=CohortBarrier(2, timeout_s=0.2),
            )
        finally:
            await adapter.aclose()
            await fake.stop()
        return outcome, fake

    outcome, fake = asyncio.run(run())
    assert fake.requests == []
    assert outcome.terminal_status == "timed_out"
    assert outcome.error_code == "DEADLINE_EXCEEDED"


def test_a_bearer_token_is_sent_and_never_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, "secret-token")

    async def run() -> tuple[SessionOutcome, FakeTranscription]:
        fake = FakeTranscription()
        origin = await fake.start()
        target = replace(
            _target(origin, allow_insecure_auth=True), auth_env=_TOKEN_ENV
        )
        adapter = HttpTranscriptionAdapter.from_target(target)
        try:
            outcome = await adapter.run(
                _request(_wav(tmp_path, 0.2), model="unauthorized")
            )
        finally:
            await adapter.aclose()
            await fake.stop()
        return outcome, fake

    outcome, fake = asyncio.run(run())
    assert fake.requests[0].authorization == "Bearer secret-token"
    assert "secret-token" not in json.dumps(outcome.__dict__, default=str)
    assert "[redacted]" in (outcome.error_detail or "")


def test_a_bearer_token_is_refused_over_plaintext(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_TOKEN_ENV, "secret-token")
    target = replace(_target("http://127.0.0.1:8000"), auth_env=_TOKEN_ENV)
    with pytest.raises(ConfigError, match="plaintext") as raised:
        HttpTranscriptionAdapter.from_target(target)
    assert "secret-token" not in str(raised.value)
    monkeypatch.delenv(_TOKEN_ENV)
    HttpTranscriptionAdapter.from_target(target)


def test_send_language_false_and_extra_fields(tmp_path: Path) -> None:
    async def run() -> FakeTranscription:
        fake = FakeTranscription()
        origin = await fake.start()
        adapter = HttpTranscriptionAdapter.from_target(
            _target(
                origin,
                send_language=False,
                form_fields={"vllm_xargs": {"locale": "en-US"}, "seed": 7},
            )
        )
        try:
            await adapter.run(_request(_wav(tmp_path, 0.2)))
        finally:
            await adapter.aclose()
            await fake.stop()
        return fake

    sent = asyncio.run(run()).requests[0].fields
    assert "language" not in sent
    assert json.loads(sent["vllm_xargs"]) == {"locale": "en-US"}
    assert sent["seed"] == "7"


@pytest.mark.parametrize(
    ("target", "match"),
    [
        (_target("host:8000"), "http or https origin"),
        (_target("http://h:1/v1/audio/transcriptions"), "server origin"),
        (_target("http://user:secret@h:1"), "user name or password"),
        (_target("https://token@h"), "user name or password"),
        (_target("http://h:1", path="v1/x"), "starting with /"),
        (_target("http://h:1", pth="/x"), "unknown http-transcription"),
        (_target("http://h:1", send_language="yes"), "must be a bool"),
        (_target("http://h:1", form_fields=["a"]), "must be an object"),
        (_target("http://h:1", form_fields={"stream": "true"}), "owns it"),
        (_target("http://h:1", form_fields={"file": "x"}), "owns it"),
        (
            replace(_target("http://h:1"), tls_verify=True),
            "plaintext http",
        ),
    ],
)
def test_bad_configuration_is_refused(target: TargetSpec, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        HttpTranscriptionAdapter.from_target(target)


def test_https_with_verification_off_is_allowed() -> None:
    target = replace(_target("https://example.test"), tls_verify=False)
    adapter = HttpTranscriptionAdapter.from_target(target)
    assert adapter._url == "https://example.test/v1/audio/transcriptions"


def test_status_names_follow_the_http_mapping() -> None:
    assert status_name(429) == "RESOURCE_EXHAUSTED"
    assert status_name(503) == "UNAVAILABLE"
    assert status_name(504) == "DEADLINE_EXCEEDED"
    assert status_name(502) == "INTERNAL"
    assert status_name(418) == "UNKNOWN"
    assert status_name(302) == "UNKNOWN"


# --- through the runner: receipt keeps what re-scoring needs -------------

_CLIPS = {"c0": "hello world", "c1": "the quick brown fox", "c2": "one two"}


def _manifest(root: Path) -> Path:
    clips = []
    for index, (name, text) in enumerate(_CLIPS.items()):
        pcm = tone_pcm(0.32 + 0.16 * index, hz=500.0 + 200 * index)
        write_wav(root / "clips" / f"{name}.wav", pcm)
        clips.append(
            {
                "id": name,
                "audio": f"clips/{name}.wav",
                "reference": text,
                "pcm_sha256": sha256_bytes(pcm),
                "duration_s": len(pcm) / 2 / 16_000,
            }
        )
    write_manifest(
        root / "manifest.json",
        manifest_id="tiny-corpus",
        language="en",
        clips=clips,
    )
    return root / "manifest.json"


def _config(
    manifest: Path, origin: str, timeout_s: float = 10.0
) -> ResolvedConfig:
    config = resolve(
        env={},
        overrides={
            ("workload", "manifest", "path"): str(manifest),
            ("workload", "mode"): "offline",
            ("workload", "pacing"): False,
            ("workload", "warmup"): 0,
            ("workload", "iterations"): 3,
            ("workload", "trials"): 1,
            ("workload", "lanes"): 1,
            ("workload", "timeout_s"): timeout_s,
            ("run", "output_path"): "receipt.json",
            ("run", "pass_policy", "normalization_policy"): "corpus_reference",
            ("run", "pass_policy", "sustainability_policy"): (
                "completion_fraction"
            ),
            ("target", "transport"): "http-transcription",
            ("target", "endpoint_url"): origin,
            ("target", "model"): "ok",
            ("target", "checkpoint_id"): "test/checkpoint",
        },
    )
    # The mock preset's scripted-transcript options are not this adapter's.
    return replace(config, target=replace(config.target, transport_options={}))


def _benchmark(
    tmp_path: Path, fake: FakeTranscription, timeout_s: float = 10.0
) -> dict[str, Any]:
    """Run the three-clip corpus once; the trial spans exactly 2 s."""
    hardware = collect_hardware(
        FixedProbe(None),
        cpu_model="injected-cpu",
        logical_cpu_count=2,
        architecture="x86_64",
        system="Linux",
        hostname="injected-host",
        collected_at="2026-01-01T00:00:00Z",
    )
    assert isinstance(hardware, HardwareRecord)
    manifest = _manifest(tmp_path / "m")

    async def run() -> dict[str, Any]:
        origin = await fake.start()
        try:
            return await run_benchmark(
                _config(manifest, origin, timeout_s),
                clock=AdvancingClock(2.0),
                hardware=hardware,
                git_state=GitState(
                    commit="unknown", dirty=True, available=False
                ),
                package_version="0.0.1",
                python_version="3.12.0",
                run_id="http-test",
                started_at="2026-01-01T00:00:00Z",
                finished_at="2026-01-01T00:00:01Z",
                materialize_dir=tmp_path / "materialized",
                env={},
            )
        finally:
            await fake.stop()

    return asyncio.run(run())


def test_the_runner_scores_an_offline_http_corpus(tmp_path: Path) -> None:
    receipt = _benchmark(
        tmp_path,
        FakeTranscription(
            scripts={
                "c0.wav": "hello world",
                "c1.wav": "the quick brown dog",
                "c2.wav": "",
            }
        ),
    )
    corpus = receipt["summary"]["pooled"]["wer"]["corpus"]
    # 1 substitution in c1 and 2 deletions in c2, over 2 + 4 + 2 words.
    assert corpus["edits"] == 3
    assert corpus["reference_tokens"] == 8
    assert corpus["complete"] is True
    # The receipt keeps every session's transcript with its clip id, and
    # every clip's reference, so WER can be scored again offline.
    outcomes = receipt["trials"][0]["outcomes"]
    assert {(o["clip_name"], o["transcript"]) for o in outcomes} == {
        ("c0.wav", "hello world"),
        ("c1.wav", "the quick brown dog"),
        ("c2.wav", ""),
    }
    references = {
        c["id"]: c["reference"] for c in receipt["dataset"]["manifest"]["clips"]
    }
    assert references == _CLIPS
    assert all(o["final_latency_s"] > 0 for o in outcomes)


def test_failed_sessions_stay_in_the_counts_and_the_offered_audio(
    tmp_path: Path,
) -> None:
    # c0 completes, c1 is refused and c2 times out: 0.32, 0.48 and 0.64 s
    # of audio offered in a trial of exactly 2 s.
    receipt = _benchmark(
        tmp_path,
        FakeTranscription(modes={"c1.wav": "refuse-429", "c2.wav": "slow"}),
        timeout_s=0.5,
    )
    pooled = receipt["summary"]["pooled"]
    counts = pooled["counts"]
    assert counts["attempted"] == 3
    assert counts["completed"] == counts["productive"] == 1
    assert counts["errored"] == 1
    assert counts["timed_out"] == 1
    assert counts["lane_unavailable"] == 0
    rtfx = receipt["trials"][0]["reduction"]["aggregate_rtfx"]
    assert rtfx["offered_audio_s"] == pytest.approx(1.44)
    assert rtfx["successful_audio_s"] == pytest.approx(0.32)
    assert rtfx["benchmark_span_s"] == pytest.approx(2.0)
    assert rtfx["value"] == pytest.approx(0.72)
    outcomes = receipt["trials"][0]["outcomes"]
    assert [o["final_latency_s"] is not None for o in outcomes] == [
        True,
        False,
        False,
    ]
    # A failed session's words are deletions, so failing does not lower WER.
    corpus = pooled["wer"]["corpus"]
    assert (corpus["edits"], corpus["reference_tokens"]) == (6, 8)

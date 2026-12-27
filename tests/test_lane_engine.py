"""The realtime-ws clients: the aiohttp adapter and the Rust lane engine.

The first tests need no engine binary: the aiohttp client's absolute pacing
schedule and send trace, the runner's session interval, the
achieved-concurrency reducer and the engine's start-up checks. The rest run
the engine (``rust/asrbench-load``) and are skipped, saying so, when it is
not built; the ``lane-engine`` CI job builds it. They drive both clients
against one scripted server and compare outcomes session by session.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import time
import wave
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("aiohttp")

from asrbench.adapters.lane_engine import (  # noqa: E402
    EXPECTED_CLOCK,
    PROTOCOL,
    LaneEngineAdapter,
    LaneEngineError,
    _hello_refusal,
)
from asrbench.adapters.realtime_ws import RealtimeWebSocketAdapter  # noqa: E402
from asrbench.config import ConfigError, resolve  # noqa: E402
from asrbench.definitions import REALTIME_PACING_SCHEDULE  # noqa: E402
from asrbench.identity import (  # noqa: E402
    FixedProbe,
    GitState,
    collect_hardware,
)
from asrbench.outcome import SessionOutcome, SessionRequest  # noqa: E402
from asrbench.reducers import _achieved_concurrency  # noqa: E402
from asrbench.runner import CohortBarrier, run_benchmark  # noqa: E402
from tests.realtime_fake import LATE_ERROR_S, FakeRealtime  # noqa: E402

_REPO = Path(__file__).parents[1]
_RATE = 16_000


def _engine_binary() -> str | None:
    named = os.environ.get("ASRBENCH_LOAD_BIN")
    if named:
        return shutil.which(named)
    for profile in ("release", "debug"):
        candidate = _REPO / "rust" / "target" / profile / "asrbench-load"
        if candidate.exists():
            return str(candidate)
    return None


_BINARY = _engine_binary()
needs_engine = pytest.mark.skipif(
    _BINARY is None,
    reason="asrbench-load is not built (cargo build --release in rust/)",
)


def _clip(directory: Path, seconds: float, rate: int = _RATE) -> Path:
    path = directory / f"clip-{seconds}-{rate}.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x00" * int(seconds * rate))
    return path


def _request(
    url: str,
    clip: Path,
    *,
    label: str = "t0-lane0-i0",
    model: str = "ok",
    chunk_ms: int = 80,
    timeout_s: float = 2.0,
    rate: int = _RATE,
    language: str | None = None,
) -> SessionRequest:
    return SessionRequest(
        endpoint_url=url,
        model=model,
        clip_path=clip,
        label=label,
        chunk_ms=chunk_ms,
        cadence_ms=None,
        timeout_s=timeout_s,
        lifecycle="full",
        pace=True,
        sample_rate_hertz=rate,
        language=language,
    )


def _serve(
    body: Callable[[FakeRealtime], Awaitable[Any]],
) -> Any:
    async def main() -> Any:
        fake = FakeRealtime()
        await fake.start()
        try:
            return await body(fake)
        finally:
            await fake.stop()

    return asyncio.run(main())


_LAST_FAKE = FakeRealtime()


def _serve_with(body: Callable[[FakeRealtime], Awaitable[Any]]) -> Any:
    """Like :func:`_serve`; the fake stays readable as ``_LAST_FAKE``."""
    global _LAST_FAKE

    async def keep(fake: FakeRealtime) -> Any:
        global _LAST_FAKE
        _LAST_FAKE = fake
        return await body(fake)

    return _serve(keep)


def test_both_clients_send_16k_only() -> None:
    # The realtime dialect has no field that declares the rate, so the
    # runner refuses an 8 kHz workload for either client.
    assert LaneEngineAdapter.supported_sample_rates == frozenset({16_000})
    assert not hasattr(RealtimeWebSocketAdapter, "supported_sample_rates")


@needs_engine
def test_engine_refuses_native_8k_itself(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.3, 8_000)

    async def body(fake: FakeRealtime) -> SessionOutcome:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            return await engine.run(_request(fake.url, clip, rate=8_000))
        finally:
            await engine.aclose()

    outcome = _serve(body)
    assert outcome.error_detail == (
        "ConfigError: realtime-ws sends only 16000 Hz, not 8000"
    )


def test_aiohttp_refuses_8k_without_connecting(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.3, 8_000)

    async def body(fake: FakeRealtime) -> SessionOutcome:
        client = RealtimeWebSocketAdapter.owning_session()
        try:
            return await client.run(_request(fake.url, clip, rate=8_000))
        finally:
            await client.aclose()

    outcome = _serve_with(body)
    assert outcome.error_detail == (
        "ConfigError: realtime-ws sends only 16000 Hz, not 8000"
    )
    assert _LAST_FAKE.connections == []


def _fake_engine(directory: Path, after_session: str) -> Path:
    """Return a stand-in engine that answers ``hello`` correctly.

    It reads one session line, then runs ``after_session``.
    """
    script = directory / "fake-engine.py"
    hello = (
        f"{{'op': 'hello', 'protocol': {PROTOCOL}, 'clock': {EXPECTED_CLOCK!r},"
        " 'now_s': time.monotonic(), 'version': 'fake'}"
    )
    script.write_text(
        "import json, os, sys, time\n"
        "sys.stdin.readline()\n"
        f"print(json.dumps({hello}), flush=True)\n"
        "sys.stdin.readline()\n"
        f"{after_session}\n"
    )
    wrapper = directory / "fake-engine"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {script}\n")
    wrapper.chmod(0o755)
    return wrapper


class _StalledPipe:
    """A stand-in for the engine's stdin whose ``drain`` never returns."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.lines.append(data.decode())

    async def drain(self) -> None:
        # A killed process's pipe stops blocking its writers.
        await self.closed.wait()


class _StandIn:
    """A stand-in process: a stalled stdin; ``kill`` records itself."""

    def __init__(self) -> None:
        self.stdin = _StalledPipe()
        self.returncode: int | None = None

    def kill(self) -> None:
        self.returncode = -9
        self.stdin.closed.set()

    async def wait(self) -> int:
        return self.returncode or 0


def _stalled_engine() -> tuple[LaneEngineAdapter, _StandIn]:
    engine = LaneEngineAdapter("unused")
    process = _StandIn()
    engine._process = process  # type: ignore[assignment]
    engine._started = True
    return engine, process


def _ops(process: _StandIn) -> list[str]:
    import json as _json

    return [_json.loads(line)["op"] for line in process.stdin.lines]


def test_an_undeliverable_cancel_ends_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Session A's line is buffered and its drain holds the write lock on a
    # full pipe. Session B waits for the lock. Cancelling A frees the lock,
    # B takes it and stalls in turn, so A's cancel cannot be written within
    # the bound: the adapter ends the engine rather than leave A running.
    monkeypatch.setattr(
        "asrbench.adapters.lane_engine.CANCEL_ACK_TIMEOUT_S", 0.2
    )

    async def main() -> tuple[LaneEngineAdapter, _StandIn]:
        engine, process = _stalled_engine()
        clip = tmp_path / "unused.wav"
        first = asyncio.create_task(
            engine.run(_request("ws://unused", clip, label="a"))
        )
        await asyncio.sleep(0.05)
        second = asyncio.create_task(
            engine.run(_request("ws://unused", clip, label="b"))
        )
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        # The kill fails the second session without any further help.
        with pytest.raises(LaneEngineError, match="did not accept a cancel"):
            await asyncio.wait_for(second, timeout=1.0)
        return engine, process

    engine, process = asyncio.run(main())
    assert _ops(process)[:2] == ["session", "session"]
    assert "cancel" not in _ops(process)[:2]
    assert process.returncode == -9
    assert engine._dead == "lane engine did not accept a cancel"


def test_cancel_is_written_after_a_buffered_line_when_the_pipe_frees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "asrbench.adapters.lane_engine.CANCEL_ACK_TIMEOUT_S", 0.2
    )

    async def main() -> _StandIn:
        engine, process = _stalled_engine()
        drained = asyncio.Event()
        calls = 0

        async def drain() -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                await drained.wait()

        process.stdin.drain = drain  # type: ignore[method-assign]
        task = asyncio.create_task(
            engine.run(_request("ws://unused", tmp_path / "unused.wav"))
        )
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return process

    process = asyncio.run(main())
    # The cancelled drain released the lock; the cancel line followed, and
    # no outcome came, so the bound expired without ending the engine.
    assert _ops(process) == ["session", "cancel"]
    assert process.returncode is None


def test_engine_output_closed_while_running_fails_promptly(
    tmp_path: Path,
) -> None:
    binary = _fake_engine(tmp_path, "os.close(1)\ntime.sleep(30)")
    clip = _clip(tmp_path, 0.3)

    async def main() -> tuple[BaseException | None, float]:
        engine = LaneEngineAdapter(str(binary))
        await engine.start()
        started = time.monotonic()
        try:
            await engine.run(_request("ws://unused", clip))
        except LaneEngineError as error:
            return error, time.monotonic() - started
        finally:
            await engine.aclose()
        return None, time.monotonic() - started

    error, elapsed = asyncio.run(main())
    assert error is not None and "still running" in str(error)
    assert elapsed < 3.0


# Fields that hold times or client-specific residue. Everything else must
# be equal between the two clients.
_TIMED = {
    "ttfs_s",
    "final_latency_s",
    "response_latencies_s",
    "first_audio_sent_s",
    "last_audio_sent_s",
    "final_received_s",
    "chunk_send_times_s",
    "audio_clock_origin_s",
    "protocol_extras",
    "error_detail",
}
#: Recorded by the engine only: the grid schedule's trace.
_ENGINE_ONLY = {
    "chunk_scheduled_times_s",
    "end_signal_scheduled_s",
    "end_signal_sent_s",
    "text_event_times_s",
    "text_event_texts",
}


def _comparable(outcome: SessionOutcome) -> dict[str, Any]:
    data = {
        k: v
        for k, v in asdict(outcome).items()
        if k not in _TIMED and k not in _ENGINE_ONLY
    }
    extras = outcome.protocol_extras
    data["extras"] = {
        key: extras.get(key)
        for key in ("timed_out", "usage", "pacing_schedule")
    }
    data["marker_keys"] = sorted(extras.get("markers", {}))
    # Exception text names each client's own error type; only its
    # presence is compared.
    data["has_error_detail"] = outcome.error_detail is not None
    data["n_sends"] = len(outcome.chunk_send_times_s or [])
    data["n_response_latencies"] = len(outcome.response_latencies_s)
    return data


# -- default tier ---------------------------------------------------------


def test_aiohttp_paces_absolutely_and_commits_after_the_last_chunk(
    tmp_path: Path,
) -> None:
    # 0.45 s at 80 ms: five full chunks and one 50 ms chunk.
    clip = _clip(tmp_path, 0.45)

    async def body(fake: FakeRealtime) -> SessionOutcome:
        adapter = RealtimeWebSocketAdapter.owning_session()
        try:
            return await adapter.run(_request(fake.url, clip))
        finally:
            await adapter.aclose()

    outcome = _serve(body)
    assert outcome.transcript == "heard 14400"
    assert (
        outcome.protocol_extras["pacing_schedule"] == REALTIME_PACING_SCHEDULE
    )
    origin = outcome.audio_clock_origin_s
    sends = outcome.chunk_send_times_s
    assert origin is not None and sends is not None and len(sends) == 6
    ends = [0.08, 0.16, 0.24, 0.32, 0.40, 0.45]
    for sent, end in zip(sends, ends, strict=True):
        assert sent >= origin + end - 1e-3
        assert sent - (origin + end) < 0.05
    # No sleep after the last chunk: finalization is the server's answer
    # to the final commit, not a client sleep.
    assert outcome.final_latency_s is not None
    assert outcome.final_latency_s < 0.04


def test_runner_stamps_session_intervals_and_concurrency(
    tmp_path: Path,
) -> None:
    async def body(fake: FakeRealtime) -> dict[str, Any]:
        config = resolve(
            env={},
            overrides={
                ("workload", "lanes"): 4,
                ("workload", "population"): [{"lanes": 4}],
                ("workload", "iterations"): 2,
                ("workload", "warmup"): 0,
                ("workload", "trials"): 1,
                ("workload", "chunk_ms"): 80,
                ("workload", "clip", "duration_s"): 0.4,
                ("target", "transport"): "realtime-ws",
                ("target", "endpoint_url"): fake.url,
                ("target", "model"): "ok",
                ("target", "checkpoint_id"): "declared-weights",
                (
                    "run",
                    "pass_policy",
                    "sustainability_policy",
                ): "completion_fraction",
            },
        )
        receipt: dict[str, Any] = await run_benchmark(
            config,
            hardware=collect_hardware(FixedProbe(None)),
            git_state=GitState(commit="unknown", dirty=False, available=False),
            materialize_dir=tmp_path,
            env={},
        )
        return receipt

    receipt = _serve(body)
    trial = receipt["trials"][0]
    block = trial["reduction"]["achieved_concurrency"]
    assert block["availability"] == "measured"
    assert block["peak"] == 4
    assert block["n_with_interval"] == 8
    assert 2.0 < block["mean"] <= 4.0
    assert trial["cell_window_s"] is not None
    for outcome in trial["outcomes"]:
        assert outcome["runner_started_s"] < outcome["runner_ended_s"]


def _interval(start: float | None, end: float | None) -> SessionOutcome:
    outcome = SessionOutcome(
        label="x",
        lifecycle="full",
        clip_name="c",
        chunk_ms=80,
        audio_duration_s=1.0,
    )
    outcome.runner_started_s = start
    outcome.runner_ended_s = end
    return outcome


def test_achieved_concurrency_counts_half_open_intervals() -> None:
    outcomes = [
        _interval(0.0, 2.0),
        _interval(2.0, 4.0),  # starts as the first ends: never two open
        _interval(1.0, 3.0),
        _interval(None, 1.0),
        _interval(3.0, 1.0),
    ]
    block = _achieved_concurrency(
        outcomes, lanes=2, window_s=(0.0, 4.0), pooled=False
    )
    assert block["peak"] == 2
    assert block["mean"] == pytest.approx(6.0 / 4.0)
    assert block["full_fraction"] == pytest.approx(2.0 / 4.0)
    assert block["n_without_interval"] == 2
    pooled = _achieved_concurrency(
        outcomes, lanes=2, window_s=(0.0, 4.0), pooled=True
    )
    assert pooled["availability"] == "unavailable"


def test_hello_refusals_name_the_mismatch() -> None:
    good = {"op": "hello", "protocol": PROTOCOL, "clock": EXPECTED_CLOCK}
    assert _hello_refusal({**good, "now_s": 5.0}, 4.0, 6.0) is None
    assert "protocol" in str(
        _hello_refusal({**good, "protocol": 9, "now_s": 5.0}, 4.0, 6.0)
    )
    assert "reads" in str(
        _hello_refusal({**good, "clock": "CLOCK_REALTIME", "now_s": 5.0}, 4, 6)
    )
    assert "bracket" in str(_hello_refusal({**good, "now_s": 9.0}, 4.0, 6.0))


def test_lane_engine_refuses_a_missing_binary(tmp_path: Path) -> None:
    config = resolve(
        env={},
        overrides={
            ("target", "transport"): "realtime-ws",
            ("target", "checkpoint_id"): "declared-weights",
            ("target", "transport_options"): {
                "client": "lane-engine",
                "lane_engine_bin": str(tmp_path / "absent"),
            },
        },
    )
    with pytest.raises(ConfigError, match="not found"):
        LaneEngineAdapter.from_target(config.target)


def test_session_ack_none_streams_without_session_updated(
    tmp_path: Path,
) -> None:
    # vLLM core's /v1/realtime answers session.update only with an error;
    # the fake's no-update model behaves that way.
    clip = _clip(tmp_path, 0.45)

    async def body(fake: FakeRealtime) -> tuple[SessionOutcome, ...]:
        results = []
        for ack, model in (
            ("none", "no-update"),
            ("updated", "no-update"),
            ("none", "error-before-update"),
        ):
            client = RealtimeWebSocketAdapter.owning_session(
                session_ack=ack, session_ack_grace_s=0.1
            )
            try:
                results.append(
                    await client.run(
                        _request(fake.url, clip, model=model, timeout_s=0.5)
                    )
                )
            finally:
                await client.aclose()
        return tuple(results)

    assumed, waited, rejected = _serve(body)
    assert assumed.transcript and assumed.error_detail is None
    assert assumed.configured
    assert "session_update_assumed_at" in assumed.protocol_extras["markers"]
    assert waited.timed_out and not waited.transcript
    assert not rejected.configured and rejected.protocol_errors


def test_session_ack_options_are_checked() -> None:
    from asrbench.adapters.session_ack import session_ack_options

    assert session_ack_options({}) == ("updated", 1.0)
    assert session_ack_options(
        {"session_ack": "none", "session_ack_grace_s": 0.5}
    ) == ("none", 0.5)
    with pytest.raises(ConfigError, match="not updated or none"):
        session_ack_options({"session_ack": "created"})
    for bad in ({"session_ack": "created"}, {"session_ack": ["none"]}):
        with pytest.raises(ConfigError, match="not updated or none"):
            session_ack_options(bad)
    for grace in (0, -1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ConfigError, match="finite positive number"):
            session_ack_options({"session_ack_grace_s": grace})


def test_the_hang_guard_budgets_the_ack_grace() -> None:
    from asrbench.definitions import RUNNER_HANG_GRACE_S
    from asrbench.runner import hang_guard_s

    plain = hang_guard_s(0.1, 1.0, pacing=False)
    assert plain == pytest.approx(0.3 + RUNNER_HANG_GRACE_S)
    assert hang_guard_s(0.1, 1.0, pacing=False, handshake_s=2.0) == (
        pytest.approx(2.2 + RUNNER_HANG_GRACE_S)
    )


@needs_engine
@pytest.mark.parametrize(
    "model", ["error-before-update", "close-before-update"]
)
def test_ack_none_streams_nothing_after_a_rejection_or_close(
    tmp_path: Path, model: str
) -> None:
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> Any:
        request = _request(fake.url, clip, model=model, timeout_s=0.5)
        return await _both(fake, request, "none")

    left, right, left_kinds, right_kinds = _serve(body)
    for outcome, kinds in ((left, left_kinds), (right, right_kinds)):
        assert not outcome.configured
        assert outcome.error_detail is not None or outcome.protocol_errors
        assert "session_update_assumed_at" not in outcome.protocol_extras.get(
            "markers", {}
        )
        assert kinds == ["session.update"]


@needs_engine
def test_ack_none_waits_the_grace_before_streaming(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> Any:
        request = _request(fake.url, clip, model="no-update", timeout_s=0.5)
        left, right, _, _ = await _both(fake, request, "none")
        opened = [item.opened_at for item in fake.connections]
        return left, right, opened

    left, right, opened = _serve(body)
    for outcome, opened_at in zip((left, right), opened, strict=True):
        assert outcome.configured and outcome.transcript
        # The audio clock starts at the start commit, before any pacing
        # delay, so this measures the grace alone.
        assert outcome.audio_clock_origin_s is not None
        assert outcome.audio_clock_origin_s - opened_at >= _GRACE_S


class _HeldBarrier:
    """Releases every waiter after ``hold_s``, as a slow cohort would."""

    def __init__(self, hold_s: float) -> None:
        self._hold_s = hold_s

    async def wait(self, label: str) -> dict[str, str]:
        await asyncio.sleep(self._hold_s)
        return {}


@needs_engine
def test_ack_none_does_not_stream_after_a_rejection_during_the_barrier(
    tmp_path: Path,
) -> None:
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> Any:
        request = _request(
            fake.url, clip, model="no-update-late-error", timeout_s=2.0
        )
        outcomes = []
        aio = RealtimeWebSocketAdapter.owning_session(
            session_ack="none", session_ack_grace_s=_GRACE_S
        )
        engine = LaneEngineAdapter(
            str(_BINARY), session_ack="none", session_ack_grace_s=_GRACE_S
        )
        await engine.start()
        try:
            for adapter in (aio, engine):
                # The rejection lands LATE_ERROR_S after the update; the
                # barrier releases well after it.
                held = _HeldBarrier(LATE_ERROR_S + 0.3)
                outcome = await adapter.run(request, admission_barrier=held)
                outcomes.append((outcome, list(fake.connections[-1].kinds)))
        finally:
            await aio.aclose()
            await engine.aclose()
        return outcomes

    for outcome, kinds in _serve(body):
        markers = outcome.protocol_extras.get("markers", {})
        assert "session_update_assumed_at" in markers
        assert "session_update_rejected_after_grace_at" in markers
        assert not outcome.configured
        assert outcome.protocol_errors
        assert kinds == ["session.update"]


# -- engine tier ----------------------------------------------------------


async def _both(
    fake: FakeRealtime, request: SessionRequest, ack: str = "updated"
) -> tuple[SessionOutcome, SessionOutcome, list[str], list[str]]:
    aio = RealtimeWebSocketAdapter.owning_session(
        session_ack=ack, session_ack_grace_s=_GRACE_S
    )
    engine = LaneEngineAdapter(
        str(_BINARY), session_ack=ack, session_ack_grace_s=_GRACE_S
    )
    await engine.start()
    try:
        left = await aio.run(request)
        left_kinds = (
            list(fake.connections[-1].kinds) if fake.connections else []
        )
        right = await engine.run(request)
        right_kinds = (
            list(fake.connections[-1].kinds) if fake.connections else []
        )
    finally:
        await aio.aclose()
        await engine.aclose()
    return left, right, left_kinds, right_kinds


_GRACE_S = 0.1


@needs_engine
@pytest.mark.parametrize("ack", ["updated", "none"])
@pytest.mark.parametrize(
    ("model", "seconds", "rate"),
    [
        ("ok", 0.45, _RATE),
        ("refused", 0.3, _RATE),
        ("error-before-update", 0.3, _RATE),
        ("close-before-update", 0.3, _RATE),
        ("no-update", 0.3, _RATE),
        ("never-done", 0.3, _RATE),
        ("close-mid-stream", 0.6, _RATE),
        ("no-update-slow-done", 0.3, _RATE),
        ("no-update-then-close", 0.6, _RATE),
        ("no-update-late-error", 0.6, _RATE),
    ],
)
def test_engine_matches_aiohttp_session_by_session(
    tmp_path: Path, model: str, seconds: float, rate: int, ack: str
) -> None:
    clip = _clip(tmp_path, seconds, rate)

    async def body(fake: FakeRealtime) -> Any:
        url = fake.url
        if model == "refused":
            # Nothing listens on the port the fake had before it stopped.
            await fake.stop()
        request = _request(url, clip, model=model, rate=rate, timeout_s=0.5)
        return await _both(fake, request, ack)

    left, right, left_kinds, right_kinds = _serve(body)
    assert _comparable(right) == _comparable(left)
    assert right_kinds == left_kinds
    for outcome in (left, right):
        markers = outcome.protocol_extras.get("markers", {})
        if model == "no-update-then-close" and ack == "none":
            assert "session_update_assumed_at" in markers
            assert "closed before session.updated" not in str(
                outcome.protocol_extras.get("exception")
            )
        if model == "no-update-late-error" and ack == "none":
            # The error lands after the first delta: the server took the
            # update, so the error does not withdraw it.
            assert outcome.interim_count > 0
            assert [e.get("code") for e in outcome.protocol_errors] == [
                "late_rejection"
            ]
            assert "session_update_rejected_after_grace_at" not in markers
            assert outcome.configured
        if model == "no-update-slow-done" and ack == "none":
            assert outcome.transcript
            assert not outcome.protocol_extras.get("timed_out")
    if left.final_latency_s is not None:
        assert right.final_latency_s is not None
        assert abs(right.final_latency_s - left.final_latency_s) < 0.05
    if left.ttfs_s is not None:
        assert right.ttfs_s is not None
        assert abs(right.ttfs_s - left.ttfs_s) < 0.05


@needs_engine
def test_engine_cancel_closes_the_socket_before_the_lane_reopens(
    tmp_path: Path,
) -> None:
    clip = _clip(tmp_path, 2.0)
    short = _clip(tmp_path, 0.3)

    async def body(
        fake: FakeRealtime,
    ) -> tuple[float, SessionOutcome]:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            task = asyncio.create_task(engine.run(_request(fake.url, clip)))
            await asyncio.sleep(0.4)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            returned = time.monotonic()
            # The lane's next session, as the runner would open it.
            nxt = await engine.run(
                _request(fake.url, short, label="t0-lane0-i1")
            )
            return returned, nxt
        finally:
            await engine.aclose()

    returned, nxt = _serve_with(body)
    first, second = _LAST_FAKE.connections[:2]
    assert first.closed_at is not None and first.closed_at <= returned
    assert first.close_code == 1000
    assert second.opened_at >= first.closed_at
    assert nxt.transcript == "heard 9600"


@needs_engine
def test_engine_cancel_during_the_barrier_wait(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> None:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            waiting = CohortBarrier(2, timeout_s=30.0)
            task = asyncio.create_task(
                engine.run(_request(fake.url, clip), admission_barrier=waiting)
            )
            await asyncio.sleep(0.3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=6.0)
            assert not engine._barrier_tasks
        finally:
            await engine.aclose()

    _serve_with(body)
    assert _LAST_FAKE.connections[0].close_code == 1000


@needs_engine
def test_engine_cancel_is_bounded_when_the_engine_stalls(
    tmp_path: Path,
) -> None:
    clip = _clip(tmp_path, 3.0)

    async def body(fake: FakeRealtime) -> float:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        assert engine._process is not None
        pid = engine._process.pid
        try:
            task = asyncio.create_task(engine.run(_request(fake.url, clip)))
            await asyncio.sleep(0.3)
            os.kill(pid, signal.SIGSTOP)
            began = time.monotonic()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return time.monotonic() - began
        finally:
            os.kill(pid, signal.SIGCONT)
            await engine.aclose()

    waited = _serve_with(body)
    assert waited < 7.0


@needs_engine
def test_engine_barrier_admits_every_lane_and_times_out(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> list[SessionOutcome]:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            barrier = CohortBarrier(16, timeout_s=2.0)
            admitted = await asyncio.gather(
                *(
                    engine.run(
                        _request(fake.url, clip, label=f"t0-lane{i}-i0"),
                        admission_barrier=barrier,
                    )
                    for i in range(16)
                )
            )
            lonely = CohortBarrier(2, timeout_s=0.3)
            late = await engine.run(
                _request(fake.url, clip, label="t0-lane99-i0"),
                admission_barrier=lonely,
            )
            return [*admitted, late]
        finally:
            await engine.aclose()

    outcomes = _serve(body)
    assert all(item.transcript == "heard 9600" for item in outcomes[:16])
    late = outcomes[16]
    assert late.timed_out
    assert late.error_detail == "TimeoutError: cohort barrier"


@needs_engine
def test_engine_death_fails_every_open_session_promptly(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 3.0)

    async def body(fake: FakeRealtime) -> list[BaseException | SessionOutcome]:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            tasks = [
                asyncio.create_task(
                    engine.run(_request(fake.url, clip, label=f"l{i}"))
                )
                for i in range(4)
            ]
            await asyncio.sleep(0.3)
            assert engine._process is not None
            os.kill(engine._process.pid, signal.SIGKILL)
            done = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True), timeout=2.0
            )
            after: BaseException | SessionOutcome
            try:
                after = await engine.run(_request(fake.url, clip, label="l9"))
            except Exception as error:  # noqa: BLE001
                after = error
            return [*done, after]
        finally:
            await engine.aclose()

    results = _serve(body)
    assert all(isinstance(item, RuntimeError) for item in results)
    assert "exited" in str(results[0])


@needs_engine
@pytest.mark.parametrize("how", ["shutdown", "eof"])
def test_engine_shutdown_ends_open_sessions(tmp_path: Path, how: str) -> None:
    clip = _clip(tmp_path, 5.0)

    async def body(fake: FakeRealtime) -> list[SessionOutcome]:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        tasks = [
            asyncio.create_task(
                engine.run(_request(fake.url, clip, label=f"l{i}"))
            )
            for i in range(3)
        ]
        await asyncio.sleep(0.3)
        assert engine._process is not None and engine._process.stdin
        if how == "shutdown":
            await engine._write({"op": "shutdown"})
        else:
            engine._process.stdin.close()
        outcomes = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
        await engine.aclose()
        return list(outcomes)

    outcomes = _serve_with(body)
    assert [item.protocol_extras.get("cancelled") for item in outcomes] == [
        "shutdown"
    ] * 3
    assert all(item.close_code == 1000 for item in _LAST_FAKE.connections)


@needs_engine
def test_a_hello_mismatch_refuses_the_run(tmp_path: Path) -> None:
    fake_engine = tmp_path / "old-engine"
    fake_engine.write_text(
        "#!/bin/sh\nread line\n"
        'echo \'{"op":"hello","protocol":0,"clock":"x","now_s":0}\'\n'
        "sleep 5\n"
    )
    fake_engine.chmod(0o755)
    config = resolve(
        env={},
        overrides={
            ("target", "transport"): "realtime-ws",
            ("target", "checkpoint_id"): "declared-weights",
            ("target", "transport_options"): {
                "client": "lane-engine",
                "lane_engine_bin": str(fake_engine),
            },
        },
    )
    with pytest.raises(ConfigError, match="protocol 0"):
        asyncio.run(
            run_benchmark(
                config,
                hardware=collect_hardware(FixedProbe(None)),
                git_state=GitState(commit="u", dirty=False, available=False),
                materialize_dir=tmp_path,
                env={},
            )
        )


def test_a_replay_drops_the_engine_path(tmp_path: Path) -> None:
    import json as _json

    from asrbench.config import config_to_dict
    from asrbench.definitions import SCHEMA_VERSION

    config = resolve(
        env={},
        overrides={
            ("target", "transport"): "realtime-ws",
            ("target", "checkpoint_id"): "declared-weights",
            ("target", "transport_options"): {
                "client": "lane-engine",
                "lane_engine_bin": "/recording/host/asrbench-load",
            },
        },
    )
    receipt = tmp_path / "r.json"
    receipt.write_text(
        _json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "resolved_config": config_to_dict(config),
            }
        )
    )
    replayed = resolve(env={}, from_receipt=receipt)
    assert replayed.target.transport_options == {"client": "lane-engine"}


def test_aiohttp_admits_more_than_100_lanes(tmp_path: Path) -> None:
    receipt = _serve_with(_lanes_body(tmp_path, 128, {"client": "aiohttp"}))
    reduction = receipt["trials"][0]["reduction"]
    assert reduction["counts"]["completed"] == 128
    assert reduction["achieved_concurrency"]["peak"] == 128


@needs_engine
def test_engine_paces_256_lanes(tmp_path: Path) -> None:
    options = {"client": "lane-engine", "lane_engine_bin": str(_BINARY)}
    receipt = _serve_with(_lanes_body(tmp_path, 256, options))
    reduction = receipt["trials"][0]["reduction"]
    assert (
        receipt["identity"]["recorded"]["adapter"] == "realtime-ws/lane-engine"
    )
    assert reduction["counts"]["completed"] == 256
    assert reduction["achieved_concurrency"]["peak"] == 256
    fidelity = reduction["pacing_fidelity"]
    if sys.platform == "linux":
        assert fidelity["validity"] == "paced"
    else:
        # macOS timer coalescing adds about 3 ms to every wake-up, one
        # lane or 256, for either client; the 5 ms floor is a Linux bound.
        assert fidelity["validity"] in {"paced", "pacing_lagged"}


def _lanes_body(
    tmp_path: Path, lanes: int, options: dict[str, str]
) -> Callable[[FakeRealtime], Awaitable[dict[str, Any]]]:
    async def body(fake: FakeRealtime) -> dict[str, Any]:
        config = resolve(
            env={},
            overrides={
                ("workload", "lanes"): lanes,
                ("workload", "population"): [{"lanes": lanes}],
                ("workload", "iterations"): 1,
                ("workload", "warmup"): 0,
                ("workload", "trials"): 1,
                ("workload", "chunk_ms"): 80,
                ("workload", "clip", "duration_s"): 1.6,
                ("workload", "timeout_s"): 10.0,
                ("target", "transport"): "realtime-ws",
                ("target", "endpoint_url"): fake.url,
                ("target", "model"): "ok",
                ("target", "checkpoint_id"): "declared-weights",
                ("target", "transport_options"): options,
                (
                    "run",
                    "pass_policy",
                    "sustainability_policy",
                ): "completion_fraction",
            },
        )
        receipt: dict[str, Any] = await run_benchmark(
            config,
            hardware=collect_hardware(FixedProbe(None)),
            git_state=GitState(commit="unknown", dirty=False, available=False),
            materialize_dir=tmp_path,
            env={},
        )
        return receipt

    return body


def test_the_engine_adapter_imports_only_the_standard_library() -> None:
    import ast

    root = Path(__file__).resolve().parents[1] / "src" / "asrbench" / "adapters"
    for name in ("lane_engine.py", "session_ack.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                tops = [str(node.module).split(".")[0]]
            else:
                continue
            for top in tops:
                assert top == "asrbench" or top in sys.stdlib_module_names, (
                    name,
                    top,
                )


@needs_engine
@pytest.mark.parametrize("language", ["en", None])
def test_both_clients_send_the_language_in_session_update(
    tmp_path: Path, language: str | None
) -> None:
    # The server detects the language when session.update carries none,
    # so a workload's language must reach the update the client sends.
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> list[list[dict[str, Any]]]:
        await _both(fake, _request(fake.url, clip, language=language))
        return [list(c.updates) for c in fake.connections]

    sent = _serve(body)
    want: dict[str, Any] = {"type": "session.update", "model": "ok"}
    if language is not None:
        want["language"] = language
    assert sent == [[want], [want]]


@needs_engine
def test_engine_records_an_empty_text_trace_for_a_silent_clip(
    tmp_path: Path,
) -> None:
    # A clip with no speech completes with an empty transcript and no text
    # event; the engine records empty lists, not missing ones.
    clip = _clip(tmp_path, 0.3)

    async def body(fake: FakeRealtime) -> SessionOutcome:
        engine = LaneEngineAdapter(str(_BINARY))
        await engine.start()
        try:
            return await engine.run(_request(fake.url, clip, model="silent"))
        finally:
            await engine.aclose()

    outcome = _serve(body)
    assert outcome.transcript == ""
    assert outcome.text_event_texts == []
    assert outcome.text_event_times_s == []

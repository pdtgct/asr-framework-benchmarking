"""The lane engine's grid schedule on both transports (engine tier)."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("grpc")
pytest.importorskip("riva.client")

from asrbench.adapters.lane_engine import LaneEngineAdapter  # noqa: E402
from asrbench.config import ConfigError, resolve  # noqa: E402
from asrbench.identity import FixedProbe, GitState, collect_hardware  # noqa: E402
from asrbench.outcome import END_SIGNAL_CLOCK, SessionRequest  # noqa: E402
from asrbench.runner import grid_phases, next_tick, run_benchmark  # noqa: E402
from tests.realtime_fake import FakeRealtime  # noqa: E402
from tests.riva_fake import FakeRiva, RunningFake  # noqa: E402
from tests.test_lane_engine import _BINARY, _clip, needs_engine  # noqa: E402


def test_next_tick_keeps_the_lane_grid() -> None:
    assert next_tick(10.0, 0.16, 9.0) == 10.0
    assert next_tick(10.0, 0.16, 10.0) == 10.0
    assert math.isclose(next_tick(10.0, 0.16, 10.01), 10.16)
    assert math.isclose(next_tick(10.0, 0.16, 10.32), 10.32)
    assert math.isclose(next_tick(10.0, 0.16, 10.33), 10.48)


def test_phases_are_seeded_and_bounded() -> None:
    assert grid_phases(3, 160, None) == [0.0, 0.0, 0.0]
    first = grid_phases(256, 160, 7)
    assert first == grid_phases(256, 160, 7)
    assert first != grid_phases(256, 160, 8)
    assert all(0.0 <= value < 0.16 for value in first)


def test_the_grid_needs_its_fields() -> None:
    with pytest.raises(ConfigError, match="restart_gap_ticks"):
        resolve(env={}, overrides={("workload", "window_s"): 2.0})
    with pytest.raises(ConfigError, match="needs window_s"):
        resolve(env={}, overrides={("workload", "ramp_s"): 2.0})


@needs_engine
def test_riva_session_times_the_end_signal_and_text(tmp_path: Path) -> None:
    clip = _clip(tmp_path, 0.8)
    running = RunningFake(FakeRiva(mode="growing"))

    async def main() -> Any:
        adapter = LaneEngineAdapter(str(_BINARY), transport="riva-grpc")
        await adapter.start()
        try:
            start = __import__("time").monotonic() + 0.3
            request = SessionRequest(
                endpoint_url=running.endpoint,
                model="m",
                clip_path=clip,
                label="t0-lane0-i0",
                chunk_ms=160,
                cadence_ms=None,
                timeout_s=5.0,
                lifecycle="full",
                pace=True,
                end_signal_delay_ms=160,
                stream_start_s=start,
            )
            return start, await adapter.run(request)
        finally:
            await adapter.aclose()

    try:
        start, outcome = asyncio.run(main())
    finally:
        running.stop()
    assert outcome.terminal_status == "completed", outcome.error_detail
    due = outcome.chunk_scheduled_times_s
    assert due is not None and len(due) == 5
    for index, value in enumerate(due):
        assert math.isclose(value, start + 0.16 * (index + 1), abs_tol=1e-6)
    assert outcome.end_signal_scheduled_s is not None
    assert math.isclose(outcome.end_signal_scheduled_s, due[-1] + 0.16, abs_tol=1e-6)
    assert outcome.final_latency_clock == END_SIGNAL_CLOCK
    assert outcome.final_latency_s is not None and outcome.final_latency_s >= 0
    assert outcome.protocol_extras["finals_before_end_signal"] == 0
    # Responses 2 and 4 add a word, and the final adds the last one.
    assert outcome.text_event_texts == ["w1 ", "w1 w2 ", "w1 w2 w3 "]
    receives = outcome.response_receive_times_s or []
    assert len(receives) == 6
    times = outcome.text_event_times_s or []
    assert times == [receives[1], receives[3], receives[5]]
    assert outcome.transcript == "w1 w2 w3 "


def _grid_config(url: str, transport: str, options: dict[str, Any]) -> Any:
    return resolve(
        env={},
        overrides={
            ("workload", "lanes"): 4,
            ("workload", "population"): [{"lanes": 4}],
            ("workload", "warmup"): 0,
            ("workload", "trials"): 2,
            ("workload", "chunk_ms"): 80,
            ("workload", "clip", "duration_s"): 0.4,
            ("workload", "timeout_s"): 5.0,
            ("workload", "end_signal_delay_ms"): 80,
            ("workload", "restart_gap_ticks"): 4,
            ("workload", "phase_seed"): 11,
            ("workload", "ramp_s"): 0.5,
            ("workload", "window_s"): 1.5,
            ("workload", "tail_s"): 0.3,
            ("target", "transport"): transport,
            ("target", "endpoint_url"): url,
            ("target", "model"): "ok",
            ("target", "checkpoint_id"): "declared-weights",
            ("target", "transport_options"): options,
            ("run", "pass_policy", "sustainability_policy"): "completion_fraction",
        },
    )


def _check_grid(receipt: dict[str, Any]) -> None:
    for trial in receipt["trials"]:
        grid = trial["grid"]
        tick = grid["tick_s"]
        lanes: dict[str, list[dict[str, Any]]] = {}
        for outcome in trial["outcomes"]:
            lanes.setdefault(outcome["label"].split("-")[1], []).append(outcome)
        assert len(lanes) == 4
        for lane, outcomes in lanes.items():
            phase = grid["lane_phases_s"][int(lane.removeprefix("lane"))]
            base = grid["origin_s"] + phase
            previous_end = None
            for outcome in sorted(outcomes, key=lambda o: o["label"]):
                assert outcome["terminal_status"] in ("", "completed")
                first = outcome["chunk_scheduled_times_s"][0]
                steps = (first - base) / tick
                assert abs(steps - round(steps)) < 1e-6, (lane, steps)
                assert first <= grid["deadline_s"] + 1e-9
                if previous_end is not None:
                    assert first - previous_end >= 4 * tick - 1e-6
                previous_end = outcome["end_signal_scheduled_s"]
                late = [
                    sent - due
                    for sent, due in zip(
                        outcome["chunk_send_times_s"],
                        outcome["chunk_scheduled_times_s"],
                        strict=True,
                    )
                ]
                assert min(late) >= 0
            assert len(outcomes) >= 3
    phases = [trial["grid"]["lane_phases_s"] for trial in receipt["trials"]]
    assert phases[0] != phases[1]


async def _run(config: Any, tmp_path: Path) -> dict[str, Any]:
    receipt: dict[str, Any] = await run_benchmark(
        config,
        hardware=collect_hardware(FixedProbe(None)),
        git_state=GitState(commit="unknown", dirty=False, available=False),
        materialize_dir=tmp_path,
        env={},
    )
    return receipt


@needs_engine
def test_grid_schedule_on_realtime_ws(tmp_path: Path) -> None:
    options = {
        "client": "lane-engine",
        "lane_engine_bin": str(_BINARY),
        "session_ack": "none",
        "session_ack_grace_s": 0.02,
    }

    async def main() -> dict[str, Any]:
        fake = FakeRealtime()
        await fake.start()
        try:
            return await _run(_grid_config(fake.url, "realtime-ws", options), tmp_path)
        finally:
            await fake.stop()

    receipt = asyncio.run(main())
    _check_grid(receipt)
    assert receipt["identity"]["recorded"]["adapter"] == "realtime-ws/lane-engine"


@needs_engine
def test_grid_schedule_on_riva_grpc(tmp_path: Path) -> None:
    running = RunningFake(FakeRiva(mode="growing"))
    options = {"client": "lane-engine", "lane_engine_bin": str(_BINARY)}
    try:
        receipt = asyncio.run(
            _run(_grid_config(running.endpoint, "riva-grpc", options), tmp_path)
        )
    finally:
        running.stop()
    _check_grid(receipt)
    assert receipt["identity"]["recorded"]["adapter"] == "riva-grpc/lane-engine"


def test_aiohttp_refuses_the_grid(tmp_path: Path) -> None:
    config = _grid_config("ws://127.0.0.1:9/v1/realtime", "realtime-ws", {})
    with pytest.raises(ConfigError, match="does not send"):
        asyncio.run(_run(config, tmp_path))

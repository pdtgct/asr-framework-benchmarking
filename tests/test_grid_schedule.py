"""The lane engine's grid schedule on both transports (engine tier)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("grpc")
pytest.importorskip("riva.client")

from asrbench.adapters.lane_engine import LaneEngineAdapter  # noqa: E402
from asrbench.config import ConfigError, resolve  # noqa: E402
from asrbench.identity import (  # noqa: E402
    FixedProbe,
    GitState,
    collect_hardware,
)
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
    assert math.isclose(
        outcome.end_signal_scheduled_s, due[-1] + 0.16, abs_tol=1e-6
    )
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


def _grid_config(
    url: str, transport: str, options: dict[str, Any], duration_s: float = 0.37
) -> Any:
    return resolve(
        env={},
        overrides={
            ("workload", "lanes"): 4,
            ("workload", "population"): [{"lanes": 4}],
            ("workload", "warmup"): 0,
            ("workload", "trials"): 2,
            ("workload", "chunk_ms"): 80,
            ("workload", "clip", "duration_s"): duration_s,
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
            ("target", "engine_version"): "build-1",
            ("target", "transport_options"): options,
            (
                "run",
                "pass_policy",
                "sustainability_policy",
            ): "completion_fraction",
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
            ordered = sorted(
                outcomes, key=lambda o: int(o["label"].rsplit("i", 1)[1])
            )
            for outcome in ordered:
                assert outcome["terminal_status"] in ("", "completed")
                dues = outcome["chunk_scheduled_times_s"]
                first = dues[0]
                steps = (first - base) / tick
                assert abs(steps - round(steps)) < 1e-6, (lane, steps)
                # Every chunk, the short last one included, is on a tick,
                # and the planned schedule is the one that ran.
                extras = outcome["protocol_extras"]
                assert extras["grid_first_chunk_due_s"] == pytest.approx(first)
                assert extras["grid_chunks"] == len(dues)
                for index, due in enumerate(dues):
                    assert due == pytest.approx(first + index * tick)
                assert outcome["end_signal_scheduled_s"] == pytest.approx(
                    dues[-1] + grid["end_signal_delay_ms"] / 1000
                )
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
            return await _run(
                _grid_config(fake.url, "realtime-ws", options), tmp_path
            )
        finally:
            await fake.stop()

    receipt = asyncio.run(main())
    _check_grid(receipt)
    assert (
        receipt["identity"]["recorded"]["adapter"] == "realtime-ws/lane-engine"
    )
    # The console's finalization uses the end-signal clock it names.
    finalization = receipt["trials"][0]["reduction"]["finalization_s"]
    assert finalization["clock"] == END_SIGNAL_CLOCK
    assert finalization["p99"] < 0.15
    # A WebSocket receipt measures: its empty terminal status is not a
    # failure (round-2 regression).
    from asrbench import grid

    for window in grid.window_measures(receipt):
        assert window["finals"] > 0 and window["finals_missing"] == 0
        assert window["health"]["failed_sessions"] == 0
        assert window["health"]["fail"] == []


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


def _map_config(url: str, options: dict[str, Any]) -> Any:
    return resolve(
        env={},
        overrides={
            ("workload", "lanes"): 2,
            ("workload", "population"): [{"lanes": 2}],
            ("workload", "iterations"): 1,
            ("workload", "warmup"): 0,
            ("workload", "trials"): 1,
            ("workload", "chunk_ms"): 80,
            ("workload", "clip", "duration_s"): 0.4,
            ("workload", "timeout_s"): 5.0,
            ("workload", "end_signal_delay_ms"): 80,
            ("target", "transport"): "riva-grpc",
            ("target", "endpoint_url"): url,
            ("target", "model"): "ok",
            ("target", "checkpoint_id"): "declared-weights",
            ("target", "engine_version"): "build-1",
            ("target", "transport_options"): options,
            (
                "run",
                "pass_policy",
                "sustainability_policy",
            ): "completion_fraction",
        },
    )


@needs_engine
def test_map_then_measure_on_riva(tmp_path: Path) -> None:
    from asrbench import grid

    running = RunningFake(FakeRiva(mode="growing"))
    options = {"client": "lane-engine", "lane_engine_bin": str(_BINARY)}
    try:
        map_receipt = asyncio.run(
            _run(_map_config(running.endpoint, options), tmp_path)
        )
        loaded = asyncio.run(
            _run(
                _grid_config(running.endpoint, "riva-grpc", options, 0.4),
                tmp_path,
            )
        )
    finally:
        running.stop()
    text_map = grid.text_map(map_receipt)
    (entries,) = text_map["clips"].values()
    # 0.4 s at 80 ms: five chunks; words on chunks 2 and 4. The final
    # word comes after the end signal and gives no entry.
    assert entries == [[1, "w1"], [3, "w1 w2"]]
    with pytest.raises(grid.GridError, match="not on the grid"):
        grid.window_measures(map_receipt)
    with pytest.raises(grid.GridError, match="off the grid"):
        grid.text_map(loaded)
    windows = grid.window_measures(loaded, text_map)
    with pytest.raises(grid.GridError, match="another manifest"):
        grid.window_measures(loaded, {**text_map, "manifest_digest": "x"})
    assert len(windows) == 2
    for window in windows:
        assert window["finals"] > 0 and window["finals_missing"] == 0
        assert window["text_entries"] > 0
        assert window["text_differing"] == 0 and window["text_unsent"] == 0
        assert window["text_p99_strict_s"] == window["text_p99_s"]
        assert 0 <= window["text_p99_s"] < 1.0
        assert 0 <= window["final_p99_s"] < 1.0
        health = window["health"]
        assert health["offered_load"] == 1.0
        assert health["late_restarts"] == 0
        assert health["live_sessions_min"] >= 1
    with pytest.raises(grid.GridError, match="manifest"):
        grid.first_pass_accuracy(loaded)
    (name,) = text_map["clips"]
    loaded["dataset"]["manifest"] = {
        "clips": [{"id": name.removesuffix(".wav"), "reference": "w1 w2 w3"}]
    }
    accuracy = grid.first_pass_accuracy(loaded)
    assert accuracy["rows"] == accuracy["rows_in_manifest"]
    assert accuracy["missing"] == 0 and accuracy["wer"] == 0.0
    assert accuracy["repeats"] > 0 and accuracy["repeats_differing"] == 0
    later = loaded["trials"][-1]["outcomes"][-1]
    later["transcript"] = "something else"
    assert grid.first_pass_accuracy(loaded)["repeats_differing"] == 1


def test_nearest_rank_sorts_inf_last() -> None:
    from asrbench.grid import nearest_rank

    values = [3.0, 1.0, math.inf, 2.0]
    assert nearest_rank(values, 0.5) == 2.0
    assert nearest_rank(values, 0.99) == math.inf
    assert nearest_rank([], 0.5) is None


def test_student_t_matches_tables() -> None:
    from asrbench.grid import student_t_quantile

    for df, want in ((1, 6.314), (6, 1.943), (14, 1.761), (30, 1.697)):
        assert abs(student_t_quantile(0.95, df) - want) < 5e-4


def test_repeatability_and_the_pass_rule() -> None:
    from asrbench.grid import pass_rule, repeatability, servers_needed

    def window(final: float, text: float | None) -> dict[str, Any]:
        return {
            "final_p50_s": final,
            "final_p99_s": final * 3,
            "text_p50_s": text,
            "text_p99_s": None if text is None else text * 3,
            "health": {"void": [], "fail": []},
        }

    servers = [
        [window(0.040, 0.060), window(0.041, 0.061)],
        [window(0.042, 0.062), window(0.041, 0.060)],
        [window(0.039, 0.059), window(0.040, 0.060)],
        [window(0.041, 0.061), window(0.042, 0.062)],
    ]
    report = repeatability(servers)
    assert report["repeatable"] is True
    assert report["n"] == 4
    final = report["figures"]["final_p50_s"]
    assert final["median_window_difference"] < 0.05
    # The median difference is a fraction of the route's mean.
    assert final["median_window_difference"] == pytest.approx(0.001 / 0.04075)
    # No decision while a figure is missing or infinite, or a window void.
    no_map = [[window(0.040, None), window(0.041, None)]] * 3
    assert repeatability(no_map)["repeatable"] is None
    assert repeatability(no_map)["n"] is None
    slowest = [list(server) for server in servers]
    slowest[0][0] = {**slowest[0][0], "text_p99_s": math.inf}
    report = repeatability(slowest)
    assert report["figures"]["text_p99_s"]["reason"] == "infinite"
    assert report["repeatable"] is None
    void = [list(server) for server in servers]
    void[1][1] = {
        **void[1][1],
        "health": {"void": ["lateness_p99"], "fail": []},
    }
    report = repeatability(void)
    assert report["repeatable"] is None and report["invalid_windows"]
    # HC-62: s about 2 ms on a 41 ms p50 needs more than four servers per
    # route for a 7 % bound at r = 1.10.
    needed = servers_needed(0.002, 0.041, 1.10, 0.07)
    assert needed is not None and needed > 4
    same = pass_rule(
        [0.041, 0.040, 0.042, 0.041], [0.041, 0.041, 0.040, 0.042], 1.10
    )
    assert same["passes"] is True
    slower = pass_rule(
        [0.050, 0.049, 0.051, 0.050], [0.041, 0.041, 0.040, 0.042], 1.10
    )
    assert slower["passes"] is False


def test_failed_and_missing_sessions_count_against_the_window() -> None:
    from asrbench import grid

    tick = 0.16

    def session(iteration: int, first: float, sent: bool) -> dict[str, Any]:
        dues = [first + i * tick for i in range(5)] if sent else []
        return {
            "label": f"t0-lane0-i{iteration}",
            "clip_name": "c.wav",
            # The WebSocket path leaves terminal_status empty.
            "terminal_status": "" if sent else "errored",
            "protocol_errors": [],
            "transcript": "the cat" if sent else None,
            "chunk_scheduled_times_s": dues,
            "chunk_send_times_s": [d + 0.001 for d in dues],
            "end_signal_scheduled_s": dues[-1] + tick if sent else None,
            "final_latency_s": 0.02 if sent else None,
            "text_event_times_s": [dues[-1] + 0.03] if sent else [],
            "text_event_texts": ["The cat!"] if sent else [],
            "runner_started_s": first - tick,
            "runner_ended_s": first + 1.0,
            "protocol_extras": {
                "grid_first_chunk_due_s": first,
                "grid_chunks": 5,
                "late_restart": False,
            },
        }

    record = {
        "origin_s": 0.0,
        "lane_phases_s": [0.0],
        "window_start_s": 1.0,
        "window_end_s": 3.0,
        "tick_s": tick,
        "restart_gap_ticks": 4,
        "end_signal_delay_ms": 160,
        "play_chunks": [5],
    }
    window = (1.0, 3.0)
    # The lane's second session (first chunk due 1.60 s) failed to open.
    trial = {
        "grid": record,
        "outcomes": [session(0, 0.16, True), session(1, 1.60, False)],
    }
    assert grid.final_latencies(trial, window) == [math.inf]
    health = grid.window_health(trial, window)
    assert health["chunks_scheduled"] == 5 and health["chunks_sent"] == 0
    assert health["offered_load"] == 0.0
    assert (
        health["failed_sessions"] == 1 and "failed_sessions" in health["fail"]
    )
    # A lane that stalled and never started the session loses it as well.
    stalled = {"grid": record, "outcomes": [session(0, 0.16, True)]}
    stalled_health = grid.window_health(stalled, window)
    assert stalled_health["offered_load"] == 0.0
    # Low offered load fails the window; it does not void it.
    assert "offered_load" in stalled_health["fail"]
    assert "offered_load" not in stalled_health["void"]
    # No chunk sent means no lateness sample: a server failure, not a void.
    assert stalled_health["void"] == [] and health["void"] == []
    # Text matches under the measure's normalization.
    clean = {"grid": record, "outcomes": [session(1, 1.60, True)]}
    text_map = {"clips": {"c.wav": [[4, "the CAT"]]}}
    delays, accounting = grid.text_delays(clean, window, text_map, tick)
    assert delays == [pytest.approx(0.03)] and accounting["differing"] == 0
    # Text that differs from the map: on Riva the delay runs to the first
    # response at least as long as the entry; on WebSocket it counts as
    # faster than all others; strict counts it as slowest.
    other = {"clips": {"c.wav": [[4, "the dog"]]}}
    riva = session(1, 1.60, True)
    # Five chunk responses, then the end signal's flush; every text event
    # is also a response.
    riva["response_receive_times_s"] = [1.61, 1.77, 1.93, 2.09, 2.25, 2.27]
    riva["text_event_times_s"] = [2.09, 2.27]
    riva["text_event_texts"] = ["the", "the cat"]
    riva_trial = {"grid": record, "outcomes": [riva]}
    delays, accounting = grid.text_delays(riva_trial, window, other, tick)
    assert delays == [pytest.approx(2.27 - 2.24)]
    assert accounting["differing"] == 1 and accounting["strict"] == [math.inf]
    delays, _ = grid.text_delays(riva_trial, window, other, tick, "realtime-ws")
    assert delays == [-math.inf]
    # Riva records a text event only when the text changes, so a differing
    # entry is timed by responses: the text already as long as the entry at
    # the chunk's response gives that response; none long enough gives the
    # last response.
    steady = session(1, 1.60, True)
    steady["response_receive_times_s"] = [1.61, 1.77, 1.93, 2.09, 2.25]
    steady["text_event_times_s"] = [1.61]
    steady["text_event_texts"] = ["the cat"]
    steady_trial = {"grid": record, "outcomes": [steady]}
    entries = {"clips": {"c.wav": [[2, "the dog"], [3, "the dog ran"]]}}
    delays, accounting = grid.text_delays(steady_trial, window, entries, tick)
    assert delays == [pytest.approx(1.93 - 1.92), pytest.approx(2.25 - 2.08)]
    assert accounting["differing"] == 2
    # Text that matched before its chunk was due matches, with a negative
    # delay; whether an entry differs does not depend on arrival times.
    early = {"clips": {"c.wav": [[3, "the cat"]]}}
    delays, accounting = grid.text_delays(steady_trial, window, early, tick)
    assert delays == [pytest.approx(1.61 - 2.08)]
    assert accounting["differing"] == 0
    # A later matching change does not move it: the delay runs to the
    # first matching event.
    grown = dict(steady)
    grown["text_event_times_s"] = [1.61, 2.25]
    grown["text_event_texts"] = ["the cat", "the cat sat"]
    grown_trial = {"grid": record, "outcomes": [grown]}
    delays, _ = grid.text_delays(grown_trial, window, early, tick)
    assert delays == [pytest.approx(1.61 - 2.08)]
    # A chunk the server never answered counts as slowest.
    unanswered = dict(steady)
    unanswered["response_receive_times_s"] = [1.61, 1.77]
    unanswered_trial = {"grid": record, "outcomes": [unanswered]}
    delays, _ = grid.text_delays(unanswered_trial, window, entries, tick)
    assert delays == [math.inf, math.inf]
    assert grid.final_latencies(clean, window) == [pytest.approx(0.02)]
    assert grid.normalize_text("Don't  stop, NOW!") == "don't stop now"
    # A completed session whose last event came over 10 s late fails.
    late = session(1, 1.60, True)
    late["final_latency_s"] = 10.5
    late_trial = {"grid": record, "outcomes": [late]}
    assert grid.final_latencies(late_trial, window) == [math.inf]
    assert grid.window_health(late_trial, window)["failed_sessions"] == 1


def test_grid_measures_refuse_an_unknown_transport() -> None:
    from asrbench import grid

    receipt = {"identity": {"recorded": {"adapter": "mock"}}, "trials": []}
    with pytest.raises(grid.GridError, match="realtime-ws or riva-grpc"):
        grid.window_measures(receipt)


def test_map_entries_follow_normalized_growth_and_bind_strictly() -> None:
    from asrbench import grid

    outcome = {
        "clip_name": "c.wav",
        "transcript": "The cat.",
        "terminal_status": "completed",
        "protocol_errors": [],
        "chunk_send_times_s": [0.1, 0.2, 0.3, 0.4],
        "response_receive_times_s": [1.0, 2.0, 3.0, 4.0, 5.0],
        "text_event_times_s": [1.0, 2.0, 3.0, 4.0, 5.0],
        # Growth, a retraction, regrowth, then a case and punctuation change.
        "text_event_texts": ["the", "the cat", "the", "the cat", "The cat."],
    }
    receipt = {
        "run_id": "m",
        "dataset": {},
        "identity": {
            "target": {"checkpoint": {"id": "ckpt", "revision": None}},
            "recorded": {
                "adapter": "riva-grpc/lane-engine",
                "engine": {"version": "build-1"},
                "precision": None,
            },
        },
        "resolved_config": {"workload": {"lanes": 32, "chunk_ms": 160}},
        "trials": [{"outcomes": [outcome]}],
    }
    built = grid.text_map(receipt)
    assert built["clips"]["c.wav"] == [[0, "the"], [1, "the cat"]]
    # Genuine growth after a retraction is an entry: "a dog" lengthens "a".
    grown = json.loads(json.dumps(receipt))
    grown["trials"][0]["outcomes"][0]["text_event_texts"] = [
        "the",
        "the cat",
        "a",
        "a dog",
        "a dog ran",
    ]
    # "a dog ran" came in the fifth response, after the last audio
    # message: it completes no chunk and gives no entry.
    assert grid.text_map(grown)["clips"]["c.wav"] == [
        [0, "the"],
        [1, "the cat"],
        [3, "a dog"],
    ]
    # A receipt that declares no build binds nothing, on either side.
    unbuilt = json.loads(json.dumps(receipt))
    unbuilt["identity"]["recorded"]["engine"]["version"] = None
    with pytest.raises(grid.GridError, match="records no engine_version"):
        grid.text_map(unbuilt)
    # A receipt from an adapter that records no text events makes no map.
    silent = json.loads(json.dumps(receipt))
    del silent["trials"][0]["outcomes"][0]["text_event_texts"]
    del silent["trials"][0]["outcomes"][0]["text_event_times_s"]
    with pytest.raises(grid.GridError, match="no text events"):
        grid.text_map(silent)
    other = json.loads(json.dumps(receipt))
    other["identity"]["recorded"]["engine"]["version"] = None
    with pytest.raises(grid.GridError, match="engine_version"):
        grid._check_binding(built, other)
    grid._check_binding(built, receipt)


def _map_receipt(
    outcomes: list[dict[str, Any]], **workload: Any
) -> dict[str, Any]:
    return {
        "run_id": "m",
        "dataset": {},
        "identity": {
            "target": {"checkpoint": {"id": "ckpt", "revision": None}},
            "recorded": {
                "adapter": "riva-grpc/lane-engine",
                "engine": {"version": "build-1"},
                "precision": None,
            },
        },
        "resolved_config": {
            "workload": {"lanes": 32, "chunk_ms": 160, **workload}
        },
        "trials": [{"outcomes": outcomes}],
    }


def test_text_after_the_end_signal_gives_no_map_entry() -> None:
    from asrbench import grid

    outcome = {
        "clip_name": "c.wav",
        "transcript": "the cat sat",
        "terminal_status": "completed",
        "protocol_errors": [],
        "chunk_send_times_s": [0.1, 0.2, 0.3],
        "end_signal_sent_s": 2.5,
        "response_receive_times_s": [1.0, 2.0, 3.0, 4.0],
        "text_event_times_s": [1.0, 2.0, 3.0, 4.0],
        # Response 2 answers the last chunk but arrives after the end
        # signal; response 3 answers no chunk at all.
        "text_event_texts": ["the", "the cat", "the cat sat", "the cat sat on"],
    }
    built = grid.text_map(_map_receipt([outcome]))
    assert built["clips"]["c.wav"] == [[0, "the"], [1, "the cat"]]
    # Without a recorded end signal only the response index decides.
    del outcome["end_signal_sent_s"]
    built = grid.text_map(_map_receipt([outcome]))
    assert built["clips"]["c.wav"] == [
        [0, "the"],
        [1, "the cat"],
        [2, "the cat sat"],
    ]


def test_chunk_late_matches_are_counted() -> None:
    from asrbench import grid

    tick = 0.16
    first = 1.0
    dues = [first + i * tick for i in range(3)]
    outcome = {
        "label": "t0-lane0-i0",
        "clip_name": "c.wav",
        "terminal_status": "",
        "protocol_errors": [],
        "transcript": "the cat sat",
        "chunk_send_times_s": dues,
        "response_receive_times_s": [],
        # "the" 10 ms after its chunk; "the cat" a whole tick late;
        # "the cat sat" never matches.
        "text_event_times_s": [dues[0] + 0.01, dues[1] + tick + 0.01],
        "text_event_texts": ["the", "the cat"],
        "protocol_extras": {"grid_first_chunk_due_s": first, "grid_chunks": 3},
    }
    text_map = {
        "clips": {"c.wav": [[0, "the"], [1, "the cat"], [2, "the dog"]]}
    }
    trial = {"outcomes": [outcome]}
    values, accounting = grid.text_delays(
        trial, (0.0, 10.0), text_map, tick, "realtime-ws"
    )
    assert accounting["matched"] == 2
    assert accounting["chunk_late"] == 1
    assert accounting["differing"] == 1
    assert values[2] == -math.inf


def test_text_check_reads_each_clips_first_play() -> None:
    from asrbench import grid

    tick = 0.16

    def mapped(name: str) -> dict[str, Any]:
        return {
            "clip_name": name,
            "transcript": "the cat",
            "terminal_status": "completed",
            "protocol_errors": [],
            "chunk_send_times_s": [0.1, 0.2, 0.3],
            "response_receive_times_s": [1.0, 2.0, 3.0],
            "text_event_times_s": [1.0, 2.0],
            "text_event_texts": ["the", "the cat"],
        }

    names = ["a.wav", "b.wav", "c.wav", "d.wav"]
    text_map = grid.text_map(_map_receipt([mapped(n) for n in names]))

    def play(
        name: str,
        start: float,
        texts: list[str],
        times: list[float],
        ok: bool = True,
    ) -> dict[str, Any]:
        dues = [start + i * tick for i in range(3)]
        return {
            "label": f"t0-{name}-{start}",
            "clip_name": name,
            "terminal_status": "" if ok else "errored",
            "protocol_errors": [],
            "transcript": texts[-1] if ok else None,
            "runner_started_s": start,
            "chunk_scheduled_times_s": dues,
            "chunk_send_times_s": dues,
            "text_event_times_s": [start + t for t in times],
            "text_event_texts": texts,
        }

    receipt = _map_receipt(
        [
            play("a.wav", 1.0, ["the", "the cat"], [0.01, 0.17]),  # on time
            play("b.wav", 2.0, ["the", "the cat"], [0.01, 0.33]),  # late
            play("c.wav", 3.0, ["the", "the dog"], [0.01, 0.17]),  # differs
            play("d.wav", 4.0, ["x"], [0.0], ok=False),  # failed
            # A repeat of the late clip, played later: not counted.
            play("b.wav", 9.0, ["the", "the cat"], [0.01, 0.33]),
        ]
    )
    receipt["identity"]["recorded"]["adapter"] = "realtime-ws/lane-engine"
    checked = grid.text_check(receipt, text_map)
    assert checked["plays"] == 5 and checked["clips"] == 4
    assert checked["failed_first_plays"] == 1
    assert checked["entries"] == 6 and checked["matched"] == 5
    assert checked["chunk_late"] == 1 and checked["differing"] == 1
    assert checked["chunk_late_share"] == pytest.approx(0.2)
    assert checked["investigate"] == ["differing", "chunk_late"]
    assert checked["differing_clips"] == ["c.wav"]
    assert checked["chunk_late_clips"] == ["b.wav"]
    on_grid = json.loads(json.dumps(receipt))
    on_grid["resolved_config"]["workload"]["window_s"] = 60
    with pytest.raises(grid.GridError, match="off the grid"):
        grid.text_check(on_grid, text_map)
    # A completed first play without text events, or without the scheduled
    # time of a mapped chunk, is refused rather than counted.
    silent = json.loads(json.dumps(receipt))
    del silent["trials"][0]["outcomes"][0]["text_event_texts"]
    with pytest.raises(grid.GridError, match="no text events"):
        grid.text_check(silent, text_map)
    # A first play that recorded an empty trace (no speech heard) is a
    # session with no text: its entries differ.
    empty = json.loads(json.dumps(receipt))
    empty["trials"][0]["outcomes"][0].update(
        {"transcript": "", "text_event_texts": [], "text_event_times_s": []}
    )
    assert grid.text_check(empty, text_map)["differing"] == 3
    unscheduled = json.loads(json.dumps(receipt))
    unscheduled["trials"][0]["outcomes"][0]["chunk_scheduled_times_s"] = [1.0]
    with pytest.raises(grid.GridError, match="no scheduled time"):
        grid.text_check(unscheduled, text_map)


def test_a_map_of_another_version_is_refused() -> None:
    from asrbench import grid

    outcome = {
        "clip_name": "c.wav",
        "transcript": "the cat",
        "terminal_status": "completed",
        "protocol_errors": [],
        "chunk_send_times_s": [0.1, 0.2],
        "end_signal_sent_s": 2.5,
        "response_receive_times_s": [1.0, 2.0, 3.0],
        "text_event_times_s": [1.0, 2.0, 3.0],
        "text_event_texts": ["the", "the cat", "the cat sat"],
    }
    receipt = _map_receipt([outcome])
    built = grid.text_map(receipt)
    assert built["map_version"] == grid.TEXT_MAP_VERSION
    assert built["dropped"] == {
        "after_last_audio": 1,
        "after_end_signal_sent": 0,
    }
    grid._check_binding(built, receipt)
    old = {k: v for k, v in built.items() if k != "map_version"}
    with pytest.raises(grid.GridError, match="rebuild it"):
        grid._check_binding(old, receipt)


def test_repeatability_pools_the_text_shares_and_flags_them() -> None:
    from asrbench import grid

    def window(late: int, differing: int) -> dict[str, Any]:
        return {
            "trial_index": 0,
            "health": {"void": [], "fail": []},
            "final_p50_s": 0.038,
            "final_p99_s": 0.05,
            "text_p50_s": 0.037,
            "text_p99_s": 0.06,
            "text_entries": 1000,
            "text_matched": 1000 - differing,
            "text_differing": differing,
            "text_chunk_late": late,
        }

    quiet = grid.repeatability([[window(2, 3), window(2, 3)]] * 4)
    assert quiet["text"]["chunk_late_share"] == pytest.approx(2 / 997)
    assert quiet["text"]["investigate"] == []
    loud = grid.repeatability([[window(10, 20), window(0, 0)]] * 4)
    assert loud["text"]["entries"] == 8000
    assert loud["text"]["differing_share"] == pytest.approx(80 / 8000)
    assert loud["text"]["chunk_late_share"] == pytest.approx(40 / 7920)
    assert loud["text"]["investigate"] == ["chunk_late"]
    # Without the map's counts the shares are unavailable, not zero.
    bare = window(0, 0)
    del bare["text_matched"]
    assert grid.repeatability([[bare, bare]] * 4)["text"] == {
        "available": False
    }


@pytest.mark.parametrize(
    "preset",
    [
        "two-route-websocket.json",
        "two-route-riva.json",
        "riva-text-map.json",
        "websocket-text-check.json",
    ],
)
def test_two_route_presets_resolve_and_send_their_options(
    tmp_path: Path, preset: str
) -> None:
    from asrbench.adapters.lane_engine import LaneEngineAdapter
    from asrbench.config import resolve
    from asrbench.runner import _refuse_unsent_options
    from tests.test_corpus_run import _manifest

    manifest = _manifest(tmp_path)
    config = resolve(
        preset_path=Path("presets") / preset,
        env={},
        overrides={("workload", "manifest", "path"): str(manifest)},
    )
    adapter = LaneEngineAdapter(
        "asrbench-load", transport=config.target.transport
    )
    _refuse_unsent_options(adapter, config.workload)

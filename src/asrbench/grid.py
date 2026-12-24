"""Measures of a grid-schedule receipt, the text map, and repeatability.

A grid-schedule receipt (``GRID_SCHEDULE_DEFINITION``) holds, for every
trial, the window and every session's due times, send times and text
events. This module reads them; it never runs a session. Its measures:

- **Final latency** (:data:`FINAL_LATENCY_DEFINITION`): from when the end
  signal was due to the last transcript event, for each session whose end
  signal was due in the window.
- **Text delay** (:data:`TEXT_DELAY_DEFINITION`): from when a chunk was due
  to the first event whose text begins with the text that this chunk
  completes, as the text map gives it.
- **Window health**: client timer lateness, offered load against the
  schedule, live sessions and late restarts.
- **First-pass accuracy** (:data:`FIRST_PASS_DEFINITION`): pooled word
  error rate over each manifest row's first play, and the number of later
  plays whose transcript differs from the first.

The text map comes from a ``riva-grpc`` receipt that is not on the grid
schedule and has at most :data:`MAP_MAX_LANES` lanes, where the server
answers audio message ``i`` with response ``i``. :func:`window_measures`
refuses such a receipt, so a map pass yields no grid figure.

Quantiles are nearest rank over all values of a window, with an unmatched
or missing value counted as slower than every other.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from asrbench.wer import edit_counts, normalize

#: Version of the measures this module computes.
GRID_MEASURE_VERSION = "1"
FINAL_LATENCY_DEFINITION = (
    "Seconds from when the end signal was due (end_signal_delay_ms after "
    "the last chunk was due) to the last transcript event: "
    "transcription.done on realtime-ws, the stream's last response on "
    "riva-grpc. A session counts when its end signal was due in the "
    "window. A session in the window without a final counts as slower "
    "than every other."
)
TEXT_DELAY_DEFINITION = (
    "Seconds from when chunk i was due to the first text event whose "
    "cumulative text, with runs of whitespace collapsed and ends "
    "stripped, begins with the text map's entry for chunk i of that clip. "
    "An entry counts when its chunk was due in the window. An entry with "
    "no such event within TEXT_MATCH_LIMIT_S of its chunk, or whose chunk "
    "was not sent, counts as slower than every other."
)
TEXT_MAP_DEFINITION = (
    "For each clip, the cumulative text after each response that "
    "lengthened it, keyed by the chunk that response answers: response i "
    "answers audio message i, and a response after the last audio message "
    "(the end signal's flush) is keyed by the last chunk. Taken from a "
    "riva-grpc receipt off the grid schedule with at most MAP_MAX_LANES "
    "lanes; where a clip was played more than once, its first play."
)
FIRST_PASS_DEFINITION = (
    "Pooled word error rate, under the receipt's normalization policy, "
    "over the first play of each manifest row in the receipt (trials in "
    "order, then by session start). A row whose first play has no "
    "transcript is counted in missing and not scored. A row is the "
    "manifest clip a session played. A repeat is a later "
    "play of the same row; it differs when its transcript, normalized, is "
    "not the first play's, or when exactly one of the two is missing."
)
#: Seconds after its chunk was due within which an entry may match.
TEXT_MATCH_LIMIT_S = 10.0
#: A window whose client timer lateness p99 is above this is void.
LATENESS_P99_LIMIT_S = 0.005
#: A window whose offered load is below this fraction is void.
OFFERED_LOAD_MIN = 0.98
#: The largest lane count a text map may come from.
MAP_MAX_LANES = 32


class GridError(ValueError):
    """A receipt cannot give the measure asked for."""


def nearest_rank(values: Sequence[float], q: float) -> float | None:
    """Return the nearest-rank ``q`` quantile; ``inf`` sorts last."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


def normalize_text(text: str) -> str:
    """Collapse runs of whitespace to one space and strip both ends."""
    return " ".join(text.split())


def _in(due: float, window: tuple[float, float]) -> bool:
    return window[0] <= due < window[1]


def _grid(trial: Mapping[str, Any]) -> Mapping[str, Any]:
    grid = trial.get("grid")
    if not isinstance(grid, Mapping):
        raise GridError(
            "the trial is not on the grid schedule; a text-map pass gives "
            "no window measure"
        )
    return grid


def _lane(label: str) -> int:
    return int(label.split("-")[1].removeprefix("lane"))


def final_latencies(
    trial: Mapping[str, Any], window: tuple[float, float]
) -> list[float]:
    """Return the window's final latencies, ``inf`` for a missing final."""
    values: list[float] = []
    for outcome in trial["outcomes"]:
        due = outcome.get("end_signal_scheduled_s")
        if due is None or not _in(due, window):
            continue
        latency = outcome.get("final_latency_s")
        done = outcome.get("transcript") is not None
        values.append(
            float(latency) if done and latency is not None else math.inf
        )
    return values


def text_delays(
    trial: Mapping[str, Any],
    window: tuple[float, float],
    text_map: Mapping[str, Any],
    tick: float,
) -> tuple[list[float], dict[str, int]]:
    """Return the window's text delays and their accounting.

    Raises:
        GridError: A played clip is not in the map.
    """
    clips: Mapping[str, Any] = text_map["clips"]
    values: list[float] = []
    unmatched = 0
    unsent = 0
    for outcome in trial["outcomes"]:
        due_times = outcome.get("chunk_scheduled_times_s") or []
        name = outcome["clip_name"]
        if name not in clips:
            raise GridError(f"clip {name} is not in the text map")
        events = list(
            zip(
                outcome.get("text_event_times_s") or [],
                (
                    normalize_text(t)
                    for t in outcome.get("text_event_texts") or []
                ),
                strict=True,
            )
        )
        if not due_times:
            # Nothing was sent, so no chunk has a due time to place in a
            # window; window_health counts the session.
            continue
        for chunk, text in clips[name]:
            # A chunk the session did not send was due on its tick.
            due = (
                due_times[chunk]
                if chunk < len(due_times)
                else due_times[0] + chunk * tick
            )
            if not _in(due, window):
                continue
            if chunk >= len(due_times):
                unsent += 1
                values.append(math.inf)
                continue
            wanted = normalize_text(text)
            found = next(
                (
                    at
                    for at, have in events
                    if at >= due and have.startswith(wanted)
                ),
                None,
            )
            if found is None or found - due > TEXT_MATCH_LIMIT_S:
                unmatched += 1
                values.append(math.inf)
            else:
                values.append(found - due)
    return values, {"unmatched": unmatched, "unsent": unsent}


def window_health(
    trial: Mapping[str, Any], window: tuple[float, float]
) -> dict[str, Any]:
    """Client timer lateness, offered load, live sessions, late restarts."""
    grid = _grid(trial)
    tick = float(grid["tick_s"])
    gap = int(grid["restart_gap_ticks"])
    lateness: list[float] = []
    sent = 0
    lost = 0
    late_restarts = 0
    by_lane: dict[int, list[Mapping[str, Any]]] = {}
    for outcome in trial["outcomes"]:
        by_lane.setdefault(_lane(outcome["label"]), []).append(outcome)
        due_times = outcome.get("chunk_scheduled_times_s") or []
        send_times = outcome.get("chunk_send_times_s") or []
        for due, at in zip(due_times, send_times, strict=False):
            if _in(due, window):
                sent += 1
                lateness.append(at - due)
        # Chunks of the clip that were never sent, on their ticks.
        expected = math.ceil(
            round(outcome["audio_duration_s"] * 1000 / outcome["chunk_ms"], 6)
        )
        if due_times and len(due_times) < expected:
            for index in range(len(due_times), expected):
                if _in(due_times[0] + index * tick, window):
                    lost += 1
    phases = grid["lane_phases_s"]
    for lane, outcomes in by_lane.items():
        ordered = sorted(
            outcomes, key=lambda o: int(o["label"].rsplit("i", 1)[1])
        )
        base = float(grid["origin_s"]) + float(phases[lane])
        for previous, current in zip(ordered, ordered[1:], strict=False):
            if not current.get("protocol_extras", {}).get("late_restart"):
                continue
            end = previous.get("end_signal_scheduled_s")
            first = (current.get("chunk_scheduled_times_s") or [None])[0]
            if end is None or first is None:
                continue
            planned = _next_tick(base, tick, end + gap * tick)
            if _in(first, window) or _in(planned, window):
                late_restarts += 1
            at = planned
            while at < first - 1e-9:
                if _in(at, window):
                    lost += 1
                at += tick
    unplaced = sum(
        1
        for outcome in trial["outcomes"]
        if not outcome.get("chunk_scheduled_times_s")
        and outcome.get("runner_started_s") is not None
        and _in(float(outcome["runner_started_s"]), window)
    )
    live = _live_sessions(trial["outcomes"], window)
    offered = sent / (sent + lost) if sent + lost else None
    p99 = nearest_rank(lateness, 0.99)
    return {
        "chunks_sent": sent,
        "chunks_lost_to_schedule": lost,
        "offered_load": offered,
        "lateness_p50_s": nearest_rank(lateness, 0.50),
        "lateness_p99_s": p99,
        "late_restarts": late_restarts,
        "sessions_without_audio": unplaced,
        "live_sessions_mean": live[0],
        "live_sessions_min": live[1],
        "void": _void(p99, offered),
    }


def _void(p99: float | None, offered: float | None) -> list[str]:
    reasons = []
    if p99 is None or p99 > LATENESS_P99_LIMIT_S:
        reasons.append("lateness_p99")
    if offered is None or offered < OFFERED_LOAD_MIN:
        reasons.append("offered_load")
    return reasons


def _next_tick(grid_s: float, tick_s: float, at_s: float) -> float:
    if at_s <= grid_s:
        return grid_s
    return grid_s + math.ceil((at_s - grid_s) / tick_s - 1e-9) * tick_s


def _live_sessions(
    outcomes: Iterable[Mapping[str, Any]], window: tuple[float, float]
) -> tuple[float | None, int | None]:
    """Time-weighted mean and minimum of open sessions over the window."""
    edges: list[tuple[float, int]] = []
    for outcome in outcomes:
        start = outcome.get("runner_started_s")
        end = outcome.get("runner_ended_s")
        if start is None or end is None:
            continue
        edges.append((float(start), 1))
        edges.append((float(end), -1))
    if not edges:
        return None, None
    # An end and a start at one instant count the end first.
    edges.sort(key=lambda item: (item[0], item[1]))
    open_now = 0
    at = window[0]
    total = 0.0
    lowest: int | None = None
    index = 0
    while index < len(edges) and edges[index][0] <= window[0]:
        open_now += edges[index][1]
        index += 1
    while at < window[1]:
        nxt = edges[index][0] if index < len(edges) else window[1]
        nxt = min(nxt, window[1])
        if nxt > at:
            total += open_now * (nxt - at)
            lowest = open_now if lowest is None else min(lowest, open_now)
        at = nxt
        while index < len(edges) and edges[index][0] <= at:
            open_now += edges[index][1]
            index += 1
        if index >= len(edges) and at >= window[1]:
            break
    return total / (window[1] - window[0]), lowest


def window_measures(
    receipt: Mapping[str, Any], text_map: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Return one record per trial (window) of a grid-schedule receipt.

    Raises:
        GridError: The receipt is not on the grid schedule, the map
            comes from another manifest, or a clip is missing from the map.
    """
    if text_map is not None and text_map.get("manifest_digest") != (
        _manifest_digest(receipt)
    ):
        raise GridError("the text map comes from another manifest")
    records = []
    for trial in receipt["trials"]:
        grid = _grid(trial)
        window = (float(grid["window_start_s"]), float(grid["window_end_s"]))
        finals = final_latencies(trial, window)
        record: dict[str, Any] = {
            "trial_index": trial["trial_index"],
            "phase_seed": grid.get("phase_seed"),
            "finals": len(finals),
            "finals_missing": sum(1 for v in finals if math.isinf(v)),
            "final_p50_s": nearest_rank(finals, 0.50),
            "final_p99_s": nearest_rank(finals, 0.99),
            "health": window_health(trial, window),
        }
        if text_map is not None:
            delays, accounting = text_delays(
                trial, window, text_map, float(grid["tick_s"])
            )
            record.update(
                {
                    "text_entries": len(delays),
                    "text_unmatched": accounting["unmatched"],
                    "text_unsent": accounting["unsent"],
                    "text_p50_s": nearest_rank(delays, 0.50),
                    "text_p99_s": nearest_rank(delays, 0.99),
                }
            )
        records.append(record)
    return records


def first_pass_accuracy(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Score each manifest row's first play and count differing repeats."""
    policy = receipt["resolved_config"]["run"]["pass_policy"][
        "normalization_policy"
    ]
    manifest = receipt["dataset"].get("manifest")
    if manifest is None:
        raise GridError("first-pass accuracy needs a manifest receipt")
    references = {clip["id"]: clip["reference"] for clip in manifest["clips"]}
    first: dict[str, list[str] | None] = {}
    repeats = differing = 0
    for trial in receipt["trials"]:
        plays = sorted(
            trial["outcomes"],
            key=lambda o: float(o.get("runner_started_s") or 0),
        )
        for outcome in plays:
            row = str(outcome["clip_name"]).removesuffix(".wav")
            text = outcome.get("transcript")
            tokens = None if text is None else normalize(text, policy)
            if row not in first:
                first[row] = tokens
                continue
            repeats += 1
            if tokens != first[row]:
                differing += 1
    edits = reference_tokens = missing = 0
    for row, tokens in first.items():
        if tokens is None:
            missing += 1
            continue
        reference = normalize(references[row], policy)
        edits += sum(edit_counts(reference, tokens))
        reference_tokens += len(reference)
    return {
        "definition": FIRST_PASS_DEFINITION,
        "normalization_policy": policy,
        "rows": len(first),
        "rows_in_manifest": len(references),
        "missing": missing,
        "edits": edits,
        "reference_tokens": reference_tokens,
        "wer": edits / reference_tokens if reference_tokens else None,
        "repeats": repeats,
        "repeats_differing": differing,
    }


def _manifest_digest(receipt: Mapping[str, Any]) -> str | None:
    manifest = receipt["dataset"].get("manifest")
    return None if manifest is None else manifest.get("digest")


def text_map(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Build the text map from a ``riva-grpc`` receipt off the grid.

    Raises:
        GridError: The receipt is on the grid schedule, has more than
            :data:`MAP_MAX_LANES` lanes, is not ``riva-grpc``, or a clip
            has no completed session.
    """
    workload = receipt["resolved_config"]["workload"]
    adapter = receipt["identity"]["recorded"].get("adapter", "")
    if not str(adapter).startswith("riva-grpc"):
        raise GridError(f"a text map needs a riva-grpc receipt, not {adapter}")
    if workload.get("window_s") is not None:
        raise GridError("a text map comes from a pass off the grid schedule")
    if int(workload["lanes"]) > MAP_MAX_LANES:
        raise GridError(f"a text map comes from at most {MAP_MAX_LANES} lanes")
    clips: dict[str, list[list[Any]]] = {}
    finals: dict[str, str] = {}
    for trial in receipt["trials"]:
        for outcome in trial["outcomes"]:
            name = outcome["clip_name"]
            if name in clips or outcome.get("transcript") is None:
                continue
            responses = outcome.get("response_receive_times_s") or []
            chunks = len(outcome.get("chunk_send_times_s") or [])
            if not chunks:
                continue
            position = {at: index for index, at in enumerate(responses)}
            entries = []
            for at, text in zip(
                outcome.get("text_event_times_s") or [],
                outcome.get("text_event_texts") or [],
                strict=True,
            ):
                index = position.get(at)
                if index is None:
                    raise GridError(f"{name}: a text event is not a response")
                entries.append([min(index, chunks - 1), text])
            clips[name] = entries
            finals[name] = outcome["transcript"]
    return {
        "definition": TEXT_MAP_DEFINITION,
        "source_run_id": receipt.get("run_id"),
        "manifest_digest": _manifest_digest(receipt),
        "build": receipt["identity"]["recorded"].get("transport_options"),
        "clips": clips,
        "finals": finals,
    }


# -- repeatability and the pass rule -----------------------------------


def student_t_quantile(p: float, df: int) -> float:
    """Return the ``p`` quantile of Student's t with ``df`` degrees."""
    if not 0.5 <= p < 1 or df < 1:
        raise ValueError("p must be in [0.5, 1) and df at least 1")
    low, high = 0.0, 1000.0
    for _ in range(200):
        mid = (low + high) / 2
        if _t_cdf(mid, df) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - tail if t >= 0 else tail


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) by its continued fraction."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1 - x)
    )
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    f = d
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + numerator * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + numerator / c
            c = c if abs(c) > tiny else tiny
            f *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return front * f / a


#: Figures compared: measure key, quantile key, ratio limit r, n target.
FIGURES = (
    ("final", "final_p50_s", 1.10, 0.07),
    ("final", "final_p99_s", 1.15, 0.10),
    ("text", "text_p50_s", 1.10, 0.07),
    ("text", "text_p99_s", 1.15, 0.10),
)


def servers_needed(
    s: float, mean: float, r: float, target: float, *, least: int = 4
) -> int | None:
    """Return the smallest ``n >= least`` meeting the bound.

    The bound is ``t * s * sqrt((1 + r^2) / n) <= target * mean``, with
    ``t`` the 0.95 quantile at ``2n - 2`` degrees of freedom.
    """
    for n in range(least, 201):
        t = student_t_quantile(0.95, 2 * n - 2)
        if t * s * math.sqrt((1 + r * r) / n) <= target * mean:
            return n
    return None


def repeatability(
    servers: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Summarize one configuration's servers, each a list of two windows.

    A server's value is the mean of its two windows' quantiles. Returns,
    per figure, the windows' relative differences, their median, the
    servers' standard deviation s, and the servers needed per route.
    """
    if len(servers) < 3:
        raise GridError("the repeatability check needs at least three servers")
    report: dict[str, Any] = {"servers": len(servers), "figures": {}}
    for _, key, r, target in FIGURES:
        raw = [[w.get(key) for w in server] for server in servers]
        if any(v is None for server in raw for v in server):
            report["figures"][key] = {"available": False}
            continue
        windows = [[float(v or 0.0) for v in server] for server in raw]
        if any(len(server) != 2 for server in windows):
            raise GridError("each server needs exactly two windows")
        values = [statistics.fmean(server) for server in windows]
        differences = [abs(a - b) / ((a + b) / 2) for a, b in windows]
        mean = statistics.fmean(values)
        s = statistics.stdev(values)
        report["figures"][key] = {
            "available": True,
            "server_values": values,
            "window_differences": differences,
            "median_window_difference": statistics.median(differences),
            "mean": mean,
            "s": s,
            "servers_needed": servers_needed(s, mean, r, target),
        }
    p50s = [
        report["figures"][key]
        for key in ("final_p50_s", "text_p50_s")
        if report["figures"].get(key, {}).get("available")
    ]
    needed = [
        f["servers_needed"]
        for f in report["figures"].values()
        if f.get("available")
    ]
    report["repeatable"] = (
        bool(p50s)
        and all(f["median_window_difference"] <= 0.05 for f in p50s)
        and all(n is not None and n <= 8 for n in needed)
    )
    report["n"] = max((n for n in needed if n is not None), default=None)
    return report


def pass_rule(
    riva: Sequence[float], websocket: Sequence[float], r: float
) -> dict[str, Any]:
    """Apply ``R - r W + t s sqrt((1 + r^2) / n) <= 0`` to server values."""
    n = len(riva)
    if n != len(websocket) or n < 2:
        raise GridError(
            "both routes need the same number of servers, at least two"
        )
    mean_r = statistics.fmean(riva)
    mean_w = statistics.fmean(websocket)
    pooled = math.sqrt(
        (statistics.variance(riva) + statistics.variance(websocket)) / 2
    )
    t = student_t_quantile(0.95, 2 * n - 2)
    bound = mean_r - r * mean_w + t * pooled * math.sqrt((1 + r * r) / n)
    return {
        "n": n,
        "riva_mean": mean_r,
        "websocket_mean": mean_w,
        "pooled_s": pooled,
        "t": t,
        "bound": bound,
        "passes": bound <= 0,
    }

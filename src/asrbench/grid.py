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

Quantiles are nearest rank over all values of a window, with a failed or
missing value counted as slower than every other. A text-map entry that no
event of its session matches differs; :data:`TEXT_DELAY_DEFINITION` says
how each transport counts it.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from asrbench.wer import edit_counts, normalize

#: Version of the measures this module computes.
GRID_MEASURE_VERSION = "2"
#: The text map's version; a measure refuses a map of another version.
TEXT_MAP_VERSION = "2"
FINAL_LATENCY_DEFINITION = (
    "Seconds from when the end signal was due (end_signal_delay_ms after "
    "the last chunk was due) to the last transcript event: "
    "transcription.done on realtime-ws, the stream's last response on "
    "riva-grpc. A session counts when its planned end signal was due in "
    "the window, sent or not. A session in the window that failed, has "
    "no final, or whose last event came more than TEXT_MATCH_LIMIT_S "
    "after its end signal was due counts as slower than every other."
)
TEXT_DELAY_DEFINITION = (
    "Seconds from when chunk i was due to the first text event whose "
    "cumulative text begins with the text map's entry for chunk i of that "
    "clip, both normalized: lower case, letters, digits and apostrophes "
    "only, single spaces. On realtime-ws a text event is each delta and "
    "a transcription.done whose text differs from the deltas'. An entry "
    "counts when its chunk was due in the window. Cases in order: a "
    "session that failed, or a chunk it did not send, counts as slower "
    "than every other; when an event of the session matches, the delay "
    "runs to the first matching event (negative if it came before the "
    "due time), slower than every other above TEXT_MATCH_LIMIT_S; an entry "
    "that no event of the session matches differs: on riva-grpc it runs "
    "from the response to its chunk to the first response whose text "
    "(that of the latest text event at or before it) is at least as long "
    "as the entry's, else to the last response, and a chunk without a "
    "response counts as slower than every other; on realtime-ws it "
    "counts as faster than every other."
)
TEXT_MAP_DEFINITION = (
    "For each clip, the normalized cumulative text after each response "
    "that made it longer than the response before, unless it only grew "
    "back into the last entry's text, keyed by the chunk that "
    "response answers: response i "
    "answers audio message i. Text in a response after the last audio "
    "message (the end signal's flush) or after the end signal was sent "
    "completes no chunk and gives no entry; the final latency measures "
    "it. Taken from a "
    "riva-grpc receipt off the grid schedule with at most MAP_MAX_LANES "
    "lanes; where a clip was played more than once, its first play that "
    "completed without an error. The map records its manifest digest, "
    "checkpoint, build and chunk_ms, and a measure refuses a receipt "
    "that differs in any of them or declares no checkpoint, build or "
    "chunk_ms."
)
TEXT_CHECK_DEFINITION = (
    "A pass off the grid schedule against the text map, on either "
    "transport. Only each clip's first play counts (trials in order, then "
    "by session start); a failed first play is counted apart and its "
    "entries are left out of the shares. An entry's due time is its "
    "chunk's scheduled send time. An entry matches when an event's "
    "normalized text begins with it, and is chunk-late when the first "
    "matching event came chunk_ms or more after it was due; an entry no "
    "event matches differs. Shares are of matched entries "
    "(chunk_late_share) and of all entries (differing_share), each "
    "flagged above its limit."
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
#: A window whose offered load is below this fraction fails.
OFFERED_LOAD_MIN = 0.98
#: The largest lane count a text map may come from.
MAP_MAX_LANES = 32
#: Above this share of WebSocket entries differing from the map, the cause
#: must be found before the comparison's plan is frozen.
DIFFERING_SHARE_LIMIT = 0.01
#: Above this share of matched entries a whole chunk late, likewise.
CHUNK_LATE_SHARE_LIMIT = 0.005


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
    """Lower case, letters, digits and apostrophes only, single spaces."""
    kept = "".join(c if c.isalnum() or c == "'" else " " for c in text.lower())
    return " ".join(kept.split())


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


def _planned(outcome: Mapping[str, Any]) -> tuple[float, int]:
    """Return a session's planned first chunk due time and chunk count."""
    extras = outcome.get("protocol_extras") or {}
    first = extras.get("grid_first_chunk_due_s")
    chunks = extras.get("grid_chunks")
    if first is None or chunks is None:
        raise GridError(
            f"{outcome['label']} has no planned schedule; the receipt "
            "predates the planned grid record"
        )
    return float(first), int(chunks)


def _end_due(outcome: Mapping[str, Any], tick: float, delay: float) -> float:
    first, chunks = _planned(outcome)
    return first + (chunks - 1) * tick + delay


def _failed(outcome: Mapping[str, Any]) -> bool:
    """Whether a session did not complete, as ``reducers.is_completed``.

    A session completes when a transcript arrived without a timeout, a
    protocol error, an error code or an error detail. An adapter may also
    name the failure in ``terminal_status``.
    """
    if outcome.get("transcript") is None or outcome.get("timed_out"):
        return True
    if outcome.get("terminal_status") in (
        "errored",
        "timed_out",
        "lane_unavailable",
    ):
        return True
    return bool(
        outcome.get("protocol_errors")
        or outcome.get("error_code")
        or outcome.get("error_detail")
    )


def _late(outcome: Mapping[str, Any], tick: float, delay: float) -> bool:
    """Whether the last event came over the limit after the planned end."""
    latency = outcome.get("final_latency_s")
    sent = outcome.get("end_signal_scheduled_s")
    if latency is None or sent is None:
        return False
    late = float(sent) + float(latency) - _end_due(outcome, tick, delay)
    return late > TEXT_MATCH_LIMIT_S


def final_latencies(
    trial: Mapping[str, Any], window: tuple[float, float]
) -> list[float]:
    """Return the window's final latencies, ``inf`` for a missing final.

    Every session whose planned end signal was due in the window counts,
    whether or not it sent one. A session that failed, has no final, or
    whose last event came more than :data:`TEXT_MATCH_LIMIT_S` after the
    end signal was due counts as ``inf``.
    """
    grid = _grid(trial)
    tick = float(grid["tick_s"])
    delay = (grid.get("end_signal_delay_ms") or 0) / 1000
    values: list[float] = []
    for outcome in trial["outcomes"]:
        due = _end_due(outcome, tick, delay)
        if not _in(due, window):
            continue
        latency = outcome.get("final_latency_s")
        sent = outcome.get("end_signal_scheduled_s")
        if _failed(outcome) or latency is None or sent is None:
            values.append(math.inf)
            continue
        value = float(sent) + float(latency) - due
        values.append(value if value <= TEXT_MATCH_LIMIT_S else math.inf)
    return values


def text_delays(
    trial: Mapping[str, Any],
    window: tuple[float, float],
    text_map: Mapping[str, Any],
    tick: float,
    transport: str = "riva-grpc",
) -> tuple[list[float], dict[str, Any]]:
    """Return the window's text delays and their accounting.

    The cases apply in order (``TEXT_DELAY_DEFINITION``): a failed
    session, or a chunk it did not send, counts as ``inf``; a matching
    event gives its signed delay (negative when the text came before
    the chunk was due), ``inf`` above :data:`TEXT_MATCH_LIMIT_S`; an
    entry that no event of the session matches **differs**. On
    ``riva-grpc`` a differing entry runs from the response to its chunk
    to the first response whose normalized text is at least as long as
    the entry's, else to the last response, and a chunk without a
    response counts as ``inf``; on ``realtime-ws`` it counts as faster
    than all others (``-inf``). The accounting also gives ``strict``
    (the values with every differing entry counted as ``inf``),
    ``matched`` and ``chunk_late`` (matched a whole tick or more after
    the chunk was due).

    Raises:
        GridError: A played clip is not in the map.
    """
    clips: Mapping[str, Any] = text_map["clips"]
    values: list[float] = []
    strict: list[float] = []
    failed = unsent = differing = late = chunk_late = matched = 0
    differing_sessions = 0
    for outcome in trial["outcomes"]:
        name = outcome["clip_name"]
        if name not in clips:
            raise GridError(f"clip {name} is not in the text map")
        first, chunks = _planned(outcome)
        sent = len(outcome.get("chunk_send_times_s") or [])
        responses = outcome.get("response_receive_times_s") or []
        session_failed = _failed(outcome)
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
        session_differs = False
        for chunk, text in clips[name]:
            due = first + min(int(chunk), chunks - 1) * tick
            if not _in(due, window):
                continue
            if session_failed or chunk >= sent:
                if chunk >= sent:
                    unsent += 1
                else:
                    failed += 1
                values.append(math.inf)
                strict.append(math.inf)
                continue
            wanted = normalize_text(text)
            matching = [at for at, have in events if have.startswith(wanted)]
            if matching:
                # To the first matching event, signed: the map comes from
                # another run, so the text can arrive before its chunk.
                delay = matching[0] - due
                matched += 1
                chunk_late += delay >= tick
                if delay > TEXT_MATCH_LIMIT_S:
                    late += 1
                    delay = math.inf
                values.append(delay)
                strict.append(delay)
                continue
            differing += 1
            session_differs = True
            strict.append(math.inf)
            if transport != "riva-grpc":
                values.append(-math.inf)
                continue
            values.append(
                _differing_riva_delay(events, responses, chunk, due, wanted)
            )
        differing_sessions += session_differs
    return values, {
        "failed": failed,
        "unsent": unsent,
        "late": late,
        "differing": differing,
        "differing_sessions": differing_sessions,
        "matched": matched,
        "chunk_late": chunk_late,
        "strict": strict,
    }


def _differing_riva_delay(
    events: Sequence[tuple[float, str]],
    responses: Sequence[float],
    chunk: int,
    due: float,
    wanted: str,
) -> float:
    """Time a differing Riva entry by responses, not by text changes.

    From the response to ``chunk``, the first response whose text, the
    latest text event at or before it, is at least as long as ``wanted``;
    else the last response. Response and event times share one strictly
    increasing clock, so an event names its response. A chunk without a
    response counts as slower than every other.
    """
    if chunk >= len(responses):
        return math.inf
    index = 0
    text = ""
    for at in responses[chunk:]:
        while index < len(events) and events[index][0] <= at:
            text = events[index][1]
            index += 1
        if len(text) >= len(wanted):
            return at - due
    return responses[-1] - due


def _scheduled_chunks(
    trial: Mapping[str, Any], window: tuple[float, float], lanes: int
) -> int:
    """Chunks due in the window on the schedule without late restarts."""
    from asrbench.manifest import assign_clip

    grid = _grid(trial)
    tick = float(grid["tick_s"])
    gap = int(grid["restart_gap_ticks"])
    delay = (grid.get("end_signal_delay_ms") or 0) / 1000
    play_chunks = [int(n) for n in grid["play_chunks"]]
    total = 0
    for lane in range(lanes):
        base = float(grid["origin_s"]) + float(grid["lane_phases_s"][lane])
        first = base + tick
        iteration = 0
        while first < window[1]:
            chunks = play_chunks[
                assign_clip(
                    lane=lane,
                    iteration=iteration,
                    lanes=lanes,
                    clip_count=len(play_chunks),
                )
            ]
            total += sum(
                1 for i in range(chunks) if _in(first + i * tick, window)
            )
            end = first + (chunks - 1) * tick + delay
            first = _next_tick(base, tick, end + gap * tick)
            iteration += 1
    return total


def window_health(
    trial: Mapping[str, Any], window: tuple[float, float]
) -> dict[str, Any]:
    """Client timer lateness, offered load, failures, live sessions."""
    grid = _grid(trial)
    tick = float(grid["tick_s"])
    delay = (grid.get("end_signal_delay_ms") or 0) / 1000
    lateness: list[float] = []
    sent = 0
    late_restarts = 0
    failed = 0
    premature = 0
    unplaced = 0
    for outcome in trial["outcomes"]:
        due_times = outcome.get("chunk_scheduled_times_s") or []
        send_times = outcome.get("chunk_send_times_s") or []
        for due, at in zip(due_times, send_times, strict=False):
            if _in(due, window):
                sent += 1
                lateness.append(at - due)
        first, chunks = _planned(outcome)
        touches = _in(first, window) or _in(
            _end_due(outcome, tick, delay), window
        )
        extras = outcome.get("protocol_extras") or {}
        if touches and extras.get("late_restart"):
            late_restarts += 1
        if touches and not send_times:
            unplaced += 1
        if _in(_end_due(outcome, tick, delay), window):
            if _failed(outcome) or _late(outcome, tick, delay):
                failed += 1
            if int(extras.get("finals_before_end_signal") or 0) > 0:
                premature += 1
    lanes = len(grid["lane_phases_s"])
    scheduled = _scheduled_chunks(trial, window, lanes)
    live = _live_sessions(trial["outcomes"], window)
    offered = sent / scheduled if scheduled else None
    p99 = nearest_rank(lateness, 0.99)
    return {
        "chunks_sent": sent,
        "chunks_scheduled": scheduled,
        "offered_load": offered,
        "lateness_p50_s": nearest_rank(lateness, 0.50),
        "lateness_p99_s": p99,
        "late_restarts": late_restarts,
        "sessions_without_audio": unplaced,
        "failed_sessions": failed,
        "premature_finals": premature,
        "live_sessions_mean": live[0],
        "live_sessions_min": live[1],
        "void": _void(p99),
        "fail": _fail(failed, premature, offered),
    }


def _fail(failed: int, premature: int, offered: float | None) -> list[str]:
    """Return why a window fails, if it does.

    Offered load below 98 % (the measure's Load), or pass-rule item 4:
    every session ends cleanly within 10 s, with no final before the end
    signal.
    """
    reasons = []
    if offered is None or offered < OFFERED_LOAD_MIN:
        reasons.append("offered_load")
    if failed:
        reasons.append("failed_sessions")
    if premature:
        reasons.append("premature_finals")
    return reasons


def _void(p99: float | None) -> list[str]:
    """Only the client's timer voids a window.

    A window with no lateness sample sent no chunk; that is the server's
    failure, which offered load and failed sessions already count, not a
    timer fault.
    """
    if p99 is not None and p99 > LATENESS_P99_LIMIT_S:
        return ["lateness_p99"]
    return []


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
    if text_map is not None:
        _check_binding(text_map, receipt)
    adapter = str(receipt["identity"]["recorded"].get("adapter", ""))
    transport = adapter.split("/", 1)[0]
    if transport not in ("realtime-ws", "riva-grpc"):
        raise GridError(
            f"grid measures need realtime-ws or riva-grpc, not {adapter}"
        )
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
                trial, window, text_map, float(grid["tick_s"]), transport
            )
            strict = accounting.pop("strict")
            record.update(
                {
                    "text_entries": len(delays),
                    "text_failed": accounting["failed"],
                    "text_unsent": accounting["unsent"],
                    "text_late": accounting["late"],
                    "text_differing": accounting["differing"],
                    "text_differing_sessions": accounting["differing_sessions"],
                    "text_matched": accounting["matched"],
                    # Matched a whole chunk or more after the map's chunk
                    # was due; reported only.
                    "text_chunk_late": accounting["chunk_late"],
                    "text_p50_s": nearest_rank(delays, 0.50),
                    "text_p99_s": nearest_rank(delays, 0.99),
                    # Differing entries counted as slowest; reported only.
                    "text_p99_strict_s": nearest_rank(strict, 0.99),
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


def _binding(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """What a text map is tied to: the checkpoint, build and chunking."""
    identity = receipt["identity"]
    checkpoint = identity["target"]["checkpoint"]
    recorded = identity["recorded"]
    return {
        "checkpoint_id": checkpoint.get("id"),
        "checkpoint_revision": checkpoint.get("revision"),
        # The plugin build, declared alike on both routes with
        # --engine-version; the frontend differs between routes by design.
        "engine_version": (recorded.get("engine") or {}).get("version"),
        "precision": recorded.get("precision"),
        "chunk_ms": receipt["resolved_config"]["workload"]["chunk_ms"],
    }


def _require_binding(binding: Mapping[str, Any], what: str) -> None:
    """Refuse a binding without a declared build or checkpoint.

    Two receipts that both leave the build unrecorded do not show that
    they ran one build, so equality of ``None`` binds nothing.
    """
    for key in ("checkpoint_id", "engine_version", "chunk_ms"):
        if binding.get(key) is None:
            raise GridError(
                f"the {what} records no {key}: declare it "
                "(--engine-version for the plugin build)"
            )


def _check_binding(
    text_map: Mapping[str, Any], receipt: Mapping[str, Any]
) -> None:
    """Refuse a map from another manifest, checkpoint, build or chunking.

    Every bound field must be equal, an unrecorded one included: a map
    from a declared build does not serve a receipt that declares none.
    """
    if text_map.get("map_version") != TEXT_MAP_VERSION:
        raise GridError(
            f"the text map is version {text_map.get('map_version')}, not "
            f"{TEXT_MAP_VERSION}: rebuild it from its map pass"
        )
    if text_map.get("manifest_digest") != _manifest_digest(receipt):
        raise GridError("the text map comes from another manifest")
    have = _binding(receipt)
    _require_binding(have, "receipt")
    bound = text_map.get("binding") or {}
    for key in have:
        if bound.get(key) != have[key]:
            raise GridError(
                f"the text map's {key} is {bound.get(key)}, the receipt's "
                f"{have[key]}"
            )


def text_map(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Build the text map from a ``riva-grpc`` receipt off the grid.

    A clip with no completed session is left out; a measure that meets
    it raises.

    Raises:
        GridError: The receipt is on the grid schedule, has more than
            :data:`MAP_MAX_LANES` lanes, is not ``riva-grpc``, declares
            no checkpoint, build or chunk_ms, or records no text events.
    """
    workload = receipt["resolved_config"]["workload"]
    adapter = receipt["identity"]["recorded"].get("adapter", "")
    if not str(adapter).startswith("riva-grpc"):
        raise GridError(f"a text map needs a riva-grpc receipt, not {adapter}")
    if workload.get("window_s") is not None:
        raise GridError("a text map comes from a pass off the grid schedule")
    if int(workload["lanes"]) > MAP_MAX_LANES:
        raise GridError(f"a text map comes from at most {MAP_MAX_LANES} lanes")
    _require_binding(_binding(receipt), "receipt")
    clips: dict[str, list[list[Any]]] = {}
    finals: dict[str, str] = {}
    dropped = {"after_last_audio": 0, "after_end_signal_sent": 0}
    for trial in receipt["trials"]:
        for outcome in trial["outcomes"]:
            name = outcome["clip_name"]
            if name in clips or _failed(outcome):
                continue
            responses = outcome.get("response_receive_times_s") or []
            chunks = len(outcome.get("chunk_send_times_s") or [])
            if not chunks:
                continue
            entries: list[list[Any]] = []
            index = 0
            previous = ""
            end_sent = outcome.get("end_signal_sent_s")
            for at, text in zip(
                outcome.get("text_event_times_s") or [],
                outcome.get("text_event_texts") or [],
                strict=True,
            ):
                # Events follow responses in order: the next response at
                # this time is the one that carried the event.
                while index < len(responses) and responses[index] != at:
                    index += 1
                if index >= len(responses):
                    raise GridError(f"{name}: a text event is not a response")
                # An entry only where the normalized text is longer than
                # the event before it: a change of case or punctuation, or a
                # retraction, adds none, and neither does growing back into
                # the last entry's text after a retraction.
                normalized = normalize_text(text)
                regrown = bool(entries) and entries[-1][1].startswith(
                    normalized
                )
                # Text after the end signal completes no chunk.
                grows = len(normalized) > len(previous) and not regrown
                if grows and index >= chunks:
                    dropped["after_last_audio"] += 1
                elif grows and end_sent is not None and at > end_sent:
                    dropped["after_end_signal_sent"] += 1
                elif grows:
                    entries.append([index, normalized])
                previous = normalized
                index += 1
            if outcome.get("text_event_texts") is None:
                raise GridError(
                    f"{name}: the receipt records no text events (use the "
                    "lane engine)"
                )
            clips[name] = entries
            finals[name] = outcome["transcript"]
    return {
        "definition": TEXT_MAP_DEFINITION,
        "map_version": TEXT_MAP_VERSION,
        # Growth left out because it came after the end signal, by rule.
        "dropped": dropped,
        "source_run_id": receipt.get("run_id"),
        "manifest_digest": _manifest_digest(receipt),
        "binding": _binding(receipt),
        "clips": clips,
        "finals": finals,
    }


def text_check(
    receipt: Mapping[str, Any], text_map: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare a pass off the grid schedule with the text map.

    See :data:`TEXT_CHECK_DEFINITION`. Reported only: no window, no
    quantile.

    Raises:
        GridError: The receipt is on the grid schedule, the map is of
            another version or comes from another manifest or build, a
            clip is not in the map, or a completed first play records no
            text events or no scheduled time for a mapped chunk.
    """
    _check_binding(text_map, receipt)
    workload = receipt["resolved_config"]["workload"]
    if workload.get("window_s") is not None:
        raise GridError("a text check reads a pass off the grid schedule")
    tick = float(workload["chunk_ms"]) / 1000.0
    clips: Mapping[str, Any] = text_map["clips"]
    plays = failed = entries = matched = chunk_late = differing = 0
    first_plays: dict[str, Mapping[str, Any]] = {}
    for trial in receipt["trials"]:
        for outcome in sorted(
            trial["outcomes"],
            key=lambda o: float(o.get("runner_started_s") or 0),
        ):
            name = outcome["clip_name"]
            if name not in clips:
                raise GridError(f"clip {name} is not in the text map")
            plays += 1
            first_plays.setdefault(name, outcome)
    differing_clips: set[str] = set()
    late_clips: set[str] = set()
    for name, outcome in first_plays.items():
        if _failed(outcome):
            failed += 1
            continue
        texts = outcome.get("text_event_texts")
        times = outcome.get("text_event_times_s")
        if texts is None or times is None or len(texts) != len(times):
            raise GridError(f"{outcome['label']} records no text events")
        events = list(
            zip(times, (normalize_text(t) for t in texts), strict=True)
        )
        scheduled = outcome.get("chunk_scheduled_times_s") or []
        for chunk, text in clips[name]:
            if int(chunk) >= len(scheduled):
                raise GridError(
                    f"{outcome['label']} has no scheduled time for chunk "
                    f"{chunk}"
                )
            entries += 1
            wanted = normalize_text(text)
            matching = [at for at, have in events if have.startswith(wanted)]
            if not matching:
                differing += 1
                differing_clips.add(name)
                continue
            matched += 1
            if matching[0] - float(scheduled[int(chunk)]) >= tick:
                chunk_late += 1
                late_clips.add(name)
    return {
        "definition": TEXT_CHECK_DEFINITION,
        "plays": plays,
        "clips": len(first_plays),
        "failed_first_plays": failed,
        **_shares(entries, matched, differing, chunk_late),
        "differing_clips": sorted(differing_clips),
        "chunk_late_clips": sorted(late_clips),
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


def _shares(
    entries: int, matched: int, differing: int, chunk_late: int
) -> dict[str, Any]:
    """Differing and chunk-late shares, with the measure's flags."""
    differing_share = differing / entries if entries else None
    late_share = chunk_late / matched if matched else None
    investigate = []
    if differing_share is not None and differing_share > DIFFERING_SHARE_LIMIT:
        investigate.append("differing")
    if late_share is not None and late_share > CHUNK_LATE_SHARE_LIMIT:
        investigate.append("chunk_late")
    return {
        "entries": entries,
        "matched": matched,
        "differing": differing,
        "chunk_late": chunk_late,
        "differing_share": differing_share,
        "chunk_late_share": late_share,
        "differing_share_limit": DIFFERING_SHARE_LIMIT,
        "chunk_late_share_limit": CHUNK_LATE_SHARE_LIMIT,
        # A cause to find before the comparison's plan is frozen.
        "investigate": investigate,
    }


def _text_shares(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pool the windows' text counts; unavailable without a map."""
    keys = ("text_entries", "text_matched", "text_differing", "text_chunk_late")
    if not windows or any(w.get(k) is None for w in windows for k in keys):
        return {"available": False}
    total = {k: sum(int(w[k]) for w in windows) for k in keys}
    return {
        "available": True,
        **_shares(
            total["text_entries"],
            total["text_matched"],
            total["text_differing"],
            total["text_chunk_late"],
        ),
    }


def repeatability(
    servers: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Summarize one configuration's servers, each a list of two windows.

    A server's value is the mean of its two windows' quantiles. Returns,
    per figure, the windows' differences, their median as a fraction of
    the route's mean, the servers' standard deviation s, and the servers
    needed per route. ``repeatable`` and ``n`` are ``None`` while a figure
    is missing or infinite, or a window is void or failed.
    """
    if len(servers) < 3:
        raise GridError("the repeatability check needs at least three servers")
    if any(len(server) != 2 for server in servers):
        raise GridError("each server needs exactly two windows")
    report: dict[str, Any] = {"servers": len(servers), "figures": {}}
    invalid = [
        {
            "server": index,
            "trial_index": window.get("trial_index"),
            "void": window["health"]["void"],
            "fail": window["health"].get("fail", []),
        }
        for index, server in enumerate(servers)
        for window in server
        if window["health"]["void"] or window["health"].get("fail")
    ]
    report["invalid_windows"] = invalid
    # Only valid windows: a void or failed one counts failed entries,
    # which are neither matched nor differing.
    report["text"] = _text_shares(
        [
            window
            for server in servers
            for window in server
            if not window["health"]["void"] and not window["health"].get("fail")
        ]
    )
    for _, key, r, target in FIGURES:
        raw = [[w.get(key) for w in server] for server in servers]
        if any(v is None for server in raw for v in server):
            report["figures"][key] = {"available": False, "reason": "missing"}
            continue
        windows = [
            [float(v) for v in server if v is not None] for server in raw
        ]
        if any(math.isinf(v) for server in windows for v in server):
            report["figures"][key] = {"available": False, "reason": "infinite"}
            continue
        values = [statistics.fmean(server) for server in windows]
        differences = [abs(a - b) for a, b in windows]
        mean = statistics.fmean(values)
        s = statistics.stdev(values)
        report["figures"][key] = {
            "available": True,
            "server_values": values,
            "window_differences": differences,
            "median_window_difference": statistics.median(differences) / mean,
            "mean": mean,
            "s": s,
            "servers_needed": servers_needed(s, mean, r, target),
        }
    figures = report["figures"].values()
    if invalid or not all(f["available"] for f in figures):
        report["repeatable"] = None
        report["n"] = None
        return report
    needed = [f["servers_needed"] for f in figures]
    p50s = [report["figures"][k] for k in ("final_p50_s", "text_p50_s")]
    report["n"] = None if None in needed else max(needed)
    report["repeatable"] = (
        all(f["median_window_difference"] <= 0.05 for f in p50s)
        and report["n"] is not None
        and report["n"] <= 8
    )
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

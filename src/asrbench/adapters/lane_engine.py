"""Adapter that runs realtime-ws sessions in the Rust lane engine.

``asrbench-load`` (``rust/asrbench-load``) drives the sessions and takes
every timestamp; this adapter starts it, writes one ``session`` line per
:class:`SessionRequest`, and returns the ``outcome`` line it answers with.
``docs/lane-engine.md`` defines the protocol and its failure modes.

Standard library only: the engine is a subprocess, not an import.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import time
from dataclasses import asdict, fields
from typing import Any

from asrbench.adapter import SessionAdmissionBarrier, SessionProgressCallback
from asrbench.adapters.session_ack import (
    DEFAULT_SESSION_ACK_GRACE_S,
    session_ack_options,
)
from asrbench.config import ConfigError
from asrbench.outcome import SessionOutcome, SessionRequest
from asrbench.spec import TargetSpec

#: Protocol version this adapter speaks. 2 adds ``session_ack`` and
#: ``session_ack_grace_s`` to ``session``; an engine that speaks 1 would
#: ignore them, so the hello refuses it.
PROTOCOL = 3
#: The clock the engine must read: the one ``time.monotonic`` reads.
EXPECTED_CLOCK = {
    "darwin": "CLOCK_UPTIME_RAW",
}.get(os.uname().sysname.lower(), "CLOCK_MONOTONIC")
HELLO_TIMEOUT_S = 10.0
#: Bound on writing ``cancel`` and reading the session's outcome, together.
CANCEL_ACK_TIMEOUT_S = 5.0
#: Bound on writing ``shutdown``; then on the process exiting.
SHUTDOWN_WRITE_TIMEOUT_S = 2.0
CLOSE_TIMEOUT_S = 10.0
#: Bound on the process exiting after it closed its standard output.
EXIT_AFTER_EOF_S = 1.0
_OUTCOME_FIELDS = frozenset(item.name for item in fields(SessionOutcome))
#: Stream buffer limit: an outcome line carries every interim latency.
_LINE_LIMIT = 64 * 1024 * 1024


class LaneEngineError(RuntimeError):
    """The engine exited or broke the protocol."""


class LaneEngineAdapter:
    """Drives ``/v1/realtime`` sessions through ``asrbench-load``."""

    name = "realtime-ws/lane-engine"
    #: Same contract as :class:`RealtimeWebSocketAdapter`: the dialect has
    #: no field that declares the rate, so only 16 kHz is sent. The grid
    #: schedule's options are sent by the engine on both transports.
    supported_workload_options: frozenset[str] = frozenset(
        {"end_signal_delay_ms", "window_s", "language"}
    )
    supported_sample_rates = frozenset({16_000})

    def __init__(
        self,
        binary: str,
        *,
        session_ack: str = "updated",
        session_ack_grace_s: float = DEFAULT_SESSION_ACK_GRACE_S,
        transport: str = "realtime-ws",
    ) -> None:
        """Store the engine path; :meth:`start` launches it.

        ``session_ack`` and ``session_ack_grace_s`` travel with every
        session, as the aiohttp client applies them. ``transport`` is
        ``realtime-ws`` or ``riva-grpc``; the engine runs both on one
        schedule and one clock.
        """
        if transport not in ("realtime-ws", "riva-grpc"):
            raise ConfigError(f"lane engine has no transport {transport!r}")
        self._transport = transport
        self.name = f"{transport}/lane-engine"
        if transport == "riva-grpc":
            # The engine sends these Riva fields; the rate is declared.
            self.supported_workload_options = frozenset(
                {
                    "end_signal_delay_ms",
                    "window_s",
                    "language",
                    "punctuation",
                    "interim_results",
                }
            )
            self.supported_sample_rates = frozenset({8_000, 16_000})
        self._binary = binary
        self._session_ack = session_ack
        self._session_ack_grace_s = session_ack_grace_s
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[SessionOutcome]] = {}
        self._barriers: dict[str, SessionAdmissionBarrier] = {}
        self._barrier_tasks: dict[str, asyncio.Task[None]] = {}
        self._start_lock = asyncio.Lock()
        #: Set once ``hello`` is accepted; a refused start is kept, so no
        #: later ``run`` uses a half-started engine.
        self._started = False
        self._start_error: ConfigError | None = None
        self._dead: str | None = None
        self._clock_record: dict[str, Any] = {}
        #: Outcomes for a label with no waiting session; never matched.
        self.stray_outcomes = 0
        #: Lines the engine answered with ``error``.
        self.engine_errors: list[str] = []

    @classmethod
    def from_target(cls, target: TargetSpec) -> LaneEngineAdapter:
        """Build from ``transport_options.lane_engine_bin``.

        Raises:
            ConfigError: The binary is not found.
        """
        named = target.transport_options.get("lane_engine_bin", "asrbench-load")
        if not isinstance(named, str) or not named:
            raise ConfigError("lane_engine_bin must be a non-empty string")
        found = shutil.which(named)
        if found is None:
            raise ConfigError(
                f"lane engine binary {named!r} not found; build it with "
                "`cargo build --release` in rust/ and put it on PATH or "
                "name it in transport_options.lane_engine_bin"
            )
        ack, grace = session_ack_options(target.transport_options)
        return cls(
            found,
            session_ack=ack,
            session_ack_grace_s=grace,
            transport=target.transport,
        )

    async def start(self) -> None:
        """Launch the engine and check its protocol and clock.

        Raises:
            ConfigError: The engine does not answer, speaks another
                protocol, or reads another clock.
        """
        async with self._start_lock:
            if self._start_error is not None:
                raise self._start_error
            if self._started:
                return
            try:
                await self._launch()
            except ConfigError as error:
                self._start_error = error
                raise
            except BaseException:
                # Cancelled or broken during ``hello``: reap the child, so a
                # later start launches a fresh one instead of orphaning it.
                await self._kill()
                self._process = None
                raise
            self._started = True

    async def _launch(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            self._binary,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            limit=_LINE_LIMIT,
        )
        assert self._process.stdout is not None
        before = time.monotonic()
        await self._write({"op": "hello", "protocol": PROTOCOL})
        try:
            line = await asyncio.wait_for(
                self._process.stdout.readline(), timeout=HELLO_TIMEOUT_S
            )
        except (TimeoutError, asyncio.TimeoutError) as error:  # noqa: UP041
            await self._kill()
            raise ConfigError("lane engine did not answer hello") from error
        after = time.monotonic()
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as error:
            await self._kill()
            raise ConfigError(
                f"lane engine hello unreadable: {line!r}"
            ) from error
        if not isinstance(reply, dict):
            await self._kill()
            raise ConfigError(f"lane engine hello is not an object: {line!r}")
        refusal = _hello_refusal(reply, before, after)
        if refusal is not None:
            await self._kill()
            raise ConfigError(refusal)
        self._clock_record = {
            "engine_version": reply.get("version"),
            "engine_clock": reply.get("clock"),
            "python_clock": time.get_clock_info("monotonic").implementation,
        }
        self._reader = asyncio.create_task(self._read())
        self._reader.add_done_callback(self._reader_ended)

    async def run(
        self,
        request: SessionRequest,
        *,
        admission_barrier: SessionAdmissionBarrier | None = None,
        progress_callback: SessionProgressCallback | None = None,
    ) -> SessionOutcome:
        """Run one session in the engine and return its outcome."""
        del progress_callback  # diagnostics stay in the engine's stderr
        # Waits on the start lock while another caller validates ``hello``.
        await self.start()
        if self._dead is not None:
            # The runner records this as an errored session.
            raise LaneEngineError(self._dead)
        label = request.label
        if label in self._pending:
            raise LaneEngineError(f"label {label} is already open")
        future: asyncio.Future[SessionOutcome] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[label] = future
        if admission_barrier is not None:
            self._barriers[label] = admission_barrier
        payload = asdict(request)
        payload["clip_path"] = str(request.clip_path)
        payload["session_ack"] = self._session_ack
        payload["session_ack_grace_s"] = self._session_ack_grace_s
        payload["transport"] = self._transport
        # Set as soon as the session line is in the pipe's buffer, before
        # ``drain``: from then on the engine will open the session.
        written: list[bool] = []
        try:
            await self._write(
                {
                    "op": "session",
                    "request": payload,
                    "barrier": admission_barrier is not None,
                },
                enqueued=written,
            )
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # The runner's hang guard fired. Stop the engine session and
            # wait for its outcome, which the engine publishes only after
            # closing the socket, before the lane opens its next session.
            # One bound covers the write and the wait, and the timeout
            # cancels both: nothing outlives this handler.
            if written:
                cancel_sent: list[bool] = []
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self._cancel_and_wait(label, future, cancel_sent),
                        timeout=CANCEL_ACK_TIMEOUT_S,
                    )
                if not cancel_sent and not future.done():
                    # The pipe stayed full: the session would run on with
                    # no way to stop it while the lane is reused. End the
                    # engine, which fails every session it holds. This
                    # session's future is abandoned, so cancel it first.
                    future.cancel()
                    self._fail_all("lane engine did not accept a cancel")
                    await self._kill()
            raise
        except (BrokenPipeError, ConnectionResetError) as error:
            self._fail_all(f"lane engine pipe closed: {error}")
            raise LaneEngineError(str(self._dead)) from error
        finally:
            self._pending.pop(label, None)
            self._barriers.pop(label, None)
            task = self._barrier_tasks.pop(label, None)
            if task is not None:
                task.cancel()

    async def _cancel_and_wait(
        self,
        label: str,
        future: asyncio.Future[SessionOutcome],
        sent: list[bool],
    ) -> None:
        await self._write(
            {"op": "cancel", "label": label, "reason": "cancelled"},
            enqueued=sent,
        )
        await future

    async def aclose(self) -> None:
        """Shut the engine down, then kill it if it does not exit."""
        process = self._process
        if process is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                self._write({"op": "shutdown"}),
                timeout=SHUTDOWN_WRITE_TIMEOUT_S,
            )
        if process.stdin is not None:
            with contextlib.suppress(Exception):
                process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=CLOSE_TIMEOUT_S)
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            await self._kill()
        if self._reader is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._reader, timeout=CLOSE_TIMEOUT_S)
        for task in list(self._barrier_tasks.values()):
            task.cancel()
        self._barrier_tasks.clear()

    async def _write(
        self, message: dict[str, Any], *, enqueued: list[bool] | None = None
    ) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise LaneEngineError("lane engine is not running")
        data = (json.dumps(message) + "\n").encode()
        async with self._write_lock:
            process.stdin.write(data)
            if enqueued is not None:
                enqueued.append(True)
            await process.stdin.drain()

    async def _read(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise LaneEngineError(f"not an object: {line!r}")
                op = message.get("op")
                if op == "outcome":
                    self._deliver(message["outcome"])
                elif op == "admitted":
                    self._admit(str(message["label"]))
                elif op == "error":
                    self._engine_error(message)
        except Exception as error:  # noqa: BLE001 - any breakage ends the run
            self._fail_all(f"lane engine protocol error: {error!r}")
            await self._kill()
            return
        # End of output: no outcome can follow. Wait briefly for the exit
        # code, then fail every waiting session whether or not it came.
        try:
            code = await asyncio.wait_for(
                process.wait(), timeout=EXIT_AFTER_EOF_S
            )
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            self._fail_all("lane engine closed its output and is still running")
            await self._kill()
            return
        self._fail_all(f"lane engine exited with code {code}")

    def _reader_ended(self, task: asyncio.Task[None]) -> None:
        # However the reader ended, no later outcome can arrive.
        if task.cancelled():
            self._fail_all("lane engine reader cancelled")
        elif task.exception() is not None:
            self._fail_all(f"lane engine reader failed: {task.exception()!r}")
        else:
            self._fail_all(self._dead or "lane engine reader ended")

    def _engine_error(self, message: dict[str, Any]) -> None:
        detail = str(message.get("detail"))
        self.engine_errors.append(detail)
        label = message.get("label")
        future = self._pending.get(str(label)) if label is not None else None
        if future is not None and not future.done():
            future.set_exception(LaneEngineError(detail))

    def _deliver(self, raw: dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            raise LaneEngineError(f"outcome is not an object: {raw!r}")
        label = str(raw.get("label"))
        future = self._pending.get(label)
        if future is None or future.done():
            self.stray_outcomes += 1
            return
        known = {
            key: value for key, value in raw.items() if key in _OUTCOME_FIELDS
        }
        outcome = SessionOutcome(**known)
        outcome.protocol_extras["lane_engine"] = dict(self._clock_record)
        future.set_result(outcome)

    def _admit(self, label: str) -> None:
        barrier = self._barriers.get(label)
        if barrier is None:
            return
        self._barrier_tasks[label] = asyncio.create_task(
            self._await_barrier(label, barrier)
        )

    async def _await_barrier(
        self, label: str, barrier: SessionAdmissionBarrier
    ) -> None:
        try:
            markers = await barrier.wait(label)
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
            with contextlib.suppress(Exception):
                await self._write({"op": "barrier_timeout", "label": label})
            return
        with contextlib.suppress(Exception):
            await self._write(
                {"op": "release", "label": label, "markers": markers}
            )

    def _fail_all(self, detail: str) -> None:
        self._dead = self._dead or detail
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(LaneEngineError(detail))

    async def _kill(self) -> None:
        process = self._process
        if process is None or process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


def _hello_refusal(
    reply: dict[str, Any], before: float, after: float
) -> str | None:
    """Return why the engine's ``hello`` is unacceptable, or ``None``."""
    if reply.get("op") != "hello":
        return f"lane engine answered {reply.get('op')!r}, not hello"
    if reply.get("protocol") != PROTOCOL:
        return (
            f"lane engine speaks protocol {reply.get('protocol')!r}; "
            f"this adapter speaks {PROTOCOL}"
        )
    if reply.get("clock") != EXPECTED_CLOCK:
        return (
            f"lane engine reads {reply.get('clock')!r}; time.monotonic "
            f"reads {EXPECTED_CLOCK} "
            f"({time.get_clock_info('monotonic').implementation})"
        )
    now = reply.get("now_s")
    if not isinstance(now, (int, float)) or not before <= now <= after:
        return (
            f"lane engine clock {now!r} is outside the bracket "
            f"[{before}, {after}] of time.monotonic; the two processes "
            "do not read one clock"
        )
    return None

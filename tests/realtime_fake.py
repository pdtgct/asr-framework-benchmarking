"""A scripted vLLM ``/v1/realtime`` server on the loopback interface.

The session's ``model`` picks a behaviour, so one server serves every case
of a test:

``ok``                  session.created, session.updated, one delta per
                        ``DELTA_EVERY`` appends after the start commit,
                        transcription.done on the final commit
``error-before-update`` an ``error`` event instead of session.updated
``close-before-update`` closes the socket instead of session.updated
``no-update``           never answers session.update
``never-done``          never sends transcription.done
``close-mid-stream``    closes the socket after ``CLOSE_AFTER`` appends
``no-update-slow-done`` as ``no-update`` (vLLM core's handshake), and the
                        final arrives ``SLOW_DONE_S`` after the final commit
``no-update-then-close`` as ``no-update``, then closes after ``CLOSE_AFTER``
                        appends
``no-update-late-error`` as ``no-update``, then an ``error`` after
                        ``LATE_ERROR_S``, then the session runs on
``silent``              as ``ok`` with no delta and an empty
                        transcription.done (a clip with no speech)

Every connection records the client's message types in order, the audio
bytes it received, and when the socket closed, so a test can compare wire
order between clients and see that a cancelled session closed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any

from aiohttp import WSMsgType, web

DELTA_EVERY = 2
SLOW_DONE_S = 0.4
LATE_ERROR_S = 0.4
CLOSE_AFTER = 3


@dataclass
class Connection:
    """What one client socket did."""

    model: str = ""
    #: Each ``session.update`` exactly as the client sent it.
    updates: list[dict[str, Any]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    audio_bytes: int = 0
    opened_at: float = 0.0
    closed_at: float | None = None
    #: The client's WebSocket close code; ``None`` when the client dropped
    #: the connection without a Close frame.
    close_code: int | None = None


class FakeRealtime:
    """The scripted server. ``connections`` is in accept order."""

    def __init__(self) -> None:
        """Start with no connections."""
        self.connections: list[Connection] = []
        self._runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> str:
        """Listen on an ephemeral loopback port and return the URL."""
        app = web.Application()
        app.router.add_get("/v1/realtime", self._socket)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.url = f"ws://127.0.0.1:{port}/v1/realtime"
        return self.url

    async def stop(self) -> None:
        """Stop listening."""
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    def open_at(self, instant: float) -> int:
        """Return how many sockets were open at a monotonic instant."""
        return sum(
            1
            for item in self.connections
            if item.opened_at <= instant
            and (item.closed_at is None or item.closed_at > instant)
        )

    async def _socket(self, request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse(max_msg_size=0)
        await socket.prepare(request)
        record = Connection(opened_at=time.monotonic())
        self.connections.append(record)
        await socket.send_str(json.dumps({"type": "session.created"}))
        started = False
        appends = 0
        late_error: asyncio.Task[None] | None = None
        try:
            async for message in socket:
                if message.type is not WSMsgType.TEXT:
                    continue
                event = json.loads(message.data)
                kind = event.get("type")
                record.kinds.append(_kind(event))
                if kind == "session.update":
                    record.updates.append(event)
                    record.model = str(event.get("model"))
                    if record.model == "error-before-update":
                        await socket.send_str(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": "model not found",
                                    "code": "model_not_found",
                                }
                            )
                        )
                    elif record.model == "close-before-update":
                        break
                    elif not record.model.startswith("no-update"):
                        await socket.send_str(
                            json.dumps({"type": "session.updated"})
                        )
                    if record.model == "no-update-late-error":
                        # A task, so the handler keeps reading appends
                        # and sending deltas while the error waits.
                        late_error = asyncio.create_task(
                            _send_late_error(socket)
                        )
                elif kind == "input_audio_buffer.commit":
                    if not event.get("final"):
                        started = True
                    elif record.model != "never-done":
                        if record.model.endswith("slow-done"):
                            await asyncio.sleep(SLOW_DONE_S)
                        await socket.send_str(
                            json.dumps(
                                {
                                    "type": "transcription.done",
                                    "text": ""
                                    if record.model == "silent"
                                    else f"heard {record.audio_bytes}",
                                    "usage": {"bytes": record.audio_bytes},
                                }
                            )
                        )
                elif kind == "input_audio_buffer.append":
                    appends += 1
                    record.audio_bytes += len(base64.b64decode(event["audio"]))
                    if record.model in (
                        "close-mid-stream",
                        "no-update-then-close",
                    ) and (appends >= CLOSE_AFTER):
                        break
                    if (
                        started
                        and appends % DELTA_EVERY == 0
                        and record.model != "silent"
                    ):
                        await socket.send_str(
                            json.dumps(
                                {
                                    "type": "transcription.delta",
                                    "delta": f"w{appends} ",
                                }
                            )
                        )
                        await asyncio.sleep(0)
        finally:
            if late_error is not None:
                late_error.cancel()
                await asyncio.gather(late_error, return_exceptions=True)
            record.closed_at = time.monotonic()
            record.close_code = socket.close_code
            await socket.close()
        return socket


async def _send_late_error(socket: web.WebSocketResponse) -> None:
    await asyncio.sleep(LATE_ERROR_S)
    if not socket.closed:
        await socket.send_str(
            json.dumps(
                {"type": "error", "error": "late", "code": "late_rejection"}
            )
        )


def _kind(event: dict[str, object]) -> str:
    kind = str(event.get("type"))
    if kind == "input_audio_buffer.commit":
        return f"commit:{'final' if event.get('final') else 'start'}"
    return kind

"""A scripted OpenAI-style transcription server on the loopback interface.

It serves both routes the adapter targets, vLLM's
``/v1/audio/transcriptions`` and the Riva frontend plugin's
``/plugins/riva/v1/audio/transcriptions``, and answers in the shapes
those servers use: ``{"text", "usage"}`` on success and
``{"error": {"message", "type", "param", "code"}}`` on failure.

The request's ``model`` part picks a behaviour, so one server serves every
case of a test:

``ok``          the text scripted for the uploaded file name, else ``text``
``empty``       200 with an empty text
``refuse-429``  429 with an error body
``refuse-503``  503 with an error body
``error-body``  400 with an error body naming a parameter
``unauthorized`` 401 with an error body
``gateway``     504 with an error body
``slow``        answers after ``SLOW_S``
``bad-json``    200 with a body that is not JSON
``no-text``     200 with a JSON object that has no ``text``
``plain-500``   500 with a non-JSON body
``redirect``    307 to the other route
``drop``        closes the connection before any response
``truncate``    closes the connection inside the response body

``modes`` names a behaviour per uploaded file name and takes precedence.
"""

from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass, field
from typing import Any

from aiohttp import BodyPartReader, web

CORE_PATH = "/v1/audio/transcriptions"
FRONTEND_PATH = "/plugins/riva/v1/audio/transcriptions"
SLOW_S = 2.0


@dataclass
class Received:
    """One request exactly as the server saw it."""

    path: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    file_name: str = ""
    file_type: str = ""
    audio: bytes = b""
    authorization: str | None = None
    accept: str | None = None

    def wav_seconds(self) -> float:
        """Return the uploaded file's duration from its WAV header."""
        with wave.open(io.BytesIO(self.audio), "rb") as reader:
            return reader.getnframes() / reader.getframerate()


def _error(status: int, message: str, param: str | None = None) -> web.Response:
    return web.json_response(
        {
            "error": {
                "message": message,
                "type": "BadRequestError" if status < 500 else "ServerError",
                "param": param,
                "code": status,
            }
        },
        status=status,
    )


class FakeTranscription:
    """The scripted server. ``requests`` is in arrival order."""

    def __init__(
        self,
        scripts: dict[str, str] | None = None,
        text: str = "hello world",
        modes: dict[str, str] | None = None,
    ) -> None:
        """Script a text per uploaded file name, or one default text."""
        self.scripts = dict(scripts or {})
        self.modes = dict(modes or {})
        self.text = text
        self.requests: list[Received] = []
        self._runner: web.AppRunner | None = None
        self.origin = ""

    async def start(self) -> str:
        """Listen on an ephemeral loopback port and return the origin."""
        app = web.Application()
        app.router.add_post(CORE_PATH, self._handle)
        app.router.add_post(FRONTEND_PATH, self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        self.origin = f"http://127.0.0.1:{port}"
        return self.origin

    async def stop(self) -> None:
        """Shut the listener down."""
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        seen = Received(
            path=request.path,
            authorization=request.headers.get("Authorization"),
            accept=request.headers.get("Accept"),
        )
        reader = await request.multipart()
        while (part := await reader.next()) is not None:
            assert isinstance(part, BodyPartReader)
            if part.name == "file":
                seen.file_name = part.filename or ""
                seen.file_type = part.headers.get("Content-Type", "")
                seen.audio = bytes(await part.read())
            else:
                seen.fields[str(part.name)] = await part.text()
        self.requests.append(seen)
        return await self._answer(request, seen)

    async def _answer(
        self, request: web.Request, seen: Received
    ) -> web.StreamResponse:
        mode = self.modes.get(seen.file_name) or seen.fields.get("model", "ok")
        reply: dict[str, Any] = {
            "text": self.scripts.get(seen.file_name, self.text),
            "usage": {"type": "duration", "seconds": 3},
        }
        if mode == "empty":
            reply["text"] = ""
        elif mode == "refuse-429":
            return _error(429, "too many requests in flight")
        elif mode == "refuse-503":
            return _error(503, "server is draining")
        elif mode == "error-body":
            return _error(400, "language 'xx' is not supported", "language")
        elif mode == "unauthorized":
            return _error(401, "bad credentials Bearer secret-token")
        elif mode == "gateway":
            return _error(504, "engine deadline")
        elif mode == "slow":
            await asyncio.sleep(SLOW_S)
        elif mode == "bad-json":
            return web.Response(text="<html>not json</html>")
        elif mode == "no-text":
            return web.json_response({"usage": {"seconds": 1}})
        elif mode == "plain-500":
            return web.Response(text="boom", status=500)
        elif mode == "redirect":
            return web.Response(
                status=307, headers={"Location": self.origin + FRONTEND_PATH}
            )
        elif mode in ("drop", "truncate"):
            broken = web.StreamResponse(headers={"Content-Length": "100"})
            if mode == "truncate":
                await broken.prepare(request)
                await broken.write(b'{"text": "hel')
            assert request.transport is not None
            request.transport.abort()
            return broken
        return web.json_response(reply)

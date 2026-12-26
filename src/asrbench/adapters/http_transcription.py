"""Offline HTTP file transcription adapter.

One session is one ``POST`` of a whole clip as a multipart file to an
OpenAI-style transcription endpoint, answered by one JSON body. Two routes
speak this shape, and the path is configurable so either can be measured:
vLLM's ``/v1/audio/transcriptions`` and the Riva frontend plugin's
``/plugins/riva/v1/audio/transcriptions``. The request carries the
``file`` part and the text parts ``model``, ``language``,
``response_format`` (``json``) and ``stream`` (``false``). A successful
response is ``{"text": ..., "usage": {...}}``. A refusal or failure is
``{"error": {"message", "type", "param", "code"}}`` with the HTTP status
on the response. Server-sent events (``stream=true``) are not requested
and not parsed.

Only offline mode runs. The adapter has no pacing, no chunking and no
partial results, so streaming mode is refused with ``UNSUPPORTED``.

Timing and error classes follow the other offline transport,
``riva-grpc`` unary ``Recognize``, so RTFx, latency per file and WER mean
the same on both. The clip is read and the WAV file built on a worker
thread before the cohort barrier, so preparing one lane does not hold up
another lane's clock. The clock starts when the request is handed to the
HTTP client, after the barrier, and stops when the response body has
been read. First and last
audio sent are both that start, so ``final_latency_s`` is the request
latency and TTFS stays empty. An HTTP status maps to the gRPC status
name of ``google.rpc.Code``'s HTTP mapping (429 ``RESOURCE_EXHAUSTED``,
503 ``UNAVAILABLE``, 504 ``DEADLINE_EXCEEDED``, 401 ``UNAUTHENTICATED``,
403 ``PERMISSION_DENIED``, 400, 413 and 422 ``INVALID_ARGUMENT``, 404
``NOT_FOUND``, other 5xx ``INTERNAL``, anything else ``UNKNOWN``), and
the same classification applies as on gRPC after audio has started: a
deadline is a timeout, a connection that never opened or an
authentication refusal is ``lane_unavailable``, and any other status, a
connection lost after it opened (``UNAVAILABLE``) or a malformed body is
a session error. A refusal (429, 503) is therefore an errored session
that stays in the denominators. A redirect is not followed, because it
would upload the clip twice and to a server the receipt does not name;
it is an errored session. The HTTP status is kept beside the code on the
protocol error.

A bearer token is read from the environment variable named by
``target.auth_env`` for each request. It is not stored on the adapter,
the request or the outcome, and it is not put on a plaintext ``http``
URL unless ``allow_insecure_auth`` is set. ``https`` verifies the peer
when ``target.tls_verify`` is true and skips verification when it is
false, which the receipt records. ``http`` with ``tls_verify`` true is
refused, since it would record a check that never happened.

``endpoint_url`` is the server origin and may not carry a user name or
password. ``transport_options.path`` is the
route and defaults to ``/v1/audio/transcriptions``. One connection pool
per event loop serves every session, so a lane's first request carries
the TCP (and TLS) connect and later requests reuse the connection, as an
HTTP client does.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import time
from typing import Any
from urllib.parse import urlsplit

from asrbench.adapter import SessionAdmissionBarrier, SessionProgressCallback
from asrbench.audio import BYTES_PER_SAMPLE, read_pcm16
from asrbench.clips import pcm16_wav
from asrbench.config import ConfigError
from asrbench.outcome import (
    FINALIZATION_CLOCK,
    NATIVE_LATENCY_CLOCK,
    RESPONSE_LATENCY_CLOCK,
    SessionOutcome,
    SessionRequest,
)
from asrbench.spec import TargetSpec

DEFAULT_PATH = "/v1/audio/transcriptions"
_TRANSPORT_KEYS = frozenset(
    {"path", "send_language", "form_fields", "allow_insecure_auth"}
)
#: Parts this adapter owns; ``form_fields`` may not override them.
_RESERVED_FIELDS = frozenset(
    {"file", "model", "language", "response_format", "stream"}
)
_BEARER = re.compile(r"(?i)bearer\s+\S+")
_DETAIL_LIMIT = 500
#: ``google.rpc.Code`` HTTP mapping, for the statuses a server answers.
_STATUS_NAMES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    408: "DEADLINE_EXCEEDED",
    409: "ABORTED",
    413: "INVALID_ARGUMENT",
    422: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}
_LANE_CODES = frozenset({"UNAUTHENTICATED", "PERMISSION_DENIED"})


def _import_aiohttp() -> Any:
    """Import aiohttp, or fail as configuration.

    Raises:
        ConfigError: The ``http`` extra is not installed.
    """
    try:
        import aiohttp
    except ImportError as error:
        raise ConfigError(
            "http-transcription requires the http extra (aiohttp)"
        ) from error
    return aiohttp


def _progress(
    callback: SessionProgressCallback | None,
    label: str,
    event: str,
    **fields: object,
) -> None:
    """Report one bounded lifecycle edge. Never a body, never a header."""
    if callback is not None:
        callback(label, event, fields)


def status_name(status: int) -> str:
    """Return the gRPC status name an HTTP status maps to.

    Args:
        status: An HTTP response status outside 200 to 299.

    Returns:
        The status name; ``INTERNAL`` for other 5xx and ``UNKNOWN`` for
        any other status.
    """
    named = _STATUS_NAMES.get(status)
    if named is not None:
        return named
    return "INTERNAL" if status >= 500 else "UNKNOWN"


class HttpTranscriptionAdapter:
    """Post one whole clip per session to an HTTP transcription route.

    ``transport_options`` keys: ``path`` (route, default
    ``/v1/audio/transcriptions``), ``send_language`` (send
    ``language``, default true), ``form_fields`` (extra text parts, such
    as ``vllm_xargs`` as a JSON object) and ``allow_insecure_auth``.
    The auth field stored here is the environment variable name.
    """

    name = "http-transcription"
    #: The WAV header declares the rate; the adapter never resamples.
    supported_sample_rates = frozenset({8_000, 16_000})
    supported_workload_options = frozenset({"language", "mode"})

    def __init__(
        self,
        url: str,
        *,
        path: str,
        send_language: bool,
        form_fields: dict[str, str],
        auth_env: str | None,
        tls_verify: bool,
        allow_insecure_auth: bool,
    ) -> None:
        """Store the route and identity options. Not a token."""
        self._path = path
        self._url = url + path
        self._secure = urlsplit(url).scheme == "https"
        self._send_language = send_language
        self._form_fields = dict(form_fields)
        self._auth_env = auth_env
        self._tls_verify = tls_verify
        self._allow_insecure_auth = allow_insecure_auth
        self._shared: tuple[Any, Any] | None = None

    @classmethod
    def from_target(cls, target: TargetSpec) -> HttpTranscriptionAdapter:
        """Build an adapter from a resolved target.

        Args:
            target: Server origin, auth variable name and options.

        Returns:
            An adapter that has not opened a connection.

        Raises:
            ConfigError: An option has the wrong type, the URL is not an
                ``http`` or ``https`` origin, TLS flags disagree, a
                bearer would cross plaintext without
                ``allow_insecure_auth``, or the http extra is missing.
        """
        options = dict(target.transport_options)
        unknown = sorted(set(options) - _TRANSPORT_KEYS)
        if unknown:
            raise ConfigError(
                "unknown http-transcription transport_options: "
                + ", ".join(unknown)
            )
        parts = urlsplit(target.endpoint_url)
        if "@" in parts.netloc:
            # The URL is recorded, and aiohttp would send Basic auth.
            raise ConfigError(
                "http-transcription endpoint_url may not carry a user name "
                "or password; name a token variable in target.auth_env"
            )
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ConfigError(
                "http-transcription endpoint_url must be an http or "
                "https origin such as http://host:8000"
            )
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ConfigError(
                "http-transcription endpoint_url is the server origin; "
                "set the route in transport_options.path"
            )
        secure = parts.scheme == "https"
        if not secure and target.tls_verify:
            raise ConfigError(
                "tls_verify is true and the endpoint is plaintext http; "
                "the receipt would record a check that did not happen"
            )
        path = options.get("path", DEFAULT_PATH)
        if not isinstance(path, str) or not path.startswith("/"):
            raise ConfigError(
                "http-transcription transport_options.path must be a "
                "string starting with /"
            )
        send_language = _bool(options, "send_language", default=True)
        allow_insecure = _bool(options, "allow_insecure_auth", default=False)
        fields = _form_fields(options.get("form_fields"))
        _import_aiohttp()
        adapter = cls(
            f"{parts.scheme}://{parts.netloc}",
            path=path,
            send_language=send_language,
            form_fields=fields,
            auth_env=target.auth_env,
            tls_verify=target.tls_verify,
            allow_insecure_auth=allow_insecure,
        )
        adapter._refuse_plaintext_bearer()
        return adapter

    async def aclose(self) -> None:
        """Close the connection pool, if one is open. Safe to call twice."""
        shared = self._shared
        self._shared = None
        if shared is None:
            return
        loop, session = shared
        if loop is asyncio.get_running_loop():
            try:
                await session.close()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - closing is cleanup
                return

    async def run(
        self,
        request: SessionRequest,
        *,
        admission_barrier: SessionAdmissionBarrier | None = None,
        progress_callback: SessionProgressCallback | None = None,
    ) -> SessionOutcome:
        """Transcribe one clip with one request and return what happened.

        Args:
            request: Offered work. Only ``workload_mode`` ``offline``
                runs; ``timeout_s`` bounds the whole request.
            admission_barrier: Released before the request is sent.
            progress_callback: Bounded lifecycle edges only.

        Returns:
            The session outcome. A refusal, an error body, a timeout and
            a malformed body are outcomes, not exceptions.
        """
        outcome = _new_outcome(request)
        if request.workload_mode != "offline":
            outcome.error_code = "UNSUPPORTED"
            outcome.error_detail = (
                "http-transcription implements offline mode only; "
                "streaming is not supported"
            )
            outcome.terminal_status = "errored"
            return outcome
        headers = self._headers()
        aiohttp = _import_aiohttp()
        pcm_bytes, wav = await asyncio.to_thread(_read_wav, request)
        audio_s = pcm_bytes / BYTES_PER_SAMPLE / request.sample_rate_hertz
        body = self._body(aiohttp, request, wav)
        session = self._session(aiohttp)
        outcome.audio_duration_s = audio_s
        outcome.protocol_extras["adapter"] = self.name
        outcome.protocol_extras["recognition_request"] = self._echo(request)
        if admission_barrier is not None:
            _progress(progress_callback, request.label, "barrier.waiting")
            try:
                released = await admission_barrier.wait(request.label)
            except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
                outcome.timed_out = True
                outcome.terminal_status = "timed_out"
                outcome.error_code = "DEADLINE_EXCEEDED"
                outcome.error_detail = "TimeoutError: cohort barrier"
                _progress(progress_callback, request.label, "barrier.timeout")
                return outcome
            outcome.protocol_extras.setdefault("markers", {}).update(released)
            _progress(progress_callback, request.label, "barrier.released")
        start = time.monotonic()
        outcome.first_audio_sent_s = start
        outcome.last_audio_sent_s = start
        _progress(
            progress_callback,
            request.label,
            "first_audio.sent",
            bytes=pcm_bytes,
        )
        try:
            async with session.post(
                self._url,
                data=body,
                headers=headers,
                ssl=self._tls_verify or not self._secure,
                timeout=aiohttp.ClientTimeout(total=request.timeout_s),
                allow_redirects=False,
                trace_request_ctx=outcome,
            ) as response:
                payload = await response.read()
                status = int(response.status)
                now = time.monotonic()
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - the lane stays data
            self._fail(outcome, error, request, progress_callback)
            return outcome
        if not 200 <= status < 300:
            self._fail_status(outcome, status, payload)
            return outcome
        text, usage = _parse_success(payload)
        if text is None:
            self._record_error(
                outcome,
                "MALFORMED_RESPONSE",
                f"HTTP {status} body has no text field",
                status,
            )
            outcome.terminal_status = "errored"
            return outcome
        outcome.configured = True
        outcome.transcript = text
        outcome.final_received_s = now
        outcome.final_latency_s = now - start
        outcome.final_latency_clock = FINALIZATION_CLOCK
        outcome.interim_texts = []
        if usage is not None:
            outcome.protocol_extras["server_usage_audio_s"] = usage
        outcome.terminal_status = "completed"
        _progress(
            progress_callback,
            request.label,
            "session.complete",
            has_text=bool(text),
        )
        return outcome

    def _session(self, aiohttp: Any) -> Any:
        """Return this event loop's pool, opening it on first use."""
        loop = asyncio.get_running_loop()
        if self._shared is not None and self._shared[0] is loop:
            return self._shared[1]
        trace = aiohttp.TraceConfig()
        trace.on_connection_create_end.append(_connected)
        trace.on_connection_reuseconn.append(_connected)
        session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0), trace_configs=[trace]
        )
        self._shared = (loop, session)
        return session

    def _body(
        self, aiohttp: Any, request: SessionRequest, wav: io.BytesIO
    ) -> Any:
        """Build the multipart body: text parts first, then the file."""
        form = aiohttp.FormData()
        form.add_field("model", request.model)
        if self._send_language and request.language:
            form.add_field("language", request.language)
        form.add_field("response_format", "json")
        form.add_field("stream", "false")
        for key, value in self._form_fields.items():
            form.add_field(key, value)
        form.add_field(
            "file",
            wav,
            filename=request.clip_path.name,
            content_type="audio/wav",
        )
        return form

    def _headers(self) -> dict[str, str]:
        """Build request headers. The token is not stored on this adapter."""
        self._refuse_plaintext_bearer()
        headers = {"Accept": "application/json"}
        env_name = self._auth_env
        if env_name:
            token = os.environ.get(env_name) or ""
            if token:
                headers["Authorization"] = "Bearer " + token
            del token
        return headers

    def _refuse_plaintext_bearer(self) -> None:
        """Refuse to attach a bearer token to a plaintext URL.

        Raises:
            ConfigError: ``auth_env`` names a non-empty variable, the URL
                is ``http`` and ``allow_insecure_auth`` is false. The
                message does not contain the token.
        """
        if self._secure or self._allow_insecure_auth:
            return
        env_name = self._auth_env
        if not env_name:
            return
        token = os.environ.get(env_name) or ""
        try:
            if token:
                raise ConfigError(
                    "refusing to send a bearer token over plaintext; "
                    "set transport_options.allow_insecure_auth true "
                    "to allow it"
                )
        finally:
            del token

    def _echo(self, request: SessionRequest) -> dict[str, Any]:
        return {
            "method": "POST",
            "path": self._path,
            "model": request.model,
            "language": (
                request.language
                if self._send_language and request.language
                else None
            ),
            "response_format": "json",
            "stream": False,
            "sample_rate_hertz": request.sample_rate_hertz,
            "encoding": "WAV_PCM16",
            "extra_fields": sorted(self._form_fields),
        }

    def _redact(self, text: str) -> str:
        """Remove bearer material from text stored on an outcome."""
        cleaned = _BEARER.sub("Bearer [redacted]", text)
        env_name = self._auth_env
        if env_name:
            token = os.environ.get(env_name) or ""
            if token:
                cleaned = cleaned.replace(token, "[redacted]")
            del token
        return cleaned[:_DETAIL_LIMIT]

    def _record_error(
        self,
        outcome: SessionOutcome,
        code: str,
        detail: str,
        status: int | None = None,
    ) -> None:
        detail = self._redact(detail)
        outcome.error_code = code
        outcome.error_detail = detail
        entry: dict[str, Any] = {"code": code, "detail": detail}
        if status is not None:
            entry["http_status"] = status
        outcome.protocol_errors.append(entry)

    def _fail_status(
        self, outcome: SessionOutcome, status: int, payload: bytes
    ) -> None:
        """Classify an HTTP error status the way gRPC statuses are."""
        name = status_name(status)
        detail = _error_message(payload) or f"HTTP {status}"
        if name == "DEADLINE_EXCEEDED":
            outcome.timed_out = True
            outcome.terminal_status = "timed_out"
            self._record_error(outcome, name, detail, status)
            return
        if name in _LANE_CODES:
            self._mark_lane_unavailable(outcome, name, detail, status)
            return
        outcome.terminal_status = "errored"
        self._record_error(outcome, name, detail, status)

    def _fail(
        self,
        outcome: SessionOutcome,
        error: BaseException,
        request: SessionRequest,
        progress_callback: SessionProgressCallback | None,
    ) -> None:
        """Classify a client-side failure the way gRPC errors are."""
        detail = self._redact(str(error)) or type(error).__name__
        if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
            outcome.timed_out = True
            outcome.terminal_status = "timed_out"
            outcome.error_code = "DEADLINE_EXCEEDED"
            outcome.error_detail = type(error).__name__
            return
        aiohttp = _import_aiohttp()
        if not outcome.connected and isinstance(
            error, (OSError, aiohttp.ClientConnectionError)
        ):
            self._mark_lane_unavailable(outcome, "UNAVAILABLE", detail, None)
            _progress(
                progress_callback,
                request.label,
                "lane_unavailable",
                code="UNAVAILABLE",
            )
            return
        # The server accepted the connection and then failed the session.
        lost = isinstance(
            error,
            (
                OSError,
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
            ),
        )
        outcome.terminal_status = "errored"
        self._record_error(
            outcome, "UNAVAILABLE" if lost else type(error).__name__, detail
        )

    def _mark_lane_unavailable(
        self,
        outcome: SessionOutcome,
        code: str,
        detail: str,
        status: int | None,
    ) -> None:
        """Record an unopened lane and drop any latency not earned."""
        outcome.terminal_status = "lane_unavailable"
        outcome.configured = False
        outcome.final_latency_s = None
        outcome.first_audio_sent_s = None
        outcome.last_audio_sent_s = None
        outcome.final_received_s = None
        outcome.timed_out = False
        self._record_error(outcome, code, detail, status)


async def _connected(_session: Any, context: Any, _params: Any) -> None:
    """Mark the outcome connected: its request has an open connection."""
    context.trace_request_ctx.connected = True


def _read_wav(request: SessionRequest) -> tuple[int, io.BytesIO]:
    """Read one clip and return its PCM length and the WAV file to post.

    The WAV is written into the buffer rather than passed to its
    constructor. A buffer built from ``bytes`` shares them until aiohttp
    asks for its size, and that copies the whole file inside the clock.
    """
    pcm = read_pcm16(request.clip_path, request.sample_rate_hertz)
    wav = io.BytesIO()
    wav.write(pcm16_wav(pcm, request.sample_rate_hertz))
    wav.seek(0)
    return len(pcm), wav


def _new_outcome(request: SessionRequest) -> SessionOutcome:
    return SessionOutcome(
        label=request.label,
        lifecycle=request.lifecycle,
        clip_name=request.clip_path.name,
        chunk_ms=request.chunk_ms,
        audio_duration_s=0.0,
        latency_clock=NATIVE_LATENCY_CLOCK,
        response_latency_clock=RESPONSE_LATENCY_CLOCK,
        final_latency_clock=FINALIZATION_CLOCK,
    )


def _parse_success(payload: bytes) -> tuple[str | None, float | None]:
    """Return ``(text, usage seconds)`` of a 2xx body, or ``(None, None)``."""
    try:
        body = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return None, None
    if not isinstance(body, dict) or not isinstance(body.get("text"), str):
        return None, None
    usage = body.get("usage")
    seconds = usage.get("seconds") if isinstance(usage, dict) else None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        seconds = None
    return body["text"], None if seconds is None else float(seconds)


def _error_message(payload: bytes) -> str:
    """Return the ``error.message`` of an error body, else its text."""
    try:
        body = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return payload[:_DETAIL_LIMIT].decode("utf-8", "replace").strip()
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return str(error["message"])
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
    return json.dumps(body)[:_DETAIL_LIMIT]


def _bool(options: dict[str, Any], key: str, *, default: bool) -> bool:
    value = options.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(
            f"http-transcription transport_options.{key} must be a bool"
        )
    return value


def _form_fields(value: Any) -> dict[str, str]:
    """Validate ``form_fields``: text parts, JSON for an object or list."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(
            "http-transcription transport_options.form_fields must be an object"
        )
    fields: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ConfigError("form_fields names must be non-empty strings")
        if key in _RESERVED_FIELDS:
            raise ConfigError(
                f"form_fields may not set {key!r}; the adapter owns it"
            )
        if isinstance(item, bool):
            fields[key] = "true" if item else "false"
        elif isinstance(item, str):
            fields[key] = item
        elif isinstance(item, (int, float, dict, list)):
            fields[key] = json.dumps(item)
        else:
            raise ConfigError(
                f"form_fields.{key} must be a string, number, bool, "
                "object or list"
            )
    return fields

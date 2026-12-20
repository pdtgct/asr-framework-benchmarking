"""The realtime dialect's acknowledgement of ``session.update``.

Shared by both realtime-ws clients; standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from asrbench.config import ConfigError

#: How a client learns that ``session.update`` was accepted. vLLM-Omni
#: answers with ``session.updated``. vLLM core's ``/v1/realtime`` answers
#: only a rejection, with ``error``; under ``none`` the client streams once
#: no error arrived within the grace period.
SESSION_ACKS = frozenset({"updated", "none"})
DEFAULT_SESSION_ACK_GRACE_S = 1.0


def session_ack_options(options: Mapping[str, Any]) -> tuple[str, float]:
    """Read ``session_ack`` and ``session_ack_grace_s`` from transport options.

    Raises:
        ConfigError: An unknown mode, or a grace that is not a positive
            number.
    """
    ack = options.get("session_ack", "updated")
    if not isinstance(ack, str) or ack not in SESSION_ACKS:
        raise ConfigError(f"session_ack {ack!r} is not updated or none")
    grace = options.get("session_ack_grace_s", DEFAULT_SESSION_ACK_GRACE_S)
    if (
        isinstance(grace, bool)
        or not isinstance(grace, (int, float))
        or not math.isfinite(grace)
        or grace <= 0
    ):
        raise ConfigError(
            "session_ack_grace_s must be a finite positive number"
        )
    return str(ack), float(grace)

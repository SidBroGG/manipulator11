"""Shared configuration loader and resilient ZeroMQ REQ client."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load JSON configuration from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class ResilientReqClient:
    """Resilient ZMQ REQ client that resets the socket on timeout or ZMQ state errors."""

    def __init__(self, ctx: Any, host: str, cmd_port: int, timeout_ms: int = 1500) -> None:
        import zmq  # lazy import so config-only callers don't require pyzmq

        self._zmq = zmq
        self._ctx = ctx
        self._host = host
        self._cmd_port = cmd_port
        self._timeout_ms = timeout_ms
        self._sock = self._connect()

    def _connect(self) -> Any:
        sock = self._ctx.socket(self._zmq.REQ)
        sock.RCVTIMEO = self._timeout_ms
        sock.SNDTIMEO = self._timeout_ms
        sock.setsockopt(self._zmq.LINGER, 0)
        sock.connect(f"tcp://{self._host}:{self._cmd_port}")
        return sock

    def _reset(self) -> None:
        self._sock.close(linger=0)
        self._sock = self._connect()

    def request(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send a JSON command and return the JSON reply, or None on timeout/error."""
        try:
            self._sock.send_json(payload)
            return self._sock.recv_json()
        except self._zmq.Again:
            logger.warning("RPi command %s timed out; resetting REQ socket.", payload.get("cmd"))
            self._reset()
            return None
        except self._zmq.ZMQError as exc:
            logger.warning("ZMQ error on command %s (%s); resetting REQ socket.", payload.get("cmd"), exc)
            self._reset()
            return None

    def close(self) -> None:
        self._sock.close(linger=0)

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Any

_ORIGINAL_CONNECT = socket.socket.connect
_AIRGAP_ENABLED = False

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class AirGapViolationError(RuntimeError):
    """Raised when code attempts an outbound non-loopback network connection."""


def _is_loopback(host: str) -> bool:
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
        host = str(address[0])
        if not _is_loopback(host):
            raise AirGapViolationError(
                f"Blocked outbound connection to {address!r} while NISHAN_AIRGAP is active."
            )
    return _ORIGINAL_CONNECT(self, address)


def enable_airgap() -> None:
    """Force offline env vars and block all non-loopback Python sockets."""
    global _AIRGAP_ENABLED
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")

    if not _AIRGAP_ENABLED:
        socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
        _AIRGAP_ENABLED = True
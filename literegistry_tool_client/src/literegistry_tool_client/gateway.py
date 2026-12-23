"""Optional head-registry discovery shared by stateless tool clients."""

from __future__ import annotations

import asyncio
from urllib.parse import urlsplit

from literegistry.coop.endpoints import EndpointRecord, wait_for_endpoint


class GatewayDiscovery:
    """Resolve at startup and refresh only after a failed HTTP attempt."""

    def __init__(self, registry: str, *, timeout: float = 30):
        self.registry = registry.removeprefix("head+")
        self.timeout = timeout
        self._current: EndpointRecord | None = None
        self._lock = asyncio.Lock()

    @property
    def current(self) -> EndpointRecord:
        if self._current is None:
            raise RuntimeError("Open GatewayDiscovery before using a tool client")
        return self._current

    async def open(self) -> None:
        if self._current is None:
            await self.refresh(None)

    async def refresh(self, failed: EndpointRecord | None) -> None:
        async with self._lock:
            # Identity distinguishes successive registrations even at the same URL.
            if self._current is not failed:
                return
            record = await wait_for_endpoint(
                self.registry, "gateway", timeout=self.timeout, healthcheck="http"
            )
            parsed = urlsplit(record.uri)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("Expected an absolute HTTP(S) gateway URL")
            self._current = record

"""Exercise the optional LiteRegistry integration without a live cluster."""

import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from literegistry_tool_client import SearchClient

pytest.importorskip("literegistry")
from literegistry_tool_client import gateway  # noqa: E402


class GatewayTests(IsolatedAsyncioTestCase):
    async def serve(self, request):
        self.calls += 1
        return web.json_response({"ok": True}, status=self.status)

    async def asyncSetUp(self):
        self.calls = 0
        self.status = 200
        app = web.Application()
        app.router.add_post("/search", self.serve)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.record = gateway.EndpointRecord(
            "gateway", str(self.server.make_url("/")), "worker", 0
        )
        lookup = patch.object(gateway, "wait_for_endpoint", return_value=self.record)
        self.lookup = lookup.start()
        self.addCleanup(lookup.stop)
        self.discovery = gateway.GatewayDiscovery("head+sqlite:///head.sqlite3")
        await asyncio.gather(self.discovery.open(), self.discovery.open())
        self.client = SearchClient(gateway=self.discovery, max_retries=2)

    async def test_success_and_bad_input_do_not_refresh(self):
        await self.client.execute(query="valid")
        self.status = 400
        with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
            await self.client.execute(query="invalid")
        self.assertEqual(self.calls, 2)
        self.lookup.assert_awaited_once_with(
            "sqlite:///head.sqlite3", "gateway", timeout=30, healthcheck="http"
        )

    async def test_late_failure_does_not_refresh_again_and_retries_are_bounded(self):
        self.status = 503
        self.lookup.return_value = gateway.EndpointRecord(
            "gateway", self.record.uri, "new", 1
        )
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            await self.client.execute(query="retry")
        await self.discovery.refresh(self.record)
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.lookup.await_count, 2)

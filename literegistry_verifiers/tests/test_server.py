"""Exercise the HTTP worker with a real single-turn harness and offline model."""

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

from literegistry import SQLiteKVStore, head_registry_uri
from literegistry.coop.endpoints import get_endpoint_registry

import pytest

pytest.importorskip("verifiers.v1")

from literegistry_verifiers.server import create_app


@contextmanager
def gateway_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.health_checks += 1
            assert self.path == "/health"
            self.send_response(503 if self.server.failed else 200)
            self.end_headers()

        def do_POST(self):
            if self.server.failed:
                self.send_error(400, "gateway unavailable")
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/search":
                if self.server.search_failed:
                    self.send_error(503, "retry search")
                    return
                assert payload["mode"] == "query" and payload["query"] == "2+2?"
                result = {"answer": "4"}
            else:
                assert self.path == "/v1/chat/completions"
                assert payload["model"] == "target"
                assert payload["messages"] == [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "2+2?"},
                ]
                assert payload["temperature"] == 0
                result = {
                    "id": "test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "target",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "4"},
                        }
                    ],
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.failed = False
        server.search_failed = False
        server.health_checks = 0
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def test_rollout(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    (tmp_path / "example_harness.py").write_text("""
import aiohttp
from literegistry_tool_client import SearchClient
import verifiers.v1 as vf
from verifiers.v1.harnesses.null.harness import NullHarness
from verifiers.v1.runtimes import ProgramResult

__all__ = ["ExampleEnv", "ExampleTasks", "ExampleHarness"]

class Data(vf.TaskData):
    answer: str
    gateway: str

class Task(vf.Task[Data]):
    pass

class ExampleTasks(vf.Taskset[Task]):
    def load(self):
        raise AssertionError("inline task should bypass dataset loading")

class ExampleHarness(NullHarness):
    async def setup(self, runtime):
        pass

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data,
                     tool_interception_url=None):
        async with aiohttp.ClientSession(raise_for_status=True) as client:
            async with client.post(
                endpoint.rstrip("/") + "/chat/completions",
                headers={"Authorization": "Bearer " + secret},
                json={"model": ctx.model, "messages": [
                    {"role": "system", "content": data.system_prompt},
                    {"role": "user", "content": data.prompt}]},
            ) as response:
                await response.read()
        return ProgramResult(exit_code=0, stdout="", stderr="")

class ExampleEnv(vf.SingleAgentEnv):
    def bind_gateway(self, gateway):
        self.search = SearchClient(gateway=gateway, max_retries=2)

    async def finalize(self, task, episode):
        if episode.traces and not episode.traces[0].errors:
            result = await self.search.execute(query=task.data.prompt)
            assert result["answer"] == task.data.answer

def build_task(env, *, idx, prompt, answer, info, gateway_url):
    return Task(Data(idx=idx, prompt=prompt, system_prompt="Be concise.",
                     answer=answer, gateway=gateway_url))
""")
    monkeypatch.syspath_prepend(str(tmp_path))

    catalog = f"sqlite://{tmp_path / 'catalog.db'}"
    head = str(tmp_path / "head")

    def test_store(uri):
        assert uri == head_registry_uri(head)
        return SQLiteKVStore(catalog)

    monkeypatch.setattr("literegistry.api.get_kvstore", test_store)

    async def publish_gateway(port):
        registry = get_endpoint_registry(head)
        try:
            await registry.publish(
                "gateway", f"http://127.0.0.1:{port}", publisher_id="test"
            )
        finally:
            await registry.close()

    app = create_app(
        "example-harness",
        head_registry=head,
        env_args={"agent": {"runtime": {"type": "subprocess"}}},
    )
    body = {
        "model": "target",
        "prompt": "2+2?",
        "answer": "4",
        "example_id": 7,
        "sampling_args": {"temperature": 0},
    }
    from literegistry.coop.endpoints import EndpointRegistry

    lookups = []
    original_get = EndpointRegistry.get

    async def counted_get(registry, name):
        lookups.append(name)
        return await original_get(registry, name)

    monkeypatch.setattr(EndpointRegistry, "get", counted_get)
    with (
        gateway_server() as first,
        gateway_server() as second,
        gateway_server() as third,
    ):
        asyncio.run(publish_gateway(first.server_port))
        with TestClient(app) as client:
            assert lookups == ["gateway"]
            assert (
                client.post("/rollout", json={**body, "prompt": [{}]}).status_code
                == 422
            )
            asyncio.run(publish_gateway(second.server_port))

            def successful_rollout():
                response = client.post("/rollout", json=body)
                assert response.status_code == 200, response.text
                result = response.json()
                assert result["ok"], result["errors"]
                assert result["task"]["data"]["idx"] == 7
                assert len(result["traces"]) == 1
                return result["task"]["data"]["gateway"]

            for _ in range(2):
                assert successful_rollout() == f"http://127.0.0.1:{first.server_port}"
            assert lookups == ["gateway"]

            assert first.health_checks == 1
            first.failed = True
            failed = client.post("/rollout", json=body)
            assert not failed.json()["ok"]
            for _ in range(2):
                assert successful_rollout() == f"http://127.0.0.1:{second.server_port}"
            assert lookups == ["gateway", "gateway"]
            assert second.health_checks == 1

            # A tool switches the shared selection while the model endpoint is healthy.
            asyncio.run(publish_gateway(third.server_port))
            second.search_failed = True
            assert successful_rollout() == f"http://127.0.0.1:{second.server_port}"
            second.failed = True
            assert successful_rollout() == f"http://127.0.0.1:{third.server_port}"
            assert lookups == ["gateway"] * 3
            assert third.health_checks == 1

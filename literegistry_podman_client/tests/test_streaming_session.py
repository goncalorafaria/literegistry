import asyncio
from unittest.mock import AsyncMock

import pytest

from literegistry_podman_client import PodmanClient, StreamingPodmanClient, StreamingPodmanSession


def client_with_commands():
    client = StreamingPodmanClient("http://gateway", recovery_timeout=0)

    async def post(endpoint, payload):
        if endpoint == "affinity/handshake":
            key = payload["client_id"]
            return dict(container_id=key, affinity_id=key, instance_id="worker", image="test")
        if endpoint == "affinity/podman/start":
            return {"command_id": payload["request_id"]}
        assert endpoint == "affinity/close"
        return {"success": True}

    async def output(affinity, command_id, *, cursor, **kwargs):
        chunks = [
            {"stream": "stdout", "data": affinity},
            {"stream": "stderr", "data": "!"},
        ]
        return dict(next_cursor=min(2, cursor + 1), chunks=chunks[cursor:cursor + 1],
                    done=cursor >= 1, running=cursor == 0, has_more=False,
                    exit_code=7, success=False, timed_out=False, error=None)

    client._post = AsyncMock(side_effect=post)
    client.command_output = AsyncMock(side_effect=output)
    return client


def test_session_substitution_and_shared_cursor():
    asyncio.run(session_substitution_and_shared_cursor())


async def session_substitution_and_shared_cursor():
    async with client_with_commands() as client:
        assert isinstance(client, PodmanClient)
        async with client.session(client_id="one") as a, client.session(client_id="two") as b:
            assert isinstance(a, StreamingPodmanSession)
            key = await a.start_tracked("work", owner="leader")
            with pytest.raises(KeyError):
                await b.read_command(key)
            first, second = await asyncio.gather(a.read_command(key, owner="a"), a.read_command(key, owner="b"))
            assert first["stdout"] == "one" and second["stderr"] == "!"
            again = await a.read_command(key)
            assert again["stdout"] == again["stderr"] == "" and again["exit_code"] == 7
            result = await b.run_command("work", max_output_chars=2)
            assert (result["stdout"], result["stderr"], result["dropped_output_chars"]) == ("tw", "", 2)
            assert result["exit_code"] == 7
            raw = await b.start_command("work")
            assert (await raw.read())["stdout"] == "two"


def test_cancelled_start_is_drained_before_close():
    asyncio.run(cancelled_start_is_drained_before_close())


async def cancelled_start_is_drained_before_close():
    client = client_with_commands()
    async with client:
        session = await client.handshake(client_id="team")
        entered, release = asyncio.Event(), asyncio.Event()
        start = session.start_command

        async def delayed(*args, **kwargs):
            entered.set()
            await release.wait()
            return await start(*args, **kwargs)

        session.start_command = delayed
        task = asyncio.create_task(session.start_tracked("work"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        closing = asyncio.create_task(session.close())
        await asyncio.sleep(0)
        assert not closing.done()
        release.set()
        await closing
        assert session.closed
        assert client.command_output.await_count == 3

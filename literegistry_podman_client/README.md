# literegistry-podman-client

`literegistry-podman-client` is a small, standalone async Python client for
running commands in rootless Podman containers through a LiteRegistry gateway.
The person using it needs only a gateway URL; they do not need Redis, Podman,
Docker, or the full `literegistry` package.

The same gateway may also expose a Docker Hub pull-through mirror. Mirror use
is configured on the Podman servers by the operator, so client code still only
passes a normal image such as `docker.io/library/ubuntu:24.04`.

## Install

Install through the LiteRegistry extra:

```bash
pip install "literegistry[podman_client]"
```

The standalone distribution is also available directly:

```bash
pip install literegistry-podman-client
```

From this repository:

```bash
pip install ./literegistry_podman_client
```

The distribution name uses hyphens. Python imports use underscores:

```python
from literegistry_podman_client import PodmanClient
```

Its runtime dependencies are `aiohttp` and Python Fire.

## Live command output

With a gateway and worker that support command polling, use the optional
`start_command()` flow to receive output while a command runs:

```python
async with PodmanClient(gateway_url) as client:
    async with client.session(image="python:3.12-slim") as session:
        job = await session.start_command(
            "python -u -c 'import time; print(1); time.sleep(2); print(2)'",
            timeout=10,
            merge_output=True,
        )
        async for chunk in job.stream():
            print(chunk["data"], end="", flush=True)
        result = await job.wait()
        assert result["success"], result
```

`merge_output=False` keeps stdout/stderr tagged separately. `job.read()` returns
the next stdout/stderr text and status, and `job.wait()` drains unread output
and caches final status without retaining a copy of the logs. For a direct
iterator use `session.stream("make build", merge_output=True)`. These APIs manage
IDs, cursors, and final acknowledgement internally. Use one consumer per command.
The raw `job.poll()` and `job.output()` batch APIs remain available for advanced
use. Advancing the cursor frees consumed output. Slow readers can receive
HTTP 410 `output_expired`; command results also expire after the worker's
retention period. Neither error means the container was lost. For reconnects,
save `job.command_id` and `job.cursor` and use `client.command_output()`.
Retry an uncertain start with the same explicit `request_id` while retained
to receive the original handle instead of executing twice.

See [the worker API and limits](../docs/podman.md#optional-live-command-output).

## Give a deployment to someone

The operator gives the user one value:

```bash
export PODMAN_GATEWAY_URL=http://gateway.example:8080
```

The user can verify both gateway features:

```bash
curl -fsS "$PODMAN_GATEWAY_URL/health"
curl -fsS "$PODMAN_GATEWAY_URL/v2/"
```

`/health` checks the LiteRegistry gateway. `/v2/` checks its Docker Registry
V2 mirror route. No Redis URL or Podman replica address is exposed to users.

## Small async example

This creates one container, writes a file, reads it in a separate command, and
always deletes the container at the end:

### Without `async with`

```python
import asyncio

from literegistry_podman_client import PodmanClient


async def main() -> None:
    gateway_url = "http://gateway.example:8080"
    client = PodmanClient(gateway_url, workdir="/tmp")
    podman = None
    await client.open()
    try:
        podman = await client.handshake(
            image="docker.io/library/ubuntu:24.04",
            client_id="rollout-17",
        )
        print(podman.container_id)

        await podman.execute("echo ai2 hello > hello.txt", check=True)
        result = await podman.execute("cat hello.txt", check=True)
        print(result.stdout, end="")
    finally:
        try:
            if podman is not None:
                await podman.close()
        finally:
            await client.aclose()


asyncio.run(main())
```

### With `async with`

```python
import asyncio

from literegistry_podman_client import PodmanClient


async def main() -> None:
    async with PodmanClient(
        "http://gateway.example:8080",
        workdir="/tmp",
    ) as client:
        async with client.session(
            image="docker.io/library/ubuntu:24.04",
            client_id="rollout-17",
        ) as podman:
            print(podman.container_id)
            await podman.execute("echo ai2 hello > hello.txt", check=True)
            result = await podman.execute("cat hello.txt", check=True)
            print(result.stdout, end="")


asyncio.run(main())
```

The image pull happens on the selected Podman replica. If the operator wired
those replicas to the gateway's mirror, the pull is transparently cached; the
user does not change the image reference or client configuration.

The installed Fire CLI exposes the same smoke test:

```bash
literegistry-podman-client ai2-hello --gateway="$PODMAN_GATEWAY_URL"
```

The runnable version is [`examples/ai2_hello.py`](examples/ai2_hello.py):

```bash
python literegistry_podman_client/examples/ai2_hello.py \
  --gateway "$PODMAN_GATEWAY_URL"
```

## Terminal sandbox loss

With client 0.1.4, `PodmanContainerLostError` signals that the current sandbox
cannot be used again. Catch it at the episode boundary; do not silently create a
replacement container and continue the same episode. The client does not
re-handshake automatically.

```python
from literegistry_podman_client import PodmanContainerLostError

try:
    result = await session.execute(command)
except PodmanContainerLostError as exc:
    # End or discard this episode according to the training policy.
    # A fresh session belongs to a new episode.
    print(exc.reason, exc.limit, exc.observed, exc.enforcement)
    raise
```

A confirmed loss marks `PodmanSession.closed` true. Later `execute()` calls raise
the same typed error locally, and `close()` is a no-op. An already-lost response
during close is also treated as successful cleanup. Low-level
`client.execute(affinity_id, ...)` raises the typed error but retains no per-session
state; callers using that API must stop submitting commands for the lost ID.

LiteRegistry 1.0.52 returns HTTP 410 with a `detail` object containing
`code="sandbox_lost"`, `recoverable=false`, the container ID, and the watchdog
reason (`memory_limit` or `pids_limit`). `limit`, `observed`, and `unit` carry the
confirmed measurement; `enforcement="userspace_watchdog"` distinguishes this from
a kernel OOM. Memory observations are approximate aggregate RSS, not native
cgroup accounting.

Reasons are retained in memory on the owning replica for one hour, capped at
10,000 records. They are lost on replica restart or eviction. The client also
recognizes gateway `410 affinity_owner_lost` and legacy structured
`404 container_not_found` responses, including FastAPI's `detail` envelope.
Legacy missing-container responses have reason `unknown`, not `memory_limit`.
Generic 404/503 responses and ordinary command failures remain gateway/command
errors; they do not prove permanent sandbox loss. In-flight requests already
sent before a loss is observed cannot be recalled.

## Explicit lifecycle

Handshake, execute, and close are all async. The affinity ID returned by the
handshake keeps every command on the replica that owns its container.

```python
client = PodmanClient(gateway_url, workdir="/home/user")
await client.open()
session = None
try:
    session = await client.handshake(image=container_image)
    first = await client.execute(
        session.affinity_id,
        "python -c 'print(6 * 7)'",
        timeout=60,
    )
    first.check_returncode()
finally:
    try:
        if session is not None:
            await session.close()
    finally:
        await client.aclose()
```

- `client.close(affinity_id)` or `session.close()` deletes the container and
  its gateway affinity binding.
- `client.aclose()` only closes the local HTTP connection pool. It cannot
  guess which concurrent sessions should be deleted.
- `check=True` or `result.check_returncode()` raises `PodmanCommandError` for a
  non-zero command exit. Without it, stdout, stderr, and the exit code remain
  available on `CommandResult`.
- `result.stdout_truncated` and `result.stderr_truncated` report whether the
  server discarded output beyond its configured capture limits. Always check
  these flags before treating captured output as complete.

## Concurrent trajectories

One `PodmanClient` is intentionally shareable. It does not store a
private "current container". Each handshake returns a separate session:

```python
async def rollout(client: PodmanClient, number: int) -> str:
    podman = await client.handshake(client_id=f"rollout-{number}")
    try:
        result = await podman.execute("echo $((20 + 22))", check=True)
        return result.stdout.strip()
    finally:
        await podman.close()


client = PodmanClient(gateway_url)
await client.open()
try:
    outputs = await asyncio.gather(
        *(rollout(client, i) for i in range(128))
    )
finally:
    await client.aclose()
```

The HTTP pool is shared, while every request carries its explicit affinity ID.
As soon as one trajectory completes, application code may start another.

## Mirror behavior

There are two distinct flows behind the gateway URL:

```text
Python client -> /affinity/* -> Podman replica -> rootless container
Podman pull   -> /v2/*       -> Docker mirror -> Docker Hub
```

The client exposes `await client.mirror_health()` as a convenience probe, but
it does not configure the mirror. The deployment operator configures each
Podman replica's `containers-registries.conf` to use the gateway URL. This is
what ensures all users of the gateway benefit from the cache.

## Build and publish

```bash
cd literegistry_podman_client
python -m build
python -m twine check dist/*
python -m twine upload dist/*
```

Publishing requires a PyPI account and token. Verify that the distribution
name `literegistry-podman-client` is available before the first upload.

### Shared gateway discovery

Share one `GatewayDiscovery` across clients in the same event loop (or use one
`PodmanClient` for all trajectories). Discovery runs once, concurrent callers
share the result, and successful gateways have no refresh TTL:

```python
from literegistry_podman_client import GatewayDiscovery, PodmanClient

# Requires `literegistry` in addition to this standalone client package.
discovery = GatewayDiscovery.from_registry(
    "redis://registry:6379", endpoint_name="gateway"
)
async with PodmanClient(gateway_discovery=discovery) as client:
    print(client.mirror_url)
    # Create independent container sessions through this shared client.
```

For another discovery backend, pass an async function returning an absolute
HTTP(S) URL to `GatewayDiscovery(discover)`. Explicit `PodmanClient(gateway_url)`
continues to work without discovery or the `literegistry` dependency.

Only an HTTP transport failure or request timeout invalidates the selection.
HTTP error responses, including worker capacity errors, do not. The failed
request is **not retried**: a command may already have executed. The next request
resolves the gateway again; a late failure from an older selection cannot clear
a newer one. Canceling one discovery waiter does not cancel the shared lookup.
Open the client before accessing `mirror_url` when no explicit URL was supplied.

## HTTP connection reuse and recovery

Owned HTTP pools reuse connections with a two-second idle keepalive. A loop
responsiveness timer detects pauses longer than two seconds; after a pause,
new requests use a fresh pool because buffered responses may refer to
connections whose server-side keepalive has already expired. Configure these
thresholds with `keepalive_timeout` and `event_loop_stall_timeout`.

Transport errors also retire the affected pool. Concurrent requests already
using it drain before it closes; failure on an older pool does not retire a
newer replacement. The failed command is never automatically resent, since its
execution outcome may be unknown. Subsequent requests reconnect.

Caller-supplied `http_session` objects remain caller-managed; configure and
replace those pools in the owning application.

## Gateway outage recovery

`PodmanClient(recovery_timeout=120)` waits with jittered exponential backoff
(up to 5 seconds between attempts) after discovery or connection-establishment
failures. Set zero to disable. Healthy pools and shared generation-aware
discovery are reused; failed pools are retired without interrupting other
in-flight requests. Affinity IDs are preserved.

Mutating requests are retried only when they were not sent. Disconnects and
read timeouts after submission retain an unknown outcome and surface to callers;
commands and creates are never blindly repeated. GET transport failures may
retry. This does not implement durable command-result tracking or handshake
idempotency. Caller timeouts must allow the recovery window.

`recovery_stats` reports retries, recovered requests, and exhausted waits.

### Tracked commands

`StreamingPodmanClient` supports the regular Podman client API. Each container
session also tracks command IDs, serializes reads of a shared cursor, and drains
accepted work before closing. Use `run_command` for blocking native execution.

```python
from literegistry_podman_client import StreamingPodmanClient

async with StreamingPodmanClient(gateway) as client:
    async with client.session(image=image) as session:
        command_id = await session.start_tracked("ls")
        batch = await session.read_command(command_id, wait_ms=1000)
        result = await session.run_command("pwd")
```

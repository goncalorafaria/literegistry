"""Serve one installed Verifiers v1 environment."""

from contextlib import AsyncExitStack
import logging
from itertools import count
import socket
from typing import Any

import aiohttp
import uvicorn
import verifiers.v1 as vf
from fastapi import HTTPException
from literegistry import ServiceAPI, head_registry_backend, head_registry_uri
from literegistry_tool_client.gateway import GatewayDiscovery
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)


class RolloutRequest(BaseModel, extra="forbid"):
    prompt: str | list[dict[str, Any]] = Field(min_length=1)
    model: str = Field(min_length=1)
    answer: str = ""
    info: dict[str, Any] = Field(default_factory=dict)
    example_id: int | None = None
    sampling_args: dict[str, Any] = Field(default_factory=dict)


def default_task(env, *, idx, prompt, answer, info, gateway_url):
    """Build an inline task for a standard prompt-based taskset."""
    task_type = env.taskset.task_type()
    data_type = task_type.data_type()
    fields = {**info, "prompt": prompt, "idx": idx}
    if answer is not None and "answer" in data_type.model_fields:
        fields["answer"] = answer
    data = data_type.model_validate(fields, extra="forbid")
    return task_type(data, env.config.taskset.task)


async def refresh_after_failure(gateway, selected):
    """Preserve the episode error if the gateway is still unavailable."""
    if gateway.current is not selected:
        return
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=2)
        ) as session:
            async with session.get(
                selected.uri.rstrip("/") + "/health", allow_redirects=False
            ) as response:
                if 200 <= response.status < 300:
                    return
    except (aiohttp.ClientError, TimeoutError):
        pass
    try:
        await gateway.refresh(selected)
    except (TimeoutError, OSError, ValueError):
        logger.warning("Could not refresh the failed gateway", exc_info=True)


def create_app(
    env_id,
    *,
    head_registry,
    env_args=None,
    api_key_var="OPENAI_API_KEY",
    hostname=None,
    port=8100,
):
    head = head_registry_backend(head_registry)
    gateway = GatewayDiscovery(head)
    plugin = vf.import_environment(env_id)
    serving_config = getattr(plugin, "serving_config", None)
    build_task = getattr(plugin, "build_task", default_task)
    example_ids = count()

    resources = AsyncExitStack()

    app = ServiceAPI(
        title=f"Verifiers rollout worker for {env_id}",
        registry_path=head_registry_uri(head),
        port=port,
        hostname=hostname or socket.getfqdn(),
        metadata={"model_path": f"verifiers/{env_id}", "backend": "http-json"},
    )

    @app.on_event("startup")
    async def start():
        await gateway.open()
        defaults = serving_config(gateway.current.uri) if serving_config else {}
        config = {**defaults, **(env_args or {}), "id": env_id}
        config["taskset"] = {"id": env_id, **config.get("taskset", {})}
        env = vf.load_environment(vf.resolve_env_config(config))
        if hasattr(env, "bind_gateway"):
            env.bind_gateway(gateway)
        await resources.enter_async_context(env.serving())
        app.state.env = env

    app.on_event("shutdown")(resources.aclose)

    @app.get("/health")
    async def health():
        return {"harness": env_id, "gateway_ready": True}

    @app.post("/rollout")
    async def rollout(request: RolloutRequest):
        env = app.state.env
        selected = gateway.current
        url = selected.uri.rstrip("/")
        idx = (
            request.example_id if request.example_id is not None else next(example_ids)
        )
        try:
            task = build_task(
                env,
                idx=idx,
                prompt=request.prompt,
                answer=request.answer if "answer" in request.model_fields_set else None,
                info=request.info,
                gateway_url=url,
            )
            sampling = vf.Sampling(**request.sampling_args)
        except ValidationError as exc:
            raise HTTPException(422, detail=exc.errors(include_context=False)) from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc

        client = vf.EvalClientConfig(base_url=url + "/v1", api_key_var=api_key_var)
        ctx = vf.ModelContext(model=request.model, sampling=sampling, client=client)
        try:
            episode = await env.run_slot(env.slots(task)[0], ctx)
        except Exception:
            await refresh_after_failure(gateway, selected)
            raise
        if not episode.ok:
            await refresh_after_failure(gateway, selected)
        return episode.model_dump(mode="json")

    return app


def serve(
    env_id: str,
    head_registry: str,
    env_args: dict | None = None,
    api_key_var: str = "OPENAI_API_KEY",
    host: str = "0.0.0.0",
    port: int = 8100,
    hostname: str | None = None,
):
    """Serve a harness through the gateway published in the supplied head registry."""
    app = create_app(
        env_id,
        head_registry=head_registry,
        env_args=env_args,
        api_key_var=api_key_var,
        hostname=hostname,
        port=port,
    )
    uvicorn.run(app, host=host, port=port)

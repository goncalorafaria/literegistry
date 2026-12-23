# Serve a Verifiers environment

The companion targets the `verifiers.v1` API in `verifiers==0.3.2.dev136`.
Install it alongside your environment package. For LiteMesh, use Python
3.12 and run this from the LiteRegistry checkout.

```bash
python -m pip install -e . -e ./literegistry_tool_client -e ./literegistry_verifiers -e ../litemesh
```

## Run a LiteMesh VMax judge

```bash
literegistry-verifiers vmax --head_registry=/shared/my-head-registry \
  --env_args='{"inference_backend":"vllm"}'
```

```bash
curl http://localhost:8100/rollout -H 'Content-Type: application/json' \
  -d '{"model":"my-model","prompt":"What is two plus two?","answer":"4","info":{"criteria":"The answer is four."}}'
```

Here `answer` is the candidate output. Read the verdict from
`traces[0].info.verdict`. Each request evaluates one rubric.

## Run a four-agent LiteMesh search team

```bash
literegistry-verifiers agent_search --head_registry=/shared/my-head-registry \
  --env_args='{"inference_backend":"vllm"}'
```

```bash
curl http://localhost:8100/rollout -H 'Content-Type: application/json' \
  -d '{"model":"my-model","prompt":"What is two plus two?","sampling_args":{"temperature":0}}'
```

The response is a native Verifiers episode. Check `ok` and `errors` for execution
status and `traces` for each agent's messages, metrics and rewards. This search
example runs without a grading model.

## Connect another plugin

The positional ID names the installed environment. Verifiers discovers the
classes exported through the package's `__all__`. The taskset defaults to the
same ID. Override `taskset.id` in `--env_args` for a separate taskset.
The worker builds one typed task directly from each request and runs one slot.
For a standard taskset, the worker constructs the task from `prompt`, the
fields in `info`, an optional `answer` and an example index. It validates
`sampling_args` with Verifiers' Sampling model.

A plugin can export two optional Python functions from its package.

- `serving_config(gateway_url)` returns environment defaults once when the
  gateway is selected. Explicit `--env_args` override these defaults.
- `build_task(env, *, idx, prompt, answer, info, gateway_url)` returns a
  native Verifiers task for one request. It receives the cached gateway URL
  and can raise `ValueError` for invalid input (HTTP 422).

An environment can implement `bind_gateway(self, gateway)` to receive the
worker's open `literegistry_tool_client.gateway.GatewayDiscovery` before
`env.serving()` starts. Pass that object to `SearchClient(gateway=gateway)`,
`FetchClient`, `TerminalExecutionClient` and `JudgeClient`. A tool-triggered
refresh updates the model endpoint for subsequent episodes.

Pass the head registry explicitly. The worker discovers the published
`gateway` on startup, caches its URL and shares one serving environment.
Model calls use the gateway's `/v1` endpoint. The client reads credentials
from `OPENAI_API_KEY` or the variable named by `--api_key_var`.
After a failed episode, the worker checks the selected gateway's health.
If unhealthy, it calls the same discovery object's `refresh(selected)`.
The environment stays open across refreshes. Use the shared object for
long-lived tool clients so they follow the current gateway.

To use the gateway's `/rollout` route, include `"harness":"vmax"` or the
corresponding environment ID in the request. The gateway selects the
`verifiers/<id>` service pool. Use the same configuration for all its replicas.

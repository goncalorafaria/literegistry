![LiteRegistry](literegistry.png)

LiteRegistry lets model and tool workers register themselves on a cluster. Clients
send requests to one gateway, which discovers workers, balances inference traffic,
and routes stateful Podman sessions back to the worker that owns the container.

## Adoption

[DR Tulu 2](https://github.com/allenai/dr-tulu2) uses LiteRegistry to orchestrate
its tool servers during reinforcement learning.

## Installation

```bash
pip install literegistry
```

The optional [verifiers worker](literegistry_verifiers/README.md) serves an installed
harness over HTTP using the head registry for gateway discovery.

## Quick start

Start Redis on the registry host. This example uses a locally installed
`redis-server`.

```bash
literegistry redis --runtime local --port 6379
```

Copy the printed `REDIS_URL` into the worker and gateway shells. On a GPU node
with vLLM installed, start a model worker.

```bash
literegistry vllm --registry "$REDIS_URL" --model meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 4
```

Start the gateway in a separate shell, then query it from the gateway host.

```bash
literegistry gateway --registry "$REDIS_URL" --host 0.0.0.0 --port 8080
```

```bash
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"meta-llama/Llama-3.1-8B-Instruct","prompt":"Hello"}'
```

## Guides

- [Registry backends and cross-node discovery](docs/registry.md)
- [vLLM and SGLang workers](docs/vllm-sglang.md) and [container runtimes](docs/runtimes.md)
- [Gateway routing](docs/gateway.md) and [load balancing](docs/load-balancing.md)
- [Code and terminal workers](docs/code-and-terminal.md), [Botbook messaging](docs/botbook.md),
  and [Podman containers and streaming commands](docs/podman.md)
- [CLI reference](docs/cli.md) and [cluster monitoring](docs/console.md)

Optional packages have their own setup guides for [tool clients](literegistry_tool_client/README.md),
the [Podman client](literegistry_podman_client/README.md), [Podman on Beaker](literegistry_podman_beaker/README.md),
and [model and tool deployment on Beaker](literegistry_base_deployment/README.md).
Browse the [full documentation](https://goncalorafaria.github.io/literegistry/) for more.

## Citation

If you use LiteRegistry in your research, please cite:

```
@software{literegistry2025,
  title={literegistry: Lightweight Service Discovery for Distributed Model Inference},
  author={Faria, Gonçalo and Smith, Noah},
  year={2025},
  url={https://github.com/goncalorafaria/literegistry}
}
```

## Contributing

Contributions welcome! Please submit a Pull Request.

## License

MIT License - see LICENSE file for details

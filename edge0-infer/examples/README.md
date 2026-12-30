# Integration examples

## API examples

Build with `cmake --preset cpu && cmake --build --preset cpu`.
`MOE_BUILD_EXAMPLES` defaults to ON when this repository is the top-level project and to OFF when it is
added to another project with `add_subdirectory()`; set it explicitly to override either default.

Run `build/cpu/bin/moe_example_native_chat "$MOE_ASSETS_35B" cpu` for two native turns.
Every operation uses the public API, including explicit resource cleanup.

Start `build/cpu/bin/edge0-infer serve --model "$MOE_ASSETS_35B"`, then run:

```sh
uv run --no-project --with openai==3.26.1 python examples/openai_client.py --model edge0_35b
```

See the [server guide](../docs/local-server.md) for supported fields.

# edge0-infer

English

`edge0-infer` runs mixture-of-experts (MoE) language models on your own hardware: a CLI, a local OpenAI- and Anthropic-compatible server and chat applications, with the same commands for every model. Each model runs on the engine built for it, and `edge0-infer` picks the engine from the model folder; there is nothing to choose:

- **Edge0 35B** (Qwen3.6-35B-A3B with a LoRA and a trained pre-router) runs on the **native engine** in this directory, built on [GGML](https://github.com/ggml-org/ggml) and with a native C++ API, on macOS, iOS, Android, Linux and Windows. Expert weights are loaded from storage on demand into a fixed pool of slots, so a model larger than the device memory budget runs without loading all of its weights. On an Apple M5 Mac it decodes at about 25 tokens per second with a peak physical footprint of about 3.4 GiB.
- **Edge0 145B** runs on **edge0-strata** with SealKV; see [Edge0 145B](docs/edge0-145b.md).

## Platforms

| Platform | Edge0 35B (native engine) | Edge0 145B, Edge0 120B (edge0-strata) |
| --- | --- | --- |
| macOS (Apple silicon) | Metal, CPU | Metal |
| iOS | Metal | — |
| Android | CPU | — |
| Linux | CPU | NVIDIA GPU (CUDA 13) |
| Windows | CPU, Vulkan | NVIDIA GPU (CUDA 13) |

SealKV measurements for Edge0 145B NVFP4 are in [`docs/`](../docs/SEALKV_IMPL.md). On the native engine, prefill and decode may run on different backends of the same device, for example Metal prefill with CPU decode.

## Quick start

Run the commands from this directory, `edge0-infer/` in a clone of the [Edge0 repository](https://github.com/Edge0-AI/Edge0):

```sh
cmake --preset mac-metal && cmake --build --preset mac-metal
build/mac-metal/bin/edge0-infer info
```

Then download and convert the model assets, and run a prompt, a chat or a local OpenAI- and Anthropic-compatible server:

```sh
build/mac-metal/bin/edge0-infer run   --model "$MOE_ASSETS_35B" --device metal --user "Introduce yourself in one sentence."
build/mac-metal/bin/edge0-infer chat  --model "$MOE_ASSETS_35B" --device metal
build/mac-metal/bin/edge0-infer serve --model "$MOE_ASSETS_35B" --device metal
```

[Getting started](docs/getting-started.md) walks through every step, including the asset download and conversion and the Android, Windows and iOS builds.

For Edge0 145B and Edge0 120B, build edge0-strata and run `edge0-infer serve --model <model folder>`; [Getting started](docs/getting-started.md#edge0-145b-and-edge0-120b-edge0-strata) has the steps.

## Documentation

- [Getting started](docs/getting-started.md): build, get the model assets, run, chat and serve, on every platform
- [Edge0 145B](docs/edge0-145b.md): running this model on edge0-strata
- [Configuration reference](docs/configuration.md): runtime, load, model and generation settings, their defaults and the CLI flags
- [Local server](docs/local-server.md): endpoints, request fields and limits
- [Architecture](docs/architecture.md): the two layers, how the native engine is organized and how a request flows through it
- [Known limitations](docs/limitations.md): behavior to be aware of
- [SealKV reports](../docs/SEALKV_IMPL.md): implementation and verification notes
- [Testing](docs/testing.md): test levels, what each needs and how to run them
- [Model asset tools](tools/assets/README.md): the asset directory, checks, tiny test fixtures and adding a model
- [Integration examples](examples/README.md): the native API example and the OpenAI SDK client
- [Measurement tools](tests/perf/README.md): developer reference for the measurement scripts and reports

## Native API

The native API belongs to the native engine. Applications link the CMake target `edge0::edge0` and include the headers in [`include/edge0/`](include/edge0/), which are the only source of signatures; the types and functions are in the namespace `edge0`. [`examples/native_chat.cpp`](examples/native_chat.cpp) shows the whole lifecycle: open the runtime, load a model, open a session, generate two streamed turns and release everything.

## License and third-party code

This directory is distributed under the Apache License 2.0 of the repository that contains it. Third-party code keeps its own license:

- GGML, vendored unmodified in `third_party/ggml/` (MIT, [`third_party/GGML_LICENSE`](third_party/GGML_LICENSE));
- cpp-httplib (MIT, [`third_party/cpp-httplib/LICENSE`](third_party/cpp-httplib/LICENSE)) and nlohmann/json (MIT, [`third_party/nlohmann-json/LICENSE.MIT`](third_party/nlohmann-json/LICENSE.MIT)), used only by the CLI and server;
- the tokenizer code adapted from llama.cpp in `src/app/text/` (MIT, [`src/app/text/LICENSE.llama.cpp`](src/app/text/LICENSE.llama.cpp)).

## Feedback and contributions

Report problems and propose changes through issues and pull requests on the repository that contains this directory.

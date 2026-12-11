# af-engn

`af-engn` is the Agent Fabric local inference engine: a hardened fork of
[llama.cpp](https://github.com/ggml-org/llama.cpp) that adds custom GGUF weight
quantization formats and keeps drop-in `llama-server` compatibility.

## What this fork adds

- **Weight quantization formats** ported from `ik_llama.cpp` and related donor
  forks: `IQ*_K`, `IQ*_KS`, `IQ*_KT`, `IQ*_KL`, `IQ1_BN`/`IQ2_BN`, `Q6_0`,
  `PQ2_0`, `PTQ1_0`, `TQK6`, `TQK7`, `TQ2_T`, `TQP5`–`TQP7`, `NVFP4_KS`,
  `F8_E4M3_KS`, `F8_E4M3_B128`, `Q8_KV`, `Q1_0` and the row-interleaved
  `_R4`/`_R8`/`_R16` layouts.
- **Backend parity** for those formats across CPU (scalar + SIMD), CUDA,
  HIP/ROCm and Vulkan (GLSL/SPIR-V), including `GET_ROWS`, `MUL_MAT` and
  `MUL_MAT_ID`.
- **`gguf-py` support** so the formats serialize and round-trip through GGUF
  with their own wire ids.
- **Test coverage** via upstream `test-backend-ops`, `test-quantize-reload` and
  `test-validate-row-data`, plus the project tooling in `scripts/quant-port/`
  and `tests/quant-port/`.

## Compatibility

Standard GGUF files, presets and command-line flags behave as in upstream
llama.cpp. Formats this fork does not know are rejected as upstream would
reject them. There is no dependency on any other Agent Fabric service: the
engine builds and runs standalone.

## Build

Upstream instructions apply:

```bash
cmake -B build -DGGML_CUDA=OFF
cmake --build build -j
```

Enable a backend with the usual upstream flags (`-DGGML_CUDA=ON`,
`-DGGML_HIP=ON`, `-DGGML_VULKAN=ON`). CPU is always built.

## Repository layout

- `./` — the fork itself, tracking `ggml-org/llama.cpp`.
- `scripts/quant-port/` — project tooling (format registry validator, Vulkan
  rebase conflict resolver).
- `tests/quant-port/` — project quantization and equivalence tests.

## Upstream sync

The fork is layered as `upstream/master` → permanent fork commits → temporary
backport commits. `BACKPORTS.md` tracks every backport and the rebase
procedure is documented in `AGENTS.md`. Fork-only changes are kept out of
files that upstream edits often, so rebases stay cheap.

## Licence

Inherits llama.cpp's MIT licence. See `LICENSE` and `AUTHORS`.
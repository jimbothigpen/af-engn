# af-engn

`af-engn` is the Agent Fabric local inference engine: a hardened fork of
[llama.cpp](https://github.com/ggml-org/llama.cpp) that adds custom GGUF weight
quantization formats and keeps drop-in `llama-server` compatibility.

## What this fork adds

- **30 weight quantization formats** ported from `ik_llama.cpp` and related donor
  forks: `IQ*_K`, `IQ*_KS`, `IQ4_KSS`, `IQ*_KT`, `IQ*_KL`, `IQ1_BN`/`IQ2_BN`, `Q6_0`,
  `PQ2_0`, `PTQ1_0`, `TQK6`, `TQK7`, `TQ2_T`, `TQP5`–`TQP7`, `NVFP4_KS`,
  `F8_E4M3_KS`, `F8_E4M3_B128`, `Q8_KV`.
- **Backend parity** for those formats across CPU (scalar + SIMD), CUDA,
  HIP/ROCm and Vulkan (GLSL/SPIR-V), including `GET_ROWS`, `MUL_MAT` and
  `MUL_MAT_ID`.
- **`gguf-py` support** so the formats serialize and round-trip through GGUF
  with their own wire ids.
- **Test coverage** via upstream `test-backend-ops`, `test-quantize-reload` and
  `test-validate-row-data`, plus the project tooling in `scripts/quant-port/`.
- **Mixed-precision allocation** in `llama-quantize`: `--rco-allocation`,
  `--rco-remap` and `--dump-allocation`.
- **`llama-server` extensions**: named per-request LoRA, PII masking
  (`/v1/pii/mask`), `/v1/systemone`, and opt-in request priority
  (`--client-priority`) and slot pin/unpin/truncate (`--slot-control`). See
  [the server documentation](../../tools/server/README.md).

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

## Release CI bar

`.github/workflows/af-engn-cpu.yml` runs on pushes to `main`, on pull requests
and on manual dispatch. It runs `scripts/check-estate-free.sh`, builds for CPU,
runs the quantization tests with `ctest`, and runs `test-backend-ops`.

## Repository layout

- `./` — the fork itself, tracking `ggml-org/llama.cpp`.
- `scripts/quant-port/` — project tooling (format registry validator, Vulkan
  rebase conflict resolver, I2_S importer).

## Importing donor I2_S models

`scripts/quant-port/import_i2s.py` converts a GGUF that stores donor-only
`I2_S` tensors (wire id 36) into a GGUF this fork loads with supported tensor
types:

```bash
python3 scripts/quant-port/import_i2s.py INPUT.gguf OUTPUT.gguf [--outtype f32|f16|bf16] [--force]
```

Limits: the conversion is import-only (no runtime type, wire id, llama ftype
or kernel is added, and the C++ reader still rejects wire 36). Each I2_S
tensor needs a multiple of 128 elements and is decoded with its single
whole-tensor FP32 scale; the four 2-bit codes map to -d, 0, +d, +2d. A
non-finite scale is rejected, and the decoded values are checked for
finiteness in the chosen outtype (a value that would overflow to +-inf or NaN
there rejects the tensor). The 28 unknown trailer bytes are kept verbatim in
an `i2s_import.trailer.<tensor>` KV. Empty arrays, non-UTF-8 strings and KV
arrays nested deeper than 64 levels are rejected. Other tensors pass through
byte-exact only for mainline wire ids below 36; `general.file_type` is set
from `--outtype`. Tests: `python3 -m pytest scripts/quant-port/test_import_i2s.py`
(the reader test uses the binary in `LLAMA_GGUF`, else `build/bin/llama-gguf`,
and is skipped when absent).

## Upstream sync

At each upstream rebase the fork is layered as `upstream/master` → permanent
fork commits → temporary backport commits. Newer commits sit above the
backports until the next rebase. `BACKPORTS.md` tracks every backport and
documents the rebase procedure.

## Licence

Inherits llama.cpp's MIT licence. See `LICENSE` and `AUTHORS`.

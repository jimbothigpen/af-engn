# Changelog

This file records `af-engn` fork additions on top of upstream llama.cpp. It
does not invent upstream release versions or dates; it tracks what this fork
adds relative to the upstream `master` it is based on.

## af-engn fork additions

- **Custom GGUF weight quantization formats**: `IQ*_K`, `IQ*_KS`, `IQ4_KSS`, `IQ*_KT`,
  `IQ*_KL`, `IQ1_BN`/`IQ2_BN`, `Q6_0`, `PQ2_0`, `PTQ1_0`, `TQK6`, `TQK7`,
  `TQ2_T`, `TQP5`-`TQP7`, `NVFP4_KS`, `F8_E4M3_KS`, `F8_E4M3_B128`,
  `Q8_KV`, ported
  from `ik_llama.cpp` and related donor forks.
- **Backend parity** for those formats across CPU (scalar + SIMD), CUDA,
  HIP/ROCm and Vulkan (GLSL/SPIR-V), including `GET_ROWS`, `MUL_MAT` and
  `MUL_MAT_ID`.
- **GGUF wire-format support** in `gguf-py` so the formats serialize and
  round-trip through GGUF with their own wire ids; the C++ reader rejects
  wire ids it does not know, same as upstream.
- **Per-type test coverage**: per-type NMSE limits and target-type checks
  for af quant round trips, plus upstream `test-backend-ops`,
  `test-quantize-reload` and `test-validate-row-data`.
- **Mixed-precision allocation** (GSQ-RCO) in `llama-quantize`:
  `--rco-allocation`, `--rco-remap`, `--dump-allocation`.
- **`llama-server` extensions**: named per-request LoRA, PII masking,
  `/v1/systemone`, slot pin/unpin/truncate behind `--slot-control`, request
  priority behind `--client-priority`, server-generated completion ids, and a
  bound of +-100 on per-request LoRA scales.
- **Import-only I2_S converter** in `scripts/quant-port/import_i2s.py`:
  converts a GGUF that stores donor-only `I2_S` tensors (wire id 36) into a
  GGUF the fork loads with supported tensor types; import-only, no runtime
  wire id is added.
- **Release bar**: minimal CPU CI workflow (`.github/workflows/af-engn-cpu.yml`)
  building on CPU and running a focused CTest suite, plus this fork's
  public landing docs (`docs/af-engn/README.md`), `SECURITY.md` af-engn
  scope section, and `AGENTS.md`/`CLAUDE.md` agent guidance.

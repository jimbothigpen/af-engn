# Active Backports (`af-engn`)

Temporary upstream-PR backports are commits on `main`, apart from the permanent `af-engn` commits (`IQ*_K` / `IQ*_KT` / `IQ*_BN` / custom server features). At each rebase they are replayed above the permanent commits. They are prefixed with `backport(pr:<repo>#<num>): <summary>`.

## Upstream Sync Procedure

Follow this exact sequence whenever rebasing `main` onto a newer `upstream/master`:

1. Fetch upstream and tags:
   ```bash
   git fetch upstream --tags
   ```
2. Audit every row in the table below against `upstream/master` (via `gh pr view <num> --repo ggml-org/llama.cpp` and `git log upstream/master --grep="#<num>"`) to identify which upstream PRs have merged or been superseded.
3. Run an interactive rebase onto `upstream/master`:
   ```bash
   git rebase -i upstream/master
   ```
   - **Drop** every `backport(pr:...)` commit whose upstream PR has landed (never merge-conflict a stale backport against a newly merged upstream version).
   - **Drop** any local companion fix whose drop condition is satisfied (see table).
   - Replay only permanent `af-engn` commits and still-unmerged `backport(pr:...)` commits.
4. Prune dropped rows from this table, and check whether any remaining Unsloth backport needs a newer repin for the updated upstream base.
5. Verify read-only push protection remains intact on all donor remotes:
   ```bash
   git remote set-url --push upstream DISABLE
   git remote set-url --push unsloth DISABLE
   git remote set-url --push ik_llama DISABLE
   ```

## Active Backports Table

Base: `upstream/master` `94be107ac` (`b12920`).

| Local Commit | Source PR / SHA | Upstream Tracking PR (ggml-org) | Status / Drop Condition |
|---|---|---|---|
| `02ec70fd3` | `unslothai/llama.cpp#397` (`805b04c23`) | Unsloth-only (keep DSpark fuse weights F32 in `llama-quantize`) | OPEN on Unsloth; drop once `llama-quantize` preserves DSpark fuse weights F32 in `upstream/master` |
| `05c9839b0` | `unslothai/llama.cpp#396` (`d96a8345a`, `9b6b8a4a0`, `bff724794`, `77941e048`) | Unsloth-only (looped layers device placement + shared host weight views) | OPEN on Unsloth; drop when looped-layer weight placement lands in `upstream/master` |
| `e51ae2969` | `unslothai/llama.cpp#421` (`975c44a44`, `b336a7e65`) | Unsloth-only (one MoE cache entry per expert weight, MCT2) | OPEN on Unsloth; drop when looped-layer MoE cache sharing lands in `upstream/master` |
| `c54e018e4` | `unslothai/llama.cpp#328` (`02428e283`) | Unsloth-only (Vulkan `top_k` misaligned input scratch + prealloc sync) | OPEN on Unsloth; drop when Vulkan misaligned `top_k` fix lands in `upstream/master` |

## Upstream-Candidate Local Fixes

| Local Commit | Purpose | Drop Condition |
|---|---|---|
| `403c403e8` | `fix(vulkan): honor f32acc for O_TYPE in flash_attn shaders` — fixes FP16 accumulator overflow in `flash_attn_base.glsl` / `flash_attn_cm1.comp` / `flash_attn.comp` when `f32acc` is requested (required for `Q8_0` PII-Tracer parity on Vulkan) | Drop once `upstream/master` fixes `O_TYPE` under `f32acc` in `ggml-vulkan` flash attention shaders |

## Retired / Merged on Rebase (`b12635` -> `b12920`, `94be107ac`)

- `unslothai/llama.cpp#405` (`ggml-org/llama.cpp#32218`, merged) and `ggml-org/llama.cpp#32773` (superseded by upstream `common_speculative_impl_draft_dspark` with confidence-head `p_min`)
- `ggml-org/llama.cpp#32740` (merged), `ggml-org/llama.cpp#32898` (merged), `unslothai/llama.cpp#385` / `#386` / `#413` (superseded by upstream compact indexed-bias `FLASH_ATTN_EXT` across CPU/CUDA/Vulkan and upstream `inkling2.cpp`), plus local companion fixes `ef33165cb` and `7d5138f38`.

# Workflow push-trigger audit (task ef8c8b79)

Scan of `.github/workflows/*.yml|*.yaml` at base `c2843c61` found 6 workflows
whose `push` trigger has **no `branches:` filter**:

| File | Existing push filter |
|---|---|
| `copilot-setup-steps.yml` | `paths:` only |
| `gguf-publish.yml` | `tags: ['gguf-v*']` only |
| `pre-tokenizer-hashes.yml` | `paths:` only |
| `python-check-requirements.yml` | `paths:` only |
| `python-type-check.yml` | `paths:` only |
| `update-ops-docs.yml` | `paths:` only |

All other push triggers already carry a `branches:` filter (typically
`[master]`) and are left untouched.

Fix applied to the 6 files: `push` now runs on `branches: [main]` plus
`tags: ['v*']`, merging (not replacing) any existing `tags` / `paths` /
`paths-ignore` filters; `pull_request: {}` added where missing (existing
`paths` filters preserved); `workflow_dispatch: {}` added where missing;
existing `schedule` triggers untouched. No job steps or other files changed.

Note: `gguf-publish.yml` previously fired only on `gguf-v*` tags; the uniform
campaign shape makes it also run on main pushes, PRs, and `v*` tags. The
existing `gguf-v*` tag filter is preserved. PM may want a follow-up to gate
the publish job itself if that behavior is undesirable.

Verify: `python3 ci/check_workflow_triggers.py`
(red at base: 6 failures; green after fix) and
`python3 -c "import yaml,glob; [yaml.safe_load(open(f)) for f in glob.glob('.github/workflows/*')]"`.

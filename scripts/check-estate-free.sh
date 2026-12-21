#!/bin/sh
# CI guard for wiki Non-negotiable #1 (public-repo scrub rule).
# DO NOT flag: RFC1918 IPs, restate/createState/replaceState/PipelineState/"real estate" prose, generic "registry".

set -eu

# scan paths (relative to repo root); skip silently if absent
paths="scripts/quant-port tools/export-lora tools/server/tests/unit tools/server/fixtures server/tests/fixtures src/llama-adapter.cpp convert_lora_to_gguf.py ui"

# af-specific identifiers
patterns="myfacetwittertube.com|\bai00\b|\bai01\b|\bai02\b|/mnt/cephfs|/opt/af-engn|/srv/data/models|\baf-fntn\b|\baf-schd\b|\baf-gtwy\b|\baf-keys\b|\baf-core\b|\baf-staging\b"

status=0
for p in $paths; do
  [ -e "$p" ] || continue
  if grep -rInE "$patterns" "$p"; then
    status=1
  fi
done

if [ "$status" -eq 0 ]; then
  echo "estate-free: clean"
else
  exit 1
fi

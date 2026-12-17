#!/bin/sh
# CI guard for the public-repo scrub rule: adapter fixture/test paths must not
# carry estate identifiers. Patterns live in the gitignored .estate-patterns
# file (override with ESTATE_PATTERNS_FILE env) so this tracked file stays clean.

set -eu

paths="scripts/quant-port tools/export-lora tools/server/tests/unit tools/server/tests/fixtures src/llama-adapter.cpp convert_lora_to_gguf.py ui"
patfile="${ESTATE_PATTERNS_FILE:-.estate-patterns}"

if [ -n "${ESTATE_PATTERNS:-}" ]; then
    grep_patterns="$ESTATE_PATTERNS"
elif [ -s "$patfile" ]; then
    grep_patterns=$(cat "$patfile")
else
    echo "estate-free: no pattern source; guard inert"
    exit 0
fi

status=0
for p in $paths; do
    [ -e "$p" ] || continue
    if grep -rInE "$grep_patterns" "$p"; then
        status=1
    fi
done

if [ "$status" -eq 0 ]; then
    echo "estate-free: clean"
else
    exit 1
fi

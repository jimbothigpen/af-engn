#!/usr/bin/env python3
"""Hygiene check: every GitHub Actions push trigger must filter to a branch.

Scans .github/workflows/*.yml|*.yaml and fails when:
  - a workflow does not parse as valid YAML, or
  - a `push` trigger has no `branches` filter (bare `push:` or a push mapping
    without `branches:`), which lets the workflow run on pushes to arbitrary
    branches.

Run: python3 ci/check_workflow_triggers.py
"""
import glob
import os
import sys

import yaml


def trigger_block(doc):
    on = doc.get("on")
    if on is None:
        on = doc.get(True)  # YAML 1.1 parses bare `on` as boolean True
    return on if isinstance(on, dict) else None


def main():
    cwd = os.getcwd()
    files = sorted(
        glob.glob(os.path.join(cwd, ".github/workflows/*.yml"))
        + glob.glob(os.path.join(cwd, ".github/workflows/*.yaml"))
    )
    failures = []
    checked = 0
    for path in files:
        rel = os.path.relpath(path, cwd)
        try:
            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            failures.append(f"{rel}: invalid YAML: {exc}")
            continue
        if not isinstance(doc, dict):
            continue
        on = trigger_block(doc)
        if on is None or "push" not in on:
            continue
        checked += 1
        push = on["push"]
        if push is None:
            failures.append(f"{rel}: `push` trigger has no branches filter")
            continue
        if not isinstance(push, dict):
            failures.append(f"{rel}: `push` trigger must be a mapping, got {type(push).__name__}")
            continue
        if not push.get("branches"):
            failures.append(f"{rel}: `push` trigger has no branches filter")

    for line in failures:
        print(line)
    if failures:
        sys.exit(1)
    print(f"ok: {len(files)} workflow files scanned, {checked} push triggers all have branches filters")


if __name__ == "__main__":
    main()

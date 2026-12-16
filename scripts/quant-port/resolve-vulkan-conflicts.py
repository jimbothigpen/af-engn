#!/usr/bin/env python3
"""Resolve the recurring ggml-vulkan.cpp type-list conflicts introduced by the
af-engn rebase onto upstream/master.

Upstream restructured the Vulkan matmul code (mmp_type_a/mmp_type_b locals,
ggml_vk_mul_mat_vec_max_cols(ctx->device)); the af-engn commits only add
GGML_TYPE entries to two type lists.  Resolution = keep the upstream
structure and union the type lists from both sides.

Every GGML_TYPE_<NAME> token in either side is collected, so the resolver does
not depend on a hardcoded family of quantization types.

The file is written only after every conflict has been resolved in memory and
checked to mention every type that appears on either side of the conflict.
A malformed or unrecognized conflict exits non-zero and leaves the file
untouched.
"""

import re
import sys

TYPE = re.compile(r"GGML_TYPE_[A-Z0-9_]+")


def union_types(a, b):
    seen = []
    for t in TYPE.findall(a) + TYPE.findall(b):
        if t not in seen:
            seen.append(t)
    return seen


def build_body(head, theirs, types):
    # the type lists are identical sets; preserve the order of first appearance
    if "mmp_type_a = f16_type;" in head:
        # pipeline-map conflict: keep upstream structure, union the prec guard types
        return (
            "        mmp_type_a = f16_type;\n"
            "        mmp_map = ggml_vk_get_mul_mat_mat_pipeline_map(ctx, mmp_type_a, mmp_type_b,\n"
            "            (" + " || ".join("src0->type == " + t for t in types) + ") && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED ?\n"
            "                GGML_PREC_F32 : ggml_prec_get_acc(dst));\n"
        )
    if "dst->ne[1] > 1" in head:
        # mul_mat_vec routing conflict
        conds = []
        for t in types:
            conds.append("src0->type == " + t)
            conds.append("src1->type == " + t)
        return (
            "               !((" + " || ".join(conds) + ") && dst->ne[1] > 1)) {\n"
        )
    raise SystemExit("unrecognized conflict shape:\n" + head + "\n---\n" + theirs)


def resolve_in_memory(src, marker):
    """Return the resolved text, or raise SystemExit without touching the disk."""
    out = []
    required = []
    pos = 0
    count = 0
    while True:
        i = src.find("<<<<<<< HEAD", pos)
        if i < 0:
            out.append(src[pos:])
            break
        j = src.find("=======", i)
        k = src.find(marker, j) if j >= 0 else -1
        if j < 0 or k < 0:
            raise SystemExit("malformed conflict near offset %d (expected %r)" % (i, marker))
        end = src.index("\n", k) + 1
        head = src[i + len("<<<<<<< HEAD"):j]
        theirs = src[j + len("======="):k]
        out.append(src[pos:i])

        types = union_types(head, theirs)
        body = build_body(head, theirs, types)
        # re-scan the raw sides so the coverage check does not trust the union step
        required.extend(TYPE.findall(head) + TYPE.findall(theirs))

        out.append(body)
        pos = end
        count += 1

    data = "".join(out)
    # validate before writing: every type token present in either side of every
    # conflict must survive in the generated output
    missing = [t for t in required if t not in data]
    if missing:
        raise SystemExit("missing type(s) in resolved output: %s" % ", ".join(missing))
    return data, count


def resolve(path, marker):
    with open(path, encoding="utf-8") as stream:
        src = stream.read()
    data, count = resolve_in_memory(src, marker)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(data)
    print("resolved %d conflict(s) in %s" % (count, path))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <path> <conflict-marker>", file=sys.stderr)
        sys.exit(2)
    resolve(sys.argv[1], sys.argv[2])

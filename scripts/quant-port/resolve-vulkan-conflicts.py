#!/usr/bin/env python3
"""Resolve the recurring ggml-vulkan.cpp type-list conflicts introduced by the
af-engn rebase onto upstream/master.

Upstream restructured the Vulkan matmul code (mmp_type_a/mmp_type_b locals,
ggml_vk_mul_mat_vec_max_cols(ctx->device)); the af-engn commits only add
GGML_TYPE_IQ*_K entries to two type lists.  Resolution = keep the upstream
structure and union the type lists from both sides.
"""

import re
import sys

MARK_PREFIX = ">>>>>>>"
IQ = re.compile(r"GGML_TYPE_IQ[0-9]+_[A-Z]+")


def union_types(a, b):
    ta = IQ.findall(a)
    tb = IQ.findall(b)
    seen = []
    for t in ta + tb:
        if t not in seen:
            seen.append(t)
    return seen


def resolve(path, marker):
    with open(path, encoding="utf-8") as stream:
        src = stream.read()
    out = []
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

        th = union_types(head, theirs)
        tt = union_types(theirs, head)
        # the type lists are identical sets; preserve the order of first appearance
        types = th if th else tt

        # detect which shape the conflict is
        if "mmp_type_a = f16_type;" in head:
            # pipeline-map conflict: keep upstream structure, union the prec guard types
            body = (
                "        mmp_type_a = f16_type;\n"
                "        mmp_map = ggml_vk_get_mul_mat_mat_pipeline_map(ctx, mmp_type_a, mmp_type_b,\n"
                "            (" + " || ".join("src0->type == " + t for t in types) + ") && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED ?\n"
                "                GGML_PREC_F32 : ggml_prec_get_acc(dst));\n"
            )
        elif "dst->ne[1] > 1" in head:
            # mul_mat_vec routing conflict
            conds = []
            for t in types:
                conds.append("src0->type == " + t)
                conds.append("src1->type == " + t)
            body = (
                "               !((" + " || ".join(conds) + ") && dst->ne[1] > 1)) {\n"
            )
        else:
            raise SystemExit("unrecognized conflict shape:\n" + head + "\n---\n" + theirs)

        out.append(body)
        pos = end
        count += 1

    open(path, "w").write("".join(out))
    print("resolved %d conflict(s) in %s" % (count, path))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <path> <conflict-marker>", file=sys.stderr)
        sys.exit(2)
    resolve(sys.argv[1], sys.argv[2])

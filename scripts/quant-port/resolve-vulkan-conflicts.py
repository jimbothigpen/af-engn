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

MARK = ">>>>>>> f9012c9da"
IQ = re.compile(r"GGML_TYPE_IQ[0-9]+_[A-Z]+")


def union_types(a, b):
    ta = IQ.findall(a)
    tb = IQ.findall(b)
    seen = []
    for t in ta + tb:
        if t not in seen:
            seen.append(t)
    return seen


def resolve(path):
    src = open(path).read()
    out = []
    pos = 0
    count = 0
    while True:
        i = src.find("<<<<<<< HEAD", pos)
        if i < 0:
            out.append(src[pos:])
            break
        j = src.find("=======", i)
        k = src.find(MARK, j)
        if j < 0 or k < 0:
            raise SystemExit("malformed conflict near offset %d" % i)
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
    resolve(sys.argv[1])

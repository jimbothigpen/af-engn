"""Unit tests for scripts/quant-port/resolve-vulkan-conflicts.py.

The resolver is loaded from the hyphenated filename with importlib.  CLI tests
spawn a real subprocess on a tempfile; the missing-type coverage check is
exercised in-process by swapping out union_types, since a subprocess cannot
observe a patched module.  Standard library only; no pytest.
"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "resolve-vulkan-conflicts.py"
MARKER = ">>>>>>> upstream/master"


def load_module():
    spec = importlib.util.spec_from_file_location("resolve_vulkan_conflicts", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RES = load_module()

PIPELINE_HEAD = """    if (qx_needs_dequant) {
        // dequant src0 to f16
        mmp_type_a = f16_type;
        mmp_map = ggml_vk_get_mul_mat_mat_pipeline_map(ctx, mmp_type_a, mmp_type_b,
            (src0->type == GGML_TYPE_IQ4_K || src0->type == GGML_TYPE_IQ2_K || src0->type == GGML_TYPE_IQ3_K || src0->type == GGML_TYPE_IQ6_K) && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED ?
                GGML_PREC_F32 : ggml_prec_get_acc(dst));
    }
"""

PIPELINE_THEIRS = """    if (qx_needs_dequant) {
        // dequant src0 to f16
        mmp_type_a = f16_type;
        mmp_map = ggml_vk_get_mul_mat_mat_pipeline_map(ctx, mmp_type_a, mmp_type_b,
            (src0->type == GGML_TYPE_TQK6 || src0->type == GGML_TYPE_IQ4_K || src0->type == GGML_TYPE_IQ2_K) && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED ?
                GGML_PREC_F32 : ggml_prec_get_acc(dst));
    }
"""

ROUTING_HEAD = """    if (!((src0->type == GGML_TYPE_IQ4_K || src1->type == GGML_TYPE_IQ4_K || src0->type == GGML_TYPE_IQ2_K || src1->type == GGML_TYPE_IQ2_K) && dst->ne[1] > 1)) {
        return ggml_vk_mul_mat_vec_max_cols(ctx->device);
    }
"""

ROUTING_THEIRS = """    if (!((src0->type == GGML_TYPE_Q6_0 || src1->type == GGML_TYPE_Q6_0 || src0->type == GGML_TYPE_NVFP4_KS || src1->type == GGML_TYPE_NVFP4_KS || src0->type == GGML_TYPE_Q8_KV || src1->type == GGML_TYPE_Q8_KV) && dst->ne[1] > 1)) {
        return ggml_vk_mul_mat_vec(ctx->device);
    }
"""


def make_conflict(head, theirs, marker=MARKER):
    return (
        "prefix line before the hunk\n"
        "<<<<<<< HEAD\n"
        + head
        + "=======\n"
        + theirs
        + marker + "\n"
        "suffix line after the hunk\n"
    )


def run_cli(tmp, text):
    """Run the real CLI on a fresh tempfile; return (code, stderr, path, before)."""
    path = tmp / "ggml-vulkan.cpp"
    path.write_text(text, encoding="utf-8")
    before = path.read_bytes()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(path), MARKER],
        capture_output=True, text=True,
    )
    return proc.returncode, proc.stderr, path, before


def write_fixture(tmp, text):
    path = tmp / "ggml-vulkan.cpp"
    path.write_text(text, encoding="utf-8")
    return path


class PipelineMapConflictTest(unittest.TestCase):
    def test_in_memory_keeps_tqk6_and_every_type(self):
        data = RES.resolve_in_memory(make_conflict(PIPELINE_HEAD, PIPELINE_THEIRS), MARKER)[0]
        self.assertIn("GGML_TYPE_TQK6", data)
        for t in ("GGML_TYPE_IQ4_K", "GGML_TYPE_IQ2_K", "GGML_TYPE_IQ3_K", "GGML_TYPE_IQ6_K"):
            self.assertIn(t, data)
        self.assertIn("mmp_type_a = f16_type;", data)
        self.assertIn("ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED", data)
        self.assertIn("GGML_PREC_F32", data)
        self.assertNotIn(MARKER, data)
        self.assertNotIn("<<<<<<< HEAD", data)
        self.assertNotIn("=======", data)
        # union order: first appearance in head, then the new theirs-only type
        order = ["GGML_TYPE_IQ4_K", "GGML_TYPE_IQ2_K", "GGML_TYPE_IQ3_K", "GGML_TYPE_IQ6_K", "GGML_TYPE_TQK6"]
        idx = [data.index("src0->type == " + t) for t in order]
        self.assertEqual(idx, sorted(idx), idx)
        self.assertIn("prefix line before the hunk", data)
        self.assertIn("suffix line after the hunk", data)

    def test_cli_writes_keeping_tqk6(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            code, err, path, before = run_cli(tmp, make_conflict(PIPELINE_HEAD, PIPELINE_THEIRS))
            self.assertEqual(code, 0, err)
            out = path.read_text(encoding="utf-8")
            self.assertIn("GGML_TYPE_TQK6", out)
            self.assertNotEqual(before, path.read_bytes())
            self.assertIn("prefix line before the hunk", out)


class RoutingConflictTest(unittest.TestCase):
    def test_in_memory_keeps_non_iq_types_and_guard_shape(self):
        data = RES.resolve_in_memory(make_conflict(ROUTING_HEAD, ROUTING_THEIRS), MARKER)[0]
        for t in ("GGML_TYPE_IQ4_K", "GGML_TYPE_IQ2_K", "GGML_TYPE_Q6_0",
                  "GGML_TYPE_NVFP4_KS", "GGML_TYPE_Q8_KV"):
            self.assertIn("src0->type == " + t, data)
            self.assertIn("src1->type == " + t, data)
        self.assertIn("dst->ne[1] > 1", data)
        self.assertIn("!(", data)
        self.assertNotIn(MARKER, data)
        self.assertNotIn("<<<<<<< HEAD", data)
        self.assertNotIn("=======", data)

    def test_cli_routing_keeps_non_iq_types(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            code, err, path, before = run_cli(tmp, make_conflict(ROUTING_HEAD, ROUTING_THEIRS))
            self.assertEqual(code, 0, err)
            out = path.read_text(encoding="utf-8")
            for t in ("GGML_TYPE_IQ4_K", "GGML_TYPE_IQ2_K", "GGML_TYPE_Q6_0",
                      "GGML_TYPE_NVFP4_KS", "GGML_TYPE_Q8_KV"):
                self.assertIn("src0->type == " + t, out)
                self.assertIn("src1->type == " + t, out)
            self.assertIn("dst->ne[1] > 1", out)
            self.assertNotEqual(before, path.read_bytes())


class MissingTypeValidationTest(unittest.TestCase):
    def _run_with_broken_union(self, text, drop):
        # the real union never drops a token; patch the module so the coverage
        # check has a real gap to detect.  The resolver must refuse to write.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            path = write_fixture(tmp, text)
            before = path.read_bytes()
            original = RES.union_types

            def broken(a, b):
                seen = []
                for t in original(a, b):
                    if t != drop:
                        seen.append(t)
                return seen

            RES.union_types = broken
            try:
                code = err = None
                try:
                    RES.resolve(str(path), MARKER)
                    code = 0
                except SystemExit as exc:
                    code = exc.code if exc.code not in (None, 0) else 1
                    err = str(exc.code)
                self.assertNotEqual(code, 0)
                self.assertIn(drop, err)
                self.assertEqual(path.read_bytes(), before)
            finally:
                RES.union_types = original

    def test_missing_theirs_type_leaves_file_unchanged(self):
        self._run_with_broken_union(make_conflict(PIPELINE_HEAD, PIPELINE_THEIRS), "GGML_TYPE_TQK6")

    def test_missing_head_type_leaves_file_unchanged(self):
        self._run_with_broken_union(make_conflict(PIPELINE_HEAD, PIPELINE_THEIRS), "GGML_TYPE_IQ6_K")


class MalformedAndUnrecognizedTest(unittest.TestCase):
    def test_malformed_marker_leaves_file_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            text = ("prefix\n<<<<<<< HEAD\n" + PIPELINE_HEAD + "=======\n" + PIPELINE_THEIRS + "postfix\n")
            code, err, path, before = run_cli(tmp, text)
            self.assertNotEqual(code, 0)
            self.assertIn("malformed conflict", err)
            self.assertEqual(path.read_bytes(), before)

    def test_unrecognized_shape_leaves_file_unchanged(self):
        text = make_conflict("int unrelated_variable = 42;\n", "int other_variable = 1;\n")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            code, err, path, before = run_cli(tmp, text)
            self.assertNotEqual(code, 0)
            self.assertIn("unrecognized conflict shape", err)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
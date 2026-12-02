#!/usr/bin/env python3
"""Tests for llama-quantize --rco-allocation, --rco-remap, and --dump-allocation.

Creates a tiny valid synthetic llama-architecture BF16 GGUF in a temp dir (no downloads)
and verifies:
  1. Parsing comments (full-line & inline #), blank lines, CRLF, ':' and '=' separators,
     and rejecting invalid quant types / malformed lines with file:line errors.
  2. Rejecting --rco-remap without --rco-allocation.
  3. --rco-allocation + --rco-remap targeting af-engn custom types (IQ3_KS, IQ2_KT, IQ4_KSS, Q6_0)
     and unquantized storage types (BF16, F32, F16) on both 2D and 1D tensors, plus unmatched
     entry warning without crashing.
  4. --dump-allocation format & --dry-run round-trip parity.
  5. Real quantization output verification via gguf-py GGUFReader.
  6. Precedence: CLI --tensor-type > --rco-allocation > --output-tensor-type / --token-embedding-type / ftype.
  7. Zero regression when new flags are omitted.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR / "gguf-py"))

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402


def make_tiny_gguf(path: pathlib.Path) -> None:
    rng = np.random.default_rng(1234)
    w = GGUFWriter(path, "llama")
    w.add_name("tiny-rco-test")
    w.add_context_length(512)
    w.add_embedding_length(256)
    w.add_block_count(1)
    w.add_feed_forward_length(512)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(1)  # F16
    w.add_tokenizer_model("llama")
    w.add_token_list([f"t{i}" for i in range(64)])
    w.add_token_scores([0.0] * 64)
    w.add_token_types([1] * 64)

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        w.add_tensor(name, arr)

    def add_f16(name: str, shape: tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float16)
        w.add_tensor(name, arr)

    add_f16("token_embd.weight",       (64, 256))
    add_f16("output.weight",           (64, 256))
    add_f32("output_norm.weight",      (256,))
    add_f32("blk.0.attn_norm.weight",  (256,))
    add_f16("blk.0.attn_q.weight",     (256, 256))
    add_f16("blk.0.attn_k.weight",     (256, 256))
    add_f16("blk.0.attn_v.weight",     (256, 256))
    add_f16("blk.0.attn_output.weight",(256, 256))
    add_f32("blk.0.ffn_norm.weight",   (256,))
    add_f16("blk.0.ffn_gate.weight",   (512, 256))
    add_f16("blk.0.ffn_up.weight",     (512, 256))
    add_f16("blk.0.ffn_down.weight",   (256, 512))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_q(bin_path: pathlib.Path, args: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    bin_dir = str(bin_path.parent)
    env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    res = subprocess.run([str(bin_path), *args], capture_output=True, text=True, env=env)
    if expect_ok and res.returncode != 0:
        raise AssertionError(f"Expected exit 0, got {res.returncode}\ncmd: {args}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    if not expect_ok and res.returncode == 0:
        raise AssertionError(f"Expected non-zero exit, got 0\ncmd: {args}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    return res


def parse_dumped_alloc(path: pathlib.Path) -> tuple[list[str], dict[str, str]]:
    headers = []
    mapping = {}
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            headers.append(s)
            continue
        k, v = [p.strip() for p in s.split(":", 1)]
        mapping[k] = v
    return headers, mapping


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantize-bin", required=True, type=pathlib.Path)
    ap.add_argument("--extra-model", type=pathlib.Path, default=None, help="Optional real GGUF for dry-run smoke test")
    args = ap.parse_args()

    qbin: pathlib.Path = args.quantize_bin
    assert qbin.is_file(), f"missing binary: {qbin}"

    with tempfile.TemporaryDirectory(prefix="test-rco-alloc-") as td:
        tmp = pathlib.Path(td)
        tiny_in = tmp / "tiny-f16.gguf"
        make_tiny_gguf(tiny_in)

        # 1. Baseline default behavior (no new flags)
        base_out = tmp / "tiny-q4km.gguf"
        run_q(qbin, [str(tiny_in), str(base_out), "Q4_K_M"])
        base_reader = GGUFReader(str(base_out))
        assert len(base_reader.tensors) == 12

        # 2. Invalid quant type reports file:line
        bad_type = tmp / "bad_type.txt"
        bad_type.write_text("# header\n\nblk.0.attn_q.weight: Q4_K\nblk.0.attn_k.weight: NOT_A_QUANT\n")
        res = run_q(qbin, ["--dry-run", "--rco-allocation", str(bad_type), str(tiny_in), "Q4_K_M"], expect_ok=False)
        assert f"{bad_type}:4:" in res.stderr and "NOT_A_QUANT" in res.stderr, res.stderr

        # 3. Malformed line reports file:line
        bad_fmt = tmp / "bad_fmt.txt"
        bad_fmt.write_text("# comment\nblk.0.attn_q.weight Q4_K\n")
        res = run_q(qbin, ["--dry-run", "--rco-allocation", str(bad_fmt), str(tiny_in), "Q4_K_M"], expect_ok=False)
        assert f"{bad_fmt}:2:" in res.stderr, res.stderr

        # 4. --rco-remap without --rco-allocation fails cleanly
        res = run_q(qbin, ["--dry-run", "--rco-remap", "IQ3_S=IQ3_KS", str(tiny_in), "Q4_K_M"], expect_ok=False)
        assert "--rco-remap requires --rco-allocation" in res.stderr, res.stderr

        # 5. --rco-allocation (comments, CRLF, ':' and '=' separators, inline comments, unmatched entry)
        #    + --rco-remap targeting af-engn custom types (IQ3_KS, IQ2_KT, IQ4_KSS, Q6_0) + BF16/F32
        rco_file = tmp / "sample.rco-allocation.txt"
        rco_file.write_bytes((
            "# RCO per-tensor GGUF allocation\r\n"
            "# Target whole-file bpw: 3.50\r\n"
            "\r\n"
            "output.weight: Q6_K            # will remap to Q6_0\r\n"
            "output_norm.weight: F32\r\n"
            "token_embd.weight: bf16        # unquantized storage override\r\n"
            "blk.0.attn_norm.weight: F32\r\n"
            "blk.0.attn_q.weight: IQ4_XS    # will remap to IQ4_KSS\r\n"
            "blk.0.attn_k.weight=iq3_s      # '=' separator + lowercase -> remap to IQ3_KS\r\n"
            "blk.0.attn_v.weight: IQ2_S     # will remap to IQ2_KT\r\n"
            "blk.0.attn_output.weight: Q4_K\r\n"
            "blk.0.ffn_norm.weight: BF16    # float cast on 1D norm tensor\r\n"
            "blk.0.ffn_gate.weight: IQ3_S\r\n"
            "blk.0.ffn_up.weight: IQ4_XS\r\n"
            "blk.0.ffn_down.weight: IQ2_S\r\n"
            "blk.99.nonexistent.weight: Q4_K # unmatched -> warn, do not crash\r\n"
        ).encode("utf-8"))

        dump1 = tmp / "dump1.txt"
        res = run_q(qbin, [
            "--dry-run",
            "--rco-allocation", str(rco_file),
            "--rco-remap", "IQ3_S=IQ3_KS",
            "--rco-remap", "IQ2_S=IQ2_KT",
            "--rco-remap", "IQ4_XS=IQ4_KSS",
            "--rco-remap", "Q6_K=Q6_0",
            "--dump-allocation", str(dump1),
            str(tiny_in), "Q4_K_M",
        ])
        combined = res.stdout + res.stderr
        assert "13 entries" in combined and "7 remapped" in combined, combined
        assert "matched 12/13 entries" in combined, combined
        assert "blk.99.nonexistent.weight" in combined, combined

        headers1, map1 = parse_dumped_alloc(dump1)
        assert any("Whole-file bpw:" in h for h in headers1), headers1
        assert any("Histogram:" in h for h in headers1), headers1
        assert map1 == {
            "token_embd.weight":        "BF16",
            "output.weight":            "Q6_0",
            "output_norm.weight":       "F32",
            "blk.0.attn_norm.weight":   "F32",
            "blk.0.attn_q.weight":      "IQ4_KSS",
            "blk.0.attn_k.weight":      "IQ3_KS",
            "blk.0.attn_v.weight":      "IQ2_KT",
            "blk.0.attn_output.weight": "Q4_K",
            "blk.0.ffn_norm.weight":    "BF16",
            "blk.0.ffn_gate.weight":    "IQ3_KS",
            "blk.0.ffn_up.weight":      "IQ4_KSS",
            "blk.0.ffn_down.weight":    "IQ2_KT",
        }, map1

        # 6. Round-trip dumped allocation back into --rco-allocation --dry-run --dump-allocation
        dump2 = tmp / "dump2.txt"
        run_q(qbin, [
            "--dry-run",
            "--rco-allocation", str(dump1),
            "--dump-allocation", str(dump2),
            str(tiny_in), "Q4_K_M",
        ])
        _, map2 = parse_dumped_alloc(dump2)
        assert map2 == map1, f"round-trip mismatch:\n{map1}\nvs\n{map2}"

        # 7. Precedence: CLI --tensor-type > --rco-allocation > --output-tensor-type / --token-embedding-type / ftype
        dump_prec = tmp / "dump_prec.txt"
        run_q(qbin, [
            "--dry-run",
            "--output-tensor-type", "Q8_0",
            "--token-embedding-type", "Q4_0",
            "--tensor-type", "blk\\.0\\.attn_q\\.weight=Q8_0",
            "--rco-allocation", str(dump1),
            "--dump-allocation", str(dump_prec),
            str(tiny_in), "Q4_K_M",
        ])
        _, map_prec = parse_dumped_alloc(dump_prec)
        # CLI --tensor-type overrides RCO (IQ4_KSS -> Q8_0)
        assert map_prec["blk.0.attn_q.weight"] == "Q8_0", map_prec
        # RCO overrides --output-tensor-type (Q8_0) and --token-embedding-type (Q4_0)
        assert map_prec["output.weight"] == "Q6_0", map_prec
        assert map_prec["token_embd.weight"] == "BF16", map_prec

        # 8. Real quantization with --rco-allocation + --rco-remap verified via gguf-py GGUFReader
        #    (IQ2_KT requires imatrix on real quantize; remap IQ2_S -> IQ4_KS for no-imatrix real run)
        real_out = tmp / "tiny-rco-real.gguf"
        run_q(qbin, [
            "--rco-allocation", str(rco_file),
            "--rco-remap", "IQ3_S=IQ3_KS",
            "--rco-remap", "IQ2_S=IQ4_KS",
            "--rco-remap", "IQ4_XS=IQ4_KSS",
            "--rco-remap", "Q6_K=Q6_0",
            str(tiny_in), str(real_out), "Q4_K_M",
        ])
        r = GGUFReader(str(real_out))
        got = {t.name: t.tensor_type for t in r.tensors}
        assert got["output.weight"]            == GGMLQuantizationType.Q6_0
        assert got["token_embd.weight"]        == GGMLQuantizationType.BF16
        assert got["blk.0.attn_q.weight"]      == GGMLQuantizationType.IQ4_KSS
        assert got["blk.0.attn_k.weight"]      == GGMLQuantizationType.IQ3_KS
        assert got["blk.0.attn_v.weight"]      == GGMLQuantizationType.IQ4_KS
        assert got["blk.0.attn_output.weight"] == GGMLQuantizationType.Q4_K
        assert got["blk.0.ffn_norm.weight"]    == GGMLQuantizationType.BF16
        assert got["output_norm.weight"]       == GGMLQuantizationType.F32

        # 9. Optional real-model dry-run + dump + remap round-trip (zero disk bloat)
        if args.extra_model and args.extra_model.is_file():
            m_dump1 = tmp / "model_dump1.txt"
            m_dump2 = tmp / "model_dump2.txt"
            run_q(qbin, ["--dry-run", "--dump-allocation", str(m_dump1), str(args.extra_model), "Q4_K_M"])
            _, m_map1 = parse_dumped_alloc(m_dump1)
            assert len(m_map1) > 100
            run_q(qbin, [
                "--dry-run",
                "--rco-allocation", str(m_dump1),
                "--rco-remap", "Q4_K=IQ4_KSS",
                "--rco-remap", "Q6_K=Q6_0",
                "--dump-allocation", str(m_dump2),
                str(args.extra_model), "Q4_K_M",
            ])
            _, m_map2 = parse_dumped_alloc(m_dump2)
            assert set(m_map2.keys()) == set(m_map1.keys())
            assert "IQ4_KSS" in m_map2.values() and "Q6_0" in m_map2.values()
            print(f"Real-model dry-run smoke PASS: {args.extra_model.name} ({len(m_map2)} tensors remapped)")

    print("test_rco_allocation: ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

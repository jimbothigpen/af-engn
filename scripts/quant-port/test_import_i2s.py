"""Tests for the import-only I2_S converter (import_i2s.py).

Donor fixtures are built with the small hand-written GGUF writer below, which
is independent of the converter's own parser.  Scratch files are written to
pytest's tmp_path; no binary fixtures are committed.  The C++ reader test uses
the llama-gguf binary named by LLAMA_GGUF, or build/bin/llama-gguf, and is
skipped when neither is present.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType, LlamaFileType  # noqa: E402

IMPORTER = Path(__file__).resolve().parent / "import_i2s.py"

# GGUF value type ids (little-endian GGUF v2/v3)
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32, T_BOOL = 4, 5, 6, 7
T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 8, 9, 10, 11, 12

ARCH_KV = ("general.architecture", T_STRING, "llama")


# ---------------------------------------------------------------------------
# fixture helpers: independent GGUF writer
# ---------------------------------------------------------------------------

def _pad(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _pack_str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def _pack_scalar(t: int, v) -> bytes:
    if t == T_UINT8:
        return struct.pack("<B", v)
    if t == T_INT8:
        return struct.pack("<b", v)
    if t == T_UINT16:
        return struct.pack("<H", v)
    if t == T_INT16:
        return struct.pack("<h", v)
    if t == T_UINT32:
        return struct.pack("<I", v)
    if t == T_INT32:
        return struct.pack("<i", v)
    if t == T_FLOAT32:
        return struct.pack("<f", v)
    if t == T_BOOL:
        return b"\x01" if v else b"\x00"
    if t == T_STRING:
        return _pack_str(v)
    if t == T_UINT64:
        return struct.pack("<Q", v)
    if t == T_INT64:
        return struct.pack("<q", v)
    if t == T_FLOAT64:
        return struct.pack("<d", v)
    raise AssertionError(f"unsupported value type {t}")


def _pack_kv(kv) -> bytes:
    key, vtype, value = kv[0], kv[1], kv[2]
    sub = kv[3] if len(kv) > 3 else None
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == T_ARRAY:
        out += struct.pack("<I", sub) + struct.pack("<Q", len(value))
        for item in value:
            out += _pack_scalar(sub, item)
    else:
        out += _pack_scalar(vtype, value)
    return out


def build_gguf(path: Path, kvs: list[tuple], tensors: list[dict], *,
               magic: bytes = b"GGUF", version: int = 3, alignment: int = 32,
               n_tensors: int | None = None, n_kv: int | None = None) -> Path:
    """Write a little-endian GGUF file.

    Each tensor dict has keys name, ne (list), wire (int), data (bytes) and
    optionally an explicit data-section offset (default: sequential, padded).
    """
    buf = bytearray()
    buf += magic
    buf += struct.pack("<I", version)
    buf += struct.pack("<Q", len(tensors) if n_tensors is None else n_tensors)
    buf += struct.pack("<Q", len(kvs) if n_kv is None else n_kv)
    for kv in kvs:
        buf += _pack_kv(kv)
    offsets = []
    cursor = 0
    for t in tensors:
        off = t.get("offset", cursor)
        offsets.append(off)
        cursor = off + _pad(len(t["data"]), alignment)
    for t, off in zip(tensors, offsets):
        buf += _pack_str(t["name"])
        buf += struct.pack("<I", len(t["ne"]))
        for n in t["ne"]:
            buf += struct.pack("<Q", n)
        buf += struct.pack("<I", t["wire"])
        buf += struct.pack("<Q", off)
    buf += b"\x00" * (-len(buf) % alignment)
    data_start = len(buf)
    for t, off in zip(tensors, offsets):
        blob = t["data"]
        if not blob:
            continue
        end = data_start + off + len(blob)
        if end > len(buf):
            buf += b"\x00" * (end - len(buf))
        buf[data_start + off:end] = blob
    path.write_bytes(bytes(buf))
    return path


def nested_array_kv(key: str, depth: int, leaf: int = 42) -> bytes:
    """A KV whose value is a depth-level nested array ending in one int32."""
    def enc(d: int) -> bytes:
        if d == 1:
            return struct.pack("<I", T_INT32) + struct.pack("<Q", 1) + struct.pack("<i", leaf)
        return struct.pack("<I", T_ARRAY) + struct.pack("<Q", 1) + enc(d - 1)
    return _pack_str(key) + struct.pack("<I", T_ARRAY) + enc(depth)


# ---------------------------------------------------------------------------
# decoder oracle helpers (independent of the converter)
# ---------------------------------------------------------------------------

def prod(xs) -> int:
    w = 1
    for n in xs:
        w *= n
    return w


def packed_codes(w: int) -> bytearray:
    """Packed bytes whose code (b + g + j) % 4 covers all four codes in all
    four shift groups of every 128-value block."""
    x = bytearray(w // 4)
    for b in range(w // 128):
        for g in range(4):
            for j in range(32):
                x[b * 32 + j] |= ((b + g + j) % 4) << (6 - 2 * g)
    return x


def packed_codes_no3(w: int) -> bytearray:
    """Packed bytes using codes 0..2 only (no code 3)."""
    x = bytearray(w // 4)
    for b in range(w // 128):
        for g in range(4):
            for j in range(32):
                x[b * 32 + j] |= ((b + g + j) % 3) << (6 - 2 * g)
    return x


def expected_decode(x: bytes, w: int, d32: np.float32) -> np.ndarray:
    """Expected f32 decode from the contract formula, computed per element."""
    out = np.empty(w, dtype=np.float32)
    for v in range(w):
        b, r = divmod(v, 128)
        g, j = divmod(r, 32)
        code = (x[b * 32 + j] >> (6 - 2 * g)) & 3
        out[v] = d32 * np.float32(code - 1)
    return out


def bf16_ref(v: float) -> bytes:
    """Independent bfloat16 round-to-nearest-even via Python ints."""
    u = int.from_bytes(struct.pack("<f", v), "little")
    u2 = u + ((u >> 16) & 1) + 0x7FFF
    return struct.pack("<H", (u2 >> 16) & 0xFFFF)


def i2s_payload(ne: list[int], d_bytes: bytes, trailer28: bytes | None = None,
                codes: bool = True) -> bytes:
    w = prod(ne)
    x = packed_codes(w) if codes else bytearray(w // 4)
    tail = trailer28 if trailer28 is not None else bytes(28)
    return bytes(x) + d_bytes + tail


def run_import(donor: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(IMPORTER), str(donor), str(out), *extra],
        capture_output=True, text=True, env=env,
    )


def assert_one_line_error(r: subprocess.CompletedProcess) -> str:
    """Assert a rejection printed exactly one non-empty stderr line, no traceback."""
    assert r.returncode != 0
    err = r.stderr
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, f"expected one non-empty stderr line, got {lines!r}"
    assert "Traceback" not in err, err
    assert lines[0].startswith("import_i2s: error:"), lines[0]
    return lines[0]


def read_tensor(path: Path, name: str):
    reader = GGUFReader(str(path))
    for t in reader.tensors:
        if t.name == name:
            return reader, t
    raise AssertionError(f"tensor {name} not found in {path}")


def simple_donor(tmp: Path, ne: list[int], d_bytes: bytes, name: str = "i2", **kw) -> Path:
    payload = i2s_payload(ne, d_bytes, **kw)
    return build_gguf(tmp / "donor.gguf", [ARCH_KV],
                      [dict(name=name, ne=ne, wire=36, data=payload)])


# ---------------------------------------------------------------------------
# a. all four codes in all four shift groups, several geometries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ne", [(128,), (256,), (384,), (1024,), (128, 3)],
                         ids=["w128", "w256", "w384", "w1024", "ne128x3"])
def test_a_all_codes_all_shift_groups(tmp_path, ne):
    w = prod(ne)
    d32 = np.float32(0.25)
    x = packed_codes(w)
    donor = simple_donor(tmp_path, list(ne), struct.pack("<f", 0.25))
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    _, t = read_tensor(out, "i2")
    assert t.tensor_type == GGMLQuantizationType.F32
    assert list(t.shape) == list(ne)
    exp = expected_decode(bytes(x), w, d32)
    assert t.data.tobytes() == exp.tobytes()


# ---------------------------------------------------------------------------
# b. one scale for the whole multi-row tensor
# ---------------------------------------------------------------------------

def test_b_one_scale_for_whole_tensor(tmp_path):
    ne = [128, 3]
    w = prod(ne)
    x = packed_codes(w)
    # first four bytes of row 1: a per-row scale re-read would pick up 9.0 here
    x[32:36] = struct.pack("<f", 9.0)
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=ne, wire=36,
                             data=bytes(x) + struct.pack("<f", 0.5) + bytes(28))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    _, t = read_tensor(out, "i2")
    exp = expected_decode(bytes(x), w, np.float32(0.5))
    assert t.data.tobytes() == exp.tobytes()
    # the fixture discriminates: decoding row 1 with a scale re-read from its
    # own bytes gives different values than the whole-tensor scale
    row1 = expected_decode(bytes(x[32:64]), 128, np.float32(9.0))
    assert row1.tobytes() != exp[128:256].tobytes()


# ---------------------------------------------------------------------------
# c. scale classes; non-finite scales rejected
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d_bytes", [
    struct.pack("<f", 1.0),
    struct.pack("<f", -1.0),
    struct.pack("<f", 0.0),
    b"\x01\x00\x00\x00",
    struct.pack("<f", 1e30),
], ids=["plus1", "minus1", "zero", "denormal", "1e30"])
def test_c_finite_scales_decode_exactly(tmp_path, d_bytes):
    donor = simple_donor(tmp_path, [128], d_bytes)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    _, t = read_tensor(out, "i2")
    d32 = np.frombuffer(d_bytes, dtype="<f4")[0]
    exp = expected_decode(bytes(packed_codes(128)), 128, d32)
    assert t.data.tobytes() == exp.tobytes()


@pytest.mark.parametrize("d_bytes", [b"\x00\x00\x80\x7f", b"\x00\x00\xc0\x7f"],
                         ids=["inf", "nan"])
def test_c_nonfinite_scale_rejected(tmp_path, d_bytes):
    donor = simple_donor(tmp_path, [128], d_bytes)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "tensor 'i2'" in msg
    assert "not finite" in msg
    assert not out.exists()


# ---------------------------------------------------------------------------
# d. the 28 unknown trailer bytes are preserved byte-exact in a KV
# ---------------------------------------------------------------------------

def test_d_trailer_bytes_preserved_in_kv(tmp_path):
    pattern = bytes(((i * 7 + 13) % 255) + 1 for i in range(28))
    assert len(set(pattern)) == 28 and 0 not in pattern
    donor = simple_donor(tmp_path, [128], struct.pack("<f", 0.5), trailer28=pattern)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    reader = GGUFReader(str(out))
    field = reader.get_field("i2s_import.trailer.i2")
    assert field is not None
    assert field.types == [GGUFValueType.ARRAY, GGUFValueType.UINT8]
    vals = field.contents()
    assert len(vals) == 28
    assert bytes(int(v) for v in vals) == pattern


# ---------------------------------------------------------------------------
# e. rejections: non-zero exit, one-line message, no output file
# ---------------------------------------------------------------------------

REJECT_CASES = {
    "w100": "not a multiple of 128",
    "trunc_payload": "extends past end of file",
    "trunc_scale": "extends past end of file",
    "ne_overflow": "overflows 63 bits",
    "offset_eof": "extends past end of file",
    "offset_misaligned": "not a multiple of alignment",
    "wire37": "unsupported wire type 37",
    "wire1024": "unsupported wire type 1024",
    "bad_magic": "bad GGUF magic",
    "bad_version": "unsupported GGUF version 4",
}


def _reject_donor(tmp_path: Path, case: str) -> Path:
    full_i2s = i2s_payload([128], struct.pack("<f", 0.5))
    tensors = [dict(name="i2", ne=[128], wire=36, data=full_i2s)]
    kw: dict = {}
    if case == "w100":
        tensors = [dict(name="i2", ne=[100], wire=36, data=bytes(57))]
    elif case == "trunc_payload":
        tensors = [dict(name="i2", ne=[128], wire=36, data=bytes(20))]
    elif case == "trunc_scale":
        tensors = [dict(name="i2", ne=[128], wire=36,
                        data=bytes(32) + struct.pack("<f", 0.5))]
    elif case == "ne_overflow":
        tensors = [dict(name="i2", ne=[1 << 40, 1 << 40], wire=36, data=b"")]
    elif case == "offset_eof":
        tensors = [dict(name="i2", ne=[128], wire=36, data=b"", offset=4096)]
    elif case == "offset_misaligned":
        tensors = [dict(name="i2", ne=[128], wire=36, data=full_i2s, offset=16)]
    elif case == "wire37":
        tensors = [dict(name="i2", ne=[128], wire=37, data=bytes(64))]
    elif case == "wire1024":
        tensors = [dict(name="i2", ne=[128], wire=1024, data=bytes(64))]
    elif case == "bad_magic":
        kw["magic"] = b"XXUF"
    elif case == "bad_version":
        kw["version"] = 4
    else:
        raise AssertionError(case)
    return build_gguf(tmp_path / "donor.gguf", [ARCH_KV], tensors, **kw)


@pytest.mark.parametrize("case", list(REJECT_CASES))
def test_e_rejections(tmp_path, case):
    donor = _reject_donor(tmp_path, case)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert REJECT_CASES[case] in msg, msg
    if case not in ("bad_magic", "bad_version"):
        assert "tensor 'i2'" in msg, msg
    assert not out.exists(), f"case {case} left an output file"


# ---------------------------------------------------------------------------
# f. mixed file: byte-exact passthrough, KV preservation, file_type
# ---------------------------------------------------------------------------

def test_f_mixed_file_passthrough_and_kvs(tmp_path):
    data32 = struct.pack("<128f", *[i * 0.5 for i in range(128)])
    data16 = struct.pack("<96e", *[i / 8 for i in range(96)])
    i2_data = i2s_payload([128, 2], struct.pack("<f", 0.5))
    kvs = [
        ARCH_KV,
        ("general.name", T_STRING, "mixed-model"),
        ("general.file_type", T_INT32, 7),
        ("test.int", T_INT64, 1234567890123),
        ("test.float", T_FLOAT32, 3.140625),
        ("test.bool", T_BOOL, True),
        ("test.strings", T_ARRAY, ["alpha", "beta", "gamma"], T_STRING),
    ]
    tensors = [
        dict(name="dense.f32", ne=[64, 2], wire=0, data=data32),
        dict(name="dense.f16", ne=[32, 3], wire=1, data=data16),
        dict(name="i2", ne=[128, 2], wire=36, data=i2_data),
    ]
    donor = build_gguf(tmp_path / "donor.gguf", kvs, tensors)

    out = tmp_path / "out.gguf"
    r = run_import(donor, out, "--outtype", "f32")
    assert r.returncode == 0, r.stderr
    reader = GGUFReader(str(out))
    by_name = {t.name: t for t in reader.tensors}
    assert by_name["dense.f32"].tensor_type == GGMLQuantizationType.F32
    assert by_name["dense.f32"].data.tobytes() == data32
    assert by_name["dense.f16"].tensor_type == GGMLQuantizationType.F16
    assert by_name["dense.f16"].data.tobytes() == data16
    assert by_name["i2"].tensor_type == GGMLQuantizationType.F32
    assert reader.get_field("general.name").contents() == "mixed-model"
    assert reader.get_field("test.int").contents() == 1234567890123
    assert reader.get_field("test.float").contents() == 3.140625
    assert reader.get_field("test.bool").contents() is True
    assert reader.get_field("test.strings").contents() == ["alpha", "beta", "gamma"]
    assert reader.get_field("general.file_type").contents() == int(LlamaFileType.ALL_F32)
    assert reader.get_field("i2s_import.version").contents() == 1
    assert reader.get_field("i2s_import.outtype").contents() == "f32"

    out16 = tmp_path / "out16.gguf"
    r = run_import(donor, out16, "--outtype", "f16")
    assert r.returncode == 0, r.stderr
    reader16 = GGUFReader(str(out16))
    assert reader16.get_field("general.file_type").contents() == int(LlamaFileType.MOSTLY_F16)
    assert reader16.get_field("i2s_import.outtype").contents() == "f16"

    outb = tmp_path / "outbf16.gguf"
    r = run_import(donor, outb, "--outtype", "bf16")
    assert r.returncode == 0, r.stderr
    readerb = GGUFReader(str(outb))
    assert readerb.get_field("general.file_type").contents() == int(LlamaFileType.MOSTLY_BF16)
    assert readerb.get_field("i2s_import.outtype").contents() == "bf16"


def test_f2_quantized_passthrough_q80_q4k(tmp_path):
    q80_size = GGML_QUANT_SIZES[GGMLQuantizationType.Q8_0][1]
    ne8 = [64, 2]
    n8 = (ne8[0] // 32) * q80_size * ne8[1]
    data8 = bytes((i * 37 + 5) % 256 for i in range(n8))
    q4k_block, q4k_size = GGML_QUANT_SIZES[GGMLQuantizationType.Q4_K]
    ne4k = [256]
    n4k = (ne4k[0] // q4k_block) * q4k_size
    data4k = bytes((i * 11 + 7) % 256 for i in range(n4k))
    i2_data = i2s_payload([128], struct.pack("<f", 0.5))
    tensors = [
        dict(name="q8", ne=ne8, wire=8, data=data8),
        dict(name="q4k", ne=ne4k, wire=12, data=data4k),
        dict(name="i2", ne=[128], wire=36, data=i2_data),
    ]
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV], tensors)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    by_name = {t.name: t for t in GGUFReader(str(out)).tensors}
    assert by_name["q8"].tensor_type == GGMLQuantizationType.Q8_0
    assert by_name["q8"].data.tobytes() == data8
    assert by_name["q4k"].tensor_type == GGMLQuantizationType.Q4_K
    assert by_name["q4k"].data.tobytes() == data4k
    assert by_name["i2"].tensor_type == GGMLQuantizationType.F32


# ---------------------------------------------------------------------------
# g. --outtype f16 and bf16 produce the expected rounded values
# ---------------------------------------------------------------------------

def test_g_outtype_rounding(tmp_path):
    w = 128
    x = packed_codes(w)
    d_bytes = struct.pack("<f", 0.1)
    d32 = np.frombuffer(d_bytes, dtype="<f4")[0]
    exp32 = expected_decode(bytes(x), w, d32)
    donor = simple_donor(tmp_path, [128], d_bytes)

    out16 = tmp_path / "out16.gguf"
    r = run_import(donor, out16, "--outtype", "f16")
    assert r.returncode == 0, r.stderr
    _, t16 = read_tensor(out16, "i2")
    assert t16.tensor_type == GGMLQuantizationType.F16
    exp16 = b"".join(struct.pack("<e", float(v)) for v in exp32)
    assert t16.data.tobytes() == exp16
    assert exp16 != exp32.tobytes(), "f16 output must differ from f32 (rounding)"

    outb = tmp_path / "outbf16.gguf"
    r = run_import(donor, outb, "--outtype", "bf16")
    assert r.returncode == 0, r.stderr
    _, tb = read_tensor(outb, "i2")
    assert tb.tensor_type == GGMLQuantizationType.BF16
    expb = b"".join(bf16_ref(float(v)) for v in exp32)
    assert tb.data.tobytes() == expb
    assert expb != exp32.tobytes(), "bf16 output must differ from f32 (rounding)"


# ---------------------------------------------------------------------------
# h. the af-engn C++ GGUF reader accepts the output and rejects the donor
# ---------------------------------------------------------------------------

def _gguf_tool() -> Path:
    env = os.environ.get("LLAMA_GGUF")
    if env:
        path = Path(env)
        if path.exists():
            return path
        pytest.skip(f"LLAMA_GGUF is set but does not exist: {env}")
    fallback = REPO_ROOT / "build" / "bin" / "llama-gguf"
    if fallback.exists():
        return fallback
    pytest.skip("llama-gguf not found; set LLAMA_GGUF to its path or build it as build/bin/llama-gguf")


def test_h_cpp_reader_accepts_output_rejects_donor(tmp_path):
    tool = _gguf_tool()
    data32 = struct.pack("<128f", *[float(i) for i in range(128)])
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV], [
        dict(name="dense.f32", ne=[128], wire=0, data=data32),
        dict(name="i2", ne=[128], wire=36,
             data=i2s_payload([128], struct.pack("<f", 0.5))),
    ])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    ok = subprocess.run([str(tool), str(out), "r", "n"],
                        capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stderr
    assert "gguf_ex_read_0: n_tensors: 2" in ok.stdout

    bad = subprocess.run([str(tool), str(donor), "r", "n"],
                         capture_output=True, text=True, env=env)
    assert bad.returncode != 0, "C++ reader must still reject the donor"
    assert "unsupported wire type" in bad.stderr


# ---------------------------------------------------------------------------
# 1. finite scale, non-finite output in the chosen outtype
# ---------------------------------------------------------------------------

FLT_MAX_BYTES = struct.pack("<f", float(np.finfo(np.float32).max))


@pytest.mark.parametrize("outtype,needle", [
    ("f32", "not finite for outtype f32"),
    ("f16", "not finite for outtype f16"),
    ("bf16", "not finite for outtype bf16"),
], ids=["f32_overflow", "f16_overflow", "bf16_overflow"])
def test_nonfinite_output_rejected(tmp_path, outtype, needle):
    if outtype == "f32":
        d_bytes, use3 = struct.pack("<f", 3e38), True
    elif outtype == "f16":
        d_bytes, use3 = struct.pack("<f", 1e5), True
    else:
        d_bytes, use3 = FLT_MAX_BYTES, False
    w = 128
    x = packed_codes(w) if use3 else packed_codes_no3(w)
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=[128], wire=36,
                             data=bytes(x) + d_bytes + bytes(28))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out, "--outtype", outtype)
    msg = assert_one_line_error(r)
    assert needle in msg, msg
    assert "tensor 'i2'" in msg
    assert not out.exists()


def test_f32_large_scale_no_code3_accepted(tmp_path):
    d_bytes = struct.pack("<f", 3e38)
    x = packed_codes_no3(128)
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=[128], wire=36,
                             data=bytes(x) + d_bytes + bytes(28))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    _, t = read_tensor(out, "i2")
    d32 = np.frombuffer(d_bytes, dtype="<f4")[0]
    exp = expected_decode(bytes(x), 128, d32)
    assert t.data.tobytes() == exp.tobytes()


def test_f16_unit_scale_accepted(tmp_path):
    donor = simple_donor(tmp_path, [128], struct.pack("<f", 1.0))
    out = tmp_path / "out.gguf"
    r = run_import(donor, out, "--outtype", "f16")
    assert r.returncode == 0, r.stderr
    _, t = read_tensor(out, "i2")
    assert t.tensor_type == GGMLQuantizationType.F16
    exp32 = expected_decode(bytes(packed_codes(128)), 128, np.float32(1.0))
    exp16 = b"".join(struct.pack("<e", float(v)) for v in exp32)
    assert t.data.tobytes() == exp16


# ---------------------------------------------------------------------------
# 2. nesting deeper than 64 rejected; RecursionError/MemoryError caught
# ---------------------------------------------------------------------------

def test_deep_nested_array_rejected(tmp_path):
    key = "deep"
    kv_bytes = nested_array_kv(key, 65)
    # one KV with the deep array, no tensors
    donor = tmp_path / "donor.gguf"
    hdr = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
    donor.write_bytes(hdr + kv_bytes)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "nesting deeper than 64" in msg
    assert f"field '{key}'" in msg
    assert not out.exists()


# ---------------------------------------------------------------------------
# 4. non-UTF-8 string values and string array elements rejected
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kv", [
    ("bad.string", T_STRING, b"\xff\xfe"),
    ("bad.list", T_ARRAY, ["ok", b"\xff\xfe"], T_STRING),
], ids=["scalar", "array_element"])
def test_non_utf8_strings_rejected(tmp_path, kv):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV, kv],
                       [dict(name="i2", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert kv[0] in msg
    assert "not valid UTF-8" in msg
    assert not out.exists()


# ---------------------------------------------------------------------------
# 5. one test per structural validation rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_dims", [0, 5], ids=["ndims0", "ndims5"])
def test_n_dims_out_of_range_rejected(tmp_path, n_dims):
    ne = [] if n_dims == 0 else [1, 1, 1, 1, 1]
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=ne, wire=36, data=b"")])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert f"n_dims {n_dims} not in 1..4" in msg
    assert not out.exists()


def test_zero_dimension_rejected(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=[128, 0], wire=36, data=b"")])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "dimension 1 is 0" in msg
    assert not out.exists()


def test_overlapping_tensors_rejected(tmp_path):
    full_i2s = i2s_payload([128], struct.pack("<f", 0.5))
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV], [
        dict(name="i2a", ne=[128], wire=36, data=full_i2s),
        dict(name="i2b", ne=[128], wire=36, data=full_i2s, offset=32),
    ])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "overlaps" in msg
    assert not out.exists()


def test_duplicate_tensor_name_rejected(tmp_path):
    full_i2s = i2s_payload([128], struct.pack("<f", 0.5))
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV], [
        dict(name="i2", ne=[128], wire=36, data=full_i2s),
        dict(name="i2", ne=[128], wire=36, data=full_i2s),
    ])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "duplicate name" in msg
    assert not out.exists()


def test_duplicate_kv_key_rejected(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV, ARCH_KV],
                       [dict(name="i2", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "duplicate key" in msg
    assert not out.exists()


def test_empty_tensor_name_rejected(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "empty name" in msg
    assert not out.exists()


def test_empty_kv_key_rejected(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [("", T_STRING, "x")],
                       [dict(name="i2", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "empty key" in msg
    assert not out.exists()


@pytest.mark.parametrize("align_kv,needle", [
    (("general.alignment", T_INT32, 32), "must be UINT32"),
    (("general.alignment", T_UINT32, 33), "not a power of two"),
], ids=["wrong_type", "not_power_of_two"])
def test_bad_alignment_rejected(tmp_path, align_kv, needle):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV, align_kv],
                       [dict(name="i2", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))])
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert needle in msg
    assert not out.exists()


def test_header_counts_exceed_file_rejected(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV], [], n_tensors=10 ** 15)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "header counts exceed file size" in msg
    assert not out.exists()


def test_version2_accepted(tmp_path):
    donor = build_gguf(tmp_path / "donor.gguf", [ARCH_KV],
                       [dict(name="i2", ne=[128], wire=36,
                             data=i2s_payload([128], struct.pack("<f", 0.5)))],
                       version=2)
    out = tmp_path / "out.gguf"
    r = run_import(donor, out)
    assert r.returncode == 0, r.stderr
    assert read_tensor(out, "i2")[1].tensor_type == GGMLQuantizationType.F32


def test_output_exists_refused_without_force(tmp_path):
    donor = simple_donor(tmp_path, [128], struct.pack("<f", 0.5))
    out = tmp_path / "out.gguf"
    out.write_bytes(b"original sentinel content")
    r = run_import(donor, out)
    msg = assert_one_line_error(r)
    assert "exists" in msg
    assert out.read_bytes() == b"original sentinel content"


def test_output_exists_replaced_with_force(tmp_path):
    donor = simple_donor(tmp_path, [128], struct.pack("<f", 0.5))
    out = tmp_path / "out.gguf"
    out.write_bytes(b"original sentinel content")
    r = run_import(donor, out, "--force")
    assert r.returncode == 0, r.stderr
    assert out.read_bytes()[:4] == b"GGUF"


def test_empty_input_rejected(tmp_path):
    inp = tmp_path / "empty.gguf"
    inp.write_bytes(b"")
    out = tmp_path / "out.gguf"
    r = run_import(inp, out)
    msg = assert_one_line_error(r)
    assert "empty file" in msg
    assert not out.exists()
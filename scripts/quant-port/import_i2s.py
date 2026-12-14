#!/usr/bin/env python3
"""Import-only converter for donor GGUF files that contain I2_S tensors.

I2_S is a donor-only storage type (wire id 36): a packed 2-bit payload of W/4
bytes followed by a 32-byte trailer whose first 4 bytes hold one little-endian
FP32 scale for the whole tensor.  The remaining 28 trailer bytes are not
interpreted here; they are preserved verbatim in an output KV named
"i2s_import.trailer.<tensor name>".

This script reads the donor header, key-values and tensor infos itself (the
repo gguf-py has no wire id 36), decodes every I2_S tensor with its single
whole-tensor scale, and writes a GGUF that contains only mainline tensor
types.  Tensors of other mainline types are copied byte-exact.  No runtime
type, wire id or llama file type is added anywhere else.

Usage:
    import_i2s.py INPUT.gguf OUTPUT.gguf [--outtype f32|f16|bf16] [--force]
"""

from __future__ import annotations

import argparse
import mmap
import os
import struct
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import numpy as np  # noqa: E402

from gguf import GGUFWriter  # noqa: E402
from gguf.constants import (  # noqa: E402
    GGMLQuantizationType,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFValueType,
    LlamaFileType,
)
from gguf.quants import quant_row_size, quant_shape_to_byte_shape  # noqa: E402

I2S_WIRE = 36
I2S_BLOCK = 128
I2S_TRAILER = 32

# Mainline wire ids below 36 that both gguf-py and the af-engn reader accept
# with the same meaning: the ids present in gguf-py's GGMLQuantizationType.
PASSTHROUGH_WIRES = frozenset(t.value for t in GGMLQuantizationType if t.value < 36)

OUTTYPES = ("f32", "f16", "bf16")
FILE_TYPES = {
    "f32": LlamaFileType.ALL_F32,
    "f16": LlamaFileType.MOSTLY_F16,
    "bf16": LlamaFileType.MOSTLY_BF16,
}

# Container-internal keys: alignment is re-emitted by the writer, file_type is
# set from --outtype, split keys describe sharding of a file we do not shard,
# i2s_import.* keys belong to this converter and are recomputed.
SKIP_KEYS = ("general.alignment", "general.file_type")
SKIP_PREFIXES = ("general.split.", "i2s_import.")


class ImportFailure(Exception):
    """A rejected input or output condition; message is one line."""


def fail(msg: str) -> None:
    raise ImportFailure(msg)


class _Reader:
    """Bounds-checked little-endian reader over a memory-mapped file."""

    def __init__(self, data: mmap.mmap) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int, what: str) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            fail(f"truncated file while reading {what}")
        b = bytes(self.data[self.pos:self.pos + n])
        self.pos += n
        return b

    def u32(self, what: str) -> int:
        return struct.unpack("<I", self.take(4, what))[0]

    def u64(self, what: str) -> int:
        return struct.unpack("<Q", self.take(8, what))[0]

    def string(self, what: str) -> str:
        raw = self.take(self.u64(f"length of {what}"), what)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            fail(f"{what} is not valid UTF-8")


class _Tensor:
    def __init__(self, name: str, ne: list[int], wire: int, offset: int, size: int) -> None:
        self.name = name
        self.ne = ne
        self.wire = wire
        self.offset = offset
        self.size = size
        self.abs_off = -1  # filled once the data section start is known


class _Donor:
    def __init__(self) -> None:
        self.kvs: dict[str, tuple[int, int | None, object]] = {}
        self.tensors: list[_Tensor] = []
        self.alignment = GGUF_DEFAULT_ALIGNMENT


def _check_vtype(vt_raw: int, ctx: str) -> GGUFValueType:
    try:
        return GGUFValueType(vt_raw)
    except ValueError:
        fail(f"{ctx}: invalid GGUF value type {vt_raw}")


def _read_value(r: _Reader, vtype: GGUFValueType, ctx: str):
    if vtype in (GGUFValueType.UINT8, GGUFValueType.INT8):
        return struct.unpack("<b" if vtype == GGUFValueType.INT8 else "<B", r.take(1, ctx))[0]
    if vtype in (GGUFValueType.UINT16, GGUFValueType.INT16):
        return struct.unpack("<h" if vtype == GGUFValueType.INT16 else "<H", r.take(2, ctx))[0]
    if vtype in (GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.FLOAT32):
        fmt = {GGUFValueType.UINT32: "<I", GGUFValueType.INT32: "<i", GGUFValueType.FLOAT32: "<f"}[vtype]
        return struct.unpack(fmt, r.take(4, ctx))[0]
    if vtype == GGUFValueType.BOOL:
        return r.take(1, ctx)[0] != 0
    if vtype == GGUFValueType.STRING:
        raw = r.take(r.u64(f"length of {ctx}"), ctx)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            fail(f"{ctx}: string value is not valid UTF-8")
    if vtype in (GGUFValueType.UINT64, GGUFValueType.INT64, GGUFValueType.FLOAT64):
        fmt = {GGUFValueType.UINT64: "<Q", GGUFValueType.INT64: "<q", GGUFValueType.FLOAT64: "<d"}[vtype]
        return struct.unpack(fmt, r.take(8, ctx))[0]
    fail(f"{ctx}: invalid GGUF value type {int(vtype)}")


def _read_array_values(r: _Reader, sub: int, count: int, ctx: str, depth: int) -> list:
    if depth > 64:
        fail(f"{ctx}: KV array nesting deeper than 64")
    if sub == GGUFValueType.ARRAY:
        out = []
        for i in range(count):
            elem_ctx = f"{ctx}[{i}]"
            sub2 = _check_vtype(r.u32(f"element type of {elem_ctx}"), elem_ctx)
            count2 = r.u64(f"length of {elem_ctx}")
            if count2 == 0:
                fail(f"{ctx}: empty arrays are not supported")
            out.append(_read_array_values(r, sub2, count2, elem_ctx, depth + 1))
        return out
    return [_read_value(r, sub, f"{ctx}[{i}]") for i in range(count)]


def _read_field(r: _Reader, ctx: str) -> tuple[int, int | None, object]:
    vtype = _check_vtype(r.u32(f"type of {ctx}"), ctx)
    if vtype == GGUFValueType.ARRAY:
        sub = _check_vtype(r.u32(f"element type of {ctx}"), ctx)
        count = r.u64(f"length of {ctx}")
        if count == 0:
            fail(f"{ctx}: empty arrays are not supported")
        return int(vtype), int(sub), _read_array_values(r, sub, count, ctx, 1)
    return int(vtype), None, _read_value(r, vtype, ctx)


def parse(data: mmap.mmap) -> _Donor:
    r = _Reader(data)
    if r.take(4, "GGUF magic") != b"GGUF":
        fail("bad GGUF magic (expected little-endian GGUF file)")
    version = r.u32("GGUF version")
    if version not in (2, 3):
        fail(f"unsupported GGUF version {version} (supported: 2, 3)")
    n_tensors = r.u64("tensor count")
    n_kv = r.u64("KV count")
    if n_tensors > len(data) or n_kv > len(data):
        fail("header counts exceed file size")

    doc = _Donor()
    for i in range(n_kv):
        key = r.string(f"KV #{i} key")
        if not key:
            fail(f"KV #{i}: empty key")
        if key in doc.kvs:
            fail(f"field '{key}': duplicate key")
        ctx = f"field '{key}'"
        vtype, sub, val = _read_field(r, ctx)
        doc.kvs[key] = (vtype, sub, val)

    align_field = doc.kvs.get("general.alignment")
    if align_field is not None:
        vtype, _, val = align_field
        if vtype != GGUFValueType.UINT32:
            fail("field 'general.alignment': must be UINT32")
        if val == 0 or (val & (val - 1)) != 0:
            fail(f"field 'general.alignment': {val} is not a power of two")
        doc.alignment = int(val)

    seen: set[str] = set()
    for i in range(n_tensors):
        name = r.string(f"tensor #{i} name")
        if not name:
            fail(f"tensor #{i}: empty name")
        if name in seen:
            fail(f"tensor '{name}': duplicate name")
        seen.add(name)
        ctx = f"tensor '{name}'"
        n_dims = r.u32(f"{ctx} n_dims")
        if not 1 <= n_dims <= 4:
            fail(f"{ctx}: n_dims {n_dims} not in 1..4")
        ne = [r.u64(f"{ctx} dimension {j}") for j in range(n_dims)]
        w = 1
        for j, n in enumerate(ne):
            if n == 0:
                fail(f"{ctx}: dimension {j} is 0")
            if n > ((1 << 63) - 1) // w:
                fail(f"{ctx}: element count overflows 63 bits")
            w *= n
        wire = r.u32(f"{ctx} type")
        offset = r.u64(f"{ctx} offset")

        if wire == I2S_WIRE:
            if w % I2S_BLOCK != 0:
                fail(f"{ctx}: element count {w} is not a multiple of 128")
            size = w // 4 + I2S_TRAILER
        elif wire in PASSTHROUGH_WIRES:
            qtype = GGMLQuantizationType(wire)
            try:
                row = quant_row_size(ne[0], qtype)
            except ValueError as e:
                fail(f"{ctx}: {e}")
            size = row * (w // ne[0])
        else:
            fail(f"{ctx}: unsupported wire type {wire}")

        doc.tensors.append(_Tensor(name, ne, wire, offset, size))

    data_start = (r.pos + doc.alignment - 1) // doc.alignment * doc.alignment
    placed: list[tuple[int, int, str]] = []
    for t in doc.tensors:
        if t.offset % doc.alignment != 0:
            fail(f"tensor '{t.name}': offset {t.offset} is not a multiple of alignment {doc.alignment}")
        t.abs_off = data_start + t.offset
        if t.abs_off + t.size > len(data):
            fail(f"tensor '{t.name}': data at offset {t.offset} of size {t.size} extends past end of file")
        placed.append((t.offset, t.size, t.name))
    placed.sort()
    for (off0, size0, name0), (off1, _, name1) in zip(placed, placed[1:]):
        if off0 + size0 > off1:
            fail(f"tensor '{name0}' overlaps tensor '{name1}'")
    return doc


def decode_i2_s(payload: bytes, d: np.float32, ne: list[int]) -> np.ndarray:
    """Decode a whole I2_S tensor; one scale for the entire tensor.

    For each 128-value block, 32 packed bytes x[0..31] produce the outputs
    b*128 + g*32 + j as d * (((x[j] >> shift_g) & 3) - 1) with shifts
    6, 4, 2, 0, so codes 0..3 map to -d, 0, +d, +2d.  Code 3 is legal.
    """
    w = 1
    for n in ne:
        w *= n
    x = np.frombuffer(payload, dtype=np.uint8, count=w // 4)
    blocks = x.reshape(w // I2S_BLOCK, 32)
    out = np.empty(w, dtype=np.float32).reshape(w // I2S_BLOCK, I2S_BLOCK)
    with np.errstate(over="ignore"):
        for g, shift in enumerate((6, 4, 2, 0)):
            codes = ((blocks >> np.uint8(shift)) & np.uint8(3)).astype(np.int16)
            out[:, g * 32:(g + 1) * 32] = (codes - 1).astype(np.float32) * d
    return out.reshape(tuple(reversed(ne)))


def f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 bytes (round-to-nearest-even)."""
    flat = arr.reshape(-1)
    u = flat.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    bf = ((u + lsb + np.uint32(0x7FFF)) >> np.uint32(16)).astype(np.uint16)
    nan_mask = np.isnan(flat)
    if nan_mask.any():
        bf[nan_mask] = ((u[nan_mask] >> np.uint32(16)).astype(np.uint16) | np.uint16(0x40))
    return bf.view(np.uint8).reshape((*arr.shape[:-1], arr.shape[-1] * 2))


def _outtype_finite(arr: np.ndarray, outtype: str) -> bool:
    if outtype == "bf16":
        u = arr.view(np.uint16)
        return bool(((u & np.uint16(0x7F80)) != np.uint16(0x7F80)).all())
    return bool(np.isfinite(arr).all())


def convert(input_path: Path, output_path: Path, outtype: str, force: bool) -> None:
    if output_path.exists() and not force:
        fail(f"output file '{output_path}' exists (use --force to overwrite)")

    with open(input_path, "rb") as f:
        if input_path.stat().st_size == 0:
            fail("empty file")
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            doc = parse(data)

            # Decode or copy every tensor before touching the output path.
            out_tensors: list[tuple[str, np.ndarray, tuple[int, ...] | None, GGMLQuantizationType | None]] = []
            trailer_kvs: list[tuple[str, list[int]]] = []
            for t in doc.tensors:
                raw = bytes(data[t.abs_off:t.abs_off + t.size])
                if t.wire == I2S_WIRE:
                    scale_off = t.size - I2S_TRAILER
                    d = np.frombuffer(raw, dtype=np.dtype("<f4"), count=1, offset=scale_off)[0]
                    if not np.isfinite(d):
                        fail(f"tensor '{t.name}': I2_S scale {float(d)!r} is not finite")
                    decoded = decode_i2_s(raw[:scale_off], d, t.ne)
                    if outtype == "f32":
                        final, raw_shape, raw_dtype = decoded, None, None
                    elif outtype == "f16":
                        with np.errstate(over="ignore"):
                            final = decoded.astype(np.float16)
                        raw_shape, raw_dtype = None, None
                    else:
                        final = f32_to_bf16(decoded)
                        raw_shape, raw_dtype = final.shape, GGMLQuantizationType.BF16
                    if not _outtype_finite(final, outtype):
                        fail(f"tensor '{t.name}': decoded values are not finite for outtype {outtype}")
                    out_tensors.append((t.name, final, raw_shape, raw_dtype))
                    trailer_kvs.append((f"i2s_import.trailer.{t.name}", list(raw[-(I2S_TRAILER - 4):])))
                else:
                    qtype = GGMLQuantizationType(t.wire)
                    byte_shape = quant_shape_to_byte_shape(tuple(reversed(t.ne)), qtype)
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(byte_shape)
                    out_tensors.append((t.name, arr, byte_shape, qtype))

            _write_output(doc, out_tensors, trailer_kvs, output_path, outtype)
        finally:
            data.close()


def _write_output(
    doc: _Donor,
    out_tensors: list[tuple[str, np.ndarray, tuple[int, ...] | None, GGMLQuantizationType | None]],
    trailer_kvs: list[tuple[str, list[int]]],
    output_path: Path,
    outtype: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, prefix=output_path.name + ".", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        w = GGUFWriter(str(tmp_path), arch="")
        if doc.alignment != GGUF_DEFAULT_ALIGNMENT:
            w.add_custom_alignment(doc.alignment)
        for name, arr, raw_shape, raw_dtype in out_tensors:
            if raw_dtype is None:
                w.add_tensor(name, arr)
            else:
                w.add_tensor(name, arr, raw_shape=raw_shape, raw_dtype=raw_dtype)
        for key, (vtype, sub, val) in doc.kvs.items():
            if key in SKIP_KEYS or key.startswith(SKIP_PREFIXES):
                continue
            w.add_key_value(key, val, GGUFValueType(vtype),
                            GGUFValueType(sub) if sub is not None else None)
        w.add_file_type(int(FILE_TYPES[outtype]))
        w.add_uint32("i2s_import.version", 1)
        w.add_string("i2s_import.outtype", outtype)
        for key, val in trailer_kvs:
            w.add_key_value(key, val, GGUFValueType.ARRAY, GGUFValueType.UINT8)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="import_i2s",
        description="Import a donor GGUF with I2_S (wire 36) tensors into a GGUF of supported tensor types.",
    )
    p.add_argument("input", type=Path, help="donor GGUF file")
    p.add_argument("output", type=Path, help="output GGUF file")
    p.add_argument("--outtype", choices=OUTTYPES, default="f32", help="storage type for imported I2_S tensors")
    p.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    args = p.parse_args(argv)
    try:
        convert(args.input, args.output, args.outtype, args.force)
    except (ImportFailure, OSError, RecursionError, MemoryError) as e:
        print(f"import_i2s: error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

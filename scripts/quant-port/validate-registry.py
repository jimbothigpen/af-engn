import argparse
import json
import sys
from pathlib import Path

PIN = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"
NAMES = "F32 F16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 F64 IQ1_M BF16 TQ1_0 TQ2_0 MXFP4 NVFP4 Q1_0 Q2_0 F8_E4M3".split()
IDS = [0, 1, 2, 3, *range(6, 31), 34, 35, *range(39, 44)]
ACTIVE = [{"id": i, "name": "GGML_TYPE_" + name} for i, name in zip(IDS, NAMES)]
HOLES = [4, 5, 31, 32, 33, 36, 37, 38]
ROOT_KEYS = {"schema_version", "status", "sources", "upstream", "allocation", "formats", "dialects", "runtime_layouts", "recipes", "fixtures", "evidence", "blockers", "extensions"}
EXTENSION_KEYS = {"id", "wire_id", "name", "type_name", "status", "donor_source", "donor_id"}
EXTENSION_STATUSES = {"PILOT_VERIFIED", "IMPLEMENTING", "VERIFIED"}
FORMAT_KEYS = {"key", "name", "state", "origin", "serialized_id", "classification", "layout", "numerical_contract", "encoder", "import_contract", "fixture_ids", "evidence_ids", "acceptance"}
DIALECT_KEYS = {"key", "source_key", "source_name", "disk_id", "discriminator", "target_format_key", "equivalence", "evidence_ids", "fixture_ids"}
UINT32 = 2**32 - 1


class Invalid(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def keys(value, expected, where):
    require(isinstance(value, dict) and set(value) == expected, f"{where}: expected exact keys {sorted(expected)}")


def uint(value):
    return type(value) is int and 0 <= value <= UINT32


def text(value):
    return isinstance(value, str) and bool(value.strip())


def unknown(value):
    return isinstance(value, dict) and set(value) == {"unknown", "blocker_ids"} and text(value["unknown"]) and isinstance(value["blocker_ids"], list) and bool(value["blocker_ids"]) and all(text(x) for x in value["blocker_ids"])


def validate(data):
    keys(data, ROOT_KEYS, "root")
    require(type(data["schema_version"]) is int and data["schema_version"] == 1, "unsupported schema version")
    require(data["status"] == "DRAFT", "unsupported: frozen registry validation is not implemented")
    for field in ("sources", "formats", "dialects", "runtime_layouts", "recipes", "fixtures", "evidence", "blockers", "extensions"):
        require(isinstance(data[field], list), f"{field}: expected array")
    require(len(data["sources"]) == 1, "unsupported: only pinned mainline source is currently supported")
    source = data["sources"][0]
    keys(source, {"key", "repository_url", "commit", "local_path"}, "source")
    require(source == {"key": "mainline", "repository_url": "https://github.com/ggml-org/llama.cpp", "commit": PIN, "local_path": "sources/llama.cpp"}, "pinned mainline source mismatch")
    upstream = data["upstream"]
    keys(upstream, {"source_key", "enum_path", "enum_symbol", "count_sentinel", "active", "historical_holes", "reserved_below_extension_start"}, "upstream")
    require(upstream == {"source_key": "mainline", "enum_path": "ggml/include/ggml.h", "enum_symbol": "ggml_type", "count_sentinel": {"name": "GGML_TYPE_COUNT", "value": 44}, "active": ACTIVE, "historical_holes": HOLES, "reserved_below_extension_start": 1024}, "upstream reservations or historical holes mismatch")
    allocation = data["allocation"]
    keys(allocation, {"extension_start", "next_extension_id", "tombstones"}, "allocation")
    require(type(allocation["extension_start"]) is int and allocation["extension_start"] == 1024, "extension_start must be 1024")
    high = allocation["next_extension_id"]
    require(uint(high) and high >= 1024, "invalid allocation high-water mark")
    require(isinstance(allocation["tombstones"], list), "tombstones: expected array")
    occupied, retired_keys, format_keys, format_names = set(), set(), set(), set()
    for tomb in allocation["tombstones"]:
        keys(tomb, {"id", "former_key", "reason", "evidence_ids"}, "tombstone")
        ident = tomb["id"]
        require(uint(ident) and 1024 <= ident < high, "tombstone ID outside allocated range")
        require(ident not in occupied, "duplicate ID")
        require(text(tomb["former_key"]) and tomb["former_key"] not in retired_keys and text(tomb["reason"]), "duplicate or invalid retired key/reason")
        require(isinstance(tomb["evidence_ids"], list) and all(text(x) for x in tomb["evidence_ids"]), "invalid tombstone evidence IDs")
        occupied.add(ident)
        retired_keys.add(tomb["former_key"])
    extensions = data["extensions"]
    extension_ids, wire_ids, extension_names, type_names = set(), set(), set(), set()
    for offset, entry in enumerate(extensions):
        keys(entry, EXTENSION_KEYS, "extension")
        runtime_id, wire_id = entry["id"], entry["wire_id"]
        require(type(runtime_id) is int and runtime_id == 44 + offset and runtime_id not in extension_ids, "extension runtime ID must be unique and sequential starting at 44")
        require(uint(wire_id) and wire_id == allocation["extension_start"] + offset and wire_id not in wire_ids, "extension wire ID must be unique and sequential from extension_start")
        require(text(entry["name"]) and entry["name"] not in extension_names, "duplicate or invalid extension name")
        require(text(entry["type_name"]) and entry["type_name"] not in type_names, "duplicate or invalid extension type_name")
        require(entry["status"] in EXTENSION_STATUSES, "invalid extension status")
        require(text(entry["donor_source"]), "invalid extension donor_source")
        require(uint(entry["donor_id"]), "invalid extension donor_id")
        extension_ids.add(runtime_id)
        wire_ids.add(wire_id)
        extension_names.add(entry["name"])
        type_names.add(entry["type_name"])
    if extensions:
        require(high == allocation["extension_start"] + len(extensions), "extension next_extension_id must follow sequential wire allocation")
    for entry in data["formats"]:
        keys(entry, FORMAT_KEYS, "format")
        key, name, ident = entry["key"], entry["name"], entry["serialized_id"]
        require(text(key) and key not in format_keys and key not in retired_keys, "duplicate or invalid format key")
        require(text(name) and name not in format_names, "duplicate or invalid format name")
        format_keys.add(key)
        format_names.add(name)
        require(entry["state"] == "DRAFT", "unsupported: FROZEN and RETIRED format validation is not implemented")
        require(entry["origin"] in ("UPSTREAM", "EXTENSION"), "invalid format origin")
        require(entry["classification"] in ("UPSTREAM_EQUIV", "DISTINCT_STORED", "CHANGED_ENCODING", "IMPORT_ONLY", "LOSSLESS_REPACK") or unknown(entry["classification"]), "invalid format classification")
        if ident is not None:
            require(uint(ident), "invalid serialized ID")
            if entry["origin"] == "UPSTREAM":
                require(any(x["id"] == ident and x["name"] == name for x in ACTIVE), "upstream ID/name mismatch")
            else:
                require(1024 <= ident < high, "extension ID reserved or not below high-water mark")
            require(ident not in occupied, "duplicate ID")
            occupied.add(ident)
        for field in ("fixture_ids", "evidence_ids", "acceptance"):
            require(isinstance(entry[field], list), f"{field}: expected array")
        for field in ("layout", "numerical_contract", "encoder", "import_contract"):
            require(unknown(entry[field]), f"unsupported: {field} must remain explicitly UNKNOWN in this validator")
    dialect_keys = set()
    for mapping in data["dialects"]:
        keys(mapping, DIALECT_KEYS, "dialect")
        require(text(mapping["key"]) and mapping["key"] not in dialect_keys, "duplicate or invalid dialect key")
        dialect_keys.add(mapping["key"])
        require(mapping["target_format_key"] in format_keys, "dangling dialect target")
        require(mapping["equivalence"] == "UNKNOWN", "unsupported: alias equivalence proof and ambiguity validation")
        require(unknown(mapping["discriminator"]), "unsupported: dialect discriminator validation")
        require(mapping["source_key"] == "mainline" and text(mapping["source_name"]), "invalid dialect source")
        require(mapping["disk_id"] is None or uint(mapping["disk_id"]), "invalid dialect disk ID")
        require(isinstance(mapping["evidence_ids"], list) and isinstance(mapping["fixture_ids"], list), "invalid dialect references")
    for field in ("runtime_layouts", "recipes", "fixtures", "evidence", "blockers"):
        require(not data[field], f"unsupported: nonempty {field} validation not implemented")
    require(not any(t["evidence_ids"] for t in allocation["tombstones"]), "unsupported: tombstone evidence references")
    require(not any(x["fixture_ids"] or x["evidence_ids"] or x["acceptance"] for x in data["formats"]), "unsupported: format references and acceptance validation")
    require(not any(x["evidence_ids"] or x["fixture_ids"] for x in data["dialects"]), "unsupported: dialect references")
    return True


def validate_history(data, previous):
    validate(previous)
    old_high = previous["allocation"]["next_extension_id"]
    require(data["allocation"]["next_extension_id"] >= old_high, "allocation high-water mark regressed")
    old = {x["serialized_id"]: x["key"] for x in previous["formats"] if x["serialized_id"] is not None and x["origin"] == "EXTENSION"}
    old_extensions = {x["id"]: x for x in previous["extensions"]}
    new_extensions = {x["id"]: x for x in data["extensions"]}
    for ident, record in old_extensions.items():
        require(new_extensions.get(ident) == record, "historical extension changed or removed")
    old_tombs = {x["id"]: x for x in previous["allocation"]["tombstones"]}
    live = {x["serialized_id"]: x["key"] for x in data["formats"] if x["serialized_id"] is not None and x["origin"] == "EXTENSION"}
    tombs = {x["id"]: x for x in data["allocation"]["tombstones"]}
    for ident, record in old_tombs.items():
        require(tombs.get(ident) == record, "historical tombstone changed or removed")
    for ident, key in old.items():
        require(live.get(ident) == key or tombs.get(ident, {}).get("former_key") == key, "issued ID removed or recycled")
    for ident in (set(live) | set(tombs)) - (set(old) | set(old_tombs)):
        require(ident >= old_high, "historical allocation hole recycled")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Validate the af-engn format registry.",
        epilog="Example:\n"
               "  python3 scripts/quant-port/validate-registry.py work/registry/af-engn-formats.json\n"
               "  python3 scripts/quant-port/validate-registry.py registry.json --previous registry-old.json",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("registry", type=Path, help="path to af-engn-formats.json to validate (required)")
    parser.add_argument("--previous", type=Path, help="path to a prior registry JSON for allocation-history checks")
    parser.add_argument("--source-path", type=Path, help="optional mainline source checkout path to verify against the registry's claimed local_path")
    args = parser.parse_args()
    try:
        with args.registry.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if args.source_path is not None:
            source = data["sources"][0]
            claimed = Path(source["local_path"])
            if claimed != args.source_path and str(args.source_path) not in (str(claimed), str(claimed.resolve())):
                raise ValueError(f"registry claims local_path {claimed!r} but --source-path {args.source_path!r} was supplied")
            if not args.source_path.is_dir():
                raise ValueError(f"--source-path {args.source_path!r} is not a directory")
        validate(data)
        if args.previous:
            with args.previous.open(encoding="utf-8") as stream:
                validate_history(data, json.load(stream))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: supported DRAFT structural checks only; full schema and allocation history NOT verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())

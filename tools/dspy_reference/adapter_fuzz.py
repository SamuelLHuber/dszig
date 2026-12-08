#!/usr/bin/env python3
"""Seeded trace-derived adapter differential fuzzing for DSPy 3.5.0 and DSZig.

`generate` extracts real assistant completions from the committed DSPy mock and
live-model transcripts, mutates them deterministically, executes the locked DSPy
adapters, and writes a self-contained receipt. `compare` canonicalizes the native
consumer's output and reports every behavioral difference with enough input to
replay it.
"""

import argparse
import collections
import hashlib
import json
import math
import random
import re
import struct
import sys
from pathlib import Path

import dspy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402

if dspy.__version__ != "3.5.0":
    raise RuntimeError("This oracle requires DSPy 3.5.0")

ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPTS = [
    "tests/fixtures/dspy_3_5_0_mock_suite.json",
    "tests/fixtures/live/dspy_3.5.0_gpt-5.6-luna.json",
    "tests/fixtures/live/dspy_3.5.0_gpt-6-luna.json",
]
ADAPTERS = {"chat": dspy.ChatAdapter, "json": dspy.JSONAdapter, "xml": dspy.XMLAdapter}
SIGNATURES = {"typed": ref.Typed, "indented": ref.Indented}
UNICODE_INSERTS = ["雪😀", "«x»", "\u2028", "\t", "ß∑≈"]
FIELD_NAMES = {
    "typed": ["flag", "count", "ratio", "label", "items"],
    "indented": ["label"],
}


def canonical(value):
    """Lossless comparison form for the simple values these signatures produce."""
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        if math.isnan(value):
            return ["float", "nan"]
        if math.isinf(value):
            return ["float", "infinity" if value > 0 else "-infinity"]
        return ["float", struct.pack(">d", value).hex()]
    if isinstance(value, str):
        return ["string", value]
    if isinstance(value, (list, tuple)):
        return ["array", [canonical(item) for item in value]]
    if isinstance(value, dict):
        return ["object", [[canonical(key), canonical(item)] for key, item in value.items()]]
    return ["type", type(value).__name__, repr(value)]


def outcome(function):
    try:
        return {"ok": True, "value": canonical(function())}
    except dspy.AdapterParseError:
        return {"ok": False, "error": "adapter_parse"}
    except RecursionError:
        return {"ok": False, "error": "recursion_error"}
    except Exception as exc:  # noqa: BLE001 - public failure behavior is evidence.
        return {"ok": False, "error": "other:" + type(exc).__name__}


def transcript_seeds():
    seeds = []
    for relative in TRANSCRIPTS:
        path = ROOT / relative
        data = json.loads(path.read_text(encoding="utf-8"))
        names = [case["name"] for case in data["cases"]]
        for index, name in enumerate(names):
            if name.startswith("cot_qa"):
                continue
            parts = name.rsplit("_", 1)
            if len(parts) != 2 or parts[0] not in SIGNATURES or parts[1] not in ADAPTERS:
                continue
            seeds.append({
                "source": relative,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_case": name,
                "call_index": index,
                "signature": parts[0],
                "adapter": parts[1],
                "completion": data["calls"][index]["completion"],
            })
    if len(seeds) < 15:
        raise RuntimeError(f"expected at least 15 trace seeds, got {len(seeds)}")
    return seeds


def insert_at(text, rng, insertion):
    pos = rng.randrange(len(text) + 1)
    return text[:pos] + insertion + text[pos:]


def mutate_generic(text, rng):
    choice = rng.randrange(8)
    if choice == 0 or not text:
        return "prose_wrap", rng.choice(["Sure, here is the answer:\n", "Output:\n```\n"]) + text + rng.choice(["\nDone.", "\n```"])
    if choice == 1:
        return "truncate", text[:rng.randrange(len(text))]
    if choice == 2:
        return "insert_unicode", insert_at(text, rng, rng.choice(UNICODE_INSERTS))
    if choice == 3 and len(text) > 2:
        start = rng.randrange(len(text) - 1)
        end = min(len(text), start + 1 + rng.randrange(min(16, len(text) - start)))
        return "delete_span", text[:start] + text[end:]
    if choice == 4 and len(text) > 2:
        start = rng.randrange(len(text) - 1)
        end = min(len(text), start + 1 + rng.randrange(min(12, len(text) - start)))
        return "duplicate_span", text[:end] + text[start:end] + text[end:]
    if choice == 5:
        return "collapse_blank_lines", text.replace("\n\n", "\n")
    if choice == 6:
        return "leading_whitespace", " \t\n" + text
    return "nul_escape_text", insert_at(text, rng, "\\u0000")


def chat_block_replacement(text, field, replacement):
    pattern = rf"(\[\[ ## {re.escape(field)} ## \]\]\n)(.*?)(?=\n\n\[\[ ##|\Z)"
    return re.sub(pattern, lambda m: m.group(1) + replacement, text, count=1, flags=re.S)


def mutate_chat(text, signature, rng):
    fields = FIELD_NAMES[signature]
    choice = rng.randrange(10)
    if choice == 0:
        return "chat_remove_completed", text.replace("[[ ## completed ## ]]", "", 1)
    if choice == 1:
        return "chat_rename_marker", text.replace("[[ ##", "[ ##", 1)
    if choice == 2:
        field = rng.choice(fields)
        return "chat_wrong_scalar", chat_block_replacement(text, field, rng.choice(["yes", "not-a-number", "[1, 2]", "null", "3.5x"]))
    if choice == 3:
        field = rng.choice(fields)
        return "chat_unicode_value", chat_block_replacement(text, field, "雪😀\nmultiline «value»")
    if choice == 4:
        field = rng.choice(fields)
        return "chat_duplicate_field", text + f"\n\n[[ ## {field} ## ]]\nduplicate"
    if choice == 5:
        field = rng.choice(fields)
        pattern = rf"\n*\[\[ ## {re.escape(field)} ## \]\]\n.*?(?=\n\n\[\[ ##|\Z)"
        return "chat_remove_field", re.sub(pattern, "", text, count=1, flags=re.S)
    if choice == 6:
        return "chat_extra_field", text + "\n\n[[ ## unexpected ## ]]\nextra"
    if choice == 7:
        return "chat_marker_case", text.replace("[[ ##", "[[##", 1)
    return mutate_generic(text, rng)


def mutate_json_text(text, signature, rng):
    del signature
    choice = rng.randrange(11)
    if choice == 0:
        return "json_truncate_close", text.rstrip()[:-1]
    if choice == 1:
        return "json_trailing_comma", re.sub(r"\}\s*$", ",}", text)
    if choice == 2:
        return "json_single_quotes", text.replace('"', "'")
    if choice == 3:
        return "json_duplicate_count", re.sub(r"\{", '{"count": "bad",', text, count=1)
    if choice == 4:
        return "json_wrong_count", re.sub(r'("count"\s*:\s*)[-0-9.]+', r'\1"many"', text, count=1)
    if choice == 5:
        return "json_wrong_flag", re.sub(r'("flag"\s*:\s*)(true|false)', r'\1"yes"', text, count=1)
    if choice == 6:
        return "json_wrong_items", re.sub(r'("items"\s*:\s*)\[[^]]*\]', r'\1"not-a-list"', text, count=1, flags=re.S)
    if choice == 7:
        return "json_extra_field", re.sub(r"\{", '{"unexpected": {"x": [1, 2]},', text, count=1)
    if choice == 8:
        return "json_remove_count", re.sub(r'\s*"count"\s*:\s*[^,\n]+,?', "", text, count=1)
    if choice == 9:
        return "json_code_fence", "```json\n" + text + "\n```"
    return mutate_generic(text, rng)


def mutate_xml(text, signature, rng):
    fields = FIELD_NAMES[signature]
    choice = rng.randrange(12)
    if choice == 0:
        return "xml_truncate", text[:max(0, len(text) - rng.randrange(1, min(20, len(text)) + 1))]
    if choice == 1:
        field = rng.choice(fields)
        return "xml_mismatch_close", text.replace(f"</{field}>", f"</{field}x>", 1)
    if choice == 2:
        field = rng.choice(fields)
        return "xml_remove_close", text.replace(f"</{field}>", "", 1)
    if choice == 3:
        field = rng.choice(fields)
        return "xml_duplicate_field", text + f"\n<{field}>duplicate</{field}>"
    if choice == 4:
        field = rng.choice(fields)
        pattern = rf"(<{re.escape(field)}>)(.*?)(</{re.escape(field)}>)"
        return "xml_wrong_scalar", re.sub(pattern, lambda m: m.group(1) + rng.choice(["yes", "not-a-number", "3.5x"]) + m.group(3), text, count=1, flags=re.S)
    if choice == 5:
        return "xml_unescaped_amp", insert_at(text, rng, " & ")
    if choice == 6:
        return "xml_extra_field", text + "\n<unexpected>extra</unexpected>"
    if choice == 7:
        return "xml_bad_item", text.replace("<item>", "<item", 1)
    if choice == 8:
        field = rng.choice(fields)
        space = rng.choice(["\u2028", "\u3000"])
        return "xml_unicode_close_space", text.replace(f"</{field}>", f"</{field}{space}>", 1)
    if choice == 9:
        field = rng.choice(fields)
        space = rng.choice(["\u2028", "\u3000"])
        return "xml_unicode_open_space", text.replace(f"<{field}>", f"<{field}{space}>", 1)
    return mutate_generic(text, rng)


def mutate(seed, rng):
    adapter = seed["adapter"]
    # Mostly probe the matching adapter, but retain cross-format evidence.
    if rng.randrange(100) < 18:
        adapter = rng.choice(["chat", "json", "xml"])
    roll = rng.randrange(100)
    if roll < 18:
        return adapter, "identity", seed["completion"]
    if adapter == "chat":
        mutation, text = mutate_chat(seed["completion"], seed["signature"], rng)
        return adapter, mutation, text
    if adapter == "json":
        mutation, text = mutate_json_text(seed["completion"], seed["signature"], rng)
        return adapter, mutation, text
    mutation, text = mutate_xml(seed["completion"], seed["signature"], rng)
    return adapter, mutation, text


def generate(args):
    seeds = transcript_seeds()
    rows = []
    seed_values = [int(part, 0) for part in args.seeds.split(",")]
    for seed_value in seed_values:
        rng = random.Random(seed_value)
        for index in range(args.cases):
            base = seeds[rng.randrange(len(seeds))]
            adapter, mutation, completion = mutate(base, rng)
            signature = SIGNATURES[base["signature"]]
            adapter_instance = ADAPTERS[adapter]()
            row = {
                "id": f"{seed_value}/{index}",
                "seed": seed_value,
                "case_index": index,
                "source": base["source"],
                "source_case": base["source_case"],
                "source_adapter": base["adapter"],
                "call_index": base["call_index"],
                "signature": base["signature"],
                "adapter": adapter,
                "mutation": mutation,
                "completion": completion,
                "dspy": outcome(lambda adapter_instance=adapter_instance, signature=signature, completion=completion: adapter_instance.parse(signature, completion)),
            }
            rows.append(row)
    receipt = {
        "format": "dszig-adapter-fuzz-v1",
        "dspy": dspy.__version__,
        "cases_per_seed": args.cases,
        "seeds": seed_values,
        "trace_seed_count": len(seeds),
        "trace_seed_sources": sorted({seed["source"] for seed in seeds}),
        "trace_seed_sha256": {seed["source"]: seed["source_sha256"] for seed in seeds},
        "cases": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=True, indent=2) + "\n", encoding="utf-8")
    successes = sum(1 for row in rows if row["dspy"]["ok"])
    print(f"generated {len(rows)} cases ({successes} DSPy parse successes) from {len(seeds)} trace seeds")


def comparable(value):
    return canonical(value)


def compare(args):
    source = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    native = json.loads(Path(args.native).read_text(encoding="utf-8"))
    if source.get("format") != "dszig-adapter-fuzz-v1" or native.get("format") != "dszig-adapter-fuzz-native-v1":
        raise RuntimeError("incompatible adapter fuzz receipts")
    native_ids = [row["id"] for row in native["rows"]]
    counts = collections.Counter(native_ids)
    duplicate_ids = sorted(row_id for row_id, count in counts.items() if count > 1)
    native_rows = {row["id"]: row for row in native["rows"]}
    source_ids = {case["id"] for case in source["cases"]}
    extra_ids = sorted(row_id for row_id in native_rows if row_id not in source_ids)
    mismatches = []
    missing = []
    for case in source["cases"]:
        row = native_rows.get(case["id"])
        if row is None:
            missing.append(case["id"])
            continue
        expected = case["dspy"]
        actual = row["outcome"]
        same_success = expected["ok"] and actual.get("ok") and comparable(actual.get("value")) == expected["value"]
        same_failure = (not expected["ok"] and not actual.get("ok") and
                        (expected["error"] == actual.get("error") or
                         (expected["error"].startswith("other:") and actual.get("error") == "adapter_parse")))
        if not (same_success or same_failure):
            mismatches.append({"case": case, "native": actual})
    total = len(source["cases"])
    if missing or mismatches or extra_ids or duplicate_ids:
        report = {"missing": missing, "extra_ids": extra_ids, "duplicate_ids": duplicate_ids,
                  "mismatch_count": len(mismatches), "mismatches": mismatches[:100]}
        mismatch_path = ROOT / "zig-out" / "adapter_fuzz_mismatches.json"
        mismatch_path.parent.mkdir(parents=True, exist_ok=True)
        mismatch_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")
        print(f"adapter fuzz: {len(mismatches)} mismatches, {len(missing)} missing, "
              f"{len(extra_ids)} extra, {len(duplicate_ids)} duplicate IDs of {total}; details: {mismatch_path}")
        return 1
    successes = sum(1 for case in source["cases"] if case["dspy"]["ok"])
    failures = total - successes
    print(f"ok: DSZig matched DSPy adapter outcomes for {total} seeded trace-derived fuzz cases ({successes} successes, {failures} failures)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("output")
    gen.add_argument("--cases", type=int, default=1000)
    gen.add_argument("--seeds", default="0,1,2")
    comp = sub.add_parser("compare")
    comp.add_argument("receipt")
    comp.add_argument("native")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())

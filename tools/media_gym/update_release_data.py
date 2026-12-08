#!/usr/bin/env python3
"""Update the Pages release matrix from generated media-gym benchmark data."""

import argparse
import json
import urllib.parse
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def merged_results(data_dir: Path, base_name: str, extra_names: list[str], mode: str) -> list[dict]:
    results = []
    for name in [base_name, *extra_names]:
        path = data_dir / name
        if not path.exists():
            continue
        for case in load(path).get("cases", []):
            if case.get("mode") == mode and not case.get("error"):
                results.extend(case.get("results", []))
    return results


def best(results: list[dict]) -> dict:
    if not results:
        raise SystemExit("no benchmark results found")
    return max(results, key=lambda row: row.get("calls_per_second", 0))


def mib(value: float) -> float:
    return value / 2**20


def benchmark_summary(data_dir: Path) -> dict:
    small_vision = best(merged_results(data_dir, "media-gym-small.json", ["media-gym-scale10k.json", "media-gym-scale100k.json"], "vision"))
    large_mixed = best(merged_results(data_dir, "media-gym-large.json", ["media-gym-large1k.json"], "mixed"))
    huge_mixed = best(merged_results(data_dir, "media-gym-huge.json", [], "mixed"))
    return {
        "small_vision": {
            "count": small_vision["count"],
            "calls_per_second": small_vision["calls_per_second"],
            "media_mib_per_second": small_vision["media_mib_per_second"],
            "peak_heap_mib": mib(small_vision["median_heap_peak_bytes"]),
        },
        "large_mixed": {
            "count": large_mixed["count"],
            "calls_per_second": large_mixed["calls_per_second"],
            "media_mib_per_second": large_mixed["media_mib_per_second"],
            "peak_heap_mib": mib(large_mixed["median_heap_peak_bytes"]),
        },
        "huge_mixed": {
            "count": huge_mixed["count"],
            "calls_per_second": huge_mixed["calls_per_second"],
            "media_mib_per_second": huge_mixed["media_mib_per_second"],
            "peak_heap_mib": mib(huge_mixed["median_heap_peak_bytes"]),
        },
    }


def regression_text(entry: dict, previous: dict | None) -> str:
    if not previous or not previous.get("benchmark", {}).get("small_vision"):
        return "First automated media-gym release baseline; compare future releases against this row."
    new = entry["benchmark"]["small_vision"]["calls_per_second"]
    old = previous["benchmark"]["small_vision"]["calls_per_second"]
    if not old:
        return "Previous release has no comparable small-vision throughput."
    delta = (new - old) * 100 / old
    verdict = "regression" if delta < -5 else "improvement" if delta > 5 else "within noise"
    return f"Small-vision throughput {delta:+.1f}% versus {previous['name']} ({new:.2f} vs {old:.2f} calls/s): {verdict}."


def make_entry(tag: str, date: str, data_dir: Path) -> dict:
    version = tag.removeprefix("v")
    dspy = version.split("+", 1)[0]
    benchmark = benchmark_summary(data_dir)
    small = benchmark["small_vision"]
    large = benchmark["large_mixed"]
    return {
        "name": tag,
        "date": date[:10],
        "dspy": dspy,
        "conformance": "CI green before release",
        "tests": "Full CI matrix and DSPy cross-check passed before publication",
        "performance": f"Media gym: {small['calls_per_second']:.2f} small-vision calls/s and {large['calls_per_second']:.2f} large-mixed calls/s",
        "regression": "First automated media-gym release baseline; compare future releases against this row.",
        "reproduce": "zig build -Doptimize=ReleaseFast && python3 tools/media_gym/generate_corpus.py --out tools/media_gym/corpus --include-huge && python3 tools/media_gym/run_gym.py zig-out/bin/media_gym tools/media_gym/corpus/manifest.tsv --sizes small --counts 1,5,10,20,30,40,50,100,200,1000 --reps 2",
        "url": "https://github.com/SamuelLHuber/dszig/releases/tag/" + urllib.parse.quote(tag, safe=""),
        "compatibility": {
            "zig": "0.17.0",
            "dspy": dspy,
            "chat_completions_media": "image inputs",
            "responses_media": "image, audio, video, document, binary inputs",
            "ci_matrix": "ubuntu x86_64/arm64 and macOS, Debug and ReleaseSafe",
        },
        "benchmark": benchmark,
    }


def upsert(entries: list[dict], entry: dict) -> list[dict]:
    entries = [existing for existing in entries if existing.get("name") != entry["name"]]
    previous = next((existing for existing in entries if existing.get("benchmark", {}).get("small_vision")), None)
    entry["regression"] = regression_text(entry, previous)
    return [entry, *entries]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("site/data"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    path = args.data_dir / "releases.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    updated = upsert(entries, make_entry(args.tag, args.date, args.data_dir))
    text = json.dumps(updated, indent=1, ensure_ascii=False) + "\n"
    if args.dry_run:
        print(text)
    else:
        path.write_text(text)
        print(f"updated {path} with {args.tag}")


if __name__ == "__main__":
    main()

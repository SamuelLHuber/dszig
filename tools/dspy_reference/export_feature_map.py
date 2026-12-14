#!/usr/bin/env python3
"""Export the reviewed DSPy feature map for the static compatibility page."""

import json
import pathlib
import sys

SOURCE = pathlib.Path(__file__).with_name("features.json")


def export(path):
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = [
        {
            "name": row["name"],
            "status": row["status"],
            "dszig": row["dszig"],
            "checks": row["checks"],
            "upstream": row.get("upstream"),
        }
        for row in data["features"]
    ]
    out = {
        "format": "dszig-feature-map-v1",
        "dspy": data["dspy"],
        "counts": {status: sum(row["status"] == status for row in rows) for status in ("native", "partial", "missing")},
        "features": rows,
    }
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: export_feature_map.py <output.json>")
    export(sys.argv[1])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export the reviewed DSPy feature map for the static compatibility page."""

import json
import pathlib
import sys

SOURCE = pathlib.Path(__file__).with_name("features.json")


def export(path):
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    categories = data["categories"]
    rows = []
    for row in data["features"]:
        category = row.get("category")
        if category not in categories:
            raise ValueError(f"dspy.{row['name']} has missing or unknown API category: {category!r}")
        warning = row.get("warning", "")
        if row["status"] == "partial" and not warning:
            raise ValueError(f"dspy.{row['name']} is partial but has no explicit warning")
        improvement = row.get("improvement")
        if improvement is not None:
            valid_improvement = isinstance(improvement, dict) and all(
                isinstance(improvement.get(key), str) and improvement.get(key)
                for key in ("api", "benefit", "evidence")
            )
            if not valid_improvement:
                raise ValueError(f"dspy.{row['name']} has an incomplete improvement explanation")
        exported = {
            "name": row["name"],
            "status": row["status"],
            "category": category,
            "dszig": row["dszig"],
            "checks": row["checks"],
            "warning": warning,
            "upstream": row.get("upstream"),
        }
        if improvement is not None:
            exported["improvement"] = improvement
        rows.append(exported)
    out = {
        "format": "dszig-feature-map-v1",
        "dspy": data["dspy"],
        "counts": {
            **{status: sum(row["status"] == status for row in rows) for status in ("native", "partial", "missing")},
            "improved": sum(row.get("improvement") is not None for row in rows),
        },
        "categories": categories,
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

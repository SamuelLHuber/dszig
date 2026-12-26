#!/usr/bin/env python3
"""Extract the DSPy docs example inventory and merge DSZig coverage metadata.

The inventory is deliberately row-per-upstream-code-block/cell. A row is never
removed because it is inconvenient: output blocks, install commands, incomplete
pedagogical fragments, RLM/Flex interpreter examples, and full tutorials all
remain visible with an explicit status and reason.
"""

import argparse
import ast
import hashlib
import json
import pathlib
import re
import sys
import textwrap
from collections import Counter
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_DOCS = pathlib.Path("/home/ubuntu/repos/dspy-upstream/docs/docs")
COVERAGE = ROOT / "tools/docs_examples/coverage.json"
OUT = ROOT / "site/data/docs-examples.json"

FENCE = re.compile(r"^\s*```([^`\s]*)(?:\s|$)")
API = re.compile(r"\bdspy(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
IMPORT_API = re.compile(r"^\s*from\s+dspy(?:\.[A-Za-z_][A-Za-z0-9_]*)*\s+import\s+(.+)$", re.M)

INTERPRETER = re.compile(r"\b(?:RLM|Flex|PythonInterpreter|LocalInterpreter|FinalOutput)\b|dspy\.(?:RLM|Flex)")
EXTERNAL = re.compile(
    r"\b(?:requests|wikipedia|tavily|mlflow|fastapi|uvicorn|datasets|yfinance|mcp|mem0|openai|anthropic|gemini|ollama|lmstudio)\b",
    re.I,
)
INSTALL = re.compile(r"^\s*(?:!|%)(?:pip|uv|python)\b|^\s*(?:pip|uv)\s+install\b", re.M)
NOT_RELEVANT_LANGS = {"", "text", "output", "json", "bash", "shell", "sh", "yaml", "toml", "xml", "html", "javascript", "js", "css"}


def upstream_url(path: str) -> str:
    p = pathlib.PurePosixPath(path)
    parts = list(p.parts)
    if p.name in {"index.md", "index.ipynb"}:
        parts = parts[:-1]
    else:
        parts[-1] = p.stem
    return "https://dspy.ai/" + ("/".join(parts) + "/" if parts else "")


def markdown_rows(path: pathlib.Path, rel: str) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    index = 0
    block_index = 0
    while index < len(lines):
        match = FENCE.match(lines[index])
        if not match:
            index += 1
            continue
        language = match.group(1) or "text"
        start = index + 1
        index += 1
        body = []
        while index < len(lines) and not lines[index].lstrip().startswith("```"):
            body.append(lines[index])
            index += 1
        block_index += 1
        rows.append(
            {
                "id": f"{rel}#md-{block_index}",
                "path": rel,
                "source_kind": "markdown",
                "block_index": block_index,
                "line_start": start,
                "line_end": index + 1,
                "language": language,
                "code": "\n".join(body),
            }
        )
        index += 1
    return rows


def notebook_rows(path: pathlib.Path, rel: str) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    block_index = 0
    for cell_index, cell in enumerate(data.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        block_index += 1
        rows.append(
            {
                "id": f"{rel}#cell-{block_index}",
                "path": rel,
                "source_kind": "notebook",
                "block_index": block_index,
                "cell_index": cell_index,
                "language": "python",
                "code": "".join(cell.get("source", [])),
            }
        )
    return rows


def extract(docs: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(docs.rglob("*.md")):
        rel = path.relative_to(docs).as_posix()
        rows.extend(markdown_rows(path, rel))
    for path in sorted(docs.rglob("*.ipynb")):
        rel = path.relative_to(docs).as_posix()
        rows.extend(notebook_rows(path, rel))
    return rows


def apis(code: str) -> list[str]:
    found = set(API.findall(code))
    for imported in IMPORT_API.findall(code):
        for name in imported.split(","):
            name = name.strip().split(" as ", 1)[0].strip().strip("()")
            if name:
                found.add("dspy." + name)
    return sorted(found)


def parseable_python(code: str) -> bool:
    try:
        ast.parse(textwrap.dedent(code))
        return True
    except SyntaxError:
        return False


def base_status(row: dict[str, Any]) -> tuple[str, str]:
    code = row["code"].strip()
    language = row["language"]
    if language in {"py", "python"}:
        if INSTALL.search(code):
            return "environment", "Python package installation/environment setup; not executable DSPy program logic in Zig."
        if INTERPRETER.search(code):
            return "deferred", "Python-interpreter-dependent RLM/Flex/example execution is deliberately deferred until the core compatibility basics are closed."
        if not code:
            return "not-applicable", "Empty notebook cell."
        if not parseable_python(row["code"]):
            return "fragment", "Pedagogical Python fragment or notebook shell magic; inspect the surrounding complete example before mapping."
        return "uncovered", "Python example logic has no verified DSZig docs-example mapping yet."
    if language in NOT_RELEVANT_LANGS:
        if language in {"bash", "shell", "sh"} and INSTALL.search(code):
            return "environment", "Python package installation/environment setup; not executable DSPy program logic in Zig."
        return "not-applicable", "Output, configuration, shell invocation, or non-Python illustration rather than DSPy example logic."
    return "not-applicable", "Non-Python documentation block."


def enrich(row: dict[str, Any]) -> dict[str, Any]:
    code = row.pop("code")
    normalized = code.replace("\r\n", "\n")
    row["sha256"] = hashlib.sha256(normalized.encode()).hexdigest()
    row["bytes"] = len(normalized.encode())
    row["lines"] = normalized.count("\n") + bool(normalized)
    stripped = normalized.strip().splitlines()
    row["first_line"] = stripped[0][:160] if stripped else ""
    row["upstream_url"] = upstream_url(row["path"])
    row["apis"] = apis(normalized) if row["language"] in {"py", "python"} else []
    row["python_parseable"] = parseable_python(normalized) if row["language"] in {"py", "python"} else None
    row["external_dependency"] = bool(EXTERNAL.search(normalized))
    row["python_example"] = row["language"] in {"py", "python"}
    status, reason = base_status({**row, "code": normalized})
    row["coverage_status"] = status
    row["reason"] = reason
    return row


def load_coverage() -> dict[str, Any]:
    if not COVERAGE.exists():
        return {"mappings": {}}
    data = json.loads(COVERAGE.read_text(encoding="utf-8"))
    if data.get("format") != "dszig-docs-example-coverage-v1":
        raise ValueError("coverage.json has an unknown format")
    return data


def merge(rows: list[dict[str, Any]], coverage: dict[str, Any]) -> list[str]:
    problems = []
    mappings = coverage.get("mappings", {})
    by_id = {row["id"]: row for row in rows}
    for key in sorted(mappings):
        if key not in by_id:
            problems.append(f"coverage key does not exist in upstream inventory: {key}")
    for row in rows:
        mapping = mappings.get(row["id"])
        if not mapping:
            continue
        expected_hash = mapping.get("sha256")
        if expected_hash and expected_hash != row["sha256"]:
            problems.append(f"coverage hash drifted for {row['id']}; revalidate the mapping")
        row["coverage_status"] = mapping["status"]
        row["reason"] = mapping["reason"]
        row["coverage"] = {k: v for k, v in mapping.items() if k not in {"status", "reason", "sha256"}}
        if mapping["status"] in {"mapped", "represented"}:
            for field in ("example", "test"):
                value = mapping.get(field)
                if not value:
                    problems.append(f"{row['id']} mapping lacks {field}")
                elif not (ROOT / value).exists():
                    problems.append(f"{row['id']} mapping references missing {field}: {value}")
    return problems


def write_site(rows: list[dict[str, Any]], out: pathlib.Path) -> None:
    counts = Counter(row["coverage_status"] for row in rows)
    categories = Counter(row["path"].split("/", 1)[0] for row in rows)
    payload = {
        "format": "dszig-docs-examples-v1",
        "dspy": "3.5.1",
        "counts": dict(sorted(counts.items())),
        "sections": dict(sorted(categories.items())),
        "rows": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("docs", nargs="?", type=pathlib.Path, default=DEFAULT_DOCS)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--require-complete", action="store_true", help="fail if executable non-deferred rows remain uncovered or fragmented")
    args = parser.parse_args()
    if not args.docs.exists():
        raise SystemExit(f"DSPy docs directory not found: {args.docs}")

    rows = [enrich(row) for row in extract(args.docs)]
    problems = merge(rows, load_coverage())
    if args.require_complete:
        for row in rows:
            if row["coverage_status"] in {"uncovered", "fragment"} and row["python_example"]:
                problems.append(f"uncovered executable docs example: {row['id']} ({row['first_line'][:80]})")
    write_site(rows, args.out)
    counts = Counter(row["coverage_status"] for row in rows)
    print("docs example inventory:", ", ".join(f"{key}={counts[key]}" for key in sorted(counts)), f"total={len(rows)}")
    if problems:
        for problem in problems:
            print(f"docs example inventory failed: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

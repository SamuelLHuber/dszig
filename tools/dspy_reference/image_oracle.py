#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.Image` against DSZig (`src/image.zig`)."""

import base64
import json
import pathlib
import subprocess
import sys
import tempfile

import dspy


def normalize_part(part):
    if part.data is not None:
        return {
            "kind": "data",
            "data": base64.b64encode(part.data).decode("ascii") if isinstance(part.data, (bytes, bytearray)) else part.data,
            "media_type": part.media_type,
        }
    return {
        "kind": "url",
        "url": part.url,
        "media_type": part.media_type,
    }


def probe_case(name, kind, payload):
    try:
        if kind == "from_value":
            img = dspy.Image(payload)
        elif kind == "from_path":
            img = dspy.Image.from_path(payload)
        else:
            raise ValueError(kind)
    except Exception:
        return {"name": name, "kind": kind, "payload": payload, "construct_ok": False}

    try:
        parts = img.format()
        fmt_ok = True
        norm_parts = [normalize_part(p) for p in parts]
    except Exception:
        fmt_ok = False
        norm_parts = []

    return {
        "name": name,
        "kind": kind,
        "payload": payload,
        "construct_ok": True,
        "url": img.url,
        "format_ok": fmt_ok,
        "parts": norm_parts,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: image_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    # Minimal valid 1x1 PNG bytes
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    png_uri = f"data:image/png;base64,{png_b64}"

    with tempfile.TemporaryDirectory() as td:
        png_path = pathlib.Path(td) / "dot.png"
        png_path.write_bytes(png_bytes)

        cases = [
            probe_case("https_png", "from_value", "https://example.com/cat.png"),
            probe_case("https_whitespace", "from_value", "  https://example.com/photo.jpg?size=large  "),
            probe_case("http_unknown_ext", "from_value", "http://example.com/download?id=42"),
            probe_case("gs_url_png", "from_value", "gs://bucket-name/path/to/image.png"),
            probe_case("https_gif", "from_value", "https://example.com/anim.gif"),
            probe_case("data_uri_png", "from_value", png_uri),
            probe_case("data_uri_whitespace", "from_value", f"  {png_uri}\n"),
            probe_case("legacy_dict", "from_value", {"url": "https://example.com/a.png"}),
            probe_case("legacy_dict_nested", "from_value", {"url": {"url": png_uri}}),
            probe_case("invalid_plain_text", "from_value", "not-a-url"),
            probe_case("invalid_ftp", "from_value", "ftp://example.com/a.png"),
            probe_case("invalid_dict_extra_key", "from_value", {"url": "https://example.com/a.png", "extra": 1}),
            probe_case("invalid_number", "from_value", 12345),
            probe_case("bad_data_uri_format", "from_value", "data:image/png;base64,!!!not-base64!!!"),
            probe_case("from_path_png", "from_path", str(png_path)),
            probe_case("from_path_missing", "from_path", str(pathlib.Path(td) / "missing.png")),
        ]

        oracle_path = pathlib.Path(td) / "oracle.json"
        oracle_path.write_text(json.dumps({"cases": cases}, indent=1), encoding="utf-8")

        proc = subprocess.run([consumer, str(oracle_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 Image oracle matched ({len(cases)} cases)")


if __name__ == "__main__":
    main()

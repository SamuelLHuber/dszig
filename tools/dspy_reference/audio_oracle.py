#!/usr/bin/env python3
"""Differential oracle for DSPy 3.5.0 `dspy.Audio` against DSZig (`src/audio.zig`).

Generates constructor/format/serialization cases through real DSPy, then asks the
Zig consumer to replay the same portable input descriptions and compare every
outcome inside the consumer process. Error cases compare failure/no-failure only:
Python exception text is audit evidence, not a cross-language interface.
"""

import base64
import json
import pathlib
import subprocess
import sys
import tempfile

import dspy

B64 = base64.b64encode(b"abc123").decode("ascii")
RAW = b"abc123"


def audio_outcomes(a):
    out = {
        "data": a.data,
        "audio_format": a.audio_format,
        "repr": repr(a),
        "str": str(a),
    }
    try:
        parts = a.format()
        out["format_ok"] = True
        out["parts"] = [
            {
                "media_type": p.media_type,
                "data": base64.b64encode(p.data).decode("ascii") if isinstance(p.data, (bytes, bytearray)) else p.data,
            }
            for p in parts
        ]
    except Exception:
        out["format_ok"] = False
        out["parts"] = []
    return out


def probe(name, build):
    try:
        a = build()
    except Exception:
        return {"name": name, "construct_ok": False}
    row = {"name": name, "construct_ok": True}
    row.update(audio_outcomes(a))
    return row


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: audio_oracle.py <consumer-binary>")
    consumer = sys.argv[1]

    wav_uri = f"data:audio/wav;base64,{B64}"

    with tempfile.TemporaryDirectory() as td:
        wav_path = pathlib.Path(td) / "clip.wav"
        wav_path.write_bytes(RAW)
        txt_path = pathlib.Path(td) / "note.txt"
        txt_path.write_bytes(RAW)

        cases = []

        def add(name, kind, input_desc, build):
            row = probe(name, build)
            row["kind"] = kind
            row["input"] = input_desc
            cases.append(row)

        # Positional data URIs.
        add("uri_wav", "pos_string", {"value": wav_uri}, lambda: dspy.Audio(wav_uri))
        add("uri_mp3", "pos_string", {"value": f"data:audio/mp3;base64,{B64}"}, lambda: dspy.Audio(f"data:audio/mp3;base64,{B64}"))
        add("uri_xwav", "pos_string", {"value": f"data:audio/x-wav;base64,{B64}"}, lambda: dspy.Audio(f"data:audio/x-wav;base64,{B64}"))
        add("uri_xmp3", "pos_string", {"value": f"data:audio/x-mp3;base64,{B64}"}, lambda: dspy.Audio(f"data:audio/x-mp3;base64,{B64}"))
        add("uri_no_semicolon", "pos_string", {"value": f"data:audio/wav,{B64}"}, lambda: dspy.Audio(f"data:audio/wav,{B64}"))
        add("uri_malformed_nocomma", "pos_string", {"value": "data:audio/wav"}, lambda: dspy.Audio("data:audio/wav"))
        add("uri_empty_format", "pos_string", {"value": f"data:audio/;base64,{B64}"}, lambda: dspy.Audio(f"data:audio/;base64,{B64}"))
        add("uri_flac", "pos_string", {"value": f"data:audio/flac;base64,{B64}"}, lambda: dspy.Audio(f"data:audio/flac;base64,{B64}"))
        add("plain_string", "pos_string", {"value": "abc"}, lambda: dspy.Audio("abc"))

        # Positional bytes, with keyword variations.
        add("bytes_default", "pos_bytes", {"b64": B64}, lambda: dspy.Audio(RAW))
        add("bytes_mp3", "pos_bytes", {"b64": B64, "audio_format": "mp3"}, lambda: dspy.Audio(RAW, audio_format="mp3"))
        add("bytes_empty_format", "pos_bytes", {"b64": B64, "audio_format": ""}, lambda: dspy.Audio(RAW, audio_format=""))
        add("bytes_mpeg", "pos_bytes", {"b64": B64, "audio_format": "mpeg"}, lambda: dspy.Audio(RAW, audio_format="mpeg"))
        add("bytes_sampling_rate", "pos_bytes", {"b64": B64, "sampling_rate": 16000}, lambda: dspy.Audio(RAW, sampling_rate=16000))

        # Positional dict passthrough.
        add("dict_exact", "pos_dict", {"dict_data": B64, "dict_format": "mp3"}, lambda: dspy.Audio({"data": B64, "audio_format": "mp3"}))
        add("dict_extra_key", "pos_dict", {"dict_data": B64, "dict_format": "mp3", "extra": True}, lambda: dspy.Audio({"data": B64, "audio_format": "mp3", "x": 1}))
        add("dict_format_conflict", "pos_dict", {"dict_data": B64, "dict_format": "mp3", "kw_format": "wav"}, lambda: dspy.Audio({"data": B64, "audio_format": "mp3"}, audio_format="wav"))

        # Copy construction and conflicts.
        inner = dspy.Audio(data=B64, audio_format="wav")
        add("copy_plain", "pos_copy", {"dict_data": B64, "dict_format": "wav"}, lambda: dspy.Audio(dspy.Audio(data=B64, audio_format="wav")))
        add("copy_format_conflict", "pos_copy", {"dict_data": B64, "dict_format": "wav", "kw_format": "mp3"}, lambda: dspy.Audio(dspy.Audio(data=B64, audio_format="wav"), audio_format="mp3"))
        add("uri_format_conflict", "pos_string", {"value": wav_uri, "kw_format": "mp3"}, lambda: dspy.Audio(wav_uri, audio_format="mp3"))
        _ = inner

        # Positional/keyword data conflict.
        add("pos_and_kw_data", "pos_bytes", {"b64": B64, "kw_data": B64}, lambda: dspy.Audio(RAW, data=B64))

        # Keyword-only construction (pydantic validate_input path).
        add("kw_both", "keywords", {"keys": {"data": {"type": "string", "value": B64}, "audio_format": {"type": "string", "value": "wav"}}}, lambda: dspy.Audio(data=B64, audio_format="wav"))
        add("kw_data_only", "keywords", {"keys": {"data": {"type": "string", "value": B64}}}, lambda: dspy.Audio(data=B64))
        add("kw_extra_key", "keywords", {"keys": {"data": {"type": "string", "value": B64}, "audio_format": {"type": "string", "value": "wav"}, "extra": {"type": "int", "value": 1}}}, lambda: dspy.Audio(data=B64, audio_format="wav", extra=1))

        # Local file construction.
        add("from_path_wav", "from_path", {"path": str(wav_path)}, lambda: dspy.Audio.from_path(str(wav_path)))
        add("from_path_wrong_mime", "from_path", {"path": str(txt_path)}, lambda: dspy.Audio.from_path(str(txt_path)))
        add("from_path_missing", "from_path", {"path": str(pathlib.Path(td) / "missing.wav")}, lambda: dspy.Audio.from_path(str(pathlib.Path(td) / "missing.wav")))

        oracle_path = pathlib.Path(td) / "oracle.json"
        oracle_path.write_text(json.dumps({"cases": cases}, indent=1), encoding="utf-8")

        proc = subprocess.run([consumer, str(oracle_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)
        print(f"ok: DSPy 3.5.0 Audio oracle matched ({len(cases)} cases)")

        # Negative control: corrupt one expected outcome in a copy and require rejection.
        bad = json.loads(oracle_path.read_text(encoding="utf-8"))
        for row in bad["cases"]:
            if row.get("construct_ok"):
                row["audio_format"] = row["audio_format"] + "-corrupted"
                break
        bad_path = pathlib.Path(td) / "oracle_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        neg = subprocess.run([consumer, str(bad_path)], capture_output=True, text=True)
        if neg.returncode == 0:
            raise SystemExit("negative control failed: consumer accepted corrupted oracle")
        print("ok: negative control rejected corrupted oracle")


if __name__ == "__main__":
    main()

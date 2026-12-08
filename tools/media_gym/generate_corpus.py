#!/usr/bin/env python3
"""Generate a deterministic local multimodal stress corpus.

The corpus is deliberately generated rather than committed: large binary fixtures
would make the repository unusable, while deterministic generation gives every
runner the same bytes. PNGs and PDFs are structurally valid files, not random
bytes with a media extension.
"""

import argparse
import hashlib
import json
import math
import random
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "corpus"


def rng_bytes(seed: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + counter.to_bytes(8, "big")).digest())
        counter += 1
    return bytes(out[:length])


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


def write_png(path: Path, width: int, height: int, fidelity: str, variant: int) -> None:
    raw_rows = []
    seed = f"dszig-{fidelity}-{variant}-{width}x{height}".encode()
    if fidelity == "high":
        noise = random.Random(seed).randbytes(width * height * 3)
        rows = []
        stride = width * 3
        for y in range(height):
            rows.append(b"\x00" + noise[y * stride : (y + 1) * stride])
    else:
        rows = []
        for y in range(height):
            row = bytearray(width * 3)
            for x in range(width):
                i = x * 3
                row[i] = (x + variant * 19) % 256
                row[i + 1] = (y + variant * 31) % 256
                row[i + 2] = ((x * y) // max(1, width) + variant * 7) % 256
            rows.append(b"\x00" + bytes(row))
    raw_rows.extend(rows)
    payload = zlib.compress(b"".join(raw_rows), 6 if fidelity == "high" else 9)
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + png_chunk(b"IDAT", payload) + png_chunk(b"IEND", b"")
    path.write_bytes(png)


def pdf_stream(objects: list[bytes]) -> bytes:
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(out)


def write_pdf(path: Path, pages: int, fidelity: str, variant: int) -> None:
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    kids = []
    for page in range(pages):
        content_id = 4 + page * 2
        page_id = content_id + 1
        kids.append(f"{page_id} 0 R".encode())
        text = f"DSZig media gym {fidelity} document {variant}, page {page + 1}. " * (8 if fidelity == "low" else 24)
        if fidelity == "high":
            text += "\n" + hashlib.sha256(f"{variant}:{page}".encode()).hexdigest() * 12
        stream = f"BT /F1 10 Tf 40 780 Td ({text}) Tj ET".encode()
        if fidelity == "high":
            noise = rng_bytes(f"pdf-{variant}-{page}".encode(), 512 * 1024).hex().encode()
            stream += b"\n%" + noise + b"\n"
        objects[content_id] = b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        objects[page_id] = f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
    objects[2] = b"<< /Type /Pages /Kids [" + b" ".join(kids) + b"] /Count " + str(pages).encode() + b" >>"
    path.write_bytes(pdf_stream([objects[i] for i in sorted(objects)]))


def write_text_doc(path: Path, size: int, kind: str, variant: int) -> None:
    seed_text = {
        "txt": "Shipment events, inspection notes, and extraction targets. ",
        "md": "# Receiving report\n\n- palletized cargo\n- photographic evidence\n- signed exceptions\n\n",
        "html": "<html><body><h1>Receiving report</h1><p>Evidence and extraction targets.</p></body></html>\n",
        "json": json.dumps({"kind": "receiving-report", "events": [{"id": i, "status": "checked"} for i in range(32)]}) + "\n",
    }[kind]
    repeats = size // len(seed_text) + 1
    data = (seed_text * repeats)[:size]
    if kind == "json":
        material = data
        envelope = {"kind": "receiving-report", "variant": variant, "payload": ""}
        overhead = len(json.dumps(envelope, separators=(",", ":")))
        payload_len = max(0, size - overhead)
        while True:
            envelope["payload"] = material[:payload_len]
            data = json.dumps(envelope, separators=(",", ":"))
            overflow = len(data) - size
            if overflow <= 0 or payload_len == 0:
                break
            payload_len = max(0, payload_len - overflow)
        data += " " * (size - len(data))
    path.write_text(data, encoding="utf-8")


def write_wav(path: Path, seconds: float, fidelity: str, variant: int) -> None:
    rate = 16_000
    frames = int(rate * seconds)
    pcm = bytearray()
    for i in range(frames):
        if fidelity == "high":
            value = ((hashlib.sha256(f"wav{variant}-{i // 256}".encode()).digest()[i % 32] - 128) * 160)
        else:
            value = int(math.sin(2 * math.pi * (220 + variant * 30) * i / rate) * 12000)
        pcm.extend(struct.pack("<h", max(-32768, min(32767, value))))
    data = bytes(pcm)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(data))
    path.write_bytes(header + data)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--include-huge", action="store_true", help="also generate 4096x4096 noise PNGs and large PDFs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    entries = []
    image_specs = [("small", "low", 512, 288), ("large", "low", 1920, 1080), ("large", "high", 1920, 1080)]
    if args.include_huge:
        image_specs.append(("huge", "high", 4096, 4096))
    for size, fidelity, width, height in image_specs:
        for variant in range(3):
            name = f"image-{size}-{fidelity}-{variant}.png"
            path = args.out / name
            write_png(path, width, height, fidelity, variant)
            entries.append({"kind": "image", "size_class": size, "fidelity": fidelity, "path": str(path), "media_type": "image/png", "bytes": path.stat().st_size, "sha256": sha256(path), "width": width, "height": height})

    pdf_specs = [("small", "low", 2), ("large", "high", 8)]
    if args.include_huge:
        pdf_specs.append(("huge", "high", 24))
    for size, fidelity, pages in pdf_specs:
        for variant in range(3):
            name = f"document-{size}-{fidelity}-{variant}.pdf"
            path = args.out / name
            write_pdf(path, pages, fidelity, variant)
            entries.append({"kind": "document", "size_class": size, "fidelity": fidelity, "path": str(path), "media_type": "application/pdf", "bytes": path.stat().st_size, "sha256": sha256(path), "pages": pages})

    for ext in ("txt", "md", "html", "json"):
        for size_name, size in (("small", 64 * 1024), ("large", 1024 * 1024)):
            path = args.out / f"document-{size_name}-{ext}.{ext}"
            write_text_doc(path, size, ext, 0)
            mime = {"txt": "text/plain", "md": "text/markdown", "html": "text/html", "json": "application/json"}[ext]
            entries.append({"kind": "document", "size_class": size_name, "fidelity": ext, "path": str(path), "media_type": mime, "bytes": path.stat().st_size, "sha256": sha256(path)})

    for size_name, seconds, fidelity in (("small", 2.0, "low"), ("large", 12.0, "high")):
        for variant in range(2):
            path = args.out / f"audio-{size_name}-{fidelity}-{variant}.wav"
            write_wav(path, seconds, fidelity, variant)
            entries.append({"kind": "audio", "size_class": size_name, "fidelity": fidelity, "path": str(path), "media_type": "audio/wav", "bytes": path.stat().st_size, "sha256": sha256(path), "seconds": seconds})

    manifest = args.out / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "files": entries}, indent=2) + "\n")
    with (args.out / "manifest.tsv").open("w", encoding="utf-8") as f:
        f.write("kind\tsize_class\tfidelity\tmedia_type\tbytes\tpath\n")
        for entry in entries:
            f.write(f"{entry['kind']}\t{entry['size_class']}\t{entry['fidelity']}\t{entry['media_type']}\t{entry['bytes']}\t{entry['path']}\n")
    total = sum(entry["bytes"] for entry in entries)
    print(f"wrote {len(entries)} files, {total / 2**20:.1f} MiB, manifest: {manifest}")


if __name__ == "__main__":
    main()

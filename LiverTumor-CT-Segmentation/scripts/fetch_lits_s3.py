"""Selectively fetch LiTS / MSD Task03_Liver members from the official S3 tar via HTTP Range.

Streams each member (imagesTr + labelsTr .nii.gz) as a single Range request with
`urllib`, writing incrementally to a .part file so it resumes on restart. Single
connection is both more reliable and faster against this S3 endpoint than many
small parallel Range requests.

Source: https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar
License: CC BY-SA 4.0 (MSD dataset.json)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://hf-mirror.com/datasets/AIBM/Medical_Segmentation_Decathlon/resolve/main/Task03_Liver.tar"
BLOCK = 512
HEADERS = {"User-Agent": "python-urllib lits-range-fetcher"}


def range_get(start: int, end: int, retries: int = 8) -> bytes:
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(URL, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) == end - start + 1:
                return data
            last = RuntimeError(f"short read {len(data)} != {end - start + 1}")
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(1.0)
    raise RuntimeError(f"Range request failed at {start}-{end}: {last}")


def parse_header(buf: bytes) -> dict | None:
    if len(buf) < BLOCK or buf[257:263] != b"ustar\x00":
        return None
    name = buf[0:100].split(b"\x00", 1)[0].decode("utf-8", "replace")
    size_str = buf[124:136].split(b"\x00", 1)[0].strip().decode("ascii", "ignore")
    size = int(size_str, 8) if size_str else 0
    return {"name": name, "size": size, "typeflag": chr(buf[156])}


def build_index(cache_path: Path) -> list[dict]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD", headers=HEADERS), timeout=60) as r:
        total = int(r.headers["Content-Length"])
    print(f"Archive size: {total / 1024**3:.2f} GiB", flush=True)
    entries, offset = [], 0
    while offset + BLOCK <= total:
        hdr = parse_header(range_get(offset, offset + BLOCK - 1))
        if hdr is None:
            found = False
            step = 128 * 1024
            while offset + BLOCK <= total:
                end = min(offset + step - 1, total - 1)
                chunk = range_get(offset, end)
                idx = next((p for p in range(0, len(chunk) - BLOCK + 1, BLOCK)
                            if chunk[p + 257: p + 263] == b"ustar\x00"), -1)
                if idx >= 0:
                    offset += idx
                    found = True
                    break
                offset += len(chunk)
            if not found:
                break
            continue
        data_start = offset + BLOCK
        entries.append({**hdr, "offset": data_start})
        offset = data_start + ((hdr["size"] + BLOCK - 1) // BLOCK) * BLOCK
        if len(entries) % 100 == 0:
            print(f"  indexed {len(entries)} headers, at {offset / 1024**3:.2f} GiB", flush=True)
            cache_path.write_text(json.dumps(entries), encoding="utf-8")
    cache_path.write_text(json.dumps(entries), encoding="utf-8")
    return entries


def _case_id(name: str) -> str | None:
    base = Path(name).name
    if base.startswith("._") or not base.endswith(".nii.gz"):
        return None
    m = re.search(r"(\d+)\.nii\.gz$", base)
    return m.group(1) if m else None


def stream_member(m: dict, target: Path, retries: int = 6) -> bool:
    """Download one member directly to `target` with Range resume.

    Writes straight to the final file (no .part rename) to avoid Windows file-lock
    issues; an interrupted write leaves a partial file that the next run resumes via
    HTTP Range from `offset + current_size`.
    """
    import os
    import socket
    if target.exists() and target.stat().st_size == m["size"]:
        return True
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(60)
    try:
        for attempt in range(retries):
            if target.exists() and target.stat().st_size == m["size"]:
                return True
            got = target.stat().st_size if target.exists() else 0
            start = m["offset"] + got
            end = m["offset"] + m["size"] - 1
            if start > end:
                return False
            mode = "ab" if got > 0 else "wb"
            try:
                req = urllib.request.Request(URL, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    with target.open(mode) as f:
                        while True:
                            buf = resp.read(1024 * 1024)
                            if not buf:
                                break
                            f.write(buf)
                            got += len(buf)
                if got == m["size"]:
                    return True
            except Exception as exc:  # noqa: BLE001
                print(f"    retry {attempt + 1}/{retries} for {target.name}: {type(exc).__name__} "
                      f"({got / 1024**2:.1f} MiB)", flush=True)
                time.sleep(3.0)
        return False
    finally:
        socket.setdefaulttimeout(old_timeout)


def download_members(members: list[dict], out_dir: Path) -> None:
    todo = []
    for m in members:
        rel_out = Path(*Path(m["name"]).parts[1:])
        target = out_dir / rel_out
        target.parent.mkdir(parents=True, exist_ok=True)
        todo.append((m, target))
    total = sum(m["size"] for m, _ in todo)
    done = sum(m["size"] for m, t in todo if t.exists() and t.stat().st_size == m["size"])
    print(f"Downloading {len(todo)} members ({total / 1024**3:.2f} GiB), "
          f"already complete {done / 1024**3:.2f} GiB", flush=True)
    t0 = time.time()
    failed = 0
    for i, (m, target) in enumerate(todo, 1):
        if target.exists() and target.stat().st_size == m["size"]:
            continue
        ok = stream_member(m, target)
        if ok:
            done += m["size"]
        else:
            failed += 1
        dt = time.time() - t0
        print(f"[{i}/{len(todo)}] {target.name} "
              f"({'ok' if ok else 'FAILED'} {m['size'] / 1024**2:.1f} MiB) | "
              f"{done / 1024**3:.2f}/{total / 1024**3:.2f} GiB | "
              f"{done / 1024**2 / max(dt, 1e-6):.1f} MB/s | {dt / 60:.1f} min | failed={failed}",
              flush=True)
    print(f"Done. {failed} members failed; re-run to resume remaining.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--index", default="data/splits/msd_tar_index.json")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--case-ids", default="")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    index_path = Path(args.index)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    entries = build_index(index_path)
    labels = {_case_id(e["name"]): e for e in entries if "/labelsTr/" in e["name"] and _case_id(e["name"])}
    images = {_case_id(e["name"]): e for e in entries if "/imagesTr/" in e["name"] and _case_id(e["name"])}
    case_ids = sorted(set(labels) & set(images), key=int)
    print(f"Labelled cases: {len(case_ids)}; total imagesTr+labelsTr: "
          f"{(sum(e['size'] for e in labels.values()) + sum(e['size'] for e in images.values())) / 1024**3:.2f} GiB",
          flush=True)
    if args.index_only:
        return
    if args.case_ids:
        wanted = [c.strip() for c in args.case_ids.split(",") if c.strip()]
    else:
        wanted = case_ids[: args.max_cases] if args.max_cases > 0 else case_ids
    members = [labels[c] for c in wanted if c in labels] + [images[c] for c in wanted if c in images]
    # Order labels first (small) then images, so partial progress is useful.
    members.sort(key=lambda m: m["size"])
    download_members(members, out_dir)


if __name__ == "__main__":
    main()

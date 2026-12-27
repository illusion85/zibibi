"""Loop the fetch script until all 262 members are complete (resume-friendly)."""
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).parent / "fetch_lits_s3.py"
PYTHON = sys.executable
TARGET_TOTAL = 262  # 131 images + 131 labels


def count_complete() -> int:
    import json
    idx = json.loads((Path("data/splits/msd_tar_index.json")).read_text(encoding="utf-8"))
    want = {}
    for x in idx:
        if "imagesTr" in x["name"] or "labelsTr" in x["name"]:
            sub = "imagesTr" if "imagesTr" in x["name"] else "labelsTr"
            name = x["name"].split("/")[-1]
            if name.startswith("._"):
                continue
            want[(sub, name)] = x["size"]
    raw = Path("data/raw")
    n = 0
    for f in raw.glob("*/*.nii.gz"):
        sub = f.parent.name
        if f.stat().st_size == want.get((sub, f.name), -1):
            n += 1
    return n


def main():
    backoff = 5
    for iteration in range(1, 500):
        n = count_complete()
        print(f"\n=== iteration {iteration}: {n}/{TARGET_TOTAL} complete ===", flush=True)
        if n >= TARGET_TOTAL:
            print("All members downloaded.", flush=True)
            return
        before = n
        try:
            subprocess.run([PYTHON, str(SCRIPT)], check=False, timeout=600)
        except subprocess.TimeoutExpired:
            print("run timed out (expected); continuing", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"run error: {exc}", flush=True)
        after = count_complete()
        # If no progress, back off longer (rate-limiting window); else reset.
        if after <= before:
            print(f"no progress; backing off {backoff}s", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
        else:
            backoff = 5
            time.sleep(1)


if __name__ == "__main__":
    main()

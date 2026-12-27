"""Train E2-E5 sequentially (E1 already done), logging each to results/logs/train_<exp>.log."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PYTHON = r"C:\Users\zibiri\anaconda3\envs\layoutchunk\python.exe"
ROOT = Path(__file__).resolve().parent.parent

EXPS = ["E2", "E3", "E4", "E5"]

for exp in EXPS:
    log = ROOT / "results" / "logs" / f"train_{exp}.log"
    print(f"\n===== Starting {exp} =====", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([PYTHON, str(ROOT / "experiments" / "train_baseline.py"), "--exp", exp],
                           cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    print(f"===== {exp} exit code {r.returncode} =====", flush=True)
    if r.returncode != 0:
        print(f"{exp} FAILED, stopping", flush=True)
        break

print("ALL TRAINING DONE", flush=True)

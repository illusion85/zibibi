"""
probe_drbench.py — DR-Bench 轻量进度探针（只读，不改任何评测文件）。

原理：每个 _evaluate 条件（干净 + 10 退化 × 4 强度，共 41 轮）完成时，
      degradations/drbench.py 都会把 4436 页 GT 重写到 _drbench_tmp_gt.json，
      因此该文件的 mtime 变化次数 ≈ 已完成的轮数（首个 mtime 记为第 1 轮写入）。

输出：当前完成轮数 / 41、平均每轮耗时、预计剩余时间。

用法：
  python scripts/probe_drbench.py            # 单次采样
  python scripts/probe_drbench.py --watch 60 # 每 60 秒采样一次，Ctrl+C 退出
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "outputs" / "metrics" / "_drbench_tmp_gt.json"
RESULT = ROOT / "outputs" / "metrics" / "drbench_yolov8n_base.json"
TOTAL_CONDITIONS = 41  # 1 干净 + 10 退化 × 4 强度

# 进程启动时间戳（13:57:12 CST 启动）作为轮次 0 的参考，见 run_drbench 首轮 _evaluate
# 2026-12-24 13:57:12 +0800 = epoch 1798091832
START_EPOCH = 1798091832.0


def fmt_sec(s):
    s = int(s)
    h, m, sec = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}h{m:02d}m{sec:02d}s"


def snapshot():
    if RESULT.exists():
        # 已经出结果了
        d = json.loads(RESULT.read_text("utf-8"))
        return f"[DONE] 评测已完成，结果见 {RESULT}"
    if not GT.exists():
        return "[wait] GT 临时文件尚未生成，任务可能还在加载阶段"
    mtime = GT.stat().st_mtime
    age = time.time() - mtime
    # 估算：用进程启动到当前，除以已写 GT 的轮数，得到每轮耗时。
    # 更稳健的做法：交给调用方用两次采样间的 mtime 跳变数来推算。
    elapsed_since_start = time.time() - START_EPOCH
    return {
        "gt_mtime": time.strftime("%H:%M:%S", time.localtime(mtime)),
        "gt_age_sec": round(age, 1),
        "elapsed_since_start_sec": round(elapsed_since_start, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=0, help="周期采样秒数，0=单次")
    args = ap.parse_args()

    prev_mtime = None
    prev_t = None
    conditions_done = 0
    first = True

    while True:
        s = snapshot()
        if isinstance(s, str):
            print(s)
            if s.startswith("[DONE]") or s.startswith("[wait]"):
                # 等待状态也持续观察，直到 GT 出现或完成
                if s.startswith("[DONE]"):
                    return
                if args.watch <= 0:
                    return
        else:
            mtime = s["gt_mtime"]
            now = time.time()
            if first:
                prev_mtime = s["gt_mtime"]
                prev_t = now
                first = False
                conditions_done = 1  # 当前至少已写第 1 次 GT
                print(f"[probe] 首次采样 GT mtime={mtime}，视作第 1 轮已写入")
            else:
                if s["gt_mtime"] != prev_mtime:
                    # GT 被重写 → 完成了一个新条件
                    conditions_done += 1
                    prev_mtime = s["gt_mtime"]
                    prev_t = now
            elapsed = s["elapsed_since_start_sec"]
            per_cond = elapsed / max(conditions_done, 1)
            remain_cond = TOTAL_CONDITIONS - conditions_done
            remain = per_cond * remain_cond
            print(f"[probe] 完成约 {conditions_done}/{TOTAL_CONDITIONS} 轮 | "
                  f"已用 {fmt_sec(elapsed)} | 单轮≈{fmt_sec(per_cond)} | "
                  f"预计剩余 {fmt_sec(remain)} | GT mtime={mtime}")

        if args.watch <= 0:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()

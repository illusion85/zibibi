"""make_report_tables.py — 从真实 outputs/metrics/*.json 汇总论文表格。

严格原则：只读取已经存在的真实运行结果；不填充、不估算、不虚构任何指标。
缺失的实验在表格中以“未运行”标记，避免把计划写成已完成。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
OUT = ROOT / "outputs" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def load_all(prefix):
    return [json.loads(p.read_text("utf-8")) for p in sorted(METRICS.glob(f"{prefix}*.json"))]


def fmt(v, digits=4):
    return "未运行" if v is None else f"{float(v):.{digits}f}"


def write(name, header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    (OUT / name).write_text("\n".join(lines) + "\n", "utf-8")
    print(f"[table] {name}: {len(rows)} 行")


def main():
    # 1. 基线模型对比（YOLO + mmdet）
    rows = []
    for d in load_all("yolo_"):
        m = d.get("metrics", {})
        inn = d.get("innovations") or {}
        rows.append([
            d.get("model"), ",".join(k for k, v in inn.items() if v) or "baseline",
            f"{d.get('fraction', 1):.2f}", d.get("epochs"), d.get("imgsz"),
            fmt(m.get("box_mAP50")), fmt(m.get("box_mAP50_95")),
            fmt(m.get("seg_mAP50")), fmt(m.get("seg_mAP50_95")),
            f"{d.get('train_seconds', 0)/60:.1f} min", "results.csv / pycocotools",
        ])
    for d in load_all("mmdet_"):
        rows.append([
            d.get("model"), "baseline", f"{d.get('fraction', 1):.2f}",
            d.get("epochs"), f"{d.get('imgsz', '')}x1333",
            "见 val_evaluator 日志", "见 val_evaluator 日志",
            "见 val_evaluator 日志", "见 val_evaluator 日志",
            f"{d.get('train_seconds', 0)/60:.1f} min", "mmdet CocoMetric",
        ])
    write("T1_baseline_models.md",
          ["模型", "配置", "数据比例", "Epochs", "输入尺寸",
           "Box mAP50", "Box mAP50-95", "Mask mAP50", "Mask mAP50-95",
           "训练时间", "指标来源"], rows)

    # 2. DR-Bench 鲁棒性汇总
    dr_rows = []
    for d in load_all("drbench_"):
        rob = d.get("robustness", {})
        dr_rows.append([
            d.get("model", "?"), d.get("weights", "?"),
            d.get("n_test_pages", "?"),
            fmt(d.get("clean_map")), fmt(rob.get("avg_degraded_map")),
            fmt(rob.get("rba")), fmt(rob.get("mrd_pct")),
            fmt(rob.get("rodla_mrd")),
        ])
    write("T2_drbench_summary.md",
          ["评测标签", "权重", "测试页数", "Clean mAP", "退化平均 mAP",
           "RBA(自定义)", "mRD_pct(自定义)", "RoDLA mRD(原文)"], dr_rows)

    # 3. 跨域泛化
    cd_rows = []
    for d in load_all("cross_domain_"):
        bm = d.get("bbox_metrics", {})
        cd_rows.append([
            d.get("tag"), d.get("num_test_pages"),
            fmt(bm.get("mAP50")), fmt(bm.get("mAP")),
            d.get("predictions_kept_after_category_mapping"),
            d.get("predictions_dropped_unmapped_classes"),
            d.get("dropped_ratio"),
        ])
    write("T3_cross_domain.md",
          ["模型标签", "PubLayNet 测试页数", "Box mAP50", "Box mAP50-95",
           "映射后保留预测", "丢弃预测", "丢弃比例"], cd_rows)


if __name__ == "__main__":
    main()

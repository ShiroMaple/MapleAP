"""Offline single-frame detector comparison. Run with python -m tools.benchmark_mobs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

import numpy as np

from src.core.config import config
from src.vision.detector import _bbox_iou
from src.vision.mob_comparison import Comparison
from tools.mob_dataset import load_frames

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("left", "right", "top", "bottom")


def match(objects, predictions, threshold):
    """Descending score, one detection per annotation. Species are diagnostic only."""
    available = set(range(len(objects)))
    pairs = []
    for i in sorted(range(len(predictions)), key=lambda i: -predictions[i]["score"]):
        overlaps = [(_bbox_iou(predictions[i]["box"], objects[j]["box"]), j) for j in sorted(available)]
        iou, j = max(overlaps, default=(0, None))
        if j is not None and iou >= threshold:
            available.remove(j)
            pairs.append({"prediction": i, "truth": j, "iou": round(iou, 5)})
    return pairs


def summarize(rows):
    tp = fp = fn = negative = false_alarm = 0
    by_visibility = defaultdict(lambda: [0, 0])
    by_species = defaultdict(lambda: [0, 0])
    for row in rows:
        hits = {p["truth"] for p in row["matches"]}
        tp += len(hits)
        fp += len(row["predictions"]) - len(hits)
        fn += len(row["objects"]) - len(hits)
        if not row["objects"]:
            negative += 1
            false_alarm += bool(row["predictions"])
        for j, obj in enumerate(row["objects"]):
            for counter in (by_visibility["occluded" if obj["occluded"] else "clear"], by_species[obj["species"]]):
                counter[0] += j in hits
                counter[1] += 1
    times = [r["ms"] for r in rows]
    return dict(frames=len(rows), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                false_alarm_frames=false_alarm, negative_frames=negative,
                visibility_hits_total=dict(by_visibility), species_hits_total=dict(by_species),
                median_ms=round(median(times), 3), p95_ms=round(float(np.percentile(times, 95)), 3))


def mask_side(image, objects, side):
    """Cover one quarter of each annotated visible box. Never use predictions as labels."""
    result = image.copy()
    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        dw, dh = max(1, round((x2 - x1) / 4)), max(1, round((y2 - y1) / 4))
        l, t, r, b = {"left": (x1, y1, x1 + dw, y2), "right": (x2 - dw, y1, x2, y2),
                      "top": (x1, y1, x2, y1 + dh), "bottom": (x1, y2 - dh, x2, y2)}[side]
        result[t:b, l:r] = 114
    return result


def benchmark(frames, detector, iou, repeat, stress):
    rows = []
    for mode in detector.modes:
        detector.detect(frames[0].read(), mode)
    for frame in frames:
        image = frame.read()
        for variant in ["original", *(SIDES if stress and frame.objects else ())]:
            view = image if variant == "original" else mask_side(image, frame.objects, variant)
            for mode in detector.modes:
                times = []
                for _ in range(repeat):
                    start = perf_counter_ns()
                    predictions = detector.detect(view, mode)
                    times.append((perf_counter_ns() - start) / 1e6)
                rows.append(dict(file=frame.path.name, session=frame.session, sha256=frame.digest,
                                 split=frame.split, variant=variant, mode=mode, ms=round(median(times), 4),
                                 predictions=predictions, objects=frame.objects,
                                 matches=match(frame.objects, predictions, iou)))
    groups = defaultdict(list)
    for row in rows:
        scenario = "original" if row["variant"] == "original" else "synthetic_25pct"
        groups[(row["split"], scenario, row["mode"])].append(row)
    summary = [dict(split=k[0], scenario=k[1], mode=k[2], **summarize(v)) for k, v in groups.items()]
    return dict(summary=summary, rows=rows)


def markdown(report):
    def pct(v):
        return "—" if v is None else f"{v:.1%}"

    def hits(v):
        return "/".join(map(str, v)) if v else "—"

    info = report["identity"]
    lines = ["# 怪物识别离线基准", "",
             f"Profile `{report['profile']}` · 权重 `{info['model']}` · 输入 {info['input']} · "
             f"置信度 {info['confidence']} · 评估 IoU ≥ {report['match_iou']}", "",
             f"模型 SHA-256 `{info['model_sha256']}`", "",
             "fixture 为黑底局部图，replay 为模板校准相关原帧。只有 test 表示独立留出集。",
             "synthetic_25pct 将标注框四侧分别遮住约四分之一。可见性分组沿用原始标注。", "",
             "| 数据 | 条件 | 路径 | 帧 | TP / FP / FN | 精确率 | 召回率 | 原无遮挡命中 | 原遮挡命中 | 负帧误报 | 中位 / P95 ms |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["summary"]:
        vis = r["visibility_hits_total"]
        lines.append(f"| {r['split']} | {r['scenario']} | {r['mode']} | {r['frames']} | "
                     f"{r['tp']} / {r['fp']} / {r['fn']} | {pct(r['precision'])} | {pct(r['recall'])} | "
                     f"{hits(vis.get('clear'))} | {hits(vis.get('occluded'))} | "
                     f"{hits([r['false_alarm_frames'], r['negative_frames']] if r['negative_frames'] else None)} | "
                     f"{r['median_ms']} / {r['p95_ms']} |")
    lines += ["", f"各路径预热后每帧重复 {report['repeat']} 次，按每帧耗时中位数汇总。样本少时 P95 仅供参考。",
              "YOLO 禁用掉落物改判。v0.3 使用现有混合规则。无分母的比例用 — 表示。", ""]
    if "external" in info:
        ext = info["external"]
        lines += [f"external 为独立候选库，共 {len(ext['inventory'])} 个目录、{ext['files']} 张 PNG，"
                  f"按文件内容去重后 {ext['unique_files']} 张。本次仅测所选目录的 {ext['tested_unique']} 个不同姿态文件。"
                  f"前景采样匹配比例门槛为 {ext['settings']['min_fraction']}，与模型置信度含义不同。", ""]
    lines += ["## 按原图标注种类统计命中数", "",
              "按框重叠评估是否发现怪物。种类来自人工标注，模型只需输出 mob。", ""]
    originals = [r for r in report["summary"] if r["scenario"] == "original"]
    species = sorted({name for r in originals for name in r["species_hits_total"]})
    lines += ["| 数据 | 路径 | " + " | ".join(species) + " |", "|---|---|" + "---:|" * len(species)]
    for r in originals:
        counts = " | ".join(hits(r["species_hits_total"].get(name)) for name in species)
        lines.append(f"| {r['split']} | {r['mode']} | {counts} |")
    lines += ["", "## 原图错例", ""]
    for r in report["rows"]:
        if r["variant"] != "original":
            continue
        missed = [o["species"] for i, o in enumerate(r["objects"]) if i not in {p["truth"] for p in r["matches"]}]
        fp = len(r["predictions"]) - len(r["matches"])
        if missed or fp:
            lines.append(f"- {r['mode']} · {r['file']} · 漏检 {', '.join(missed) or '无'} · 误报 {fp}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, help="Static ONNX with names metadata, raw detection head")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--templates", type=Path, help="Optional isolated comparison of foreign poses")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "build/mob-benchmark")
    args = parser.parse_args()
    if args.repeat < 1 or not 0 < args.iou <= 1 or (args.confidence is not None and not 0 < args.confidence < 1):
        parser.error("Expected repeat >= 1, 0 < IoU <= 1 and 0 < confidence < 1")
    with tempfile.TemporaryDirectory() as tmp:
        config.user_path = str(Path(tmp) / "unused.yaml")
        profile, frames = load_frames(args.manifests)
        frames = [f for f in frames if f.split != "train"]
        if not frames:
            parser.error("No evaluation frames. Training data is excluded.")
        detector = Comparison(profile, args.model, args.confidence, args.templates)
        report = benchmark(frames, detector, args.iou, args.repeat, args.stress)
    report.update(profile=profile, identity=detector.identity, match_iou=args.iou, repeat=args.repeat)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    result = markdown(report)
    (args.out / "report.md").write_text(result, encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()

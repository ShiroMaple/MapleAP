"""Summarize a V0.10 trial directory and build HUD + attack verification sheets."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def summarize_dir(run_dir: Path, out_dir: Path | None = None, attacks_per_sheet: int = 5) -> dict:
    out_dir = out_dir or run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((run_dir / "trial.json").read_text())
    rows = data["rows"]
    start = data["start"]

    phases: Counter[str] = Counter()
    combat_reasons: Counter[str] = Counter()
    for r, s in zip(rows, rows[1:]):
        dt = s["time"] - r["time"]
        ph = r.get("phase", "startup")
        phases[ph] += dt
        if ph == "combat":
            combat_reasons[r["reason"]] += dt

    attacks = [r for r in rows if r.get("sent") == "attack"]
    supplies = [r for r in rows if r.get("sent") in ("potion_hp", "potion_mp")]
    hp_vals = [r["hp"] for r in rows if r.get("hp") is not None]
    mp_vals = [r["mp"] for r in rows if r.get("mp") is not None]

    combat_sec = phases["combat"]
    empty_sec = combat_reasons["empty"]
    summary = {
        "dir": str(run_dir),
        "stats": data["stats"],
        "phase_end": data["phase"],
        "phases_sec": {k: round(v, 3) for k, v in phases.items()},
        "combat_reasons_sec": {k: round(v, 3) for k, v in combat_reasons.items()},
        "empty_pct": round((empty_sec / combat_sec * 100.0) if combat_sec else 0.0, 2),
        "attack_count": len(attacks),
        "attack_frames": [
            {
                "frame": r["frame"],
                "sec": round((r.get("press_time") or r["time"]) - start, 3),
                "side": r.get("side"),
                "facing": r.get("facing"),
                "pos": r.get("position"),
            }
            for r in attacks
        ],
        "supply_events": [
            {
                "frame": r["frame"],
                "sec": round((r.get("press_time") or r["time"]) - start, 3),
                "sent": r["sent"],
                "hp": r.get("hp"),
                "mp": r.get("mp"),
                "stock": r.get("stock"),
            }
            for r in supplies
        ],
        "hp_range": [min(hp_vals), max(hp_vals), hp_vals[0], hp_vals[-1]] if hp_vals else None,
        "mp_range": [min(mp_vals), max(mp_vals), mp_vals[0], mp_vals[-1]] if mp_vals else None,
        "errors": data["errors"],
    }

    saved = sorted(int(p.stem) for p in run_dir.glob("*.jpg") if p.stem.isdigit())
    if saved:
        f_first = cv2.imread(str(run_dir / f"{saved[0]}.jpg"))
        f_last = cv2.imread(str(run_dir / f"{saved[-1]}.jpg"))
        if f_first is not None and f_last is not None:
            h, w = f_first.shape[:2]
            hud = np.vstack([f_first[h - 100 : h, 250 : w - 200], f_last[h - 100 : h, 250 : w - 200]])
            cv2.imwrite(str(out_dir / "hud.png"), hud)

        tiles = []
        for r in attacks:
            idx = r["frame"]
            pos = r.get("position")
            if not pos:
                continue
            cx, cy = pos
            avail = [k for k in saved if idx <= k <= idx + 8][:5]
            strip = []
            for k in avail:
                im = cv2.imread(str(run_dir / f"{k}.jpg"))
                if im is None:
                    continue
                h, w = im.shape[:2]
                x0, x1 = max(0, cx - 160), min(w, cx + 160)
                y0, y1 = max(0, cy - 150), min(h, cy + 70)
                crop = im[y0:y1, x0:x1].copy()
                cv2.putText(crop, f"f{k} {r.get('side')}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                strip.append(cv2.resize(crop, (280, 195)))
            while len(strip) < 5:
                strip.append(np.zeros((195, 280, 3), dtype=np.uint8))
            tiles.append(np.hstack(strip))

        sheets = []
        for s_idx in range(0, len(tiles), attacks_per_sheet):
            path = out_dir / f"hits_{s_idx // attacks_per_sheet + 1}.jpg"
            cv2.imwrite(str(path), np.vstack(tiles[s_idx : s_idx + attacks_per_sheet]))
            sheets.append(path.name)
        summary["hit_sheets"] = sheets
        summary["first_saved_frame"] = saved[0]
        summary["last_saved_frame"] = saved[-1]

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--per-sheet", type=int, default=5)
    args = parser.parse_args()
    summary = summarize_dir(args.run_dir, args.out, args.per_sheet)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

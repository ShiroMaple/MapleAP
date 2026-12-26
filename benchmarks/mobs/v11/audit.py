"""Audit recorded intervals against independent visual labels, never policy guesses."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .protocol import SECONDS, VERSION

LABELS = ("empty", "missed", "effective", "blocked", "unknown")


def hint(row):
    """Review queue only. Even a full scan can miss a species."""
    if row.get("phase") != "combat" or not row.get("platform") or row["action"] == "pause":
        return "uncertain"
    if row.get("eligible") or row.get("target_dx") is not None or row.get("scan_x") or row["reason"] == "distant":
        return "target"
    if row["reason"] in ("empty", "sweep"):
        return "no_target"
    return "uncertain"


def timeline(data, exists):
    start = data["start"]
    rows = data["rows"]
    gap = data["gap_sec"]
    if not isfinite(gap) or gap <= 0:
        raise ValueError("Invalid observation gap")
    result = []
    for r in rows:
        t = r["time"] - start
        if not isfinite(t) or t < 0 or (result and (t <= result[-1]["t"] or r["frame"] <= result[-1]["frame"])):
            raise ValueError("Unordered frames")
        if t >= SECONDS:
            break
        result.append(dict(t=t, frame=r["frame"], hint=hint(r), reason=r["reason"],
                           sent=r.get("pressed_action", r["sent"]), image=exists(r["frame"]), combat=r.get("phase") == "combat"))
    for i, r in enumerate(result):
        end = result[i+1]["t"] if i+1 < len(result) else (
            SECONDS if data["stats"]["stop"] == "deadline" else r["t"])
        dt = end - r["t"]
        r["dt"] = dt if dt <= gap and r["image"] and r["combat"] else 0
    return result


def review_queue(data, frames):
    """Find sustained target evidence without an attack or net movement toward it."""
    window = data["cooldown_sec"] + data["gap_sec"]
    scan_ttl = data["scan_interval"] + data["gap_sec"]
    episodes = []
    start = goal = None
    recent = last_seen = float("-inf")
    for raw, f in zip(data["rows"], frames):
        t = f["t"]
        if f["sent"] in ("attack", "potion_hp", "potion_mp"):
            recent = t
        ref = raw.get("platform")
        if (not f["dt"] or not ref or raw["action"] == "pause"
                or raw["reason"] == "cooldown" or t-recent < window):
            start = goal = None
            continue
        x = raw["world_x"]
        dx = raw.get("target_dx")
        if raw.get("scan_x") is not None:
            points = raw["scan_x"]
            if not points:
                goal = None
            else:
                dx = min((p-ref["x"] for p in points), key=abs)
        if dx is not None:
            goal, last_seen = x+dx, t
        if goal is None or t-last_seen > scan_ttl:
            start = None
            continue
        if start is None or (goal-x)*(goal-origin) < 0:
            start, origin, first = t, x, f["frame"]
        if abs(goal-x) < abs(goal-origin) and not raw["eligible"]:
            start = None
            continue
        if t-start >= window:
            if not episodes or episodes[-1]["first"] != first:
                episodes.append(dict(first=first))
            episodes[-1].update(last=f["frame"], seconds=round(t+f["dt"]-start, 3))
    return sorted(episodes, key=lambda e: -e["seconds"])


def score(data, frames, review):
    stats = data["stats"]
    by_id = {r["frame"]: i for i, r in enumerate(frames)}
    labels = {}
    for first, last, label in review.get("ranges", []):
        if label not in LABELS or first not in by_id or last not in by_id or first > last:
            raise ValueError("Invalid review range")
        for r in frames[by_id[first]:by_id[last]+1]:
            if r["frame"] in labels:
                raise ValueError("Overlapping review ranges")
            labels[r["frame"]] = label
    durations = dict.fromkeys(LABELS, 0.0)
    guesses = Counter()
    blind = 0.0
    for r in frames:
        label = labels.get(r["frame"], "unknown")
        guesses[r["hint"]] += r["dt"]
        durations[label] += r["dt"]
        if label == "missed" and r["hint"] == "no_target":
            blind += r["dt"]
    durations["unknown"] += SECONDS - sum(durations.values())
    opportunities = durations["effective"] + durations["missed"]
    live = stats["mode"] == "execute"
    full = bool(live and data.get("version") == VERSION and data.get("seconds") == SECONDS
                and data.get("settings_sha256") and stats["stop"] == "deadline" and not data["errors"]
                and frames and frames[0]["t"] <= data["gap_sec"]
                and frames[-1]["t"] >= SECONDS-data["gap_sec"]
                and all(r["combat"] and r["sent"] not in ("grab", "up", "down") for r in frames))
    attacks = {str(r["frame"]) for r in frames if r["sent"] == "attack" and live}
    outcomes = review.get("attacks", {})
    if not attacks.issuperset(outcomes) or set(outcomes.values()) - {"hit", "air", "unknown"}:
        raise ValueError("Invalid attack review")
    counts = Counter(outcomes.get(f, "unknown") for f in attacks)
    exp = review.get("exp_delta")
    if exp is not None and (type(exp) is not int or exp < 0):
        raise ValueError("Invalid EXP delta")
    clean = full and review.get("no_intervention") is True and review.get("same_platform") is True
    per_min = 60 / SECONDS
    return dict(scene=data.get("scene"), mode=stats["mode"], stop=stats["stop"],
                full_round=full, clean_round=clean, settings=data.get("settings_sha256"),
                seconds={k: round(v, 3) for k, v in durations.items()},
                review_hints_sec={k: round(v, 3) for k, v in guesses.items()},
                missed_while_no_target_sec=round(blind, 3),
                missed_pct_of_reviewed_opportunities=round(100*durations["missed"]/opportunities, 2)
                if opportunities else None,
                attacks=len(attacks), hits=counts["hit"], air=counts["air"], unresolved=counts["unknown"],
                air_pct=round(100*counts["air"]/len(attacks), 2) if attacks and not counts["unknown"] else None,
                exp_min=exp*per_min if clean and exp is not None else None,
                potion_keys_min={k: v*per_min for k, v in stats["supply"].items()} if clean else None)


def audit(root, review_path=None):
    raw = (root / "trial.json").read_bytes()
    digest = sha256(raw).hexdigest()
    data = json.loads(raw)
    frames = timeline(data, lambda n: (root / f"{n}.jpg").is_file())
    saved = root / "review.json"
    source = review_path or saved
    review = json.loads(source.read_text()) if review_path or saved.exists() else {"trial": digest}
    if review.get("trial") != digest:
        raise ValueError("Review belongs to a different recording")
    report = score(data, frames, review)
    report["trial"] = digest
    if review_path:
        saved.write_text(json.dumps(review, indent=2) + "\n")
    queue = review_queue(data, frames) if data.get("version") == VERSION else []
    report["review_queue"] = queue
    template = Path(__file__).with_name("review.html").read_text()
    payload = json.dumps([frames, review, report["mode"] == "execute", queue]).replace("<", r"\u003c")
    (root / "review.html").write_text(template.replace("/*DATA*/", payload))
    (root / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.review), indent=2, ensure_ascii=False))

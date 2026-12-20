import math


def mp_drops(rows, *, min_drop, settle_sec, max_gap) -> list[dict]:
    events = []
    cur = None
    flat = False
    prev_t = None
    prev_mp = None

    def flush():
        nonlocal cur, flat
        if cur is not None:
            drop = round(cur["start_mp"] - cur["low"], 9)
            if drop >= min_drop:
                events.append({
                    "time": cur["time"],
                    "frame": cur["frame"],
                    "end": cur["end"],
                    "drop": drop,
                })
        cur = None
        flat = False

    for row in rows:
        t = row["time"]
        mp = row.get("mp")
        if mp is None or not math.isfinite(mp):
            flush()
            prev_t = prev_mp = None
            continue
        if prev_t is None or t - prev_t > max_gap:
            flush()
        elif mp < prev_mp:
            if cur is not None and flat and t - cur["end"] >= settle_sec:
                flush()
            if cur is None:
                cur = {
                    "time": t,
                    "frame": row["frame"],
                    "end": t,
                    "start_mp": prev_mp,
                    "low": mp,
                }
            else:
                cur["end"] = t
                cur["low"] = mp
            flat = False
        elif mp > prev_mp:
            flush()
        elif cur is not None:
            flat = True
            if t - cur["end"] >= settle_sec:
                flush()
        prev_t, prev_mp = t, mp

    flush()
    return events


def schedule(cfg, pulse):
    """Each block is isolated by an observation tail after the last release."""
    train = cfg["train"]
    pairs = cfg["pairs_sec"]
    if not (0 < pulse < train["interval"] < cfg["rest_sec"] <= 4
            and 2 <= train["presses"] <= 16 and 0 < cfg["hold_sec"] <= 4
            and 1 <= len(pairs) <= 12 and all(pulse < gap <= 2 for gap in pairs)):
        raise ValueError("Invalid cast timing schedule")
    return [("hold", 1, 0., cfg["hold_sec"]),
            *(("pair", 2, gap, pulse) for gap in pairs),
            ("train", train["presses"], train["interval"], pulse)]


def play(blocks, rest, keys, key, records, clock, wait):
    """wait(deadline) also checks interlocks. Never catch up missed inputs."""
    for kind, count, gap, duration in blocks:
        block = dict(kind=kind, requested=gap, count=count, presses=[], complete=False)
        records.append(block)
        due = clock()
        for _ in range(count):
            if not wait(due):
                return
            down = clock()
            pulse = dict(down=down)
            block["presses"].append(pulse)
            try:
                keys.key_down(key)
                if not wait(down+duration):
                    return
            finally:
                keys.key_up(key)
                pulse["up"] = clock()
            due = down + gap
        if not wait(clock()+rest):
            return
        block.update(complete=True, end=clock())


def report(rows, blocks, cfg):
    events = mp_drops(rows, **cfg["mp"])
    groups = []
    for block in blocks:
        presses = block["presses"]
        if not presses:
            continue
        start = presses[0]["down"]
        end = block.get("end", rows[-1]["time"] if rows else start)
        hits = [e for e in events if start <= e["time"] < end]
        groups.append(dict(kind=block["kind"], requested=block["requested"],
                           complete=block["complete"], taps=len(presses), drops=len(hits),
                           held=[round(p["up"]-p["down"], 3) for p in presses if "up" in p],
                           input_gaps=[round(b["down"]-a["down"], 3) for a, b in zip(presses, presses[1:])],
                           frames=[e["frame"] for e in hits],
                           response_gaps=[round(b["time"]-a["time"], 3) for a, b in zip(hits, hits[1:])]))
    return dict(events=events, groups=groups)

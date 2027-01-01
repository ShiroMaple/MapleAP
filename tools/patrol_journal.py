"""Bounded-memory async JSONL shard journal for unlimited V0.15 patrol runs."""
from __future__ import annotations

from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import random
import sys
from threading import Event, Lock, Thread
from typing import Any, Callable, Iterator

# IEEE-754 finite sentinel for unbounded internal deadlines. Never persisted as a duration.
UNBOUNDED_SECONDS = sys.float_info.max
ROWS_STORAGE_FORMAT = "jsonl_shards"
DEFAULT_KEEP_RECENT = 256
DEFAULT_BATCH_SIZE = 512
DEFAULT_LATENCY_SAMPLES = 4096
DEFAULT_SHARD_DIR = "rows"
DEFAULT_STRIKE_WAIT_SEC = 2.0
_LATENCY_KEYS = ("capture_ms", "warning_ms", "detect_ms", "process_ms", "age_ms")
_BLOCKED_POLL_SEC = 0.05


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def sanitize_row(value: Any, *, sentinel: float = UNBOUNDED_SECONDS) -> Any:
    """Replace the unbounded float sentinel with None without mutating live rows.

    Genuine NaN/Infinity values are preserved so ``json.dumps(..., allow_nan=False)``
    continues to fail loudly on bugs.
    """
    if isinstance(value, float):
        return None if value == sentinel else value
    if type(value) is dict:
        changed = None
        for key, item in value.items():
            cleaned = sanitize_row(item, sentinel=sentinel)
            if cleaned is not item:
                if changed is None:
                    changed = dict(value)
                changed[key] = cleaned
        return changed if changed is not None else value
    if type(value) is list:
        changed = None
        for idx, item in enumerate(value):
            cleaned = sanitize_row(item, sentinel=sentinel)
            if cleaned is not item:
                if changed is None:
                    changed = list(value)
                changed[idx] = cleaned
        return changed if changed is not None else value
    if type(value) is tuple:
        changed = None
        for idx, item in enumerate(value):
            cleaned = sanitize_row(item, sentinel=sentinel)
            if cleaned is not item:
                if changed is None:
                    changed = list(value)
                changed[idx] = cleaned
        return tuple(changed) if changed is not None else value
    return value


class _StreamingStats:
    """Exact full-run counters and time/fps plus bounded reservoir latency stats."""

    def __init__(
        self,
        *,
        include_jump_combo: bool = False,
        include_loot: bool = False,
        latency_sample_limit: int = DEFAULT_LATENCY_SAMPLES,
        sample_seed: int = 0,
    ) -> None:
        self.include_jump_combo = bool(include_jump_combo)
        self.include_loot = bool(include_loot)
        self.latency_sample_limit = latency_sample_limit
        self._rng = random.Random(sample_seed)
        self.frames = 0
        self.actions: Counter[Any] = Counter()
        self.reasons: Counter[Any] = Counter()
        self.sent: Counter[Any] = Counter()
        self.first_time: float | None = None
        self.last_time: float | None = None
        self.jump_combo: Counter[str] = Counter()
        self._loot_sent: Counter[str] = Counter()
        self._loot_rejects: Counter[str] = Counter()
        self._loot_triggers: Counter[str] = Counter()
        self._loot_exits: Counter[str] = Counter()
        self._loot_prev_active = False
        self._lat_count: dict[str, int] = {k: 0 for k in _LATENCY_KEYS}
        self._lat_max: dict[str, float] = {}
        self._lat_samples: dict[str, list[float]] = {k: [] for k in _LATENCY_KEYS}

    def observe(self, row: dict[str, Any]) -> None:
        self.frames += 1
        if "action" in row:
            self.actions[row["action"]] += 1
        if "reason" in row:
            self.reasons[row["reason"]] += 1
        if "sent" in row:
            self.sent[row["sent"]] += 1
        ts = row.get("time")
        if _is_finite_number(ts):
            ts_f = float(ts)
            if self.first_time is None:
                self.first_time = ts_f
            self.last_time = ts_f
        for key in _LATENCY_KEYS:
            if key not in row:
                continue
            raw = row[key]
            if raw is None or not _is_finite_number(raw):
                continue
            fval = float(raw)
            count = self._lat_count[key] + 1
            self._lat_count[key] = count
            prev_max = self._lat_max.get(key)
            if prev_max is None or fval > prev_max:
                self._lat_max[key] = fval
            samples = self._lat_samples[key]
            if len(samples) < self.latency_sample_limit:
                samples.append(fval)
            else:
                pick = self._rng.randrange(count)
                if pick < self.latency_sample_limit:
                    samples[pick] = fval
        if self.include_jump_combo and row.get("jump_press_time") is not None:
            mode = "high" if row.get("throw_mode") == "high" else "normal"
            self.jump_combo[mode + "_jump"] += 1
            if row.get("attack_press_time") is not None:
                self.jump_combo[mode + "_attack"] += 1
            else:
                self.jump_combo["cancel_" + (row.get("combo_cancel_reason") or "unknown")] += 1
        if self.include_loot:
            info = row.get("stationary_loot")
            if isinstance(info, dict):
                stage = info.get("stage")
                active = stage in ("approach", "recheck", "returning")
                if active and not self._loot_prev_active and info.get("trigger"):
                    self._loot_triggers[info["trigger"]] += 1
                if not active and self._loot_prev_active and info.get("exit_reason"):
                    self._loot_exits[info["exit_reason"]] += 1
                self._loot_prev_active = active
            action_sent = row.get("sent")
            if isinstance(action_sent, str) and action_sent.startswith(
                ("loot_approach_", "loot_return_", "loot_pick")
            ):
                self._loot_sent[action_sent] += 1
            if row.get("loot_reject_reason"):
                self._loot_rejects[str(row["loot_reject_reason"])] += 1

    def build(self) -> tuple[dict[str, Any], dict[Any, int]]:
        import numpy as np

        results: dict[str, Any] = {
            "frames": self.frames,
            "actions": dict(self.actions),
            "reasons": dict(self.reasons),
        }
        if self.first_time is not None and self.last_time is not None:
            results["first_time"] = self.first_time
            results["last_time"] = self.last_time
            if self.frames > 1:
                elapsed = self.last_time - self.first_time
                results["elapsed_sec"] = round(max(0.0, elapsed), 3)
                if elapsed > 0:
                    results["fps"] = round((self.frames - 1) / elapsed, 2)
        metrics: dict[str, dict[str, Any]] = {}
        for key in _LATENCY_KEYS:
            count = self._lat_count[key]
            if count <= 0:
                continue
            samples = self._lat_samples[key]
            med, p95 = np.percentile(samples, [50, 95]).round(2)
            results[key] = {
                "median": float(med),
                "p95": float(p95),
                "max": round(float(self._lat_max[key]), 2),
            }
            metrics[key] = {
                "count": count,
                "sampled": len(samples),
                "exact": count <= self.latency_sample_limit,
            }
        results["latency_sampling"] = {
            "method": "reservoir_algorithm_r_with_exact_max",
            "max_samples": self.latency_sample_limit,
            "metrics": metrics,
        }
        if self.include_jump_combo:
            results["jump_combo"] = dict(self.jump_combo)
        if self.include_loot:
            results["stationary_loot"] = {
                "sent": dict(self._loot_sent),
                "rejects": dict(self._loot_rejects),
                "triggers": dict(self._loot_triggers),
                "exits": dict(self._loot_exits),
            }
        return results, dict(self.sent)


class PatrolJournal:
    """Drop-in ``loop.rows`` sink that asynchronously writes stabilized rows to JSONL shards.

    - ``append()`` is O(1) and never performs disk I/O or JSON serialization.
    - Rows remain in ``_pending`` until older than ``keep_recent`` and unpinned from
      executor (``latest``, ``processing``, active ``press_row`` while held), in-flight
      execution (``execute_at`` without ``execute_done``), and pending ``strike_samples``.
    - ``reversed(journal)`` yields recent in-memory rows and falls back to the last
      confirmed flushed attack row so ``exit_hide`` always sees the latest attack time.
    """

    def __init__(
        self,
        output_dir: Path | str,
        *,
        keep_recent: int = DEFAULT_KEEP_RECENT,
        batch_size: int = DEFAULT_BATCH_SIZE,
        executor: Any = None,
        strike_samples: Any = None,
        include_jump_combo: bool = False,
        include_loot: bool = False,
        on_error: Callable[[Exception], Any] | None = None,
        latency_sample_limit: int = DEFAULT_LATENCY_SAMPLES,
        sentinel: float = UNBOUNDED_SECONDS,
        sample_seed: int = 0,
        shard_dir_name: str = DEFAULT_SHARD_DIR,
        strike_wait_sec: float = DEFAULT_STRIKE_WAIT_SEC,
    ) -> None:
        if type(keep_recent) is not int or keep_recent < 1:
            raise ValueError("keep_recent must be a positive integer")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(latency_sample_limit) is not int or latency_sample_limit < 1:
            raise ValueError("latency_sample_limit must be a positive integer")
        if not _is_finite_number(strike_wait_sec) or float(strike_wait_sec) < 0:
            raise ValueError("strike_wait_sec must be a non-negative finite number")
        if not shard_dir_name or Path(shard_dir_name).is_absolute() or ".." in Path(shard_dir_name).parts:
            raise ValueError("shard_dir_name must be a safe relative directory name")

        self.output_dir = Path(output_dir)
        self.keep_recent = keep_recent
        self.batch_size = batch_size
        self._executor = executor
        self._strike_samples = strike_samples
        self._on_error = on_error
        self.sentinel = float(sentinel)
        self.shard_dir_name = shard_dir_name
        self.strike_wait_sec = float(strike_wait_sec)

        self._lock = Lock()
        self._stats_lock = Lock()
        self._wake = Event()
        self._pending: deque[dict[str, Any]] = deque()
        # Leave room for several writes or a long-lived movement lease. Never
        # block the scene thread on disk or let a stuck writer consume all RAM.
        self._pending_limit = keep_recent + max(4096, 8 * batch_size)
        self._total_appended = 0
        self._flushed_count = 0
        self._dropped_rows = 0
        self._in_flight_count = 0
        self._next_shard = 1
        self._shards: list[dict[str, Any]] = []
        self._last_attack_row: dict[str, Any] | None = None
        self._errors: list[str] = []
        self._started = False
        self._closing = False
        self._closed = False
        self._failed = False
        self._timed_out = False
        self._thread: Thread | None = None
        self._stats = _StreamingStats(
            include_jump_combo=include_jump_combo,
            include_loot=include_loot,
            latency_sample_limit=latency_sample_limit,
            sample_seed=sample_seed,
        )
        self._final_stats: dict[str, Any] | None = None
        self._final_sent: dict[Any, int] | None = None
        self._final_shards: list[dict[str, Any]] | None = None
        self._final_meta: dict[str, Any] | None = None

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._failed

    @property
    def errors(self) -> list[str]:
        with self._lock:
            return list(self._errors)

    @property
    def shards(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._final_shards is not None:
                return list(self._final_shards)
            return list(self._shards)

    @property
    def stats(self) -> dict[str, Any]:
        if self._final_stats is not None:
            return dict(self._final_stats)
        with self._stats_lock:
            stats, _ = self._stats.build()
        return stats

    @property
    def sent(self) -> dict[Any, int]:
        if self._final_sent is not None:
            return dict(self._final_sent)
        with self._stats_lock:
            _, sent = self._stats.build()
        return sent

    def start(self) -> None:
        with self._lock:
            if self._started or self._closing or self._closed or self._failed:
                return
            self._started = True
            self._thread = Thread(target=self._run_writer, name="PatrolJournalWriter", daemon=True)
            self._thread.start()

    def _remember_attack_locked(self, row: Any) -> None:
        if (
            isinstance(row, dict)
            and (row.get("pressed_action") == "attack" or row.get("sent") == "attack")
            and _is_finite_number(row.get("press_time"))
        ):
            self._last_attack_row = {
                "pressed_action": row.get("pressed_action"),
                "sent": row.get("sent"),
                "press_time": float(row["press_time"]),
            }

    def append(self, row: dict[str, Any]) -> None:
        overflow: list[dict[str, Any]] = []
        should_start = False
        stalled = False
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot append to a closed PatrolJournal")
            self._pending.append(row)
            self._total_appended += 1
            if not self._failed and len(self._pending) > self._pending_limit:
                stalled = True
            elif self._failed:
                limit = self.keep_recent + self.batch_size
                while len(self._pending) > limit:
                    old = self._pending.popleft()
                    self._remember_attack_locked(old)
                    self._dropped_rows += 1
                    overflow.append(old)
            elif len(self._pending) >= self.keep_recent + self.batch_size:
                if not self._started and not self._closing:
                    should_start = True
                self._wake.set()
        if stalled:
            self._record_error(BufferError("Patrol journal writer fell behind"), notify=True)
        if overflow:
            with self._stats_lock:
                for old in overflow:
                    self._stats.observe(old)
        if should_start:
            self.start()

    def __len__(self) -> int:
        with self._lock:
            return self._total_appended

    def __reversed__(self) -> Iterator[dict[str, Any]]:
        with self._lock:
            snapshot = list(reversed(self._pending))
            fallback = dict(self._last_attack_row) if self._last_attack_row is not None else None
        saw_valid_attack = False
        for row in snapshot:
            if (
                isinstance(row, dict)
                and (row.get("pressed_action") == "attack" or row.get("sent") == "attack")
                and _is_finite_number(row.get("press_time"))
            ):
                saw_valid_attack = True
            yield row
        if not saw_valid_attack and fallback is not None:
            yield fallback

    def rebind(self, executor):
        """Called between segments, after all former input writers have joined."""
        self._executor = executor

    def _pin_snapshot(self) -> tuple[Any, Any, Any, set[int]] | None:
        ex = self._executor
        if ex is not None:
            held = getattr(ex, "held", None)
            pinned_press = getattr(ex, "press_row", None) if held is not None else None
            pinned_proc = getattr(ex, "processing", None)
            if isinstance(pinned_proc, dict) and "execute_done" in pinned_proc:
                # Early returns leave processing pointing at a completed row.
                # An active movement lease is tracked separately by press_row.
                pinned_proc = None
            pinned_latest = getattr(ex, "latest", None)
        else:
            pinned_press = pinned_proc = pinned_latest = None
        strike_ids: set[int] = set()
        strikes = self._strike_samples
        if strikes is not None:
            try:
                for item in list(strikes):
                    if isinstance(item, tuple) and item:
                        strike_ids.add(id(item[0]))
            except RuntimeError:
                return None
        return pinned_press, pinned_proc, pinned_latest, strike_ids

    def _is_pinned(
        self,
        row: dict[str, Any],
        pins: tuple[Any, Any, Any, set[int]],
        newest_time: Any,
    ) -> bool:
        pinned_press, pinned_proc, pinned_latest, strike_ids = pins
        if row is pinned_press or row is pinned_proc or row is pinned_latest:
            return True
        if "execute_at" in row and "execute_done" not in row:
            return True
        if id(row) in strike_ids:
            return True
        if self._strike_samples is not None and self.strike_wait_sec > 0:
            if (
                (row.get("attack_press_time") is not None or row.get("sent") == "attack")
                and "samples" not in row
            ):
                rt = row.get("time")
                if _is_finite_number(rt) and _is_finite_number(newest_time):
                    if float(newest_time) - float(rt) < self.strike_wait_sec:
                        return True
        return False

    def _select_batch(self, *, final: bool) -> list[dict[str, Any]]:
        pins = None if final else self._pin_snapshot()
        if not final and pins is None:
            return []
        with self._lock:
            pending_len = len(self._pending)
            if pending_len == 0:
                return []
            if not final and pending_len <= self.keep_recent:
                return []
            limit = min(self.batch_size, pending_len if final else pending_len - self.keep_recent)
            if final:
                take = limit
            else:
                newest_time = self._pending[-1].get("time")
                take = 0
                while take < limit:
                    if self._is_pinned(self._pending[take], pins, newest_time):
                        break
                    take += 1
            if take == 0:
                return []
            batch: list[dict[str, Any]] = []
            for _ in range(take):
                row = self._pending.popleft()
                self._remember_attack_locked(row)
                batch.append(row)
            self._in_flight_count += len(batch)
            return batch

    def _write_shard(self, shard_index: int, batch: list[dict[str, Any]]) -> dict[str, Any]:
        shard_dir = self.output_dir / self.shard_dir_name
        shard_dir.mkdir(parents=True, exist_ok=True)
        name = f"part-{shard_index:06d}.jsonl"
        rel = f"{self.shard_dir_name}/{name}"
        final_path = shard_dir / name
        tmp_path = shard_dir / f".{name}.tmp"
        try:
            with tmp_path.open("w", encoding="utf8") as fh:
                for row in batch:
                    cleaned = sanitize_row(row, sentinel=self.sentinel)
                    fh.write(json.dumps(cleaned, allow_nan=False, separators=(",", ":")))
                    fh.write("\n")
                fh.flush()
            os.replace(tmp_path, final_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return {
            "file": rel,
            "count": len(batch),
            "first_frame": batch[0].get("frame"),
            "last_frame": batch[-1].get("frame"),
        }

    def _record_error(self, exc: Exception, *, notify: bool) -> str:
        msg = f"journal_error:{exc!r}"
        with self._lock:
            self._failed = True
            if msg not in self._errors:
                self._errors.append(msg)
        if notify and self._on_error is not None:
            try:
                self._on_error(exc)
            except Exception as cb_exc:
                cb_msg = f"journal_callback_error:{cb_exc!r}"
                with self._lock:
                    if cb_msg not in self._errors:
                        self._errors.append(cb_msg)
        return msg

    def _flush_once(self, *, final: bool) -> bool:
        batch = self._select_batch(final=final)
        if not batch:
            return False
        with self._lock:
            shard_index = self._next_shard
        try:
            entry = self._write_shard(shard_index, batch)
        except Exception as exc:
            with self._lock:
                self._in_flight_count -= len(batch)
                self._dropped_rows += len(batch)
            self._record_error(exc, notify=True)
            with self._stats_lock:
                for row in batch:
                    self._stats.observe(row)
            return False
        with self._lock:
            self._in_flight_count -= len(batch)
            self._flushed_count += len(batch)
            self._shards.append(entry)
            self._next_shard += 1
        with self._stats_lock:
            for row in batch:
                self._stats.observe(row)
        return True

    def _run_writer(self) -> None:
        blocked = False
        while True:
            with self._lock:
                if self._closing or self._failed:
                    return
                should_try = len(self._pending) >= self.keep_recent + self.batch_size
                if not should_try:
                    blocked = False
                self._wake.clear()
            if should_try:
                if self._flush_once(final=False):
                    blocked = False
                    continue
                blocked = True
            if blocked:
                self._wake.wait(timeout=_BLOCKED_POLL_SEC)
            else:
                self._wake.wait()

    def finish(self, *, join_timeout: float = 10.0) -> dict[str, Any]:
        with self._lock:
            if self._closed and self._final_meta is not None:
                return dict(self._final_meta)
            self._closing = True
            thread = self._thread
            self._wake.set()
        if thread is not None:
            thread.join(timeout=join_timeout)
            if thread.is_alive():
                self._record_error(
                    TimeoutError("journal writer thread did not exit in time"),
                    notify=False,
                )
                with self._lock:
                    self._timed_out = True
                    self._closed = True
                    with self._stats_lock:
                        stats, sent = self._stats.build()
                    meta = {
                        "format": ROWS_STORAGE_FORMAT,
                        "directory": self.shard_dir_name,
                        "shard_count": len(self._shards),
                        "total_rows": self._total_appended,
                        "persisted_rows": self._flushed_count,
                        "dropped_rows": self._dropped_rows,
                        "pending_rows": len(self._pending) + self._in_flight_count,
                        "keep_recent": self.keep_recent,
                        "batch_size": self.batch_size,
                        "timed_out": True,
                        "errors": list(self._errors),
                        "latency_sampling": stats["latency_sampling"],
                    }
                    self._final_stats = stats
                    self._final_sent = sent
                    self._final_shards = list(self._shards)
                    self._final_meta = meta
                    return dict(meta)

        if not self.failed:
            while self._flush_once(final=True):
                pass
        if self.failed:
            leftover: list[dict[str, Any]] = []
            with self._lock:
                while self._pending:
                    row = self._pending.popleft()
                    self._remember_attack_locked(row)
                    leftover.append(row)
                self._dropped_rows += len(leftover)
            if leftover:
                with self._stats_lock:
                    for row in leftover:
                        self._stats.observe(row)

        with self._stats_lock:
            stats, sent = self._stats.build()
        with self._lock:
            meta = {
                "format": ROWS_STORAGE_FORMAT,
                "directory": self.shard_dir_name,
                "shard_count": len(self._shards),
                "total_rows": self._total_appended,
                "persisted_rows": self._flushed_count,
                "dropped_rows": self._dropped_rows,
                "pending_rows": len(self._pending),
                "keep_recent": self.keep_recent,
                "batch_size": self.batch_size,
                "errors": list(self._errors),
                "latency_sampling": stats["latency_sampling"],
            }
            self._final_stats = stats
            self._final_sent = sent
            self._final_shards = list(self._shards)
            self._final_meta = meta
            self._closed = True
            return dict(meta)


def iter_trial_rows(
    source: Path | str | dict[str, Any],
    *,
    base_dir: Path | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream rows from either a legacy inline ``trial.json`` or a sharded unlimited run."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = json.loads(path.read_text(encoding="utf8"), parse_constant=_reject_json_constant)
        resolved_base = Path(base_dir).resolve() if base_dir is not None else path.parent.resolve()
    elif isinstance(source, dict):
        data = source
        resolved_base = Path(base_dir).resolve() if base_dir is not None else None
    else:
        raise TypeError(f"Unsupported trial source: {type(source).__name__}")

    if not isinstance(data, dict):
        raise ValueError("trial.json root must be a JSON object")

    is_sharded = data.get("rows_storage") == ROWS_STORAGE_FORMAT or "row_shards" in data
    if not is_sharded:
        rows = data.get("rows")
        if rows is None:
            return
        if not isinstance(rows, list):
            raise ValueError("trial.json rows must be a list")
        yield from rows
        return

    shards = data.get("row_shards")
    if not isinstance(shards, list):
        raise ValueError("trial.json row_shards must be a list")
    if shards and resolved_base is None:
        raise ValueError("base_dir is required when reading sharded rows from a dict")

    total = 0
    for idx, entry in enumerate(shards):
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
            raise ValueError(f"Invalid row_shards entry at index {idx}")
        rel = Path(entry["file"])
        if rel.is_absolute():
            raise ValueError(f"Shard path must be relative: {entry['file']}")
        shard_path = (resolved_base / rel).resolve()
        try:
            shard_path.relative_to(resolved_base)
        except ValueError as exc:
            raise ValueError(f"Shard path escapes base directory: {entry['file']}") from exc
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing row shard: {shard_path}")
        count = 0
        with shard_path.open("r", encoding="utf8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line, parse_constant=_reject_json_constant)
                count += 1
                total += 1
                yield row
        expected_count = entry.get("count")
        if expected_count is not None and count != expected_count:
            raise ValueError(
                f"Shard {entry['file']} row count mismatch: expected {expected_count}, got {count}"
            )

    expected_total = data.get("row_count")
    if expected_total is not None and total != expected_total:
        raise ValueError(f"Total sharded row count mismatch: expected {expected_total}, got {total}")

    tail = data.get("rows") or ()
    if not isinstance(tail, (list, tuple)):
        raise ValueError("trial.json inline tail rows must be a sequence")
    yield from tail


def load_trial_rows(
    source: Path | str | dict[str, Any],
    *,
    base_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load all rows from either a legacy inline or sharded ``trial.json``."""
    return list(iter_trial_rows(source, base_dir=base_dir))

"""Transactional, client-local maps with optional names derived from archived title crops."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import sqlite3
from threading import local
import time

from src.core.map_frames import check_id, decode_mosaic, decode_title, encode_mosaic, encode_title

_SCHEMA = """
CREATE TABLE IF NOT EXISTS survey(
    map_id TEXT PRIMARY KEY,
    alias TEXT NOT NULL DEFAULT '',
    paused INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 0,
    active INTEGER,
    backup INTEGER,
    title BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS map_names(
    map_id TEXT PRIMARY KEY REFERENCES survey(map_id) ON DELETE CASCADE,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS canvas(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    coverage REAL NOT NULL,
    updated REAL NOT NULL,
    data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS routes(
    canvas_id INTEGER NOT NULL REFERENCES canvas(id) ON DELETE CASCADE,
    owner TEXT NOT NULL,
    mode TEXT NOT NULL,
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY(canvas_id, owner, mode)
);
"""


class MapStore:
    def __init__(self, root, client, cfg):
        self.cfg = cfg
        self.base = Path(root).resolve()
        self.path = self.base / "config" / "maps" / "survey" / (client + ".sqlite3")
        self._ready = False
        self._local = local()

    @contextmanager
    def collecting(self):
        """Reuse the background writer only on its owner thread. UI reads stay separate."""
        self._local.collecting = True
        try:
            yield
        finally:
            self._local.collecting = False
            self._release()

    def _release(self):
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            self._local.conn = None
            conn.close()

    @contextmanager
    def _connection(self, write=False):
        if self.path.resolve() != self.path or not self.path.is_relative_to(self.base):
            raise ValueError("Invalid map library path")
        background = getattr(self._local, "collecting", False)
        try:
            conn = getattr(self._local, "conn", None)
            if conn is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = self._local.conn = sqlite3.connect(self.path, timeout=0.15)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA trusted_schema=OFF")
                conn.execute("PRAGMA foreign_keys=ON")
                if background:
                    # Coalesce flushes for replaceable observations. Explicit user
                    # operations still use SQLite's full durability on the UI connection.
                    conn.execute("PRAGMA synchronous=NORMAL")
                if not self._ready:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "COMMIT;")
                    self._ready = True
            with conn:
                if write:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
        except sqlite3.Error as exc:
            self._release()
            self._ready = False
            raise OSError("Cannot access the map library") from exc
        finally:
            if not background:
                self._release()

    def maps(self):
        if not self.path.is_file():
            return []
        with self._connection() as db:
            rows = db.execute("""
                SELECT m.map_id, m.alias, m.paused, m.backup IS NOT NULL AS can_restore,
                       COALESCE(c.width,0) AS width, COALESCE(c.height,0) AS height,
                       COALESCE(c.coverage,0) AS coverage, COALESCE(c.updated,0) AS updated_at,
                       m.title, COALESCE(n.name, '') AS auto_name
                FROM survey m LEFT JOIN canvas c ON m.active=c.id
                LEFT JOIN map_names n ON n.map_id=m.map_id
                ORDER BY updated_at DESC, m.map_id
            """)
            return [dict(dict(row), title=decode_title(row["title"]), paused=bool(row["paused"]),
                         can_restore=bool(row["can_restore"])) for row in rows]

    def unnamed_title(self, key):
        """Fetch at most one native strip. Release SQLite before running OCR."""
        with self._connection() as db:
            row = db.execute("""SELECT title FROM survey m LEFT JOIN map_names n ON n.map_id=m.map_id
                                WHERE m.map_id=? AND n.map_id IS NULL""", (check_id(key),)).fetchone()
        return decode_title(row[0]) if row else None

    def save_name(self, key, name):
        """A display label never changes a user's alias, map generation or annotations."""
        if not isinstance(name, str) or not name.strip() or len(name) > 96 or not name.isprintable():
            raise ValueError("Invalid map name")
        with self._connection(True) as db:
            db.execute("""INSERT OR IGNORE INTO map_names(map_id, name)
                          SELECT map_id,? FROM survey WHERE map_id=?""", (name.strip(), check_id(key)))

    def read(self, key):
        check_id(key)
        if not self.path.is_file():
            return 0, False, None
        with self._connection() as db:
            row = db.execute("""SELECT m.revision,m.paused,c.data FROM survey m
                                LEFT JOIN canvas c ON m.active=c.id WHERE map_id=?""", (key,)).fetchone()
        if row is None:
            return 0, False, None
        return row[0], bool(row[1]), decode_mosaic(row[2], self.cfg) if row[2] is not None else None

    def route_snapshot(self, key):
        """Freeze one map generation for an editor or a run. Pausing only stops capture."""
        check_id(key)
        if not self.path.is_file():
            return None
        if self.path.resolve() != self.path or not self.path.is_relative_to(self.base):
            raise ValueError("Invalid map library path")
        from contextlib import closing
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=0.15)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                row = db.execute("""SELECT m.active,m.alias,c.data FROM survey m
                                    LEFT JOIN canvas c ON m.active=c.id WHERE map_id=?""", (key,)).fetchone()
                # A read-only editor may be the first caller to open an older library.
                if row and not row[1] and db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='map_names'").fetchone():
                    name = db.execute("SELECT name FROM map_names WHERE map_id=?", (key,)).fetchone()
                    if name:
                        row = (row[0], name[0], row[2])
        except sqlite3.Error as exc:
            raise ValueError("地图库无法读取，请检查地图管理。") from exc
        if row is None:
            return None
        if row[0] is None or row[2] is None:
            raise ValueError("地图正在重建。请先恢复采集并获取画面，或撤销重建。")
        return decode_mosaic(row[2], self.cfg), row[0], row[1]

    def _route(self, db, key, canvas_id, owner, mode):
        row = db.execute("""SELECT m.active,r.revision,r.payload FROM survey m
                            LEFT JOIN routes r ON r.canvas_id=m.active AND r.owner=? AND r.mode=?
                            WHERE m.map_id=?""", (owner, mode, check_id(key))).fetchone()
        if row is None or row[0] != canvas_id:
            raise ValueError("地图已重建，请退出标注后重新获取画面。")
        return row[1] or 0, row[2]

    def load_route(self, key, canvas_id, owner, mode):
        with self._connection() as db:
            revision, raw = self._route(db, key, canvas_id, owner, mode)
        if raw is None:
            return 0, None
        if not isinstance(raw, str) or len(raw) > 524288:
            raise ValueError("巡航标注异常。")
        return revision, json.loads(raw)

    def save_route(self, key, canvas_id, owner, mode, revision, data, *, check=None):
        """Only replace marks reviewed on this canvas. Pixel growth preserves its id."""
        payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
        if len(payload) > 524288:
            raise ValueError("本图标注过多，请先核对已有标注。")
        with self._connection(True) as db:
            current, _ = self._route(db, key, canvas_id, owner, mode)
            if current != revision:
                raise ValueError("该标注已更新，请关闭后重新打开。")
            if check:
                check()
            db.execute("INSERT OR REPLACE INTO routes VALUES (?,?,?,?,?)",
                       (canvas_id, owner, mode, revision+1, payload))
        return revision + 1

    def state(self, key):
        if not self.path.is_file():
            return 0, False
        with self._connection() as db:
            row = db.execute("SELECT revision,paused FROM survey WHERE map_id=?", (check_id(key),)).fetchone()
        return (row[0], bool(row[1])) if row else (0, False)

    def save(self, sample, atlas, revision):
        """Reject stale writers after a pause, a rebuild, or a concurrent desktop edit."""
        key = check_id(sample.map_id)
        h, w = atlas.known.shape
        coverage = float(atlas.known.mean())
        if not math.isfinite(coverage) or coverage <= 0:
            raise ValueError("Empty terrain")
        payload = encode_mosaic(atlas)
        with self._connection(True) as db:
            row = db.execute("SELECT active,revision,paused FROM survey WHERE map_id=?", (key,)).fetchone()
            if row is None:
                if revision != 0:
                    return False
                db.execute("INSERT INTO survey(map_id,title) VALUES(?,?)", (key, encode_title(sample.title)))
            elif row["paused"] or row["revision"] != revision:
                return False
            params = (w, h, coverage, time.time(), payload)
            if row is not None and row["active"] is not None:
                db.execute("UPDATE canvas SET width=?,height=?,coverage=?,updated=?,data=? WHERE id=?",
                           (*params, row["active"]))
                active = row["active"]
            else:
                active = db.execute("INSERT INTO canvas(width,height,coverage,updated,data) VALUES(?,?,?,?,?)",
                                    params).lastrowid
            db.execute("UPDATE survey SET active=?,revision=revision+1 WHERE map_id=?", (active, key))
        return True

    def change(self, key, action, value=None):
        with self._connection(True) as db:
            row = db.execute("SELECT * FROM survey WHERE map_id=?", (check_id(key),)).fetchone()
            if row is None:
                raise ValueError("Unknown map")
            if action == "alias":
                if not isinstance(value, str) or len(value) > 40 or (value and not value.isprintable()):
                    raise ValueError("Invalid map alias")
                db.execute("UPDATE survey SET alias=? WHERE map_id=?", (value.strip(), key))
            elif action == "paused":
                db.execute("UPDATE survey SET paused=?,revision=revision+1 WHERE map_id=?", (int(bool(value)), key))
            elif action == "rebuild":
                if row["active"] is None:
                    return
                db.execute("DELETE FROM canvas WHERE id=?", (row["backup"],))
                db.execute("""UPDATE survey SET backup=active,active=NULL,revision=revision+1
                              WHERE map_id=?""", (key,))
            elif action == "restore" and row["backup"] is not None:
                db.execute("DELETE FROM canvas WHERE id=?", (row["active"],))
                db.execute("""UPDATE survey SET active=backup,backup=NULL,revision=revision+1
                              WHERE map_id=?""", (key,))
            else:
                raise ValueError("Unavailable map operation")

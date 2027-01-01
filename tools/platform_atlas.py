#!/usr/bin/env python3
"""Offline CLI and standalone HTML annotator generator for PlatformAtlas.

Subcommands:
    stitch  Stitch overlapping same-resolution screenshots/frames into a canvas PNG + JSON.
    html    Generate a self-contained offline HTML interactive annotator (no GUI deps).
    check   Validate an exported atlas JSON, check landmark uniqueness, and test sample frames.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.scene.platform_atlas import (  # noqa: E402
    SCHEMA_VERSION,
    PlatformAtlas,
    encode_png_b64,
    load_atlas_config,
    stitch_horizontal_frames,
)


def _parse_size_arg(text: str) -> tuple[int, int]:
    parts = text.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"Expected WIDTHxHEIGHT, got {text!r}")
    w, h = int(parts[0].strip()), int(parts[1].strip())
    if w <= 0 or h <= 0:
        raise ValueError(f"Size must be positive, got {(w, h)}")
    return (w, h)


def _resolve_images(args: argparse.Namespace) -> tuple[list[np.ndarray], list[str]]:
    paths: list[Path] = []
    ids: list[str] = []
    if getattr(args, "images", None):
        for item in args.images:
            p = Path(item)
            paths.append(p)
            ids.append(p.stem)
    elif getattr(args, "record_dir", None) and getattr(args, "frames", None):
        rec_dir = Path(args.record_dir)
        for token in args.frames.split(","):
            fid = token.strip()
            if not fid:
                continue
            p = rec_dir / f"{fid}.jpg"
            if not p.is_file():
                p = rec_dir / f"{fid}.png"
            paths.append(p)
            ids.append(fid)
    else:
        raise ValueError("Specify --images or both --record-dir and --frames")

    if not paths:
        raise ValueError("No input images specified")
    # Disambiguate duplicate stems if images come from multiple directories.
    if len(set(ids)) != len(ids):
        ids = [f"{p.parent.name}_{p.stem}" for p in paths]
    if len(set(ids)) != len(ids):
        ids = [f"{i}_{p.stem}" for i, p in enumerate(paths)]

    imgs: list[np.ndarray] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")
        buf = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image: {p}")
        imgs.append(img)
    return imgs, ids


def _load_image_file(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def build_annotator_html(
    canvas_bgr: np.ndarray,
    *,
    map_id: str,
    profile: str,
    size: tuple[int, int],
    frames: Sequence[dict[str, Any]] = (),
    initial_atlas: dict[str, Any] | None = None,
) -> str:
    """Build a single self-contained offline HTML annotator (zero external deps)."""
    if not map_id.strip():
        raise ValueError("map_id must be non-empty")
    if not profile.strip():
        raise ValueError("profile must be non-empty")
    ch, cw = canvas_bgr.shape[:2]
    w, h = int(size[0]), int(size[1])
    if cw < w or ch < h:
        raise ValueError(f"Canvas {(cw, ch)} must be >= frame size {(w, h)}")

    seed_data = {
        "schema_version": SCHEMA_VERSION,
        "map_id": map_id.strip(),
        "profile": profile.strip(),
        "size": [w, h],
        "canvas_size": [int(cw), int(ch)],
        "frames": list(frames),
        "landmarks": [],
        "platforms": [],
        "links": [],
    }
    if initial_atlas is not None:
        if initial_atlas.get("profile") != profile.strip():
            raise ValueError("initial_atlas profile mismatch")
        if list(initial_atlas.get("size", [])) != [w, h]:
            raise ValueError("initial_atlas size mismatch")
        if list(initial_atlas.get("canvas_size", [])) != [int(cw), int(ch)]:
            raise ValueError("initial_atlas canvas_size mismatch")
        seed_data["landmarks"] = [
            {k: lm[k] for k in ("id", "x", "y", "w", "h", "template_b64") if k in lm}
            for lm in initial_atlas.get("landmarks", [])
        ]
        seed_data["platforms"] = [dict(p) for p in initial_atlas.get("platforms", [])]
        seed_data["links"] = [dict(k) for k in initial_atlas.get("links", [])]

    img_b64 = encode_png_b64(canvas_bgr)
    payload_json = json.dumps(seed_data, ensure_ascii=False).replace("</", "<\\/")
    title_esc = html_lib.escape(f"PlatformAtlas - {map_id.strip()} ({profile.strip()})")

    return _HTML_TEMPLATE.replace("__TITLE__", title_esc).replace("__PAYLOAD__", payload_json).replace("__IMAGE_B64__", img_b64)


def _cmd_stitch(args: argparse.Namespace) -> int:
    cfg = load_atlas_config(args.profile, config_path=args.config)
    imgs, ids = _resolve_images(args)
    stitched = stitch_horizontal_frames(imgs, cfg["stitch"], frame_ids=ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canvas_path = out_dir / "canvas.png"
    ok, buf = cv2.imencode(".png", stitched["canvas"])
    if not ok:
        raise RuntimeError("Failed to encode stitched canvas PNG")
    canvas_path.write_bytes(buf.tobytes())
    meta = {
        "schema_version": SCHEMA_VERSION,
        "map_id": args.map_id,
        "profile": args.profile,
        "size": stitched["size"],
        "canvas_size": stitched["canvas_size"],
        "frames": stitched["frames"],
        "canvas": canvas_path.name,
    }
    meta_path = out_dir / "stitch.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"stitched {len(imgs)} frames -> {canvas_path} ({stitched['canvas_size'][0]}x{stitched['canvas_size'][1]})")
    for f in stitched["frames"]:
        print(f"  frame {f['id']}: offset={f['offset']} anchors={f['anchor_count']} score={f['score']:.3f} ref={f['matched_to']}")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_text = build_annotator_html(
            stitched["canvas"],
            map_id=args.map_id,
            profile=args.profile,
            size=tuple(stitched["size"]),
            frames=stitched["frames"],
        )
        html_path.write_text(html_text, encoding="utf-8")
        print(f"wrote annotator HTML -> {html_path}")
    return 0


def _cmd_html(args: argparse.Namespace) -> int:
    initial_atlas: dict[str, Any] | None = None
    if args.atlas:
        initial_atlas = json.loads(Path(args.atlas).read_text(encoding="utf-8"))
    if args.image:
        canvas = _load_image_file(Path(args.image))
        if args.profile == "classic_cn" and args.map_id == "auto":
            from src.core.config import config
            from tools.classic_atlas import reference

            if args.stitch_meta:
                raise ValueError("国服自动识别地图编号须使用单张原始截图。")
            canvas, args.map_id = reference(config.profile_data(args.profile), canvas)
            if initial_atlas and initial_atlas.get("map_id") != args.map_id:
                raise ValueError("已有标注与当前国服地图不一致。")
            if args.size and _parse_size_arg(args.size) != canvas.shape[1::-1]:
                raise ValueError("国服原图与指定尺寸不一致。")
        if args.size:
            size = _parse_size_arg(args.size)
        elif initial_atlas and "size" in initial_atlas:
            size = tuple(initial_atlas["size"])
        else:
            size = (int(canvas.shape[1]), int(canvas.shape[0]))
        frames: list[dict[str, Any]] = []
        if args.stitch_meta:
            meta = json.loads(Path(args.stitch_meta).read_text(encoding="utf-8"))
            if meta.get("profile") != args.profile:
                raise ValueError("stitch_meta profile mismatch")
            size = tuple(meta["size"])
            frames = list(meta.get("frames", []))
        elif initial_atlas:
            frames = list(initial_atlas.get("frames", []))
    else:
        cfg = load_atlas_config(args.profile, config_path=args.config)
        imgs, ids = _resolve_images(args)
        stitched = stitch_horizontal_frames(imgs, cfg["stitch"], frame_ids=ids)
        canvas = stitched["canvas"]
        size = tuple(stitched["size"])
        frames = stitched["frames"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_annotator_html(
        canvas,
        map_id=args.map_id,
        profile=args.profile,
        size=size,
        frames=frames,
        initial_atlas=initial_atlas,
    )
    out_path.write_text(html_text, encoding="utf-8")
    print(f"wrote annotator HTML -> {out_path} (size={size[0]}x{size[1]}, canvas={canvas.shape[1]}x{canvas.shape[0]})")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    size = _parse_size_arg(args.size)
    cn = args.profile == "classic_cn" and not args.config
    if cn:
        from src.core.config import config
        from tools.classic_atlas import load, reference
        profile = config.profile_data(args.profile)
        atlas = load(args.atlas, profile)
        if size != atlas.size:
            raise ValueError("国服地图与指定尺寸不一致。")
    else:
        atlas = PlatformAtlas.load(args.atlas, args.profile, size, config_path=args.config)
    print(
        f"atlas ok: map_id={atlas.map_id} profile={atlas.profile} "
        f"size={atlas.size} canvas={atlas.canvas_size} "
        f"landmarks={len(atlas.landmark_ids)} platforms={len(atlas.platforms)} links={len(atlas.links)}"
    )
    if args.canvas:
        canvas = _load_image_file(Path(args.canvas))
        for item in atlas.check_landmark_uniqueness(canvas):
            flag = "OK" if item["unique"] else "WARN_REPEAT"
            print(
                f"  landmark {item['id']}: {flag} self={item['self_score']:.3f} "
                f"second={item['second_score']:.3f}@{item['second_at']} margin={item['margin']:.3f}"
            )
    if args.images or (args.record_dir and args.frames):
        imgs, ids = _resolve_images(args)
        counts = {"ok": 0, "lost": 0, "ambiguous": 0}
        for fid, img in zip(ids, imgs):
            if cn:
                img, map_id = reference(profile, img)
                if map_id != atlas.map_id:
                    raise ValueError("国服截图与标注地图编号不一致。")
            res = atlas.locate(img)
            counts[res["status"]] += 1
            print(
                f"  frame {fid}: status={res['status']} offset={res['offset']} "
                f"matches={res['match_count']} unique={res['unique_count']} "
                f"score={res['score']:.3f} reason={res['reason']}"
            )
        print(f"summary: {counts}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PlatformAtlas offline stitcher, HTML annotator, and validator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_stitch = sub.add_parser("stitch", help="Stitch overlapping same-resolution frames horizontally.")
    p_stitch.add_argument("--profile", required=True)
    p_stitch.add_argument("--map-id", required=True)
    p_stitch.add_argument("--images", nargs="+")
    p_stitch.add_argument("--record-dir")
    p_stitch.add_argument("--frames", help="Comma-separated numeric frame ids inside --record-dir.")
    p_stitch.add_argument("--out-dir", required=True)
    p_stitch.add_argument("--html", help="Optional path to also emit standalone annotator HTML.")
    p_stitch.add_argument("--config", help="Optional explicit atlas.yaml path.")
    p_stitch.set_defaults(func=_cmd_stitch)

    p_html = sub.add_parser("html", help="Generate standalone offline HTML annotator.")
    p_html.add_argument("--profile", required=True)
    p_html.add_argument("--map-id", required=True, help="Use auto with --profile classic_cn --image for the HUD map ID.")
    p_html.add_argument("--image", help="Existing reference/stitched image path.")
    p_html.add_argument("--stitch-meta", help="Optional stitch.json metadata.")
    p_html.add_argument("--size", help="Frame size WIDTHxHEIGHT (defaults to image or stitch.json).")
    p_html.add_argument("--images", nargs="+", help="Or stitch directly from multiple images.")
    p_html.add_argument("--record-dir")
    p_html.add_argument("--frames", help="Comma-separated numeric frame ids inside --record-dir.")
    p_html.add_argument("--atlas", help="Optional existing atlas JSON to preload for editing.")
    p_html.add_argument("--out", required=True)
    p_html.add_argument("--config", help="Optional explicit atlas.yaml path.")
    p_html.set_defaults(func=_cmd_html)

    p_check = sub.add_parser("check", help="Validate an atlas JSON and optionally inspect sample frames.")
    p_check.add_argument("--atlas", required=True)
    p_check.add_argument("--profile", required=True)
    p_check.add_argument("--size", required=True, help="Expected frame resolution WIDTHxHEIGHT.")
    p_check.add_argument("--canvas", help="Optional stitched canvas image for duplicate landmark warnings.")
    p_check.add_argument("--images", nargs="+")
    p_check.add_argument("--record-dir")
    p_check.add_argument("--frames", help="Comma-separated numeric frame ids inside --record-dir.")
    p_check.add_argument("--config", help="Optional explicit atlas.yaml path.")
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from src.core.game_profiles import calibration_id
    args.profile = calibration_id(args.profile)
    return int(args.func(args))


_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 13px; color: #e6edf3; background: #0f141b;
  }
  .app { display: flex; flex-direction: column; height: 100vh; }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 8px 12px; background: #161d27; border-bottom: 1px solid #2b3646;
  }
  .toolbar button, .toolbar select, .toolbar input {
    font-size: 12px; color: #e6edf3; background: #222c3a;
    border: 1px solid #3a485c; border-radius: 4px; padding: 5px 9px;
  }
  .toolbar button { cursor: pointer; }
  .toolbar button.active { background: #2b6cb0; border-color: #63b3ed; color: #fff; }
  .toolbar button.primary { background: #2f855a; border-color: #68d391; color: #fff; }
  .toolbar button.danger { background: #9b2c2c; border-color: #fc8181; }
  .sep { width: 1px; height: 22px; background: #2b3646; }
  .main { display: flex; flex: 1; min-height: 0; }
  .viewport {
    flex: 1; overflow: auto; background: #090d12; padding: 12px; position: relative;
  }
  canvas { display: block; cursor: crosshair; background: #000; box-shadow: 0 0 0 1px #2b3646; }
  .sidebar {
    width: 360px; background: #161d27; border-left: 1px solid #2b3646;
    display: flex; flex-direction: column; overflow: auto; padding: 10px 12px; gap: 10px;
  }
  .card {
    background: #1c2532; border: 1px solid #2b3646; border-radius: 6px; padding: 8px 10px;
  }
  .card h3 { margin: 0 0 6px 0; font-size: 13px; color: #90cdf4; }
  .kv { display: grid; grid-template-columns: 96px 1fr; gap: 4px 8px; align-items: center; font-size: 12px; }
  .kv input {
    width: 100%; font-size: 12px; color: #e6edf3; background: #10161e;
    border: 1px solid #3a485c; border-radius: 3px; padding: 3px 6px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { border-bottom: 1px solid #2b3646; padding: 3px 4px; text-align: left; }
  td input, td select {
    width: 100%; font-size: 12px; color: #e6edf3; background: #10161e;
    border: 1px solid #3a485c; border-radius: 3px; padding: 2px 3px;
  }
  .row-btn {
    font-size: 12px; padding: 1px 6px; background: #2b3646; color: #fbd38d;
    border: 1px solid #4a5568; border-radius: 3px; cursor: pointer;
  }
  .status {
    padding: 6px 12px; font-size: 12px; background: #111822;
    border-top: 1px solid #2b3646; display: flex; justify-content: space-between; gap: 12px;
  }
  .err { color: #fc8181; }
  .ok { color: #68d391; }
  .hint { color: #a0aec0; font-size: 12px; line-height: 1.4; }
</style>
</head>
<body>
<div class="app">
  <div class="toolbar">
    <button id="mode-landmark" class="active" type="button">1 地标框选</button>
    <button id="mode-platform" type="button">2 平台端点</button>
    <button id="mode-link" type="button">3 台阶连接</button>
    <button id="mode-pan" type="button">4 平移查看</button>
    <div class="sep"></div>
    <label style="font-size:12px;">缩放 <input id="zoom" type="range" min="0.5" max="3" step="0.25" value="1"></label>
    <span id="zoom-label" style="font-size:12px;min-width:40px;">100%</span>
    <label style="font-size:12px;"><input id="show-seams" type="checkbox" checked> 帧缝</label>
    <div class="sep"></div>
    <button id="btn-undo" type="button">撤销</button>
    <button id="btn-import" type="button">导入JSON</button>
    <input id="import-file" type="file" accept="application/json" style="display:none">
    <button id="btn-export" class="primary" type="button">导出JSON</button>
  </div>
  <div class="main">
    <div class="viewport" id="viewport">
      <canvas id="canvas"></canvas>
    </div>
    <div class="sidebar">
      <div class="card">
        <h3>地图元数据</h3>
        <div class="kv">
          <span>map_id</span><input id="meta-map-id" type="text">
          <span>profile</span><input id="meta-profile" type="text" readonly>
          <span>size (单帧)</span><span id="meta-size"></span>
          <span>canvas_size</span><span id="meta-canvas"></span>
          <span>frames</span><span id="meta-frames"></span>
        </div>
      </div>
      <div class="card">
        <h3>地标 Landmarks (<span id="lm-count">0</span>)</h3>
        <div class="hint">拖拽框选固定背景/地形纹理（避开有视差的远景）。</div>
        <table>
          <thead><tr><th>ID</th><th>x,y,w,h</th><th></th></tr></thead>
          <tbody id="lm-body"></tbody>
        </table>
      </div>
      <div class="card">
        <h3>水平平台 Platforms (<span id="pl-count">0</span>)</h3>
        <div class="hint">依次点左端与右端（自动水平取均值并可手动微调）。</div>
        <table>
          <thead><tr><th>ID</th><th>left</th><th>right</th><th>feet</th><th></th></tr></thead>
          <tbody id="pl-body"></tbody>
        </table>
      </div>
      <div class="card">
        <h3>台阶连接 Links (<span id="lk-count">0</span>)</h3>
        <div class="hint">依次点下层平台、上层平台；side 为从下到上的方向。</div>
        <table>
          <thead><tr><th>lower</th><th>upper</th><th>side</th><th></th></tr></thead>
          <tbody id="lk-body"></tbody>
        </table>
      </div>
    </div>
  </div>
  <div class="status">
    <span id="status-msg" class="hint">就绪</span>
    <span id="cursor-pos" class="hint">x=0, y=0</span>
  </div>
</div>
<script>
(() => {
  const state = __PAYLOAD__;
  const img = new Image();
  const srcCanvas = document.createElement('canvas');
  const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const viewport = document.getElementById('viewport');
  const statusMsg = document.getElementById('status-msg');
  const cursorPos = document.getElementById('cursor-pos');
  const zoomInput = document.getElementById('zoom');
  const zoomLabel = document.getElementById('zoom-label');
  const showSeams = document.getElementById('show-seams');
  const metaMapId = document.getElementById('meta-map-id');
  const singleCN = state.profile === 'classic_cn';
  if (singleCN) {
    metaMapId.readOnly = true;
    document.getElementById('mode-link').hidden = true;
    document.getElementById('mode-pan').textContent = '3 平移查看';
    document.getElementById('lk-body').closest('.card').hidden = true;
    document.getElementById('lm-body').closest('.card').querySelector('.hint').textContent =
      '请在人物两侧分别框选固定地形纹理。避开人物、怪物、小地图、状态栏和远景。';
  }

  let mode = 'landmark';
  let zoom = 1.0;
  let dragStart = null;
  let dragCurr = null;
  let pendingPlatformLeft = null;
  let pendingLinkFirst = null;
  let panAnchor = null;
  const history = [];

  function snapshot() {
    history.push(JSON.stringify({
      map_id: state.map_id,
      landmarks: state.landmarks,
      platforms: state.platforms,
      links: state.links,
    }));
    if (history.length > 50) history.shift();
  }

  function setStatus(text, kind = 'hint') {
    statusMsg.textContent = text;
    statusMsg.className = kind;
  }

  function nextId(prefix, list) {
    const used = new Set(list.map(x => x.id));
    let n = 1;
    while (used.has(prefix + n)) n += 1;
    return prefix + n;
  }

  function canvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(state.canvas_size[0], Math.round((ev.clientX - rect.left) / zoom)));
    const y = Math.max(0, Math.min(state.canvas_size[1], Math.round((ev.clientY - rect.top) / zoom)));
    return [x, y];
  }

  function hitPlatform(x, y) {
    let best = null;
    let bestDist = 14;
    for (const p of state.platforms) {
      if (x >= p.left - 8 && x <= p.right + 8) {
        const d = Math.abs(y - p.feet);
        if (d <= bestDist) {
          bestDist = d;
          best = p;
        }
      }
    }
    return best;
  }

  function setMode(next) {
    mode = next;
    pendingPlatformLeft = null;
    pendingLinkFirst = null;
    dragStart = null;
    dragCurr = null;
    for (const m of ['landmark', 'platform', 'link', 'pan']) {
      document.getElementById('mode-' + m).classList.toggle('active', m === mode);
    }
    canvas.style.cursor = mode === 'pan' ? 'grab' : 'crosshair';
    setStatus('模式：' + { landmark: '地标框选', platform: '平台端点', link: '台阶连接', pan: '平移查看' }[mode]);
    render();
  }

  function patchStd(x, y, w, h) {
    const data = srcCtx.getImageData(x, y, w, h).data;
    let sum = 0;
    let sum2 = 0;
    const n = w * h;
    for (let i = 0; i < data.length; i += 4) {
      const g = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sum += g;
      sum2 += g * g;
    }
    const mean = sum / n;
    return Math.sqrt(Math.max(0, sum2 / n - mean * mean));
  }

  function render() {
    if (!img.complete || img.naturalWidth === 0) return;
    const [cw, ch] = state.canvas_size;
    canvas.width = Math.round(cw * zoom);
    canvas.height = Math.round(ch * zoom);
    ctx.save();
    ctx.scale(zoom, zoom);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(srcCanvas, 0, 0);

    if (showSeams.checked && Array.isArray(state.frames) && state.frames.length > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(246, 224, 94, 0.45)';
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.5 / zoom;
      for (const f of state.frames) {
        if (!Array.isArray(f.offset)) continue;
        ctx.strokeRect(f.offset[0], f.offset[1], state.size[0], state.size[1]);
      }
      ctx.restore();
    }

    // Landmarks
    ctx.font = Math.max(12, Math.round(12 / zoom)) + 'px sans-serif';
    for (const lm of state.landmarks) {
      ctx.strokeStyle = '#63b3ed';
      ctx.lineWidth = 2 / zoom;
      ctx.strokeRect(lm.x, lm.y, lm.w, lm.h);
      ctx.fillStyle = 'rgba(15, 20, 27, 0.78)';
      ctx.fillRect(lm.x, Math.max(0, lm.y - 16), Math.max(46, lm.id.length * 8 + 8), 16);
      ctx.fillStyle = '#90cdf4';
      ctx.fillText(lm.id, lm.x + 3, Math.max(12, lm.y - 3));
    }

    // Platforms
    const byId = {};
    for (const p of state.platforms) {
      byId[p.id] = p;
      ctx.strokeStyle = '#68d391';
      ctx.lineWidth = 3 / zoom;
      ctx.beginPath();
      ctx.moveTo(p.left, p.feet);
      ctx.lineTo(p.right, p.feet);
      ctx.stroke();
      ctx.fillStyle = '#68d391';
      ctx.beginPath();
      ctx.arc(p.left, p.feet, 4 / zoom, 0, Math.PI * 2);
      ctx.arc(p.right, p.feet, 4 / zoom, 0, Math.PI * 2);
      ctx.fill();
      if (pendingLinkFirst && pendingLinkFirst.id === p.id) {
        ctx.strokeStyle = '#fbd38d';
        ctx.lineWidth = 4 / zoom;
        ctx.beginPath();
        ctx.moveTo(p.left, p.feet);
        ctx.lineTo(p.right, p.feet);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(15, 20, 27, 0.8)';
      const lx = (p.left + p.right) * 0.5 - 18;
      ctx.fillRect(lx, p.feet + 3, Math.max(36, p.id.length * 8 + 8), 16);
      ctx.fillStyle = '#9ae6b4';
      ctx.fillText(p.id, lx + 3, p.feet + 15);
    }

    // Links
    for (const lk of state.links) {
      const lo = byId[lk.lower];
      const up = byId[lk.upper];
      if (!lo || !up) continue;
      const x1 = lk.side === 'right' ? lo.right : lo.left;
      const x2 = lk.side === 'right' ? up.left : up.right;
      ctx.strokeStyle = '#f6ad55';
      ctx.lineWidth = 2 / zoom;
      ctx.beginPath();
      ctx.moveTo(x1, lo.feet);
      ctx.lineTo(x2, up.feet);
      ctx.stroke();
    }

    // Active drafts
    if (mode === 'landmark' && dragStart && dragCurr) {
      const x = Math.min(dragStart[0], dragCurr[0]);
      const y = Math.min(dragStart[1], dragCurr[1]);
      const w = Math.abs(dragCurr[0] - dragStart[0]);
      const h = Math.abs(dragCurr[1] - dragStart[1]);
      ctx.strokeStyle = '#fbd38d';
      ctx.fillStyle = 'rgba(251, 211, 141, 0.16)';
      ctx.lineWidth = 2 / zoom;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
    }
    if (mode === 'platform' && pendingPlatformLeft) {
      ctx.fillStyle = '#fbd38d';
      ctx.beginPath();
      ctx.arc(pendingPlatformLeft[0], pendingPlatformLeft[1], 5 / zoom, 0, Math.PI * 2);
      ctx.fill();
      if (dragCurr) {
        ctx.strokeStyle = '#fbd38d';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pendingPlatformLeft[0], pendingPlatformLeft[1]);
        ctx.lineTo(dragCurr[0], pendingPlatformLeft[1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.restore();
  }

  function renderTables() {
    document.getElementById('meta-map-id').value = state.map_id;
    document.getElementById('meta-profile').value = state.profile;
    document.getElementById('meta-size').textContent = state.size[0] + ' x ' + state.size[1];
    document.getElementById('meta-canvas').textContent = state.canvas_size[0] + ' x ' + state.canvas_size[1];
    document.getElementById('meta-frames').textContent = (state.frames || []).length;
    document.getElementById('lm-count').textContent = state.landmarks.length;
    document.getElementById('pl-count').textContent = state.platforms.length;
    document.getElementById('lk-count').textContent = state.links.length;

    const lmBody = document.getElementById('lm-body');
    lmBody.innerHTML = '';
    state.landmarks.forEach((lm, idx) => {
      const tr = document.createElement('tr');
      const tdId = document.createElement('td');
      const inp = document.createElement('input');
      inp.value = lm.id;
      inp.onchange = () => { snapshot(); lm.id = inp.value.trim() || lm.id; render(); renderTables(); };
      tdId.appendChild(inp);
      const tdPos = document.createElement('td');
      tdPos.textContent = lm.x + ',' + lm.y + ' ' + lm.w + 'x' + lm.h;
      const tdDel = document.createElement('td');
      const del = document.createElement('button');
      del.className = 'row-btn';
      del.textContent = '删';
      del.onclick = () => { snapshot(); state.landmarks.splice(idx, 1); render(); renderTables(); };
      tdDel.appendChild(del);
      tr.append(tdId, tdPos, tdDel);
      lmBody.appendChild(tr);
    });

    const plBody = document.getElementById('pl-body');
    plBody.innerHTML = '';
    state.platforms.forEach((p, idx) => {
      const tr = document.createElement('tr');
      const mkNum = (field) => {
        const td = document.createElement('td');
        const inp = document.createElement('input');
        inp.type = 'number';
        inp.value = p[field];
        inp.onchange = () => {
          const val = Number(inp.value);
          if (Number.isFinite(val)) { snapshot(); p[field] = val; render(); }
        };
        td.appendChild(inp);
        return td;
      };
      const tdId = document.createElement('td');
      const inpId = document.createElement('input');
      inpId.value = p.id;
      inpId.onchange = () => {
        const oldId = p.id;
        const newId = inpId.value.trim();
        if (!newId) { inpId.value = oldId; return; }
        snapshot();
        p.id = newId;
        for (const lk of state.links) {
          if (lk.lower === oldId) lk.lower = newId;
          if (lk.upper === oldId) lk.upper = newId;
        }
        render(); renderTables();
      };
      tdId.appendChild(inpId);
      const tdDel = document.createElement('td');
      const del = document.createElement('button');
      del.className = 'row-btn';
      del.textContent = '删';
      del.onclick = () => {
        snapshot();
        state.links = state.links.filter(lk => lk.lower !== p.id && lk.upper !== p.id);
        state.platforms.splice(idx, 1);
        render(); renderTables();
      };
      tdDel.appendChild(del);
      tr.append(tdId, mkNum('left'), mkNum('right'), mkNum('feet'), tdDel);
      plBody.appendChild(tr);
    });

    const lkBody = document.getElementById('lk-body');
    lkBody.innerHTML = '';
    state.links.forEach((lk, idx) => {
      const tr = document.createElement('tr');
      const tdLo = document.createElement('td'); tdLo.textContent = lk.lower;
      const tdUp = document.createElement('td'); tdUp.textContent = lk.upper;
      const tdSide = document.createElement('td');
      const sel = document.createElement('select');
      for (const s of ['left', 'right']) {
        const opt = document.createElement('option');
        opt.value = s; opt.textContent = s; opt.selected = lk.side === s;
        sel.appendChild(opt);
      }
      sel.onchange = () => { snapshot(); lk.side = sel.value; render(); };
      tdSide.appendChild(sel);
      const tdDel = document.createElement('td');
      const del = document.createElement('button');
      del.className = 'row-btn';
      del.textContent = '删';
      del.onclick = () => { snapshot(); state.links.splice(idx, 1); render(); renderTables(); };
      tdDel.appendChild(del);
      tr.append(tdLo, tdUp, tdSide, tdDel);
      lkBody.appendChild(tr);
    });
  }

  canvas.addEventListener('mousedown', (ev) => {
    if (ev.button !== 0) return;
    if (mode === 'pan') {
      panAnchor = { x: ev.clientX, y: ev.clientY, sl: viewport.scrollLeft, st: viewport.scrollTop };
      canvas.style.cursor = 'grabbing';
      return;
    }
    const [x, y] = canvasCoords(ev);
    if (mode === 'landmark') {
      dragStart = [x, y];
      dragCurr = [x, y];
    } else if (mode === 'platform') {
      if (!pendingPlatformLeft) {
        pendingPlatformLeft = [x, y];
        setStatus('已选起点 (' + x + ',' + y + ')，请点击平台另一端');
      } else {
        const left = Math.min(pendingPlatformLeft[0], x);
        const right = Math.max(pendingPlatformLeft[0], x);
        const feet = Math.round((pendingPlatformLeft[1] + y) * 0.5);
        pendingPlatformLeft = null;
        if (right - left < 8) {
          setStatus('平台宽度过小，已忽略', 'err');
        } else {
          snapshot();
          state.platforms.push({ id: nextId('p_', state.platforms), left, right, feet });
          setStatus('已添加平台 [' + left + ', ' + right + '] feet=' + feet, 'ok');
          renderTables();
        }
      }
      render();
    } else if (mode === 'link') {
      const hit = hitPlatform(x, y);
      if (!hit) {
        setStatus('未命中平台线段，请靠近绿色平台线点击', 'err');
        return;
      }
      if (!pendingLinkFirst) {
        pendingLinkFirst = hit;
        setStatus('已选平台 ' + hit.id + '，请点击相邻台阶');
      } else {
        const a = pendingLinkFirst;
        const b = hit;
        pendingLinkFirst = null;
        if (a.id === b.id) {
          setStatus('不能连接同一平台', 'err');
        } else if (a.feet === b.feet) {
          setStatus('两个平台 feet 相同，无法确定 lower/upper', 'err');
        } else {
          const lower = a.feet > b.feet ? a : b;
          const upper = a.feet > b.feet ? b : a;
          const loCx = (lower.left + lower.right) * 0.5;
          const upCx = (upper.left + upper.right) * 0.5;
          const side = upCx >= loCx ? 'right' : 'left';
          snapshot();
          state.links.push({ lower: lower.id, upper: upper.id, side });
          setStatus('已连接 ' + lower.id + ' -> ' + upper.id + ' (' + side + ')', 'ok');
          renderTables();
        }
      }
      render();
    }
  });

  window.addEventListener('mousemove', (ev) => {
    if (panAnchor) {
      viewport.scrollLeft = panAnchor.sl - (ev.clientX - panAnchor.x);
      viewport.scrollTop = panAnchor.st - (ev.clientY - panAnchor.y);
      return;
    }
    const [x, y] = canvasCoords(ev);
    cursorPos.textContent = 'x=' + x + ', y=' + y;
    if (dragStart || pendingPlatformLeft) {
      dragCurr = [x, y];
      render();
    }
  });

  window.addEventListener('mouseup', () => {
    if (panAnchor) {
      panAnchor = null;
      canvas.style.cursor = 'grab';
      return;
    }
    if (mode === 'landmark' && dragStart && dragCurr) {
      const x = Math.min(dragStart[0], dragCurr[0]);
      const y = Math.min(dragStart[1], dragCurr[1]);
      const w = Math.abs(dragCurr[0] - dragStart[0]);
      const h = Math.abs(dragCurr[1] - dragStart[1]);
      dragStart = null;
      dragCurr = null;
      if (w >= 8 && h >= 8) {
        const std = patchStd(x, y, w, h);
        snapshot();
        const id = nextId('lm_', state.landmarks);
        state.landmarks.push({ id, x, y, w, h });
        if (std < 8) {
          setStatus('警告：地标 ' + id + ' 纹理较弱 (std=' + std.toFixed(1) + ')', 'err');
        } else {
          setStatus('已添加地标 ' + id + ' (' + x + ',' + y + ',' + w + 'x' + h + ', std=' + std.toFixed(1) + ')', 'ok');
        }
        renderTables();
      }
      render();
    }
  });

  function cropLandmarkB64(lm) {
    const tmp = document.createElement('canvas');
    tmp.width = lm.w;
    tmp.height = lm.h;
    tmp.getContext('2d').drawImage(srcCanvas, lm.x, lm.y, lm.w, lm.h, 0, 0, lm.w, lm.h);
    return tmp.toDataURL('image/png').split(',', 2)[1];
  }

  function validateBeforeExport() {
    state.map_id = metaMapId.value.trim();
    if (!state.map_id) return 'map_id 不能为空';
    if (singleCN && (!state.platforms.length || state.links.length || state.landmarks.length < 2))
      return '国服请至少框选两个分开的固定地标，再标出脚下水平平台。';
    const lmIds = new Set();
    for (const lm of state.landmarks) {
      if (!lm.id || lmIds.has(lm.id)) return '地标 ID 为空或重复: ' + lm.id;
      lmIds.add(lm.id);
    }
    const pById = {};
    for (const p of state.platforms) {
      if (!p.id || pById[p.id]) return '平台 ID 为空或重复: ' + p.id;
      if (!(p.left < p.right)) return '平台 ' + p.id + ' 必须满足 left < right';
      pById[p.id] = p;
    }
    for (const lk of state.links) {
      if (!pById[lk.lower] || !pById[lk.upper]) return '连接引用了不存在的平台';
      if (lk.lower === lk.upper) return '连接不能指向同一平台';
      if (pById[lk.lower].feet <= pById[lk.upper].feet) return '连接 ' + lk.lower + '->' + lk.upper + ' 需满足 lower.feet > upper.feet';
      if (lk.side !== 'left' && lk.side !== 'right') return 'side 必须为 left 或 right';
    }
    return null;
  }

  document.getElementById('btn-export').onclick = () => {
    const err = validateBeforeExport();
    if (err) { setStatus('导出失败：' + err, 'err'); return; }
    const out = {
      schema_version: state.schema_version,
      map_id: state.map_id,
      profile: state.profile,
      size: state.size,
      canvas_size: state.canvas_size,
      frames: state.frames || [],
      landmarks: state.landmarks.map(lm => ({
        id: lm.id, x: lm.x, y: lm.y, w: lm.w, h: lm.h,
        template_b64: lm.template_b64 || cropLandmarkB64(lm),
      })),
      platforms: state.platforms.map(p => ({ id: p.id, left: p.left, right: p.right, feet: p.feet })),
      links: state.links.map(lk => ({ lower: lk.lower, upper: lk.upper, side: lk.side })),
    };
    const blob = new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = state.map_id + '.atlas.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    setStatus('已导出 ' + a.download + '（含 ' + out.landmarks.length + ' 地标 / ' + out.platforms.length + ' 平台 / ' + out.links.length + ' 连接）', 'ok');
  };

  document.getElementById('btn-import').onclick = () => document.getElementById('import-file').click();
  document.getElementById('import-file').onchange = async (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      if (data.profile !== state.profile) throw new Error('profile 不匹配: ' + data.profile);
      if (singleCN && (data.map_id !== state.map_id || data.links?.length))
        throw new Error('请导入同一国服地图的单平台标注。');
      if (JSON.stringify(data.size) !== JSON.stringify(state.size)) throw new Error('size 不匹配');
      if (JSON.stringify(data.canvas_size) !== JSON.stringify(state.canvas_size)) throw new Error('canvas_size 不匹配');
      snapshot();
      state.map_id = data.map_id || state.map_id;
      state.landmarks = (data.landmarks || []).map(lm => ({ id: lm.id, x: lm.x, y: lm.y, w: lm.w, h: lm.h, template_b64: lm.template_b64 }));
      state.platforms = (data.platforms || []).map(p => ({ id: p.id, left: p.left, right: p.right, feet: p.feet }));
      state.links = (data.links || []).map(lk => ({ lower: lk.lower, upper: lk.upper, side: lk.side }));
      renderTables(); render();
      setStatus('已导入 ' + file.name, 'ok');
    } catch (e) {
      setStatus('导入失败：' + e.message, 'err');
    }
    ev.target.value = '';
  };

  document.getElementById('btn-undo').onclick = () => {
    if (!history.length) return;
    const prev = JSON.parse(history.pop());
    state.map_id = prev.map_id;
    state.landmarks = prev.landmarks;
    state.platforms = prev.platforms;
    state.links = prev.links;
    renderTables(); render();
    setStatus('已撤销');
  };

  for (const m of ['landmark', 'platform', 'link', 'pan']) {
    document.getElementById('mode-' + m).onclick = () => setMode(m);
  }
  zoomInput.oninput = () => {
    zoom = Number(zoomInput.value);
    zoomLabel.textContent = Math.round(zoom * 100) + '%';
    render();
  };
  showSeams.onchange = render;
  metaMapId.onchange = () => { state.map_id = metaMapId.value.trim(); };

  img.onload = () => {
    srcCanvas.width = img.naturalWidth;
    srcCanvas.height = img.naturalHeight;
    srcCtx.drawImage(img, 0, 0);
    renderTables();
    render();
    setStatus('已加载画布 ' + state.canvas_size[0] + 'x' + state.canvas_size[1]);
  };
  img.src = 'data:image/png;base64,__IMAGE_B64__';
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())

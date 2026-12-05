"""
Lightweight YOLOv8-Nano object detection engine powered by ONNX Runtime.
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort

from src.core.config import config
from src.core.context import context, DetectionBox
from src.core.paths import resolve_resource_path
from src.vision.health import scan_combat_zone_mob_hp_bars

logger = logging.getLogger("MSAP.Vision.Detector")


@dataclass
class _MobTrack:
    track_id: int
    box: DetectionBox
    missed_frames: int = 0
    origin_x: int = 0
    max_dx: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    mob_votes: int = 0
    item_votes: int = 0
    had_hp_bar: bool = False


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


class OnnxYoloDetector:
    """Performs real-time YOLOv8 object detection using ONNX Runtime with hysteresis tracking & debug trace."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or config.get("vision.detection.model_path", "assets/models/mob_yolov8n.onnx")
        self.conf_threshold = float(config.get("vision.detection.confidence_threshold", 0.55))
        self.iou_threshold = float(config.get("vision.detection.iou_threshold", 0.45))
        self.input_size: Tuple[int, int] = (640, 640)
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.class_names: List[str] = ["mob", "item", "npc"]
        self._tracks: List[_MobTrack] = []
        self._next_track_id: int = 1
        self._frame_counter: int = 0
        self._near_empty_streak: int = 0
        self._cached_far_candidates: List[DetectionBox] = []
        self._last_far_scan_time: float = 0.0

        self._init_session()

    def _init_session(self) -> None:
        resolved_model_path = resolve_resource_path(self.model_path)
        if not os.path.exists(resolved_model_path):
            logger.warning(f"ONNX model file not found at {resolved_model_path}. Object detection will be inactive.")
            return

        try:
            available_providers = ort.get_available_providers()
            providers = []
            device_pref = config.get("vision.detection.device", "auto")

            if device_pref in ("auto", "directml") and "DmlExecutionProvider" in available_providers:
                providers.append("DmlExecutionProvider")
            if device_pref in ("auto", "cuda") and "CUDAExecutionProvider" in available_providers:
                providers.append("CUDAExecutionProvider")
            providers.append("CPUExecutionProvider")

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            cpu_threads = max(1, min(8, int(config.get("vision.detection.cpu_threads", 3))))
            sess_opts.intra_op_num_threads = cpu_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_mem_pattern = True
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(resolved_model_path, sess_options=sess_opts, providers=providers)
            self.input_name = self.session.get_inputs()[0].name

            # Read model input shape
            input_shape = self.session.get_inputs()[0].shape
            if len(input_shape) == 4 and isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
                self.input_size = (input_shape[3], input_shape[2])

            # Dynamically parse class names from ONNX custom metadata if present
            meta = self.session.get_modelmeta()
            if meta and meta.custom_metadata_map:
                import ast
                names_raw = meta.custom_metadata_map.get("names")
                if names_raw:
                    try:
                        names_dict = ast.literal_eval(names_raw)
                        if isinstance(names_dict, dict):
                            max_id = max(names_dict.keys())
                            self.class_names = [names_dict.get(i, f"cls_{i}") for i in range(max_id + 1)]
                    except Exception as e:
                        logger.debug(f"Failed to parse class names from metadata: {e}")

            logger.info(f"Loaded ONNX model: {self.model_path} (classes: {self.class_names}) with providers: {self.session.get_providers()}")
        except Exception as e:
            logger.error(f"Failed to initialize ONNX Runtime session: {e}")
            self.session = None

    def _compute_near_roi_rect(self, orig_w: int, orig_h: int) -> Optional[Tuple[int, int, int, int]]:
        """Compute player-centered near-zone crop rectangle `(x1, y1, x2, y2)` scaled to frame size."""
        if not bool(config.get("vision.detection.partition_enabled", True)):
            return None

        ref_h = max(360.0, float(config.get("vision.player_tracker.reference_frame_height", 1080)))
        scale_ratio = max(0.55, min(1.5, orig_h / ref_h))
        roi_w = int(round(float(config.get("vision.detection.near_roi_width_px", 760)) * scale_ratio))
        roi_h = int(round(float(config.get("vision.detection.near_roi_height_px", 420)) * scale_ratio))
        roi_w = max(320, min(orig_w, roi_w))
        roi_h = max(220, min(orig_h, roi_h))

        # If the crop covers almost the entire frame, skip partitioning overhead
        if roi_w >= int(orig_w * 0.92) and roi_h >= int(orig_h * 0.92):
            return None

        psx, psy = context.player_screen_pos
        if psx <= 0.0 and psy <= 0.0:
            psx = orig_w * 0.5
            psy = orig_h * float(config.get("vision.camera.player_screen_y_ratio", 0.54))

        cx, cy = int(round(psx)), int(round(psy))
        x1 = max(0, min(orig_w - roi_w, cx - roi_w // 2))
        y1 = max(0, min(orig_h - roi_h, cy - int(roi_h * 0.55)))
        return (x1, y1, x1 + roi_w, y1 + roi_h)

    def _run_crop_inference(
        self,
        crop: np.ndarray,
        full_w: int,
        full_h: int,
        conf_floor: float,
        offset: Tuple[int, int] = (0, 0),
        zone: str = "near",
    ) -> List[DetectionBox]:
        blob, scale, pad = self._preprocess(crop, self.input_size)
        outputs = self.session.run(None, {self.input_name: blob})
        return self._postprocess(
            outputs[0],
            crop.shape[1],
            crop.shape[0],
            scale,
            pad,
            conf_floor=conf_floor,
            offset=offset,
            full_size=(full_w, full_h),
            zone=zone,
        )

    def detect(self, frame: np.ndarray) -> List[DetectionBox]:
        """Run inference on the frame, maintain temporal hysteresis tracks, and update raw/active context."""
        if self.session is None or frame is None or frame.size == 0:
            context.raw_yolo_detections = []
            context.yolo_near_roi_rect = None
            return []

        t0 = time.perf_counter()
        now = time.time()
        self._frame_counter += 1
        self.conf_threshold = float(config.get("vision.detection.confidence_threshold", self.conf_threshold))
        far_conf_thr = float(config.get("vision.detection.far_confidence_threshold", 0.60))
        self.iou_threshold = float(config.get("vision.detection.iou_threshold", self.iou_threshold))
        orig_h, orig_w = frame.shape[:2]

        cand_floor = min(
            self.conf_threshold,
            far_conf_thr,
            max(0.10, float(config.get("vision.detection.candidate_confidence_threshold", 0.25))),
        )
        near_rect = self._compute_near_roi_rect(orig_w, orig_h)
        context.yolo_near_roi_rect = near_rect

        try:
            if near_rect is not None:
                nx1, ny1, nx2, ny2 = near_rect
                far_interval = max(1, int(config.get("vision.detection.far_scan_interval_frames", 5)))
                run_far_this_frame = (
                    ((self._frame_counter - 1) % far_interval == 0)
                    or (self._near_empty_streak >= 2 and (now - self._last_far_scan_time) >= 0.35)
                )
                if run_far_this_frame:
                    # Strictly 1 full-frame ONNX pass on scheduled far ticks; split candidates by near_rect.
                    full_candidates = self._run_crop_inference(
                        frame,
                        orig_w,
                        orig_h,
                        conf_floor=cand_floor,
                        offset=(0, 0),
                        zone="far",
                    )
                    near_candidates: List[DetectionBox] = []
                    far_only: List[DetectionBox] = []
                    for fc in full_candidates:
                        fcx, fcy = fc.center
                        if (nx1 <= fcx <= nx2) and (ny1 <= fcy <= ny2):
                            near_candidates.append(
                                DetectionBox(
                                    class_name=fc.class_name,
                                    confidence=fc.confidence,
                                    bbox=fc.bbox,
                                    center=fc.center,
                                    distance_to_player=fc.distance_to_player,
                                    hp_ratio=fc.hp_ratio,
                                    track_id=fc.track_id,
                                    zone="near",
                                )
                            )
                        else:
                            far_only.append(fc)
                    self._cached_far_candidates = far_only
                    self._last_far_scan_time = now
                else:
                    # Near-only tick: 1 cropped ONNX pass around player + unexpired cached far boxes.
                    near_crop = frame[ny1:ny2, nx1:nx2]
                    near_candidates = self._run_crop_inference(
                        near_crop,
                        orig_w,
                        orig_h,
                        conf_floor=cand_floor,
                        offset=(nx1, ny1),
                        zone="near",
                    )
                    if (now - self._last_far_scan_time) > 1.5:
                        self._cached_far_candidates = []

                near_has_active_mob = any(
                    b.class_name == "mob" and b.confidence >= self.conf_threshold for b in near_candidates
                )
                self._near_empty_streak = 0 if near_has_active_mob else (self._near_empty_streak + 1)

                raw_candidates = list(near_candidates) + [
                    fc
                    for fc in self._cached_far_candidates
                    if not (nx1 <= fc.center[0] <= nx2 and ny1 <= fc.center[1] <= ny2)
                    and not any(_bbox_iou(fc.bbox, nc.bbox) >= 0.25 for nc in near_candidates)
                ]
            else:
                raw_candidates = self._run_crop_inference(
                    frame,
                    orig_w,
                    orig_h,
                    conf_floor=cand_floor,
                    offset=(0, 0),
                    zone="near",
                )
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return []

        # 4. Dual-threshold hysteresis tracking + kinematic mob/item disambiguation
        active_boxes, annotated_raw = self._apply_hysteresis_and_annotate(raw_candidates)

        # 5. Combat-zone overhead monster HP bar scan (locks overlapped mobs even when YOLO misses)
        psx, psy = context.player_screen_pos
        if psx <= 0.0 and psy <= 0.0:
            psx = orig_w * 0.5
            psy = orig_h * float(config.get("vision.camera.player_screen_y_ratio", 0.54))
        reach_x = float(config.get("combat.attack_reach_x", 135.0))
        reach_up = float(config.get("combat.attack_reach_up", 90.0))
        reach_down = float(config.get("combat.attack_reach_down", 55.0))

        mobs = [b for b in active_boxes if b.class_name == "mob"]
        items = [b for b in active_boxes if b.class_name == "item"]
        synthesized_hp_mobs = scan_combat_zone_mob_hp_bars(
            frame,
            (psx, psy),
            mobs,
            reach_x=reach_x,
            reach_up=reach_up,
            reach_down=reach_down,
        )
        for trk in self._tracks:
            if trk.box.hp_ratio is not None:
                trk.had_hp_bar = True
        if synthesized_hp_mobs:
            mobs.extend(synthesized_hp_mobs)
            active_boxes.extend(synthesized_hp_mobs)
            annotated_raw.extend(synthesized_hp_mobs)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Update context atomically for visualization, decision layer, and Debug Mode
        context.raw_yolo_detections = annotated_raw
        context.yolo_infer_ms = elapsed_ms
        context.yolo_scan_seq = context.latest_frame_seq
        context.detected_mobs = mobs
        context.detected_items = items

        return active_boxes

    def reset_tracks(self) -> None:
        """Clear accumulated hysteresis object tracks (e.g. on capture restart or map switch)."""
        self._tracks.clear()
        self._frame_counter = 0
        self._near_empty_streak = 0
        self._cached_far_candidates.clear()
        self._last_far_scan_time = 0.0
        context.raw_yolo_detections = []
        context.yolo_near_roi_rect = None
        context.yolo_scan_seq = -1

    def _apply_hysteresis_and_annotate(
        self,
        raw_candidates: List[DetectionBox],
    ) -> Tuple[List[DetectionBox], List[DetectionBox]]:
        """
        Keep confirmed detections (`>= zone_threshold`) plus existing IoU-matched tracks down to
        `track_keep_confidence` across transient dips, while promoting horizontally-moving `item`
        misclassifications to `mob` and extrapolating velocity on ghost frames.
        """
        hyst_on = bool(config.get("vision.detection.hysteresis_enabled", True))
        far_conf_thr = float(config.get("vision.detection.far_confidence_threshold", self.conf_threshold))
        keep_thr = min(
            self.conf_threshold,
            max(0.10, float(config.get("vision.detection.track_keep_confidence", 0.30))),
        )
        max_missed = max(0, int(config.get("vision.detection.track_max_missed_frames", 1)))

        def _zone_thr(box: DetectionBox) -> float:
            return far_conf_thr if getattr(box, "zone", "near") == "far" else self.conf_threshold

        if not hyst_on:
            self._tracks.clear()
            active: List[DetectionBox] = []
            annotated: List[DetectionBox] = []
            for box in raw_candidates:
                thr = _zone_thr(box)
                if box.confidence >= thr:
                    kept = DetectionBox(
                        class_name=box.class_name,
                        confidence=box.confidence,
                        bbox=box.bbox,
                        center=box.center,
                        distance_to_player=box.distance_to_player,
                        status="detected",
                        track_id=0,
                        hp_ratio=box.hp_ratio,
                        is_moving_x=box.is_moving_x,
                        zone=box.zone,
                    )
                    active.append(kept)
                    annotated.append(kept)
                else:
                    annotated.append(
                        DetectionBox(
                            class_name=box.class_name,
                            confidence=box.confidence,
                            bbox=box.bbox,
                            center=box.center,
                            distance_to_player=box.distance_to_player,
                            status="below_threshold",
                            track_id=0,
                            hp_ratio=box.hp_ratio,
                            is_moving_x=box.is_moving_x,
                            zone=box.zone,
                        )
                    )
            return active, annotated

        matched_track_idx: Dict[int, int] = {}  # cand_idx -> track_idx
        used_tracks = set()

        for ci, cand in enumerate(raw_candidates):
            best_ti = -1
            best_score = 0.0
            for ti, trk in enumerate(self._tracks):
                if ti in used_tracks:
                    continue
                same_cls = trk.box.class_name == cand.class_name
                cross_mob_item = {trk.box.class_name, cand.class_name} == {"mob", "item"}
                if not (same_cls or cross_mob_item):
                    continue
                pred_cx = trk.box.center[0] + int(round(trk.vx))
                pred_cy = trk.box.center[1] + int(round(trk.vy))
                iou = _bbox_iou(cand.bbox, trk.box.bbox)
                w_ref = max(24.0, float(trk.box.bbox[2] - trk.box.bbox[0]))
                c_dist = float(np.hypot(cand.center[0] - pred_cx, cand.center[1] - pred_cy))
                dist_gate = max(36.0, w_ref * 0.75) if same_cls else max(28.0, w_ref * 0.60)
                if iou >= 0.22 or c_dist <= dist_gate:
                    cls_bonus = 0.08 if same_cls else 0.0
                    score = iou + max(0.0, 0.3 - c_dist / 150.0) + cls_bonus
                    if score > best_score:
                        best_score = score
                        best_ti = ti
            if best_ti >= 0:
                matched_track_idx[ci] = best_ti
                used_tracks.add(best_ti)

        new_tracks: List[_MobTrack] = []
        active_out: List[DetectionBox] = []
        annotated_out: List[DetectionBox] = []

        # Retain transiently missed existing tracks as velocity-extrapolated ghosts
        for ti, trk in enumerate(self._tracks):
            if ti in used_tracks:
                continue
            next_missed = trk.missed_frames + 1
            eff_max_missed = max(max_missed, 3) if trk.had_hp_bar else max_missed
            if next_missed <= eff_max_missed:
                step_dx = int(round(trk.vx))
                step_dy = int(round(trk.vy * 0.5))
                gx1, gy1, gx2, gy2 = trk.box.bbox
                gbbox = (gx1 + step_dx, gy1 + step_dy, gx2 + step_dx, gy2 + step_dy)
                gcenter = (trk.box.center[0] + step_dx, trk.box.center[1] + step_dy)
                ghost = DetectionBox(
                    class_name=trk.box.class_name,
                    confidence=round(max(keep_thr, trk.box.confidence * 0.92), 3),
                    bbox=gbbox,
                    center=gcenter,
                    distance_to_player=trk.box.distance_to_player,
                    status="ghost",
                    track_id=trk.track_id,
                    hp_ratio=trk.box.hp_ratio,
                    is_moving_x=trk.box.is_moving_x,
                    zone=trk.box.zone,
                )
                new_tracks.append(
                    _MobTrack(
                        track_id=trk.track_id,
                        box=ghost,
                        missed_frames=next_missed,
                        origin_x=trk.origin_x,
                        max_dx=trk.max_dx,
                        vx=trk.vx * 0.7,
                        vy=trk.vy * 0.5,
                        mob_votes=trk.mob_votes,
                        item_votes=trk.item_votes,
                        had_hp_bar=trk.had_hp_bar,
                    )
                )
                active_out.append(ghost)

        for ci, cand in enumerate(raw_candidates):
            ti = matched_track_idx.get(ci, -1)
            thr = _zone_thr(cand)
            eff_keep = keep_thr if getattr(cand, "zone", "near") == "near" else max(keep_thr, far_conf_thr - 0.12)
            if ti >= 0 and cand.confidence >= eff_keep:
                prev_trk = self._tracks[ti]
                trk_id = prev_trk.track_id
                raw_dx = float(cand.center[0] - prev_trk.box.center[0])
                raw_dy = float(cand.center[1] - prev_trk.box.center[1])
                vx = 0.55 * prev_trk.vx + 0.45 * raw_dx
                vy = 0.55 * prev_trk.vy + 0.45 * raw_dy
                origin_x = prev_trk.origin_x
                max_dx = max(prev_trk.max_dx, float(abs(cand.center[0] - origin_x)))
                mob_votes = prev_trk.mob_votes + (1 if cand.class_name == "mob" else 0)
                item_votes = prev_trk.item_votes + (1 if cand.class_name == "item" else 0)
                had_hp = prev_trk.had_hp_bar or (cand.hp_ratio is not None)
                is_moving_x = max_dx >= 6.0 or abs(vx) >= 2.5

                # Kinematic rule: landed items NEVER move horizontally; moving items are misclassified mobs
                resolved_cls = cand.class_name
                if resolved_cls == "item" and (is_moving_x or had_hp or mob_votes > item_votes):
                    resolved_cls = "mob"

                status = "detected" if cand.confidence >= thr else "tracked"
                box_obj = DetectionBox(
                    class_name=resolved_cls,
                    confidence=cand.confidence,
                    bbox=cand.bbox,
                    center=cand.center,
                    distance_to_player=cand.distance_to_player,
                    status=status,
                    track_id=trk_id,
                    hp_ratio=cand.hp_ratio if cand.hp_ratio is not None else prev_trk.box.hp_ratio,
                    is_moving_x=is_moving_x,
                    zone=cand.zone,
                )
                new_tracks.append(
                    _MobTrack(
                        track_id=trk_id,
                        box=box_obj,
                        missed_frames=0,
                        origin_x=origin_x,
                        max_dx=max_dx,
                        vx=vx,
                        vy=vy,
                        mob_votes=mob_votes,
                        item_votes=item_votes,
                        had_hp_bar=had_hp,
                    )
                )
                active_out.append(box_obj)
                annotated_out.append(box_obj)
            elif cand.confidence >= thr:
                trk_id = self._next_track_id
                self._next_track_id += 1
                box_obj = DetectionBox(
                    class_name=cand.class_name,
                    confidence=cand.confidence,
                    bbox=cand.bbox,
                    center=cand.center,
                    distance_to_player=cand.distance_to_player,
                    status="detected",
                    track_id=trk_id,
                    hp_ratio=cand.hp_ratio,
                    is_moving_x=cand.is_moving_x,
                    zone=cand.zone,
                )
                new_tracks.append(
                    _MobTrack(
                        track_id=trk_id,
                        box=box_obj,
                        missed_frames=0,
                        origin_x=cand.center[0],
                        max_dx=0.0,
                        vx=0.0,
                        vy=0.0,
                        mob_votes=1 if cand.class_name == "mob" else 0,
                        item_votes=1 if cand.class_name == "item" else 0,
                        had_hp_bar=(cand.hp_ratio is not None),
                    )
                )
                active_out.append(box_obj)
                annotated_out.append(box_obj)
            else:
                annotated_out.append(
                    DetectionBox(
                        class_name=cand.class_name,
                        confidence=cand.confidence,
                        bbox=cand.bbox,
                        center=cand.center,
                        distance_to_player=cand.distance_to_player,
                        status="below_threshold",
                        track_id=0,
                        hp_ratio=cand.hp_ratio,
                        is_moving_x=cand.is_moving_x,
                        zone=cand.zone,
                    )
                )

        self._tracks = new_tracks
        active_out.sort(key=lambda d: d.confidence, reverse=True)
        annotated_out.sort(key=lambda d: d.confidence, reverse=True)
        return active_out, annotated_out

    def _preprocess(self, img: np.ndarray, target_size: Tuple[int, int]) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        tw, th = target_size
        h, w = img.shape[:2]
        r = min(tw / w, th / h)
        nw, nh = int(round(w * r)), int(round(h * r))

        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((th, tw, 3), 114, dtype=np.uint8)

        dx = (tw - nw) // 2
        dy = (th - nh) // 2
        canvas[dy : dy + nh, dx : dx + nw] = resized

        # HWC BGR -> CHW RGB -> Normalize
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor, r, (dx, dy)

    def _postprocess(
        self,
        output: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad: Tuple[int, int],
        conf_floor: Optional[float] = None,
        offset: Tuple[int, int] = (0, 0),
        full_size: Optional[Tuple[int, int]] = None,
        zone: str = "near",
    ) -> List[DetectionBox]:
        # Typical YOLOv8 shape: (1, 4 + num_classes, num_anchors)
        if len(output.shape) == 3:
            if output.shape[1] < output.shape[2]:
                preds = output[0].T  # shape (num_anchors, 4 + num_classes)
            else:
                preds = output[0]
        else:
            return []

        eff_conf = float(self.conf_threshold if conf_floor is None else conf_floor)
        boxes = []
        confidences = []
        class_ids = []

        dx, dy = pad
        off_x, off_y = offset
        fw, fh = full_size if full_size is not None else (orig_w + off_x, orig_h + off_y)
        mob_cid = self.class_names.index("mob") if "mob" in self.class_names else -1
        item_cid = self.class_names.index("item") if "item" in self.class_names else -1

        for row in preds:
            cx, cy, bw, bh = row[:4]
            scores = row[4:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])

            if conf >= eff_conf:
                # Map back to crop coordinate system, then shift by crop offset into full-frame space
                x1 = int((cx - bw / 2 - dx) / scale)
                y1 = int((cy - bh / 2 - dy) / scale)
                x2 = int((cx + bw / 2 - dx) / scale)
                y2 = int((cy + bh / 2 - dy) / scale)

                x1 = max(0, min(orig_w, x1)) + off_x
                y1 = max(0, min(orig_h, y1)) + off_y
                x2 = max(0, min(orig_w, x2)) + off_x
                y2 = max(0, min(orig_h, y2)) + off_y
                box_w = max(1, x2 - x1)
                box_h = max(1, y2 - y1)

                # Disambiguate mob vs item when a larger sprite or dual-scored mob is tagged as item
                if class_id == item_cid and mob_cid >= 0 and mob_cid < len(scores):
                    mob_score = float(scores[mob_cid])
                    if mob_score >= conf * 0.65 or box_w >= 46 or box_h >= 42:
                        class_id = mob_cid
                        conf = max(conf, mob_score)

                boxes.append([x1, y1, box_w, box_h])
                confidences.append(conf)
                class_ids.append(class_id)

        if not boxes:
            return []

        # Run NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, eff_conf, self.iou_threshold)
        results = []

        psx, psy = context.player_screen_pos
        if psx > 0.0 and psy > 0.0:
            ref_x, ref_y = psx, psy
        else:
            ref_x = fw / 2.0
            ref_y = fh * float(config.get("vision.camera.player_screen_y_ratio", 0.54))

        target_classes = config.get("vision.detection.target_classes", None)
        allow_auto_loot_items = bool(config.get("combat.auto_loot.enabled", False)) and bool(
            config.get("combat.auto_loot.yolo_seek_enabled", True)
        )
        effective_classes = list(target_classes) if target_classes else None
        if effective_classes is not None and allow_auto_loot_items and "item" not in effective_classes:
            effective_classes.append("item")

        for i in indices:
            idx = int(i) if isinstance(i, (int, np.integer)) else int(i[0])
            x, y, w, h = boxes[idx]
            cid = class_ids[idx]
            cname = self.class_names[cid] if cid < len(self.class_names) else f"cls_{cid}"

            # Optional class filtering
            if effective_classes and cname not in effective_classes:
                continue

            cx = x + w // 2
            cy = y + h // 2
            dist = float(np.hypot(cx - ref_x, cy - ref_y))

            results.append(
                DetectionBox(
                    class_name=cname,
                    confidence=confidences[idx],
                    bbox=(x, y, x + w, y + h),
                    center=(cx, cy),
                    distance_to_player=dist,
                    zone=zone,
                )
            )

        # Sort by confidence
        results.sort(key=lambda d: d.confidence, reverse=True)
        return results

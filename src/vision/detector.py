"""
Lightweight YOLOv8-Nano object detection engine powered by ONNX Runtime.
"""

from __future__ import annotations
import logging
import os
from typing import List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort

from src.core.config import config
from src.core.context import context, DetectionBox

logger = logging.getLogger("MSAP.Vision.Detector")


class OnnxYoloDetector:
    """Performs real-time YOLOv8 object detection using ONNX Runtime with CPU/DirectML acceleration."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or config.get("vision.detection.model_path", "assets/models/mob_yolov8n.onnx")
        self.conf_threshold = config.get("vision.detection.confidence_threshold", 0.55)
        self.iou_threshold = config.get("vision.detection.iou_threshold", 0.45)
        self.input_size: Tuple[int, int] = (640, 640)
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.class_names: List[str] = ["mob", "item", "npc"]

        self._init_session()

    def _init_session(self) -> None:
        if not os.path.exists(self.model_path):
            logger.warning(f"ONNX model file not found at {self.model_path}. Object detection will be inactive.")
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
            self.session = ort.InferenceSession(self.model_path, sess_options=sess_opts, providers=providers)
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

    def detect(self, frame: np.ndarray) -> List[DetectionBox]:
        """Run inference on the frame and return list of DetectionBoxes in game coordinates."""
        if self.session is None or frame is None or frame.size == 0:
            return []

        orig_h, orig_w = frame.shape[:2]

        # 1. Letterbox Preprocessing
        blob, scale, pad = self._preprocess(frame, self.input_size)

        # 2. Run Inference
        try:
            outputs = self.session.run(None, {self.input_name: blob})
            output = outputs[0]  # shape (1, 4 + num_classes, num_boxes) or (1, num_boxes, 4 + num_classes)
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return []

        # 3. Postprocess Output
        boxes = self._postprocess(output, orig_w, orig_h, scale, pad)

        # Update context
        context.detected_mobs = [b for b in boxes if b.class_name == "mob"]
        context.detected_items = [b for b in boxes if b.class_name == "item"]

        return boxes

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
        pad: Tuple[int, int]
    ) -> List[DetectionBox]:
        # Typical YOLOv8 shape: (1, 4 + num_classes, num_anchors)
        if len(output.shape) == 3:
            if output.shape[1] < output.shape[2]:
                preds = output[0].T  # shape (num_anchors, 4 + num_classes)
            else:
                preds = output[0]
        else:
            return []

        boxes = []
        confidences = []
        class_ids = []

        dx, dy = pad

        for row in preds:
            cx, cy, bw, bh = row[:4]
            scores = row[4:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])

            if conf >= self.conf_threshold:
                # Map back to original coordinate system
                x1 = int((cx - bw / 2 - dx) / scale)
                y1 = int((cy - bh / 2 - dy) / scale)
                x2 = int((cx + bw / 2 - dx) / scale)
                y2 = int((cy + bh / 2 - dy) / scale)

                # Clamp
                x1 = max(0, min(orig_w, x1))
                y1 = max(0, min(orig_h, y1))
                x2 = max(0, min(orig_w, x2))
                y2 = max(0, min(orig_h, y2))

                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(conf)
                class_ids.append(class_id)

        if not boxes:
            return []

        # Run NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.iou_threshold)
        results = []

        center_screen_x = orig_w // 2
        center_screen_y = orig_h // 2

        target_classes = config.get("vision.detection.target_classes", None)

        for i in indices:
            idx = int(i) if isinstance(i, (int, np.integer)) else int(i[0])
            x, y, w, h = boxes[idx]
            cid = class_ids[idx]
            cname = self.class_names[cid] if cid < len(self.class_names) else f"cls_{cid}"
            
            # Optional class filtering
            if target_classes and cname not in target_classes:
                continue

            cx = x + w // 2
            cy = y + h // 2
            dist = float(np.hypot(cx - center_screen_x, cy - center_screen_y))

            results.append(
                DetectionBox(
                    class_name=cname,
                    confidence=confidences[idx],
                    bbox=(x, y, x + w, y + h),
                    center=(cx, cy),
                    distance_to_player=dist,
                )
            )

        # Sort by confidence
        results.sort(key=lambda d: d.confidence, reverse=True)
        return results

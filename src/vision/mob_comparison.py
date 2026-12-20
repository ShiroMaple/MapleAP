"""Side-effect-free single-frame paths shared by the benchmark and sequence viewer."""
from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path

import cv2
import onnxruntime as ort

from src.core.config import config
from src.core.paths import resolve_resource_path
from src.vision.detector import OnnxYoloDetector
from src.vision.mob_appearance import MobAppearance
from src.vision.mob_templates import TemplateProbe

MODES = ("yolo", "opencv", "v0.3")


class Comparison:
    def __init__(self, profile, model, confidence, templates=None):
        settings = config.get("vision.detection.mob_appearance")
        model = model or Path(resolve_resource_path(config.get("vision.detection.model_path")))
        self.net = OnnxYoloDetector(str(model.resolve()))
        net = self.net
        if net.session is None:
            raise ValueError(f"Unable to load ONNX: {model}")
        meta = net.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta.get("names", "{}"))
        if not isinstance(names, dict) or "mob" not in names.values() or net.class_names.count("mob") != 1:
            raise ValueError("Expected ONNX metadata names with a 'mob' class")
        shape = net.session.get_inputs()[0].shape
        output = net.session.get_outputs()[0].shape
        if (len(shape) != 4 or shape[:2] != [1, 3] or not all(type(n) is int for n in shape)
                or len(output) != 3 or output[0] != 1 or not all(type(n) is int for n in output)
                or min(output[1:]) != 4 + len(net.class_names)):
            raise ValueError(f"Expected static raw YOLO detection output without NMS: {shape} -> {output}")
        self.appearance = MobAppearance(profile, settings)
        self.threshold = confidence if confidence is not None else net.conf_threshold
        self.floor = min(self.threshold, max(0.10, config.get("vision.detection.candidate_confidence_threshold", 0.25)))
        asset = Path(resolve_resource_path(f"assets/templates/profiles/{profile}")) / settings["model"]
        self.identity = dict(model=model.name, model_sha256=sha256(model.read_bytes()).hexdigest(),
                             input=shape, classes=net.class_names, providers=net.session.get_providers(),
                             templates_sha256=sha256(asset.read_bytes()).hexdigest(), template_settings=settings,
                             confidence=self.threshold, candidate_floor=self.floor, nms_iou=net.iou_threshold,
                             onnxruntime=ort.__version__, opencv=cv2.__version__)
        self.modes = MODES
        if templates:
            self.external = TemplateProbe(templates, config.get("vision.detection.template_benchmark"), net.iou_threshold)
            self.modes = (*MODES, "external")
            self.identity["external"] = self.external.identity

    def detect(self, image, mode):
        if mode == "external":
            return self.external.detect(image)
        h, w = image.shape[:2]
        boxes, sprites = [], []
        net = self.net
        if mode != "opencv":
            blob, scale, pad = net._preprocess(image, net.input_size)
            output = net.session.run(None, {net.input_name: blob})[0]
            boxes = net._postprocess(output, w, h, scale, pad, conf_floor=self.floor,
                                     allow_item_promotion=mode == "v0.3")
        if mode != "yolo":
            sprites = self.appearance.detect(image, (w / 2, h / 2), self.threshold, net.iou_threshold)
        sprite_ids = {id(b) for b in sprites}
        return [dict(box=list(map(int, b.bbox)), score=float(b.confidence),
                     source="opencv" if id(b) in sprite_ids else ("yolo" if mode == "yolo" else "yolo_post"))
                for b in net.merge_appearance(boxes, sprites)
                if b.class_name == "mob" and b.confidence >= self.threshold]

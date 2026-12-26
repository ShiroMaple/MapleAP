"""Local evidence of a damaged monster. Never creates a detection box."""
import cv2
import numpy as np


def find_bars(image, feet, cfg):
    low, high = cfg["height_band"]
    crop = image[max(0, feet-high):max(0, feet-low)]
    if not crop.size:
        return []
    mask = cv2.inRange(crop, (cfg["white_min"],)*3, (255,)*3)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (abs(w+2-cfg["width"]) > cfg["size_slop"] or
                abs(h+2-cfg["height"]) > cfg["size_slop"]):
            continue
        # The white rectangle encloses a black outline and left-aligned fill.
        strip = crop[y+h//2, x:x+w].astype(np.int16)
        b, g, r = strip.T
        green = g-np.maximum(b, r) > cfg["color_margin"]
        red = r-np.maximum(b, g) > cfg["color_margin"]
        empty = strip.max(axis=1) <= cfg["dark_max"]
        if green[2:5].any() and (red | empty)[-5:-2].any() and not green[-5:-2].any():
            bars.append((x+w/2, round(float(green[2:-2].mean()), 3)))
    return bars

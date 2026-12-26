"""Distinguish a visible floor end from a foreground break in the floor texture."""
import cv2

from src.scene.support import Support


def endpoints_visible(support, image, floor):
    # A measured span can stop on a post, HUD edge or broken texture. Look
    # beyond *both* ends, without using this test to authorize walking.
    width = image.shape[1]
    cfg = support.cfg
    for edge, side, y in ((floor.left, -1, floor.top), (floor.right, 1, floor.top+floor.rise)):
        outside = edge if side < 0 else width-edge
        if outside < cfg.min_span:
            return False
        for distance in range(cfg.window, 2*cfg.min_span, cfg.window):
            x = edge+side*distance
            if not 0 <= x < width:
                break
            span = Support.span(support, image, x, round(y))
            if span and (span[1] <= edge+cfg.window if side < 0 else span[0] >= edge-cfg.window):
                return False
    return True


class ForegroundSupport(Support):
    """Join two aligned spans only across a recognized, calibrated solid-floor prop."""

    def __init__(self, original, overlays):
        super().__init__(vars(original.cfg), original.ignore)
        self.original = original
        self.overlays = overlays

    def span(self, image, x, y):
        base = self.original.span(image, x, y)
        width = image.shape[1]
        for tile, c in self.overlays:
            h, w = tile.shape
            pad = c["slop"]
            top = y-c["offset"]
            if top < pad or top+h+pad > len(image) or width < w:
                continue
            band = cv2.cvtColor(image[top-pad:top+h+pad], cv2.COLOR_BGR2GRAY)
            scores = cv2.matchTemplate(band, tile, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, _) = cv2.minMaxLoc(scores)
            if score < c["score"]:
                continue
            center = u+w//2
            reach = c["half_gap"] + self.cfg.window
            if not reach <= center < width-reach:
                continue
            if any(l < center+reach and r > center-reach and t <= y < b
                   for l, t, r, b in self.ignore):
                continue
            left = self.original.span(image, center-reach, y)
            right = self.original.span(image, center+reach, y)
            if (left and right and left[0] < x < right[1]
                    and center-c["half_gap"] <= left[1] <= center
                    and center <= right[0] <= center+c["half_gap"]):
                return left[0], right[1]
        return base

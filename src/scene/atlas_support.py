"""Project annotated platforms into a scrolling view without changing tracker coordinates."""
from src.scene.support import Support


class AtlasSupport(Support):
    def __init__(self, original, atlas, job):
        super().__init__(vars(original.cfg), original.ignore)
        self.atlas = atlas
        if not atlas.platforms:
            raise ValueError("No platform in atlas")
        self.platforms = [{k: round(v) if k != "id" else v for k,v in p.items()} for p in atlas.platforms]
        self.options = {}
        self.levels = []
        self.surface = None
        self._image = None
        self.location = {"status": "lost"}
        self.current = None
        self.tolerance = job["walk_smoothing"]["max_dy_px"]
        self.max_shift = job["ledge_move"]["match_tol_y"]
        self._origin = None
        self._floor_id = None
        self._misses = 0

    def _locate(self, image):
        # Lease checks precede the scene update. Share observations only within
        # one capture, and never renew a lease from a dead-reckoned location.
        if image is not self._image:
            self._image = image
            previous = self.location.get("offset") if self.location["status"] == "ok" else None
            if previous is None:
                self.location = self.atlas.locate(image)
            else:
                self.location = self.atlas.locate(image, near=previous, radius=self.cfg.min_span)
        return self.location

    def _floor(self, x, y, offset):
        ox, oy = offset
        matches = [p for p in self.platforms
                   if p["left"] < x + ox < p["right"]
                   and abs(y + oy - p["feet"]) <= self.tolerance]
        return matches[0] if len(matches) == 1 else None

    def span(self, image, x, y):
        loc = self._locate(image)
        if loc["status"] != "ok":
            return None
        ox, oy = loc["offset"]
        p = self._floor(x, y, (ox, oy))
        if p is None or p["id"] != self._floor_id:
            return None
        return max(0, round(p["left"]-ox)), min(image.shape[1], round(p["right"]-ox))

    def update(self, image, player, offset):
        self.current = None
        loc = self._locate(image)
        self._image = None
        dx, dy = offset
        if loc["status"] == "ok":
            ox, oy = map(round, loc["offset"])
            origin = (ox+dx, oy+dy)
            if self._origin is not None and max(abs(a-b) for a,b in zip(origin, self._origin)) > self.max_shift:
                # A discontinuity requires a new settled observation sequence.
                self.bounds.clear()
                self._origin = None
                self.location = {"status": "conflict"}
            else:
                self._origin = origin
                self._misses = 0
        elif loc["status"] == "lost" and self._origin is not None and self._misses < self.cfg.settle_frames:
            self._misses += 1
            self.location = {"status": "coast", "offset": [self._origin[0]-dx, self._origin[1]-dy]}
        else:
            self._origin = None
        if player.get("screen") and self._origin is not None:
            x, y = player["screen"]
            self.current = self._floor(x, y-self.cfg.plate_offset, self.location["offset"])
        floor_id = self.current["id"] if self.current else None
        if floor_id != self._floor_id:
            self.bounds.clear()
            self._floor_id = floor_id
        return super().update(image, player, offset)

    def _surface(self, image, x, y, offset):
        if not self.current:
            return None, None
        p = self.current
        ox, oy = self.location["offset"]
        l, r = round(p["left"]-ox), round(p["right"]-ox)
        if self.location["status"] == "coast":
            # Optical flow may continue an established walk well inside the
            # floor for a couple of frames. Never use it for a step or landing.
            if not self.bounds or min(x-l, r-x) <= self.cfg.min_span + self.max_shift*self._misses:
                return None, None
        return (l, r), round(p["feet"]-oy-offset[1])

    def candidates(self, ref, sides, cfg, width):
        """Emit only explicitly linked neighbours from a fresh registration."""
        from src.decision.ledge_move import LedgeCandidate
        if not self.current or self.location["status"] != "ok":
            return []
        ox, oy = map(round, self.location["offset"])
        found = []
        platforms = {p["id"]: p for p in self.platforms}
        for link in self.atlas.links:
            up = link["lower"] == self.current["id"]
            if not up and link["upper"] != self.current["id"]:
                continue
            side = link["side"] if up else ("right" if link["side"] == "left" else "left")
            if side not in sides:
                continue
            p = platforms[link["upper" if up else "lower"]]
            edge = self.current[side]
            other = p["left" if side == "right" else "right"]
            if abs(edge-other) > cfg["max_edge_gap_px"]:
                continue
            distance = abs(edge-ox-ref["x"])
            delta = p["feet"]-self.current["feet"]
            kind = "up" if up else "down"
            if not cfg["min_step_px"] <= (-delta if up else delta) <= cfg["max_"+kind+"_px"]:
                continue
            margin = cfg["screen_margin_px"]
            a, b = max(margin, p["left"]-ox), min(width-margin, p["right"]-ox)
            if b-a < cfg["min_landing_px"] or distance > cfg["approach_max_px"]:
                continue
            feet = p["feet"]-oy
            found.append(LedgeCandidate(side, kind, edge-ox, feet, feet, delta, (a,b), b-a,
                                        distance, 1., b-a, True))
        return sorted(found, key=lambda c: sides.index(c.side))

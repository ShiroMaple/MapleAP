"""OCR may extend a paused review, never authorize movement on a mismatched map."""
from concurrent.futures import Future
from threading import Thread


class MapReview:
    def __init__(self, cfg):
        self.cfg = cfg
        self.start = None
        self.pending = None
        self.last = None

    def clear(self):
        self.start = None

    def check(self, ref, cur, at):
        if self.start is None:
            self.start = at
            self.last = None
            if (ref is not None and cur is not None and ref.shape == cur.shape
                    and (self.pending is None or self.pending.done())):
                self.pending = self.last = future = Future()

                def compare():
                    try:
                        from src.vision.map_title_ocr import read_title
                        pair = [read_title(im, self.cfg) for im in (ref, cur)]
                    except Exception:
                        pair = [None, None]
                    future.set_result(pair)

                Thread(target=compare, name="MapReview", daemon=True).start()
        titles = self.last.result() if self.last and self.last.done() else [None, None]
        same = bool(titles[0] and titles[0] == titles[1])
        limit = self.cfg["same_title_grace_sec" if same else "confirm_sec"]
        elapsed = max(0., at - self.start)
        return elapsed >= limit, dict(titles=titles, elapsed=round(elapsed, 3), limit=limit)

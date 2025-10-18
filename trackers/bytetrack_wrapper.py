from __future__ import annotations
import numpy as np
try:
    from yolox.tracker.byte_tracker import BYTETracker
    HAVE_BT = True
except Exception:
    HAVE_BT = False

from .tracker_base import TrackerBase, BBox

class ByteTrackWrapper(TrackerBase):
    """Adapter so track_video.py can swap backends transparently."""
    def __init__(self, track_thresh=0.25, match_thresh=0.8, track_buffer=30):
        if not HAVE_BT:
            raise RuntimeError("ByteTrack not available; install YOLOX/ByteTrack")
        from dataclasses import dataclass
        @dataclass
        class Args:
            track_thresh: float = track_thresh
            match_thresh: float = match_thresh
            track_buffer: int = track_buffer
            aspect_ratio_thresh: float = 3.0
            min_box_area: float = 1.0
            mot20: bool = False
        self.bt = BYTETracker(Args())
        self._active: list[tuple[int,BBox,float]] = []

    def reset(self): self._active = []
    def configure(self, **kw): pass
    def predict(self): pass  # ByteTrack predicts internally during update()

    def update(self, detections: list[BBox], scores: list[float]) -> None:
        if len(detections)==0:
            self._active = []; return
        arr = np.array([[b[0],b[1],b[2],b[3],s] for b,s in zip(detections, scores)], dtype=float)
        H,W = 1080,1920
        tracks = self.bt.update(arr, (H,W), (H,W))
        out = []
        for t in tracks:
            x1,y1,x2,y2 = t.tlbr
            out.append((int(t.track_id), [float(x1),float(y1),float(x2),float(y2)], float(t.score)))
        self._active = out

    def get_active(self) -> list[tuple[int,BBox,float]]:
        return self._active
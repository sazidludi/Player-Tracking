from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
from .tracker_base import TrackerBase, BBox
from utils import iou_xyxy, bbox_center

# State: [cx, cy, s, r, vx, vy, vs]

def _kf_for_bbox(b, dt=1/30, q=0.05, r_meas=1.5):
    x1,y1,x2,y2 = b
    w = max(1.0, x2-x1); h=max(1.0, y2-y1)
    cx = x1 + w/2; cy = y1 + h/2; s = w*h; r = w/(h+1e-6)
    kf = KalmanFilter(dim_x=7, dim_z=4)
    kf.F = np.eye(7)
    kf.F[0,4]=dt; kf.F[1,5]=dt; kf.F[2,6]=dt
    kf.H = np.zeros((4,7)); kf.H[0,0]=1; kf.H[1,1]=1; kf.H[2,2]=1; kf.H[3,3]=1
    kf.P = np.eye(7)*10
    kf.Q = np.eye(7)*q
    kf.R = np.eye(4)*r_meas
    kf.x[:4] = np.array([[cx],[cy],[s],[r]])
    return kf


def _xyxy_to_state(z):
    x1,y1,x2,y2 = z
    w = max(1.0, x2-x1); h=max(1.0, y2-y1)
    cx = x1 + w/2; cy = y1 + h/2; s = w*h; r = w/(h+1e-6)
    return np.array([cx,cy,s,r])


def _state_to_xyxy(x):
    cx,cy,s,r = x[:4]
    w = np.sqrt(max(1e-6, s*r))
    h = max(1e-6, s/(w+1e-6))
    return np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])

@dataclass
class Track:
    id: int
    kf: KalmanFilter
    hits: int = 0
    age: int = 0
    time_since_update: int = 0
    last_bbox: np.ndarray | None = None
    last_obs: np.ndarray | None = None
    conf_ema: float = 0.0

class OC_SortTracker(TrackerBase):
    def __init__(self, match_iou=0.3, max_age=30, min_hits=3, dt=1/30, q=0.05, r_meas=1.5,
                 dir_cos_min=0.2, max_speed_px_per_frame=250):
        self.match_iou = match_iou
        self.max_age = max_age
        self.min_hits = min_hits
        self.dt = dt
        self.q = q
        self.r_meas = r_meas
        self.dir_cos_min = dir_cos_min
        self.max_speed = max_speed_px_per_frame
        self.next_id = 1
        self.tracks: List[Track] = []

    def reset(self):
        self.tracks.clear(); self.next_id = 1

    def configure(self, **kw):
        for k,v in kw.items():
            if hasattr(self, k): setattr(self, k, v)

    def predict(self) -> None:
        for t in self.tracks:
            t.kf.predict(); t.age += 1; t.time_since_update += 1

    def _predicted_velocity(self, t: Track):
        # velocity from state (vx, vy)
        return np.array([float(t.kf.x[4,0]), float(t.kf.x[5,0])], dtype=float)

    def _direction_gate(self, trk_box, det_box, vel_vec) -> bool:
        a = bbox_center(det_box) - bbox_center(trk_box)
        b = np.array(vel_vec, dtype=float)
        na = np.linalg.norm(a)+1e-6; nb = np.linalg.norm(b)+1e-6
        cos = float(np.dot(a,b)/(na*nb))
        spd = float(np.linalg.norm(a))
        if cos < self.dir_cos_min: return False
        if spd > self.max_speed: return False
        return True

    def update(self, detections: List[BBox], scores: List[float]) -> None:
        det_boxes = np.array(detections) if detections else np.empty((0,4))
        det_scores = np.array(scores) if scores else np.empty((0,))
        trk_boxes = np.array([_state_to_xyxy(t.kf.x[:,0]) for t in self.tracks]) if self.tracks else np.empty((0,4))

        if len(det_boxes) and len(trk_boxes):
            iou = iou_xyxy(trk_boxes, det_boxes)
            cost = 1.0 - iou
            ri, ci = linear_sum_assignment(cost)
        else:
            ri, ci = np.array([], dtype=int), np.array([], dtype=int)
            iou = np.zeros((len(trk_boxes), len(det_boxes)))

        matched = set(); unmatched_trk = set(range(len(self.tracks))); unmatched_det = set(range(len(det_boxes)))
        for r,c in zip(ri,ci):
            if iou[r,c] >= self.match_iou:
                vel = self._predicted_velocity(self.tracks[r])
                if self._direction_gate(trk_boxes[r], det_boxes[c], vel):
                    matched.add((r,c)); unmatched_trk.discard(r); unmatched_det.discard(c)

        for r,c in matched:
            t = self.tracks[r]
            z = _xyxy_to_state(det_boxes[c])
            t.kf.update(z)
            t.hits += 1
            t.time_since_update = 0
            t.last_bbox = _state_to_xyxy(t.kf.x[:,0])
            t.last_obs = det_boxes[c]
            t.conf_ema = float(0.6 * t.conf_ema + 0.4 * det_scores[c]) if t.hits>1 else float(det_scores[c])

        for c in unmatched_det:
            kf = _kf_for_bbox(det_boxes[c], dt=self.dt, q=self.q, r_meas=self.r_meas)
            self.tracks.append(Track(id=self.next_id, kf=kf, hits=1, age=1, time_since_update=0,
                                     last_bbox=det_boxes[c], last_obs=det_boxes[c], conf_ema=float(det_scores[c]) ))
            self.next_id += 1

        survivors = []
        for t in self.tracks:
            if (t.time_since_update <= self.max_age) or (t.hits < self.min_hits and t.age <= self.max_age):
                survivors.append(t)
        self.tracks = survivors

    def get_active(self) -> List[Tuple[int, BBox, float]]:
        out = []
        for t in self.tracks:
            if t.hits >= self.min_hits and t.time_since_update == 0:
                out.append((t.id, _state_to_xyxy(t.kf.x[:,0]).tolist(), float(max(0.0, min(1.0, t.conf_ema)))))
        return out
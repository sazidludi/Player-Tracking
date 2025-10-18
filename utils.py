from __future__ import annotations
import json, logging, os, tempfile
from pathlib import Path
import cv2
import numpy as np

# ------------------------- Logging -------------------------

def setup_logging(log_path: Path | None = None):
    handlers = [logging.StreamHandler()]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=handlers)

# ------------------------- Geometry & IoU -------------------------

def iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    A = a[:, None, :]
    B = b[None, :, :]
    x1 = np.maximum(A[..., 0], B[..., 0])
    y1 = np.maximum(A[..., 1], B[..., 1])
    x2 = np.minimum(A[..., 2], B[..., 2])
    y2 = np.minimum(A[..., 3], B[..., 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    areaA = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    areaB = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    union = areaA + areaB - inter + 1e-6
    return inter / union

# ------------------------- Drawing & Quality -------------------------

def draw_box(img, box, color=(50, 220, 50), text=None):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    if text:
        cv2.rectangle(img, (x1, max(0, y1 - 20)), (x1 + 8 * len(text) + 12, y1), color, -1)
        cv2.putText(img, text, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img

def sharpness_varlap(img_bgr) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

# ------------------------- Helpers -------------------------

def bbox_center(b):
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=float)

def speed_px_per_frame(prev_box, new_box):
    return float(np.linalg.norm(bbox_center(prev_box) - bbox_center(new_box)))

# ------------------------- Safe IO -------------------------

def safe_write_jsonl(path: Path, obj: dict) -> bool:
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")
        return True
    except Exception:
        logging.exception("JSONL write failed for %s", path)
        return False


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception:
            pass

# ------------------------- Video validation -------------------------

def validate_video(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0:  # fallback defensively
        logging.warning("FPS reported as 0; defaulting to 30")
        fps = 30.0
    if w <= 0 or h <= 0 or n <= 0:
        return None
    return {"fps": fps, "width": w, "height": h, "frames": n}

from __future__ import annotations
import json, logging, os, tempfile
from pathlib import Path
import cv2
import numpy as np

# LOGGING
def setup_logging(log_path: Path | None = None):
    handlers = [logging.StreamHandler()]
    if log+ath:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", handlers=handlers) 

#Geometry and IoU (Intersection over Union)
def iou_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
     return np.zeros((len(a), len(b)), dtype=float)
    A = a[:, None, :] # Expand dimensions for broadcasting
    B = b[None, :, :] # Expand dimensions for broadcasting
    x1 = np.maximum(A[..., 0], B[..., 0]) # x1, y1 are the top-left corners
    y1 = np.maximum(A[..., 1], B[..., 1]) # x2, y2 are the bottom-right corners
    x2 = np.minimum(A[..., 2], B[..., 2]) 
    y2 = np.minimum(A[..., 3], B[..., 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    areaA = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1]) 
    areaB = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1]) 
    union = areaA + areaB - inter + 1e-6
    return inter / union 

#Drawing and Quality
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
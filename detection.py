from typing import List, Tuple
from ultralytics import YOLO

class Detector:
    def __init__(self, model_path: str, conf=0.35, iou=0.5, classes=(0,)):
        self.model = YOLO(model_path)
        self.conf = conf; self.iou = iou; self.classes = classes

    def infer(self, frame_bgr) -> Tuple[List[List[float]], List[float]]:
        res = self.model(frame_bgr, verbose=False, conf=self.conf, iou=self.iou, classes=list(self.classes))[0]
        dets, scores = [], []
        for b in res.boxes:
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0]) if b.conf is not None else 0.0
            dets.append([x1,y1,x2,y2]); scores.append(conf)
        return dets, scores
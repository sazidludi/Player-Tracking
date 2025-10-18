from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple, Any

BBox = List[float]  # [x1,y1,x2,y2]

class TrackerBase(ABC):
    @abstractmethod
    def predict(self) -> None: ...

    @abstractmethod
    def update(self, detections: List[BBox], scores: List[float]) -> None: ...

    @abstractmethod
    def get_active(self) -> List[Tuple[int, BBox, float]]:
        """Return (track_id, bbox, track_confidence)."""
        ...

    def get_tentative(self) -> List[Tuple[int, BBox]]:
        return []

    def reset(self) -> None: ...

    def configure(self, **kw: Any) -> None: ...
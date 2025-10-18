import numpy as np
from utils import iou_xyxy

def test_iou_basic():
    a = np.array([[0,0,10,10]])
    b = np.array([[0,0,10,10],[10,10,20,20]])
    i = iou_xyxy(a,b)
    assert i.shape == (1,2)
    assert abs(i[0,0]-1.0) < 1e-6
    assert i[0,1] == 0
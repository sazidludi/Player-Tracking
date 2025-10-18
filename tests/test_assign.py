import numpy as np
from track_video import greedy_assign

def test_greedy_assign_prefers_high_iou():
    trk = [[0,0,10,10],[50,50,60,60]]
    tag = [[0,0,10,10],[49,49,61,61]]
    pairs = greedy_assign(trk, tag, 0.1)
    assert (0,0) in pairs and (1,1) in pairs
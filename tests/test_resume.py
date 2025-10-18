from track_video import load_state
from pathlib import Path
import json

def test_state_load(tmp_path):
    p = tmp_path/"state.json"
    p.write_text(json.dumps({"last_frame": 123}), encoding='utf-8')
    st = load_state(p)
    assert st["last_frame"] == 123
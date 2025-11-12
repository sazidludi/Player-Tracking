````markdown


### Setup
```bat
:: Windows (cmd)
py -m venv .venv
.\.venv\Scripts\activate.bat
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  :: pick CUDA if you have it
copy config.example.json config.json
````

### Run (with ROI UI)

```bat
python launch_app.py C:\\path\\to\\match.mp4
```

1. Browser opens → choose a frame → draw **Include** (green) and **Exclude** (red) rectangles, and optionally **Tag** player names.
2. Click **Save ROI** (and **Save Tags**).
3. Return to terminal and press **ENTER**.
4. Results in `out/`.

### ByteTrack ( as of now its optional but in future it can help with occulusions)

* Clone: `git clone https://github.com/ifzhang/ByteTrack`
* **Do not** run `pip install -r requirements.txt` if it tries to build ONNX.
* Instead install only what’s needed:

```bat
cd ByteTrack
pip install loguru scikit-image thop ninja tabulate tensorboard lap cython_bbox onemetric
python setup.py develop
```

* Then set in `config.json`: `"backend": "bytetrack"`.

### Notes

* We **do not compute player speed** for output; speed is only used as a plausibility gate to avoid impossible jumps. This is a future feature but it will be based on pixels as field lengths differ from team to team
* Everything is 0-based frame indexing; `render_overlay.py` aligns exactly.
* Spectators are suppressed by ROI **include/exclude**.

```
```

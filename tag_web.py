from __future__ import annotations
from flask import Flask, request, render_template_string, send_file, session, abort
import cv2, io, os, secrets
from pathlib import Path
import json

app = Flask(__name__)
app.config.update(SECRET_KEY=secrets.token_hex(16), MAX_CONTENT_LENGTH=16*1024*1024)

BASE_DIR = Path(os.getcwd()).resolve()

TEMPLATE = """
<!doctype html>
<title>Tag Players & ROI</title>
<style>
body{font-family:system-ui;margin:20px}
canvas{border:1px solid #ccc;cursor:crosshair}
pre{white-space:pre-wrap}
.toolbar{margin:8px 0;display:flex;gap:8px;align-items:center}
.badge{padding:2px 6px;border-radius:6px;background:#efefef;border:1px solid #ddd}
legend{font-weight:600}
</style>
<h2>Tag Players & ROI — frame <span id=fdisp>{{frame}}</span></h2>
<div class=toolbar>
  <label>Frame: <input id=frame type=number min=0 value="{{frame}}" style="width:100px"></label>
  <button onclick="go()">Go</button>
  <span class=badge>Mode:
    <label><input type=radio name=mode value="tag" checked> Tag</label>
    <label><input type=radio name=mode value="include"> Include</label>
    <label><input type=radio name=mode value="exclude"> Exclude</label>
  </span>
  <button onclick="undo()">Undo</button>
  <button onclick="saveROI()">Save ROI</button>
  <button onclick="saveTags()">Save Tags</button>
</div>
<canvas id=c width={{w}} height={{h}}></canvas>
<details style=\"margin-top:10px\"><summary><b>Current data</b></summary>
  <legend>ROI</legend>
  <pre id=roiBox></pre>
  <legend>Tags</legend>
  <pre id=tagsBox></pre>
</details>
<script>
const token='{{token}}';
let video='{{video}}'; let frame={{frame}}; let w={{w}}, h={{h}};
const c=document.getElementById('c'), ctx=c.getContext('2d');
let tags=[]; let includeRects=[]; let excludeRects=[];
let start=null; let img=new Image();
function mode(){return document.querySelector('input[name=mode]:checked').value}
function load(){img.onload=()=>{ctx.drawImage(img,0,0); redraw();}; img.src=`/frame?video=${encodeURIComponent(video)}&frame=${frame}`; document.getElementById('fdisp').textContent=frame;}
function go(){const v=parseInt(document.getElementById('frame').value||'0'); frame=Math.max(0,v); load();}
function pt(e){const r=c.getBoundingClientRect(); return {x:Math.round(e.clientX-r.left), y:Math.round(e.clientY-r.top)}}
c.onmousedown=e=>{start=pt(e)}
c.onmouseup=e=>{
  if(!start) return; const p=pt(e);
  let x1=Math.min(start.x,p.x), y1=Math.min(start.y,p.y), x2=Math.max(start.x,p.x), y2=Math.max(start.y,p.y);
  if(x2-x1<10||y2-y1<10){start=null;return;}
  const m=mode();
  if(m==='tag'){
    const name=prompt('Player name?');
    if(name){tags.push({identity:name,bbox:[x1,y1,x2,y2]});}
  } else if(m==='include') {
    includeRects.push([x1,y1,x2,y2]);
  } else if(m==='exclude') {
    excludeRects.push([x1,y1,x2,y2]);
  }
  start=null; redraw();
}
function drawRect(bb, color){ctx.strokeStyle=color; ctx.lineWidth=2; ctx.strokeRect(bb[0],bb[1],bb[2]-bb[0],bb[3]-bb[1]);}
function redraw(){ctx.drawImage(img,0,0);
  for(const r of includeRects){drawRect(r,'#33cc66')}
  for(const r of excludeRects){drawRect(r,'#ff5b5b')}
  ctx.font='14px system-ui';
  for(const t of tags){const [x1,y1,x2,y2]=t.bbox; drawRect(t.bbox,'#33ccff'); ctx.fillStyle='rgba(51,204,255,0.25)'; ctx.fillRect(x1,y1,Math.max(64,8*t.identity.length),20); ctx.fillStyle='#000'; ctx.fillText(t.identity,x1+4,y1+15);}  
  document.getElementById('roiBox').textContent = JSON.stringify({frame, include:includeRects, exclude:excludeRects}, null, 2);
  document.getElementById('tagsBox').textContent = JSON.stringify(tags, null, 2);
}
function undo(){const m=mode(); if(m==='tag'&&tags.length) tags.pop(); else if(m==='include'&&includeRects.length) includeRects.pop(); else if(m==='exclude'&&excludeRects.length) excludeRects.pop(); redraw();}
async function saveROI(){const body={video:video, frame:frame, include:includeRects, exclude:excludeRects}; const r=await fetch('/save_roi',{method:'POST',headers:{'Content-Type':'application/json','X-CSRF':token},body:JSON.stringify(body)}); if(!r.ok){alert('Save ROI failed'); return;} const j=await r.json(); alert('ROI saved to '+j.path)}
async function saveTags(){const body={video:video, frame:frame, tags:tags}; const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json','X-CSRF':token},body:JSON.stringify(body)}); if(!r.ok){alert('Save tags failed'); return;} const j=await r.json(); alert('Tags saved to '+j.path)}
load();
</script>
"""

# ---------- helpers ----------

def is_under_base(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except Exception:
        return False


def safe_video_path(p: str) -> Path:
    path = Path(p).expanduser().resolve(strict=True)
    if not path.is_file(): abort(400, "invalid video path")
    if path.is_symlink(): abort(400, "symlinks not allowed")
    if not is_under_base(path, BASE_DIR): abort(400, "path outside allowed root")
    return path


def clamp_frame(path: Path, frame: int) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): abort(400, "video open failed")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if total <= 0: abort(400, "invalid video")
    return max(0, min(frame, total-1))

@app.get('/tag')
def tag():
    video = request.args.get('video','')
    frame = int(request.args.get('frame','0'))
    path = safe_video_path(video)
    frame = clamp_frame(path, frame)
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read(); cap.release()
    if not ok: abort(400, "bad frame")
    h, w = img.shape[:2]
    session['csrf']=session.get('csrf') or secrets.token_urlsafe(16)
    return render_template_string(TEMPLATE, video=str(path), frame=frame, w=w, h=h, token=session['csrf'])

@app.get('/frame')
def frame_img():
    video = request.args.get('video',''); frame = int(request.args.get('frame','0'))
    path = safe_video_path(video)
    frame = clamp_frame(path, frame)
    cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read(); cap.release()
    if not ok: abort(400, "bad frame")
    _, buf = cv2.imencode('.jpg', img)
    return send_file(io.BytesIO(buf.tobytes()), mimetype='image/jpeg')

@app.post('/save')
def save():
    if request.headers.get('X-CSRF') != session.get('csrf'): abort(403)
    data = request.get_json(force=True)
    out = {"frame": int(data['frame']), "tags": data.get('tags', [])}
    path = Path('init_tags.json')
    path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return {"ok": True, "path": str(path)}

@app.post('/save_roi')
def save_roi():
    if request.headers.get('X-CSRF') != session.get('csrf'): abort(403)
    data = request.get_json(force=True)
    out = {"frame": int(data['frame']), "include": data.get('include', []), "exclude": data.get('exclude', [])}
    path = Path('roi.json')
    path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return {"ok": True, "path": str(path)}

if __name__=='__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
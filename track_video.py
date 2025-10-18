import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from detection import Detector
from trackers.oc_sort_tracker import OC_SortTracker
from utils import draw_box, sharpness_varlap, iou_xyxy, setup_logging, validate_video, safe_write_jsonl, speed_px_per_frame, atomic_write_text
import logging

# ------------------------- Identity helpers -------------------------

def greedy_assign(trk_boxes, tag_boxes, iou_thresh=0.35):
    if not trk_boxes or not tag_boxes: return []
    A = np.array(trk_boxes); B = np.array(tag_boxes)
    M = iou_xyxy(A,B)
    flat = [(-M[i,j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1])]
    flat.sort()
    pairs, used_r, used_c = [], set(), set()
    for neg,i,j in flat:
        v = -neg
        if v < iou_thresh: break
        if i in used_r or j in used_c: continue
        pairs.append((i,j)); used_r.add(i); used_c.add(j)
    return pairs

# ------------------------- ROI helpers -------------------------

def _inside_any(pt, rects):
    if not rects: return True  # if no include rects, accept all
    x,y = pt
    for x1,y1,x2,y2 in rects:
        if x1 <= x <= x2 and y1 <= y <= y2: return True
    return False

def _inside_none(pt, rects):
    x,y = pt
    for x1,y1,x2,y2 in rects:
        if x1 <= x <= x2 and y1 <= y <= y2: return False
    return True

# ------------------------- Resume helpers -------------------------

def load_state(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            logging.warning("state.json corrupted; ignoring")
    return {"last_frame": -1}

# ------------------------- Main -------------------------

def main(args):
    global cv2  # Fix for cv2 scope issue
    
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")

    # Validate video
    meta = validate_video(args.video)
    if not meta:
        logging.error("Invalid video: %s", args.video); sys.exit(1)
    fps, width, height = float(meta["fps"]), meta["width"], meta["height"]

    # Load config (optional)
    cfg = {}
    if args.config and Path(args.config).exists():
        try: cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        except Exception: logging.warning("Invalid config.json; continuing with CLI/defaults")

    def cfg_or(cli_val, cfg_key, default):
        return cli_val if (cli_val not in (None, 0, 0.0, "")) else cfg.get(cfg_key, default)

    det_conf = cfg_or(args.conf, "det_conf", 0.35)
    det_iou  = cfg_or(args.det_iou, "det_iou", 0.5)
    detection_interval = max(1, int(cfg_or(args.detection_interval, "detection_interval", 1)))

    # Detector
    model_path = cfg_or(args.model, "model", "yolov8n.pt")
    det = Detector(model_path, conf=det_conf, iou=det_iou)

    # Tracker selection
    tcfg = cfg.get("tracker", {})
    backend = (tcfg.get("backend", "ocsort") or args.backend).lower()
    if backend == "bytetrack":
        try:
            from trackers.bytetrack_wrapper import ByteTrackWrapper
            tracker = ByteTrackWrapper(track_thresh=0.25, match_thresh=0.8, track_buffer=int(fps*0.8))
        except Exception as e:
            logging.error("ByteTrack backend requested but not available: %s", e)
            logging.info("Falling back to OC-SORT")
            tracker = OC_SortTracker(match_iou=tcfg.get("match_iou", args.iou),
                                     max_age=int(fps*tcfg.get("max_age_sec", args.max_age_sec)),
                                     min_hits=tcfg.get("min_hits", args.min_hits), dt=1.0/max(1e-6,fps),
                                     dir_cos_min=tcfg.get("dir_cos_min", args.dir_cos_min),
                                     max_speed_px_per_frame=tcfg.get("max_speed_px_per_frame", args.max_speed))
    else:
        tracker = OC_SortTracker(match_iou=tcfg.get("match_iou", args.iou),
                                 max_age=int(fps*tcfg.get("max_age_sec", args.max_age_sec)),
                                 min_hits=tcfg.get("min_hits", args.min_hits), dt=1.0/max(1e-6,fps),
                                 dir_cos_min=tcfg.get("dir_cos_min", args.dir_cos_min),
                                 max_speed_px_per_frame=tcfg.get("max_speed_px_per_frame", args.max_speed))

    # Identity state with TTL
    id_to_identity: dict[int,str] = {}
    identity_state: dict[str, dict] = {}
    recover_ttl = int(cfg_or(args.recover_ttl_sec, "recover_ttl_sec", 2.0) * fps)

    # Files
    tracks_path = out_dir / "tracks.jsonl"
    crops_dir = out_dir / "crops"; crops_dir.mkdir(exist_ok=True)
    state_path = out_dir / "state.json"

    # Resume
    st = load_state(state_path)
    start_frame = max(0, int(args.start_frame), int(st.get("last_frame", -1)) + 1 if args.resume else 0)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logging.error("Cannot open video"); sys.exit(1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    # Video writer
    overlay_path = out_dir / "overlay.mp4"
    def open_writer(codec="avc1"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        w = cv2.VideoWriter(str(overlay_path), fourcc, fps, (width, height))
        return w
    writer = open_writer("avc1")
    if not writer.isOpened():
        logging.warning("avc1 failed, trying mp4v")
        writer = open_writer("mp4v")
    if not writer.isOpened():
        logging.warning("mp4v failed, trying XVID → .avi")
        alt = out_dir / "overlay.avi"
        four = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(alt), four, fps, (width, height))
        if writer.isOpened(): overlay_path = alt
    if not writer.isOpened():
        cap.release(); logging.error("All codecs failed"); sys.exit(1)

    # Init tags (optional)
    init_frame, init_tags = None, None
    if args.init_tags and Path(args.init_tags).exists():
        try:
            init_tags = json.loads(Path(args.init_tags).read_text(encoding="utf-8"))
            assert isinstance(init_tags, dict) and isinstance(init_tags.get("frame"), int)
            assert isinstance(init_tags.get("tags"), list)
            init_frame = int(init_tags["frame"])
        except Exception as e:
            logging.exception("Invalid init_tags: %s", e)
            cap.release(); writer.release(); sys.exit(1)

    # ROI (optional)
    include_rects, exclude_rects = [], []
    if args.roi and Path(args.roi).exists():
        try:
            roi = json.loads(Path(args.roi).read_text(encoding="utf-8"))
            include_rects = list(roi.get("include", []))
            exclude_rects = list(roi.get("exclude", []))
        except Exception as e:
            logging.warning("Bad ROI file: %s", e)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    remain = total - start_frame if total > 0 else None
    pbar = tqdm(total=remain, desc="Tracking", dynamic_ncols=True)

    best_crop_score: dict[int, tuple[float,str]] = {}
    json_write_failures = 0

    try:
        while True:
            idx_before = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx = idx_before  # 0-based

            # Detect at interval N
            run_detect = (frame_idx % detection_interval == 0)
            if run_detect:
                try:
                    dets, scores = det.infer(frame)
                except Exception as e:
                    logging.exception("Detector failure at frame %d: %s", frame_idx, e)
                    dets, scores = [], []
            else:
                dets, scores = [], []

            # ROI filter on detections by center
            if dets:
                filtered_dets = []
                filtered_scores = []
                for bb, sc in zip(dets, scores):
                    cx = (bb[0]+bb[2])/2.0; cy=(bb[1]+bb[3])/2.0
                    if _inside_any((cx,cy), include_rects) and _inside_none((cx,cy), exclude_rects):
                        filtered_dets.append(bb); filtered_scores.append(sc)
                dets, scores = filtered_dets, filtered_scores

            # Prediction then association
            tracker.predict()
            tracker.update(dets, scores)
            active = tracker.get_active()  # (tid, bbox, tconf)

            # Initial identity assignment
            if init_tags and (frame_idx == init_frame) and not id_to_identity:
                tag_boxes = [t["bbox"] for t in init_tags.get("tags", [])]
                tag_names = [t["identity"] for t in init_tags.get("tags", [])]
                trk_boxes = [b for (_tid,b,_s) in active]
                for trk_i, tag_i in greedy_assign(trk_boxes, tag_boxes, iou_thresh=cfg_or(args.assign_iou, "assign_iou", 0.35)):
                    tid = active[trk_i][0]; name = tag_names[tag_i]
                    if name in identity_state and identity_state[name].get("track_id") in [t for (t,_,_) in active]:
                        continue
                    id_to_identity[tid] = name
                    identity_state[name] = {"last_bbox": active[trk_i][1], "last_seen": frame_idx, "track_id": tid}

            # Identity recovery (IoU + TTL)
            unlabeled = [(tid, box) for (tid, box, _s) in active if tid not in id_to_identity]
            current_tids = {tid for (tid, _b, _s) in active}
            eligible = [(name, st) for name, st in identity_state.items()
                        if (frame_idx - st.get("last_seen", 0) <= recover_ttl)
                        and st.get("track_id") not in current_tids]
            if unlabeled and eligible:
                A = np.array([st["last_bbox"] for (_n, st) in eligible])
                B = np.array([box for (_tid, box) in unlabeled])
                M = iou_xyxy(A, B)
                order = [(-M[i,j], i, j) for i in range(M.shape[0]) for j in range(M.shape[1])]
                order.sort()
                used_r, used_c = set(), set()
                for neg,i,j in order:
                    val = -neg
                    if val < cfg_or(args.assign_iou, "assign_iou", 0.35): break
                    if i in used_r or j in used_c: continue
                    name = eligible[i][0]
                    if name in {v for v in id_to_identity.values()}:
                        continue
                    new_tid, new_box = unlabeled[j]
                    id_to_identity[new_tid] = name
                    identity_state[name] = {"last_bbox": new_box, "last_seen": frame_idx, "track_id": new_tid}
                    used_r.add(i); used_c.add(j)

            # Write + overlay
            overlay = frame.copy()
            for (tid, box, tconf) in active:
                ident = id_to_identity.get(tid)

                # Plausibility gate: drop records that jump too far (still draw box for debug)
                prior = identity_state.get(ident, {}).get("last_bbox") if ident else None
                if prior is not None and speed_px_per_frame(prior, box) > cfg_or(args.max_speed, "tracker.max_speed_px_per_frame", 250):
                    logging.warning("Implausible jump for %s at frame %d; not recording", ident, frame_idx)
                else:
                    rec = {"frame": frame_idx, "track_id": int(tid), "bbox": [float(v) for v in box],
                           "identity": ident, "track_conf": float(tconf) }
                    if safe_write_jsonl(tracks_path, rec):
                        json_write_failures = 0
                    else:
                        json_write_failures += 1
                        if json_write_failures >= 5:
                            logging.error("Aborting: repeated JSON write failures")
                            raise RuntimeError("too many write failures")

                label = f"{ident or f'T{tid}'} ({tconf:.2f})"
                draw_box(overlay, box, text=label)
                if ident:
                    identity_state[ident] = {"last_bbox": box, "last_seen": frame_idx, "track_id": tid}

                # Early crops with eviction
                if frame_idx <= (start_frame + int(fps*cfg_or(args.warmup_sec, "warmup_sec", 10.0))):
                    x1,y1,x2,y2 = map(int, box)
                    x1=max(0,x1); y1=max(0,y1); x2=min(width,x2); y2=min(height,y2)
                    if x2>x1 and y2>y1:
                        crop = frame[y1:y2, x1:x2]
                        score = sharpness_varlap(crop)
                        entry = best_crop_score.get(tid)
                        if (entry is None) or (score > entry[0]):
                            path = crops_dir / f"track_{tid}.jpg"
                            try:
                                cv2.imwrite(str(path), crop)
                                best_crop_score[tid] = (score, str(path))
                                if len(best_crop_score) > 400:
                                    worst_tid, (wscore, wpath) = min(best_crop_score.items(), key=lambda kv: kv[1][0])
                                    best_crop_score.pop(worst_tid, None)
                                    try:
                                        if wpath and Path(wpath).exists(): Path(wpath).unlink()
                                    except Exception:
                                        logging.warning("Failed to delete evicted crop %s", wpath)
                            except Exception:
                                logging.warning("Crop save failed for tid %d", tid)

            writer.write(overlay)
            atomic_write_text(state_path, json.dumps({"last_frame": frame_idx}, indent=2))
            if remain is not None: pbar.update(1)

    finally:
        try: writer.release()
        except Exception: pass
        try: cap.release()
        except Exception: pass
        try: pbar.close()
        except Exception: pass

    # Mapping template
    map_path = out_dir / "mapping_template.csv"
    try:
        with map_path.open("w", encoding="utf-8", newline="") as f:
            f.write("track_id,identity\n")
            for tid in sorted(best_crop_score.keys()):
                f.write(f"{tid},\n")
    except Exception:
        logging.warning("Failed to write mapping_template.csv")

    logging.info("Done. Tracks: %s | Overlay: %s", tracks_path, overlay_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--model", default="")
    ap.add_argument("--init_tags", type=str, default="")
    ap.add_argument("--conf", type=float, default=0.0)
    ap.add_argument("--det_iou", type=float, default=0.0)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--dir_cos_min", type=float, default=0.2)
    ap.add_argument("--max_speed", type=float, default=250)
    ap.add_argument("--max_age_sec", type=float, default=0.8)
    ap.add_argument("--min_hits", type=int, default=3)
    ap.add_argument("--warmup_sec", type=float, default=10.0)
    ap.add_argument("--assign_iou", type=float, default=0.35)
    ap.add_argument("--recover_ttl_sec", type=float, default=2.0)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--detection_interval", type=int, default=1)
    ap.add_argument("--roi", type=str, default="")
    ap.add_argument("--backend", choices=["ocsort","bytetrack"], default="ocsort")
    args = ap.parse_args()
    main(args)
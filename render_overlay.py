import argparse, json, logging
import cv2
from pathlib import Path
from utils import draw_box, setup_logging


def iter_tracks_by_frame(path):
    cur, bucket = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            fr = int(r["frame"]) ; tid = int(r["track_id"]) ; box = r["bbox"]
            ident = r.get("identity") ; tconf = r.get("track_conf")
            if cur is None: cur = fr
            if fr != cur:
                yield cur, bucket
                cur, bucket = fr, []
            bucket.append((tid, box, ident, tconf))
        if cur is not None:
            yield cur, bucket


def main(args):
    setup_logging()
    it = iter(iter_tracks_by_frame(args.tracks))
    try: next_frame, items = next(it)
    except StopIteration: next_frame, items = None, []

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        logging.error("Cannot open video"); raise SystemExit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(args.out, fourcc, fps, (w, h))
    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(args.out, fourcc, fps, (w, h))

    while True:
        idx_before = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        ok, img = cap.read()
        if not ok: break
        frame_idx = idx_before
        overlay = img.copy()

        while next_frame is not None and next_frame < frame_idx:
            try: next_frame, items = next(it)
            except StopIteration: next_frame, items = None, []

        if next_frame == frame_idx:
            for (tid, box, ident, tconf) in items:
                label = f"{ident or f'T{tid}'}" + (f" ({tconf:.2f})" if tconf is not None else "")
                draw_box(overlay, box, text=label)

        out.write(overlay)

    out.release(); cap.release()
    logging.info("Wrote %s", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", default="out/overlay.mp4")
    main(ap.parse_args())
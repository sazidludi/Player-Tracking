#!/usr/bin/env python3
"""
Simple tracking script that actually works
Usage: python simple_track.py --video videos/football_010147AM.mp4
"""
import cv2
import argparse
from pathlib import Path
from detection import Detector  
from trackers.oc_sort_tracker import OC_SortTracker
from utils import safe_write_jsonl, setup_logging, validate_video, draw_box
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--out', default='out', help='Output directory')
    parser.add_argument('--conf', type=float, default=0.2, help='Detection confidence threshold')
    parser.add_argument('--iou', type=float, default=0.1, help='IoU threshold for matching')
    parser.add_argument('--min_hits', type=int, default=1, help='Minimum hits to confirm track')
    args = parser.parse_args()
    
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup
    setup_logging(out_dir / 'debug.log')
    meta = validate_video(args.video)
    fps = meta['fps']
    
    print(f"Video: {args.video}")
    print(f"Resolution: {meta['width']}x{meta['height']}")
    print(f"FPS: {fps}")
    print(f"Frames: {meta['frames']}")
    
    # Initialize detector and tracker
    det = Detector('yolov8n.pt', conf=args.conf)
    tracker = OC_SortTracker(
        match_iou=args.iou, 
        max_age=int(fps*2), 
        min_hits=args.min_hits, 
        dt=1/fps
    )
    
    # Open video and writer
    cap = cv2.VideoCapture(args.video)
    tracks_path = out_dir / 'tracks.jsonl'
    tracks_path.unlink(missing_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(
        str(out_dir / 'overlay.mp4'), 
        fourcc, 
        fps, 
        (meta['width'], meta['height'])
    )
    
    pbar = tqdm(total=meta['frames'], desc='Tracking')
    frame_idx = 0
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            # Detect and track
            dets, scores = det.infer(frame)
            tracker.predict()
            tracker.update(dets, scores)
            active = tracker.get_active()
            
            # Write tracks and draw overlay
            overlay = frame.copy()
            for tid, box, tconf in active:
                rec = {
                    'frame': frame_idx, 
                    'track_id': tid, 
                    'bbox': box, 
                    'identity': None, 
                    'track_conf': tconf
                }
                safe_write_jsonl(tracks_path, rec)
                draw_box(overlay, box, text=f'T{tid} ({tconf:.2f})')
            
            writer.write(overlay)
            frame_idx += 1
            pbar.update(1)
    
    finally:
        cap.release()
        writer.release()
        pbar.close()
    
    print(f'\n✓ Done!')
    print(f'  Tracks: {tracks_path}')
    print(f'  Overlay: {out_dir / "overlay.mp4"}')
    
    # Count tracks
    with open(tracks_path) as f:
        num_records = sum(1 for _ in f)
    print(f'  Total tracking records: {num_records}')

if __name__ == '__main__':
    main()
import cv2
import argparse
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from detection import Detector  
from trackers.oc_sort_tracker import OC_SortTracker
from utils import safe_write_jsonl, setup_logging, validate_video, draw_box
from tqdm import tqdm


class TrackRecovery:
    """Handles track recovery when players are temporarily occluded"""
    
    def __init__(self, iou_threshold=0.3, max_recovery_frames=30):
        self.iou_threshold = iou_threshold
        self.max_recovery_frames = max_recovery_frames
        self.lost_tracks = {}  # track_id -> (last_bbox, frame_lost)
        
    def mark_lost(self, track_id, bbox, frame):
        """Mark a track as temporarily lost"""
        self.lost_tracks[track_id] = (bbox, frame)
    
    def try_recover(self, active_tracks, current_frame):
        """Attempt to recover lost tracks by matching with active tracks"""
        recovered = []
        
        for lost_id, (last_bbox, frame_lost) in list(self.lost_tracks.items()):
            # Remove if too old
            if current_frame - frame_lost > self.max_recovery_frames:
                del self.lost_tracks[lost_id]
                continue
            
            # Try to match with current active tracks
            for tid, bbox, conf in active_tracks:
                if self._iou(last_bbox, bbox) > self.iou_threshold:
                    recovered.append((lost_id, tid))
                    del self.lost_tracks[lost_id]
                    break
        
        return recovered
    
    def _iou(self, box1, box2):
        """Calculate IoU between two boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        inter_area = max(0, inter_xmax - inter_xmin) * max(0, inter_ymax - inter_ymin)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        union_area = box1_area + box2_area - inter_area
        return inter_area / (union_area + 1e-6)


def calculate_player_stats(tracks_by_id, fps):
    """Calculate movement statistics for each tracked player"""
    stats = {}
    
    for tid, records in tracks_by_id.items():
        if len(records) < 10:  # Ignore very short tracks
            continue
        
        # Extract center positions
        positions = []
        for r in records:
            cx = (r['bbox'][0] + r['bbox'][2]) / 2
            cy = (r['bbox'][1] + r['bbox'][3]) / 2
            positions.append((cx, cy))
        
        # Calculate total distance and speeds
        total_distance = 0
        max_speed = 0
        speeds = []
        
        for i in range(1, len(records)):
            p1 = np.array(positions[i-1])
            p2 = np.array(positions[i])
            dist = np.linalg.norm(p2 - p1)
            total_distance += dist
            
            frame_diff = records[i]['frame'] - records[i-1]['frame']
            if frame_diff > 0:
                speed = dist / frame_diff * fps  # pixels per second
                speeds.append(speed)
                max_speed = max(max_speed, speed)
        
        avg_speed = np.mean(speeds) if speeds else 0
        
        # Calculate average bounding box area (indicates player size/distance from camera)
        areas = [(r['bbox'][2] - r['bbox'][0]) * (r['bbox'][3] - r['bbox'][1]) 
                 for r in records]
        avg_area = np.mean(areas)
        
        stats[tid] = {
            'frames_tracked': len(records),
            'duration_seconds': len(records) / fps,
            'total_distance_px': total_distance,
            'avg_speed_px_s': avg_speed,
            'max_speed_px_s': max_speed,
            'avg_bbox_area': avg_area,
            'first_frame': records[0]['frame'],
            'last_frame': records[-1]['frame'],
            'avg_position': [np.mean([p[0] for p in positions]), 
                           np.mean([p[1] for p in positions])]
        }
    
    return stats


def save_best_crops(frame, active_tracks, frame_idx, best_crops, meta):
    """Save the sharpest/best crop for each player"""
    for tid, box, tconf in active_tracks:
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(meta['width'], x2), min(meta['height'], y2)
        
        if x2 > x1 and y2 > y1:
            crop = frame[y1:y2, x1:x2]
            
            # Calculate sharpness (variance of Laplacian)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Keep only if sharper than previous
            if tid not in best_crops or sharpness > best_crops[tid][2]:
                best_crops[tid] = (frame_idx, crop.copy(), sharpness)


def main():
    parser = argparse.ArgumentParser(
        description='Main Tracker Script - Primary tracking tool',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--out', default='out', help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25, help='Detection confidence threshold')
    parser.add_argument('--iou', type=float, default=0.2, help='IoU threshold for track matching')
    parser.add_argument('--min_hits', type=int, default=3, help='Minimum hits to confirm track')
    parser.add_argument('--save_crops', action='store_true', help='Save best crop image per player')
    parser.add_argument('--crop_window', type=int, default=300, help='Frames to collect crops (default: first 300)')
    args = parser.parse_args()
    
    # Setup output directories
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / 'crops'
    if args.save_crops:
        crops_dir.mkdir(exist_ok=True)
    
    # Initialize logging
    setup_logging(out_dir / 'tracking.log')
    
    # Validate and get video metadata
    meta = validate_video(args.video)
    if not meta:
        print(f"ERROR: Could not open video: {args.video}")
        return
    
    fps = meta['fps']
    
    # Print configuration
    print("=" * 70)
    print("PLAYER TRACKING CONFIGURATION")
    print("=" * 70)
    print(f"Video: {args.video}")
    print(f"Resolution: {meta['width']}x{meta['height']}")
    print(f"FPS: {fps}")
    print(f"Total Frames: {meta['frames']}")
    print(f"Detection Confidence: {args.conf}")
    print(f"IoU Threshold: {args.iou}")
    print(f"Min Hits: {args.min_hits}")
    print(f"Save Crops: {args.save_crops}")
    print("=" * 70)
    print()
    
    # Initialize detector and tracker
    print("Initializing detector and tracker...")
    det = Detector('yolov8n.pt', conf=args.conf)
    tracker = OC_SortTracker(
        match_iou=args.iou,
        max_age=int(fps*1.5),
        min_hits=args.min_hits,
        dt=1/fps,
        dir_cos_min=0.3,
        max_speed_px_per_frame=150
    )
    
    # Track recovery system
    recovery = TrackRecovery()
    
    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Could not open video file")
        return
    
    # Setup output files
    tracks_path = out_dir / 'tracks.jsonl'
    tracks_path.unlink(missing_ok=True)
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(
        str(out_dir / 'overlay.mp4'),
        fourcc, 
        fps,
        (meta['width'], meta['height'])
    )
    
    # Data collection
    tracks_by_id = defaultdict(list)
    best_crops = {}
    
    # Progress bar
    pbar = tqdm(total=meta['frames'], desc='Processing')
    frame_idx = 0
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            # Run detection
            dets, scores = det.infer(frame)
            
            # Update tracker
            tracker.predict()
            tracker.update(dets, scores)
            active = tracker.get_active()
            
            # Create overlay
            overlay = frame.copy()
            
            # Process each active track
            for tid, box, tconf in active:
                # Save tracking record
                rec = {
                    'frame': frame_idx,
                    'track_id': tid,
                    'bbox': box,
                    'identity': None,
                    'track_conf': tconf
                }
                safe_write_jsonl(tracks_path, rec)
                tracks_by_id[tid].append(rec)
                
                # Draw bounding box
                label = f'Player {tid} ({tconf:.2f})'
                draw_box(overlay, box, color=(50, 220, 50), text=label)
                
                # Save crops during early frames
                if args.save_crops and frame_idx < args.crop_window:
                    save_best_crops(frame, [(tid, box, tconf)], frame_idx, best_crops, meta)
            
            # Write overlay frame
            writer.write(overlay)
            
            frame_idx += 1
            pbar.update(1)
    
    finally:
        cap.release()
        writer.release()
        pbar.close()
    
    print("\nProcessing complete!")
    
    # Save best crops
    if args.save_crops and best_crops:
        print(f"\nSaving {len(best_crops)} player crops...")
        for tid, (frame, crop, sharpness) in best_crops.items():
            crop_path = crops_dir / f'player_{tid}.jpg'
            cv2.imwrite(str(crop_path), crop)
    
    # Calculate statistics
    print("Calculating player statistics...")
    stats = calculate_player_stats(tracks_by_id, fps)
    
    # Save statistics to JSON
    stats_path = out_dir / 'player_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    # Generate summary report
    print("\n" + "=" * 70)
    print("TRACKING SUMMARY")
    print("=" * 70)
    
    with open(tracks_path) as f:
        num_records = sum(1 for _ in f)
    
    print(f"Total tracking records: {num_records}")
    print(f"Unique players tracked: {len(stats)}")
    print(f"Frames processed: {frame_idx}")
    
    # Top players by tracking duration
    if stats:
        sorted_players = sorted(stats.items(), 
                               key=lambda x: x[1]['frames_tracked'], 
                               reverse=True)
        
        print(f"\nTop 10 Most Tracked Players:")
        print("-" * 70)
        
        for i, (tid, s) in enumerate(sorted_players[:10], 1):
            print(f"\n{i}. Player {tid}:")
            print(f"   Tracked: {s['duration_seconds']:.1f}s ({s['frames_tracked']} frames)")
            print(f"   Distance: {s['total_distance_px']:.0f} pixels")
            print(f"   Avg Speed: {s['avg_speed_px_s']:.1f} px/s")
            print(f"   Max Speed: {s['max_speed_px_s']:.1f} px/s")
            print(f"   Avg Position: ({s['avg_position'][0]:.0f}, {s['avg_position'][1]:.0f})")
    
    # Output files summary
    print("\n" + "=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)
    print(f"Overlay Video: {out_dir / 'overlay.mp4'}")
    print(f"Tracking Data: {tracks_path}")
    print(f"Statistics: {stats_path}")
    if args.save_crops:
        print(f"Player Crops: {crops_dir}/")
    print("=" * 70)
    print()


if __name__ == '__main__':
    main()
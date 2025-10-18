import cv2
import argparse
import json
import numpy as np
from pathlib import Path
from detection import Detector
from trackers.oc_sort_tracker import OC_SortTracker
from utils import validate_video, draw_box
from tqdm import tqdm


class SinglePlayerSelector:
    """Interactive player selection from first frame"""
    
    def __init__(self, frame, detections):
        self.frame = frame.copy()
        self.detections = detections
        self.selected_bbox = None
        self.selected_index = None
        
    def select(self):
        """Display detections and let user click to select one"""
        display = self.frame.copy()
        
        # Draw all detected players with numbers
        for i, (bbox, score) in enumerate(self.detections):
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(display, f"{i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Instructions
        cv2.putText(display, "Click on the player to track (or press ESC to quit)", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.namedWindow('Select Player to Track')
        cv2.setMouseCallback('Select Player to Track', self._on_click)
        
        while True:
            cv2.imshow('Select Player to Track', display)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                return None
            
            if self.selected_bbox is not None:
                cv2.destroyAllWindows()
                return self.selected_bbox
    
    def _on_click(self, event, x, y, flags, param):
        """Handle mouse click to select player"""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check which bbox was clicked
            for i, (bbox, score) in enumerate(self.detections):
                x1, y1, x2, y2 = bbox
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.selected_bbox = bbox
                    self.selected_index = i
                    break


def track_single_player(video_path, initial_bbox, player_name, output_dir, conf_threshold=0.25):
    """Track a single player throughout the video"""
    
    meta = validate_video(video_path)
    fps = meta['fps']
    
    print(f"Tracking: {player_name}")
    print(f"Video: {meta['width']}x{meta['height']} @ {fps} fps")
    print(f"Total frames: {meta['frames']}\n")
    
    # Initialize detector
    det = Detector('yolov8n.pt', conf=conf_threshold)
    
    # Storage for this player's data
    player_data = []
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(
        str(output_dir / f'{player_name}_tracking.mp4'),
        fourcc, fps, (meta['width'], meta['height'])
    )
    
    # Last known position for recovery
    last_bbox = initial_bbox
    lost_frames = 0
    max_lost_frames = int(fps * 2)  # 2 seconds
    
    pbar = tqdm(total=meta['frames'], desc=f'Tracking {player_name}')
    frame_idx = 0
    
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            # Detect all people in frame
            dets, scores = det.infer(frame)
            
            # Find detection closest to last known position
            current_bbox = None
            best_iou = 0
            
            for bbox, score in zip(dets, scores):
                iou_val = calculate_iou(last_bbox, bbox)
                if iou_val > best_iou and iou_val > 0.2:  # Minimum IoU threshold
                    best_iou = iou_val
                    current_bbox = bbox
            
            # Create overlay
            overlay = frame.copy()
            
            if current_bbox is not None:
                # Found the player
                last_bbox = current_bbox
                lost_frames = 0
                
                # Save data
                cx = (current_bbox[0] + current_bbox[2]) / 2
                cy = (current_bbox[1] + current_bbox[3]) / 2
                
                player_data.append({
                    'frame': frame_idx,
                    'bbox': current_bbox,
                    'center': [cx, cy],
                    'confidence': best_iou
                })
                
                # Draw tracking box
                draw_box(overlay, current_bbox, color=(0, 255, 0), text=f'{player_name}')
                
            else:
                # Lost the player - use last known position
                lost_frames += 1
                if lost_frames < max_lost_frames:
                    # Still searching - draw last known position in yellow
                    draw_box(overlay, last_bbox, color=(0, 255, 255), text=f'{player_name} (searching...)')
                else:
                    # Give up - draw in red
                    draw_box(overlay, last_bbox, color=(0, 0, 255), text=f'{player_name} (LOST)')
            
            writer.write(overlay)
            frame_idx += 1
            pbar.update(1)
    
    finally:
        cap.release()
        writer.release()
        pbar.close()
    
    return player_data


def calculate_iou(box1, box2):
    """Calculate intersection over union"""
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


def calculate_player_statistics(player_data, fps):
    """Calculate statistics for the tracked player"""
    if len(player_data) < 2:
        return None
    
    positions = [d['center'] for d in player_data]
    
    # Calculate distances and speeds
    total_distance = 0
    max_speed = 0
    speeds = []
    
    for i in range(1, len(positions)):
        p1 = np.array(positions[i-1])
        p2 = np.array(positions[i])
        dist = np.linalg.norm(p2 - p1)
        total_distance += dist
        
        frame_diff = player_data[i]['frame'] - player_data[i-1]['frame']
        if frame_diff > 0:
            speed = dist / frame_diff * fps
            speeds.append(speed)
            max_speed = max(max_speed, speed)
    
    avg_speed = np.mean(speeds) if speeds else 0
    
    stats = {
        'frames_tracked': len(player_data),
        'duration_seconds': len(player_data) / fps,
        'total_distance_pixels': total_distance,
        'average_speed_px_s': avg_speed,
        'max_speed_px_s': max_speed,
        'first_frame': player_data[0]['frame'],
        'last_frame': player_data[-1]['frame'],
        'average_position': [np.mean([p[0] for p in positions]), 
                           np.mean([p[1] for p in positions])]
    }
    
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--player_name', default='Player', help='Name for this player')
    parser.add_argument('--out', default='single_player_tracking')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--frame', type=int, default=0, help='Frame to select player from')
    args = parser.parse_args()
    
    # Setup output
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Open video and get selection frame
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    
    if not ok:
        print("ERROR: Could not read frame from video")
        return
    
    # Detect players in first frame
    print("Detecting players in frame...")
    det = Detector('yolov8n.pt', conf=args.conf)
    dets, scores = det.infer(frame)
    
    if len(dets) == 0:
        print("ERROR: No players detected in frame")
        return
    
    print(f"Found {len(dets)} potential players")
    
    # Let user select which player to track
    selector = SinglePlayerSelector(frame, list(zip(dets, scores)))
    selected_bbox = selector.select()
    
    if selected_bbox is None:
        print("No player selected. Exiting.")
        return
    
    print(f"\nSelected player at position: {selected_bbox}")
    print("Starting tracking...\n")
    
    # Track the selected player
    player_data = track_single_player(
        args.video, 
        selected_bbox, 
        args.player_name,
        out_dir,
        args.conf
    )
    
    # Save tracking data
    data_path = out_dir / f'{args.player_name}_data.json'
    with open(data_path, 'w') as f:
        json.dump(player_data, f, indent=2)
    
    # Calculate and save statistics
    stats = calculate_player_statistics(player_data, validate_video(args.video)['fps'])
    
    if stats:
        stats_path = out_dir / f'{args.player_name}_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Print summary
        print("\n" + "=" * 70)
        print(f"TRACKING SUMMARY: {args.player_name}")
        print("=" * 70)
        print(f"Tracked for: {stats['duration_seconds']:.1f} seconds ({stats['frames_tracked']} frames)")
        print(f"Total distance: {stats['total_distance_pixels']:.0f} pixels")
        print(f"Average speed: {stats['average_speed_px_s']:.1f} px/s")
        print(f"Max speed: {stats['max_speed_px_s']:.1f} px/s")
        print(f"Average position: ({stats['average_position'][0]:.0f}, {stats['average_position'][1]:.0f})")
        print("=" * 70)
        print(f"\nOutput video: {out_dir / f'{args.player_name}_tracking.mp4'}")
        print(f"Tracking data: {data_path}")
        print(f"Statistics: {stats_path}")
        print()


if __name__ == '__main__':
    main()
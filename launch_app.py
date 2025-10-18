import subprocess, sys, webbrowser, time
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("Usage: python launch_app.py /path/to/video.mp4"); return
    video = str(Path(sys.argv[1]).resolve())

    tagger = subprocess.Popen([sys.executable, 'tag_web.py'])
    time.sleep(1.2)
    webbrowser.open(f'http://127.0.0.1:5000/tag?video={video}&frame=0')
    input("\nDraw include/exclude boxes (ROI) and/or tag players, then press ENTER to continue...")

    roi = Path('roi.json')
    init = Path('init_tags.json')
    out_dir = Path('out'); out_dir.mkdir(exist_ok=True)

    cmd = [sys.executable, 'track_video.py', '--video', video, '--out', str(out_dir), '--resume']
    if init.exists():
        cmd += ['--init_tags', str(init)]
    if roi.exists():
        cmd += ['--roi', str(roi)]

    subprocess.check_call(cmd)

    subprocess.check_call([
        sys.executable, 'render_overlay.py', '--video', video, '--tracks', str(out_dir / 'tracks.jsonl'), '--out', str(out_dir / 'overlay.mp4')
    ])

    print("\nAll done. See:")
    print(f"  Tracks: {out_dir / 'tracks.jsonl'}")
    print(f"  Overlay: {out_dir / 'overlay.mp4'}")

if __name__ == '__main__':
    main()
"""Join rendered frames into a video:  python make_video.py output/frames output/stone_dancer.mp4"""
import sys
from pathlib import Path

import cv2

files = sorted(Path(sys.argv[1]).glob("[0-9]*.png"))
numbers = [int(f.stem) for f in files]
if not files or numbers != list(range(1, len(files) + 1)):
    raise SystemExit(f"frames are missing: found {len(files)}, last is {numbers[-1] if numbers else None}")
height, width = cv2.imread(str(files[0])).shape[:2]
video = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height))
for file in files:
    video.write(cv2.imread(str(file)))
video.release()
check = cv2.VideoCapture(sys.argv[2])
print(f"{int(check.get(cv2.CAP_PROP_FRAME_COUNT))} frames, {len(files) / 24:.1f}s -> {sys.argv[2]}")

"""Can a pose reader trained on living people read carvings? Prints and draws what it finds."""
import sys
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent
BONES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,31),(28,32),(0,11),(0,12)]

if __name__ == "__main__":
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(ROOT / "models/pose_landmarker_heavy.task").read_bytes()),
        num_poses=12, min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2)
    out = ROOT / "output"; out.mkdir(exist_ok=True)
    with vision.PoseLandmarker.create_from_options(options) as reader:
        for name in sys.argv[1:]:
            image = cv2.imread(str(ROOT / "photos" / name))
            scale = max(1, 900 / max(image.shape[:2]))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            found = reader.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))).pose_landmarks
            print(name, image.shape, "figures found:", len(found), "mean visibility:", [round(float(np.mean([p.visibility for p in f[11:29]])), 2) for f in found])
            h, w = image.shape[:2]
            for figure in found:
                xy = [(int(p.x * w), int(p.y * h)) for p in figure]
                for a, b in BONES:
                    cv2.line(image, xy[a], xy[b], (0, 255, 255), 3)
                for i in {i for bone in BONES for i in bone}:
                    cv2.circle(image, xy[i], 5, (0, 0, 255) if i % 2 else (255, 80, 0), -1)
            cv2.imwrite(str(out / f"pose_{name}"), image)

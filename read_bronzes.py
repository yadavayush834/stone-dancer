"""Reads the pose of each bronze in the Kadavul photo, one close-up at a time."""
import cv2, json, math
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from read_pose import ROOT, BONES

# x0, y0, x1, y1 of every statue that is fully in the picture
BOXES = {"a1": (135,0,310,200), "a2": (380,0,570,208), "a3": (635,15,815,215), "a4": (870,5,1050,222), "a5": (1090,12,1265,226),
         "a6": (1320,35,1500,232), "a7": (1570,32,1735,236), "b1": (35,422,250,695), "b2": (325,428,545,700), "b3": (615,440,810,702),
         "b4": (880,452,1062,706), "b5": (1140,452,1332,710), "b6": (1370,448,1560,712), "b7": (1640,452,1835,715),
         "c2": (250,935,482,1308), "c3": (548,930,790,1308), "c4": (832,938,1105,1308), "c5": (1155,936,1358,1305),
         "c6": (1428,940,1640,1306), "c7": (1700,942,1965,1306)}

if __name__ == "__main__":
    photo = cv2.imread(str(ROOT / "photos/kadavul_bronzes.jpg"))
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(ROOT / "models/pose_landmarker_heavy.task").read_bytes()),
        min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2)
    tiles, found_names = [], []
    with vision.PoseLandmarker.create_from_options(options) as reader:
        for name, (x0, y0, x1, y1) in BOXES.items():
            pad = 25
            crop = photo[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
            size = 640 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=size, fy=size, interpolation=cv2.INTER_CUBIC)
            tile = np.zeros((640, 640, 3), np.uint8)
            h, w = crop.shape[:2]
            tile[(640 - h) // 2:(640 - h) // 2 + h, (640 - w) // 2:(640 - w) // 2 + w] = crop
            rgb = np.ascontiguousarray(tile[..., ::-1])
            result = reader.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if result.pose_landmarks:
                found_names.append(name)
                xy = [(int(p.x * 640), int(p.y * 640)) for p in result.pose_landmarks[0]]
                for a, b in BONES:
                    cv2.line(tile, xy[a], xy[b], (255, 255, 0), 4)
                for i in {i for bone in BONES for i in bone}:
                    cv2.circle(tile, xy[i], 7, (0, 0, 255) if i % 2 else (255, 80, 0), -1)
            cv2.putText(tile, name, (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            tiles.append(cv2.resize(tile, (320, 320), interpolation=cv2.INTER_AREA))
    print(f"FOUND {len(found_names)} of {len(BOXES)}: {found_names}")
    cv2.imwrite(str(ROOT / "output/bronzes.png"), np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, 20, 5)]))

"""Compare pose readers on real statues: MediaPipe and any number of our own.

    python compare.py --set bronzes --models output/reader/best.pt
    python compare.py --set new --models output/reader/best.pt output/reader2/best.pt

"new" is the final test. Do not use it to choose settings or versions.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import bronze_answers
import new_answers
from bronze_answers import LINES, NAMES
from read_pose import ROOT
from reader.data import JOINTS, SIZE, to_tensor
from reader.model import PoseReader, read
from score_bronzes import mediapipe_guess, score

# Early training poses were blended from these four, so they are never counted.
UNFAIR = {"a3", "a4", "c3", "c4"}
SETS = {"bronzes": ({k: v for k, v in bronze_answers.MARKS.items() if k not in UNFAIR}, ROOT / "output/bronzes"),
        "new": (new_answers.MARKS, ROOT / "output/new_test")}


def mediapipe(photos, answers):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(ROOT / "models/pose_landmarker_heavy.task").read_bytes()),
        min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2)
    result = {}
    with vision.PoseLandmarker.create_from_options(options) as reader:
        for name, photo in photos.items():
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
            found = reader.detect(image).pose_landmarks
            if found:
                result[name] = mediapipe_guess(np.array([[p.x * 640, p.y * 640] for p in found[0]]), answers[name])
    return result


def ours(photos, file):
    model = PoseReader(pretrained=False)
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.eval()
    small = np.stack([cv2.cvtColor(cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                      for p in photos.values()])
    places = (read(model, to_tensor(small, "cpu"))[0].numpy() + 1) * 320
    return {s: {n: places[i, JOINTS.index(n)] for n in NAMES} for i, s in enumerate(photos)}


def draw(photos, predictions, file):
    tiles = []
    for name, photo in photos.items():
        photo, at = photo.copy(), predictions.get(name)
        if at:
            at = [tuple(int(v) for v in at[n]) if n in at else None for n in NAMES]
            for a, b in LINES:
                if at[a] and at[b]:
                    cv2.line(photo, at[a], at[b], (0, 200, 255) if b >= 10 else (255, 220, 0), 3, cv2.LINE_AA)
            for i, p in enumerate(at):
                if p:
                    cv2.circle(photo, p, 8, (0, 0, 255) if i >= 10 else (0, 230, 0), -1)
        cv2.putText(photo, name, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
        tiles.append(cv2.resize(photo, (320, 320), interpolation=cv2.INTER_AREA))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 5)
    cv2.imwrite(str(file), np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, len(tiles), 5)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=SETS, required=True)
    parser.add_argument("--models", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    answers, folder = SETS[args.set]
    photos = {name: cv2.imread(str(folder / f"{name}.png")) for name in answers}
    results = {}
    for label, guess in [("MediaPipe", mediapipe(photos, answers))] + [(m.parent.name, ours(photos, m)) for m in args.models]:
        results[label] = score(guess, answers)
        draw(photos, guess, folder / f"result_{label}.png")
        print("RESULT", f"{label:10}", "  ".join(f"{k} {v:.0%}" if isinstance(v, float) else f"{k}: {v} of {len(answers)}"
                                                 for k, v in results[label].items()))
    (folder / "results.json").write_text(json.dumps(results, indent=1))

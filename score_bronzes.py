"""Scores a pose reader on the 20 bronzes. A joint counts if it is close enough
to the answer: within 20% of the neck-to-pelvis distance.

    python score_bronzes.py        scores Google's MediaPipe as the baseline
"""
import json

import numpy as np

from bronze_answers import MARKS, NAMES

GROUPS = {"body and legs": range(0, 6), "front arms": range(6, 10), "back arms": range(10, 14), "everything": range(14)}


def score(predictions, answers=MARKS):
    """predictions: statue -> {joint name: (x, y)} on the 640 x 640 cut-outs."""
    hits = {g: [0, 0] for g in GROUPS}
    good = 0
    for statue, marks in answers.items():
        limit = 0.2 * np.hypot(marks[0][0] - marks[1][0], marks[0][1] - marks[1][1])
        guess = predictions.get(statue, {})
        right = [None if m is None else NAMES[i] in guess and
                 bool(np.hypot(*np.subtract(guess[NAMES[i]], m)) <= limit) for i, m in enumerate(marks)]
        for g, index in GROUPS.items():
            marked = [right[i] for i in index if right[i] is not None]
            hits[g][0] += sum(marked)
            hits[g][1] += len(marked)
        marked = [r for r in right if r is not None]
        good += sum(marked) >= 0.8 * len(marked)
    return {g: h[0] / h[1] for g, h in hits.items()} | {"statues at least 80% right": good}


def mediapipe_guess(points, marks):
    """Give a two-armed reader the benefit of the doubt: on each side its arm
    counts for whichever stone arm it fits best."""
    at = {"torso": (points[11] + points[12]) / 2, "pelvis": (points[23] + points[24]) / 2}
    # It names sides as the person's own. Take the sides as seen in the picture.
    for side, own in (("l", 1), ("r", 0)):
        at |= {f"thigh_{side}": points[25 + own], f"shin_{side}": points[27 + own]}
        arm = points[13 + own], points[15 + own]
        fits = {}
        for pair in ("front", "back"):
            index = [NAMES.index(f"{pair}_{bone}_{side}") for bone in ("upper", "fore")]
            gaps = [np.hypot(*(a - marks[i])) for a, i in zip(arm, index) if marks[i] is not None]
            fits[pair] = np.mean(gaps) if gaps else np.inf
        pair = min(fits, key=fits.get)
        at |= {f"{pair}_upper_{side}": arm[0], f"{pair}_fore_{side}": arm[1]}
    return at


if __name__ == "__main__":
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from read_pose import ROOT
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(ROOT / "models/pose_landmarker_heavy.task").read_bytes()),
        min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2)
    predictions = {}
    with vision.PoseLandmarker.create_from_options(options) as reader:
        for name, marks in MARKS.items():
            image = cv2.cvtColor(cv2.imread(str(ROOT / f"output/bronzes/{name}.png")), cv2.COLOR_BGR2RGB)
            found = reader.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image)).pose_landmarks
            if found:
                predictions[name] = mediapipe_guess(np.array([[p.x * 640, p.y * 640] for p in found[0]]), marks)
    result = score(predictions) | {"statues found": len(predictions)}
    (ROOT / "output/baseline.json").write_text(json.dumps(result, indent=1))
    perfect = score({s: {n: m for n, m in zip(NAMES, v) if m} for s, v in MARKS.items()})
    print("answer key against itself:", perfect)
    for k, v in result.items():
        print(f"{k:28} {v:.0%}" if isinstance(v, float) else f"{k:28} {v} of 20")

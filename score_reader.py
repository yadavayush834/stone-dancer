"""Test our own pose reader on the 20 real bronzes, next to MediaPipe's score.

    python score_reader.py --model output/reader/best.pt

Unlike MediaPipe, our reader gets no help: every arm must carry its right name.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from bronze_answers import LINES, MARKS, NAMES
from read_pose import ROOT
from reader.data import JOINTS, SIZE, to_tensor
from reader.model import PoseReader, read
from score_bronzes import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "output/reader/best.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = PoseReader(pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval().to(args.device)
    photos = {name: cv2.imread(str(ROOT / f"output/bronzes/{name}.png")) for name in MARKS}
    small = np.stack([cv2.cvtColor(cv2.resize(p, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                      for p in photos.values()])
    places = (read(model, to_tensor(small, args.device))[0].cpu().numpy() + 1) / 2 * 640
    predictions = {s: {n: places[i, JOINTS.index(n)] for n in NAMES} for i, s in enumerate(MARKS)}
    ours = score(predictions)
    baseline = json.loads((ROOT / "output/baseline.json").read_text())
    print(f"{'':28} {'ours':>6} {'MediaPipe':>10}")
    for k, v in ours.items():
        print(f"{k:28} {v:6.0%} {baseline[k]:10.0%}" if isinstance(v, float) else f"{k:28} {v:6} {baseline[k]:10}")
    (args.model.parent / "bronzes.json").write_text(json.dumps(ours, indent=1))
    tiles = []
    for name, photo in photos.items():
        at = [tuple(int(v) for v in predictions[name][n]) for n in NAMES]
        for a, b in LINES:
            cv2.line(photo, at[a], at[b], (0, 200, 255) if b >= 10 else (255, 220, 0), 3, cv2.LINE_AA)
        for i, p in enumerate(at):
            cv2.circle(photo, p, 7, (0, 0, 255) if i >= 10 else (0, 230, 0), -1)
        cv2.putText(photo, name, (560, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        tiles.append(cv2.resize(photo, (320, 320), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(args.model.parent / "bronzes.png"), np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, 20, 5)]))


if __name__ == "__main__":
    main()

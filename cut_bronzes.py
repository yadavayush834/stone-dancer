"""Cut every bronze out of the photo as a 640 x 640 picture, and draw sheets with a grid for marking joints."""
import cv2
import numpy as np

from read_bronzes import BOXES
from read_pose import ROOT


def cut(photo, box, pad=25, size=640):
    x0, y0, x1, y1 = box
    crop = photo[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    scale = size / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = crop.shape[:2]
    tile = np.zeros((size, size, 3), np.uint8)
    tile[(size - h) // 2:(size - h) // 2 + h, (size - w) // 2:(size - w) // 2 + w] = crop
    return tile


if __name__ == "__main__":
    photo = cv2.imread(str(ROOT / "photos/kadavul_bronzes.jpg"))
    folder = ROOT / "output/bronzes"
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name, box in BOXES.items():
        tile = cut(photo, box)
        cv2.imwrite(str(folder / f"{name}.png"), tile)
        for v in range(80, 640, 80):
            cv2.line(tile, (v, 0), (v, 639), (255, 255, 255), 1)
            cv2.line(tile, (0, v), (639, v), (255, 255, 255), 1)
            cv2.putText(tile, str(v), (v + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, str(v), (2, v - 3), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (639, 639), (0, 160, 255), 2)
        cv2.putText(tile, name, (575, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3, cv2.LINE_AA)
        tiles.append(tile)
    for s in range(5):
        a, b, c, e = tiles[s * 4:s * 4 + 4]
        cv2.imwrite(str(folder / f"grid{s + 1}.png"), np.vstack([np.hstack([a, b]), np.hstack([c, e])]))
    print("cut", len(tiles))

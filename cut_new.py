"""Cut 19 other dancing statues out of the Commons photos: the second, untouched test.

Chosen and marked before any pose reader was run on them.
"""
import cv2
import numpy as np

from cut_bronzes import cut
from read_pose import ROOT

# Boxes around the figure, measured on the photo scaled to 320 pixels.
BOXES = {
    "n001": (38, 55, 240, 285), "n002": (28, 40, 218, 255), "n004": (42, 25, 215, 255), "n017": (65, 62, 212, 240),
    "n023": (48, 38, 205, 222), "n028": (55, 45, 250, 262), "n057": (55, 55, 198, 290), "n081": (45, 48, 240, 258),
    "n086": (35, 35, 175, 255), "n090": (58, 98, 192, 225), "n093": (55, 62, 180, 280), "n099": (58, 42, 245, 258),
    "n109": (40, 30, 250, 268), "n112": (45, 42, 238, 265), "n114": (38, 52, 250, 272), "n118a": (15, 32, 160, 215),
    "n118b": (168, 36, 319, 215), "n154": (48, 12, 190, 232), "n155": (5, 30, 195, 305)}

if __name__ == "__main__":
    folder = ROOT / "output/new_test"
    folder.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name, box in BOXES.items():
        photo = cv2.imread(str(ROOT / f"photos/new_test/{name[:4]}.jpg"))
        scale = max(photo.shape[:2]) / 320
        tile = cut(photo, [round(v * scale) for v in box], pad=round(6 * scale))
        cv2.imwrite(str(folder / f"{name}.png"), tile)
        for v in range(80, 640, 80):
            cv2.line(tile, (v, 0), (v, 639), (255, 255, 255), 1)
            cv2.line(tile, (0, v), (639, v), (255, 255, 255), 1)
            for place in ((v + 2, 12), (2, v - 3)):
                cv2.putText(tile, str(v), place, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(tile, str(v), place, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (639, 639), (0, 160, 255), 2)
        cv2.putText(tile, name, (530, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3, cv2.LINE_AA)
        tiles.append(tile)
    tiles.append(np.zeros((640, 640, 3), np.uint8))
    for s in range(5):
        a, b, c, e = tiles[s * 4:s * 4 + 4]
        cv2.imwrite(str(folder / f"grid{s + 1}.png"), np.vstack([np.hstack([a, b]), np.hstack([c, e])]))
    print("cut", len(BOXES))

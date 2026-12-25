import cv2, glob, json, numpy as np
B = [("head","torso"),("torso","pelvis")] + [(a+s,b+s) for s in "lr" for a,b in (("hip_","thigh_"),("thigh_","shin_"),("shin_","foot_"),("shoulder_front_","front_upper_"),("front_upper_","front_fore_"),("front_fore_","front_hand_"),("shoulder_back_","back_upper_"),("back_upper_","back_fore_"),("back_fore_","back_hand_"))]
from dancer.figure import KEYPOINTS
I = {n:i for i,(n,_) in enumerate(KEYPOINTS)}; T = []
for f in sorted(glob.glob("output/trial/*.png"))[:12]:
    im = cv2.resize(cv2.imread(f), None, fx=1.5, fy=1.5); j = json.load(open(f[:-3]+"json"))["joints"]
    for a,b in B:
        c = (0,200,255) if a.startswith(("back","shoulder_back")) else (255,220,0)
        cv2.line(im, tuple(int(v*1.5) for v in j[I[a]][:2]), tuple(int(v*1.5) for v in j[I[b]][:2]), c, 1, cv2.LINE_AA)
    for x,y,v in j: cv2.circle(im, (int(x*1.5),int(y*1.5)), 3, (0,230,0) if v else (0,0,255), -1)
    T.append(im)
if len(T) == 12: cv2.imwrite("output/trial_sheet.png", np.vstack([np.hstack(T[r:r+4]) for r in (0,4,8)]))

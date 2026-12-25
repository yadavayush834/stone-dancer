import sys
sys.path.insert(0, '.')
import cv2, numpy as np, torch, bronze_answers as B, score_bronzes as S
from reader.data import JOINTS, to_tensor
from reader.model import PoseReader, read
m = PoseReader(pretrained=False); m.load_state_dict(torch.load('output/reader/best.pt', map_location='cpu', weights_only=True)); m.eval()
names = list(B.MARKS)
x = np.stack([cv2.cvtColor(cv2.resize(cv2.imread(f'output/bronzes/{n}.png'), (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for n in names])
at = (read(m, to_tensor(x, 'cpu'))[0].numpy() + 1) * 320
ours = {s: {n: at[i, JOINTS.index(n)] for n in B.NAMES} for i, s in enumerate(names)}
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from read_pose import ROOT
o = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=(ROOT / 'models/pose_landmarker_heavy.task').read_bytes()), min_pose_detection_confidence=.2, min_pose_presence_confidence=.2)
google = {}
with vision.PoseLandmarker.create_from_options(o) as r:
    for n in names:
        f = r.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(cv2.imread(f'output/bronzes/{n}.png'), cv2.COLOR_BGR2RGB))).pose_landmarks
        if f: google[n] = S.mediapipe_guess(np.array([[p.x * 640, p.y * 640] for p in f[0]]), B.MARKS[n])
full, used = dict(B.MARKS), {'a3', 'a4', 'c3', 'c4'}
for title, keep in (('16 bronzes never used', set(full) - used), ('4 bronzes used for poses', used)):
    S.MARKS.clear(); S.MARKS.update({k: v for k, v in full.items() if k in keep})
    print('RESULT', title)
    for who, p in (('ours', ours), ('google', google)):
        print('RESULT  ', who, {k: round(v, 2) for k, v in S.score(p).items()})

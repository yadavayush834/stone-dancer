# Stone Dancer

**Dancers carved on Indian temples have been standing still for a thousand years. This project wants to turn a photo of one into a stone figure that comes alive and dances.**

![A stone dancer steps out of the wall and dances](docs/dancer.gif)

*Made in Blender from four poses that were read by eye from bronze statues. The movement between the poses is invented.*

> **Work in progress.** The dancer and the pose reader both work, but they are not connected yet: you cannot put in a photo and get a dance out.

## Why it needs its own AI

Many of these dancers have **four arms**. Ordinary pose readers only know people with two, and often do not see a statue at all. So this project trains its own reader, on dancers made in Blender where the exact position of every joint is known.

![Computer-made training pictures](docs/training_pictures.jpg)

*Training pictures. Green joints are visible, red ones are hidden.*

## Results

Share of joints placed correctly (within 20% of the neck-to-pelvis distance) on 19 real statues from museums and temples. All joints were marked by eye before any reader was run on them.

| | Google MediaPipe | Our first reader | Our second reader |
|---|---|---|---|
| Body and legs | 35% | 58% | **63%** |
| Front arms | 9% | 9% | **32%** |
| Back arms | 24% | **48%** | 46% |
| **All joints** | 27% | 47% | **53%** |
| Statues at least 80% right | 1 of 19 | 2 of 19 | 2 of 19 |

![Joints found on four real bronzes](docs/pose_reader.jpg)

*Second reader on real bronzes, with its mistakes: legs are mostly right, arms crossing the chest often are not.*

How to read these numbers fairly:

- MediaPipe was made for people with two arms. On each side, its arm was counted for whichever stone arm it fitted best.
- On 16 other bronzes the second reader gets 84% and MediaPipe 22%. That number flatters our reader, because its training pictures were improved after looking at mistakes on those same bronzes.
- Most of the 19 statues show the same Nataraja pose, and four have more than four arms, so only their body and legs are scored.

## Try it

Needs Python 3.12 and [Blender](https://www.blender.org/download/) 5.3. Commands are for Windows.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m unittest tests.test_figure tests.test_random_pose tests.test_reader
```

**Repeat the test on real statues.** Download Google's [pose_landmarker_heavy.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task) into a folder called `models` first.

```
.venv\Scripts\python cut_new.py
.venv\Scripts\python compare.py --set new --models weights/pose_reader.pt
```

The pictures with the joints drawn on them are saved in `output/new_test`.

**Make the dance video:**

```
blender -b --factory-startup --python blender/dance.py -- --out output/dancer.blend --frames output/frames
.venv\Scripts\python make_video.py output/frames output/stone_dancer.mp4
```

**Train the reader yourself** (about 13 minutes on a laptop RTX 5060, plus up to two hours to make the pictures). Both steps can be stopped and started again.

```
powershell -ExecutionPolicy Bypass -File make_pictures.ps1 -Count 6000 -Workers 3 -Out output/pictures2
.venv\Scripts\python train_reader.py --data output/pictures2 --out output/reader2
```

## What is where

| | |
|---|---|
| `dancer/` | The four-armed skeleton, its poses and the random pose maker |
| `blender/` | The stone dancer, the dance and the training pictures |
| `reader/`, `train_reader.py` | The four-arm pose reader. Its first layers start from ResNet-18 trained on ImageNet |
| `weights/` | The trained second reader |
| `compare.py`, `*_answers.py` | The test on real statues and the joints marked by eye |
| `photos/` | Test photos with their credits |

## Roadmap

- [x] Four-armed stone dancer that moves in Blender
- [x] Own four-arm pose reader
- [ ] Photo in, dancing statue out, with joints you can drag to correct them
- [ ] Better reading of crossed arms, worn stone and busy backgrounds

## Honest limits

- A photo has no depth, so how far a limb comes forward is a guess.
- The movement between poses is invented. It is not a historical record of the karanas, and experts disagree on how they moved.

## Photo credits

The photos belong to their authors and keep their own licences (public domain, CC0, CC BY and CC BY-SA). Authors, licences and sources are listed in [photos/credits.json](photos/credits.json) and [photos/new_test/credits.json](photos/new_test/credits.json). The photo of the Kadavul bronzes is by Himalayan Academy Publications, Kapaa, Kauai, Hawaii (CC BY-SA 2.5).

The four photos in the picture above are from Wikimedia Commons and are public domain or CC0: the Nataraja bronzes of the Linden-Museum, the Museum Rietberg (photo: Andreas Praefcke), the Musée Guimet and the Art Institute of Chicago. The joints were drawn on by this project.

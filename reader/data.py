"""Training pictures for the pose reader, and the random changes made to them.

Joints are kept as x, y from -1 to 1 across the picture, plus visible 0/1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dancer.figure import KEYPOINTS

JOINTS = [name for name, _ in KEYPOINTS]
# Mirroring a picture turns every left joint into a right one.
MIRRORED = [JOINTS.index(n[:-1] + {"l": "r", "r": "l"}[n[-1]] if n[-2:] in ("_l", "_r") else n) for n in JOINTS]
SIZE = 256


def pack(folder: Path):
    """Put all finished pictures in one file that is read from disk as needed."""
    import cv2
    labels = sorted(folder.glob("*.json"))
    if not labels:
        raise SystemExit(f"no pictures in {folder}")
    images_file, joints_file = (folder / f"packed_{len(labels)}_{kind}.npy" for kind in ("images", "joints"))
    if not joints_file.exists():
        images = np.lib.format.open_memmap(images_file, "w+", np.uint8, (len(labels), SIZE, SIZE, 3))
        joints = np.zeros((len(labels), len(JOINTS), 3), np.float32)
        for i, label in enumerate(labels):
            images[i] = cv2.cvtColor(cv2.imread(str(label.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
            joints[i] = json.loads(label.read_text(encoding="utf-8"))["joints"]
        joints[..., :2] = joints[..., :2] / SIZE * 2 - 1
        images.flush()
        np.save(joints_file, joints)   # written last: if it exists, the images are complete
    return np.load(images_file, mmap_mode="r"), np.load(joints_file)


def to_tensor(images, device):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 255


def move(images, joints, generator=None):
    """Mirror, turn, resize and shift every picture, together with its joints."""
    n, device = len(images), images.device

    def rand(low, high):
        return torch.rand(n, device=device, generator=generator) * (high - low) + low
    flip = rand(0, 1) < 0.5
    angle, scale = torch.deg2rad(rand(-20, 20)), torch.exp(rand(-.3, .3))
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    # grid_sample wants the map from new position to old position.
    turn = torch.stack([torch.stack([cos, -sin], 1), torch.stack([sin, cos], 1)], 1)
    turn[:, :, 0] *= torch.where(flip, -1.0, 1.0)[:, None]
    shift = torch.stack([rand(-.15, .15), rand(-.15, .15)], 1)
    grid = F.affine_grid(torch.cat([turn, shift[:, :, None]], 2), images.shape, align_corners=False)
    edge = ("zeros", "border", "reflection")[int(torch.randint(3, (1,), device=device, generator=generator))]
    images = F.grid_sample(images, grid, padding_mode=edge, align_corners=False)
    places = (joints[..., :2] - shift[:, None]) @ torch.linalg.inv(turn).transpose(1, 2)
    joints = torch.cat([places, joints[..., 2:]], 2)
    return images, torch.where(flip[:, None, None], joints[:, MIRRORED], joints)


def disguise(images):
    """Change colours, light and sharpness, so the reader learns shape and not paint."""
    n, _, h, w = images.shape
    device = images.device

    def rand(low, high, *shape):
        return torch.rand(n, *(shape or (1, 1, 1)), device=device) * (high - low) + low
    # A faint second picture, like a reflection in museum glass.
    other = images[torch.randperm(n, device=device)]
    images = torch.maximum(images, other * rand(0, .45) * (rand(0, 1) < .3))
    images = images.clamp(1e-4, 1) ** torch.exp(rand(-.5, .5))
    images = images * rand(.6, 1.4) * rand(.75, 1.25, 3, 1, 1)
    mean = images.mean((1, 2, 3), keepdim=True)
    images = (images - mean) * rand(.6, 1.5) + mean
    grey = images.mean(1, keepdim=True)
    images = torch.where(rand(0, 1) < .2, grey.expand_as(images), images)
    if torch.rand(1) < .5:   # small or soft photos
        small = int(h * float(torch.rand(1) * .6 + .25))
        images = F.interpolate(F.interpolate(images, (small, small), mode="area"), (h, w), mode="bilinear")
    # Cover a few patches, so the reader has to use the rest of the body.
    ys, xs = torch.arange(h, device=device)[None, None, :, None], torch.arange(w, device=device)[None, None, None]
    for _ in range(2):
        cy, cx, ry, rx = rand(0, h), rand(0, w), rand(8, 28), rand(8, 28)
        cover = ((ys - cy).abs() < ry) & ((xs - cx).abs() < rx) & (rand(0, 1) < .35)
        images = torch.where(cover, rand(0, 1, 3, 1, 1).expand_as(images), images)
    return (images + torch.randn_like(images) * rand(0, .06)).clamp(0, 1)

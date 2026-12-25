"""Pose reader: a picture goes in, one 64 x 64 map per joint comes out.

The first layers start from ResNet-18 trained on ordinary photos (ImageNet),
because our own pictures are all computer made. Everything else is ours.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from reader.data import JOINTS, MIRRORED

MAP = 64


class PoseReader(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.side = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in (64, 128, 256, 512)])
        self.merge = nn.ModuleList([nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128),
                                                  nn.ReLU(inplace=True)) for _ in range(3)])
        self.maps = nn.Conv2d(128, len(JOINTS), 1)
        self.seen = nn.Linear(512, len(JOINTS))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[:, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[:, None, None])

    def forward(self, images):
        x, levels = self.stem((images - self.mean) / self.std), []
        for stage in self.stages:
            x = stage(x)
            levels.append(x)
        seen = self.seen(x.mean((2, 3)))
        x = self.side[3](levels[3])
        for i in (2, 1, 0):
            x = self.merge[i](F.interpolate(x, scale_factor=2, mode="bilinear") + self.side[i](levels[i]))
        return self.maps(x), seen


def centres(device):
    return (torch.arange(MAP, device=device) + .5) / MAP * 2 - 1


def average_place(chance):
    """Mean position of each map; chance is batch x joints x MAP x MAP and sums to 1."""
    c = centres(chance.device)
    return torch.stack([(chance.sum(2) * c).sum(2), (chance.sum(3) * c).sum(2)], 2)


def target_maps(places, spread=1.5):
    c = centres(places.device)
    width = spread * 2 / MAP
    x = torch.exp(-((c - places[..., :1]) / width) ** 2 / 2)
    y = torch.exp(-((c - places[..., 1:2]) / width) ** 2 / 2)
    maps = y[..., :, None] * x[..., None, :]
    return maps / maps.sum((2, 3), keepdim=True).clamp_min(1e-8)


def loss_function(maps, seen, joints):
    maps, seen = maps.float(), seen.float()
    places, visible = joints[..., :2], joints[..., 2]
    inside = (places.abs() < 1).all(2).float()
    weight = inside * (.4 + .6 * visible)   # hidden joints are a guess, so they count less
    log = F.log_softmax(maps.flatten(2), 2)
    shape = -(target_maps(places).flatten(2) * log).sum(2)
    distance = (average_place(log.exp().view_as(maps)) - places).abs().sum(2)
    total = weight.sum().clamp_min(1)
    return ((shape + 4 * distance) * weight).sum() / total + .3 * F.binary_cross_entropy_with_logits(seen, visible * inside)


def find_joints(maps):
    """Best place for each joint: the peak, refined by its close surroundings. Also how peaked it is."""
    chance = F.softmax(maps.float().flatten(2), 2).view_as(maps)
    peak = chance.flatten(2).argmax(2)
    grid = torch.arange(MAP, device=maps.device)
    near = ((grid[None, None, :, None] - (peak // MAP)[..., None, None]).abs() <= 3) & \
           ((grid[None, None, None, :] - (peak % MAP)[..., None, None]).abs() <= 3)
    local = chance * near
    mass = local.sum((2, 3), keepdim=True)
    return average_place(local / mass), mass[..., 0, 0]


@torch.no_grad()
def read(model, images):
    """Read each picture and its mirror image, and average the two."""
    maps, seen = model(images)
    other, other_seen = model(images.flip(3))
    places, sure = find_joints((maps.float() + other.float().flip(3)[:, MIRRORED]) / 2)
    return places, sure, torch.sigmoid((seen.float() + other_seen.float()[:, MIRRORED]) / 2)

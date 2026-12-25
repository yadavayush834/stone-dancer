"""Four-armed dancer: skeleton, poses and movement. Plain numpy, no Blender.

Axes: X points to the viewer's right, -Y towards the viewer, Z up. Metres.
Sides are named as the viewer sees them: "l" is the left of the picture.
A pose is a set of directions, one per bone, so it can be read off a photo.
"""
from __future__ import annotations

import numpy as np

# bone: (joint it starts from, length)
BONES = {"waist": ("pelvis", 0.17), "torso": ("waist", 0.30), "head": ("torso", 0.25)}
for _s in "lr":
    BONES |= {f"thigh_{_s}": (f"hip_{_s}", 0.42), f"shin_{_s}": (f"thigh_{_s}", 0.40), f"foot_{_s}": (f"shin_{_s}", 0.17)}
    for _p in ("front", "back"):
        BONES |= {f"{_p}_upper_{_s}": (f"shoulder_{_p}_{_s}", 0.27), f"{_p}_fore_{_s}": (f"{_p}_upper_{_s}", 0.24),
                  f"{_p}_hand_{_s}": (f"{_p}_fore_{_s}", 0.13)}
AXES = ("shoulders", "hips")   # directions pointing to the viewer's right

# Joints the pose reader has to find, with the thickness of the stone around them.
KEYPOINTS = [("head", .10), ("torso", .09), ("pelvis", .16)]
for _s in "lr":
    KEYPOINTS += [(f"hip_{_s}", .13), (f"thigh_{_s}", .08), (f"shin_{_s}", .06), (f"foot_{_s}", .06)]
    for _p in ("front", "back"):
        KEYPOINTS += [(f"shoulder_{_p}_{_s}", .09), (f"{_p}_upper_{_s}", .06), (f"{_p}_fore_{_s}", .05), (f"{_p}_hand_{_s}", .04)]


def d(x, z, y=0.0):
    """Direction as seen in a photo (x right, z up). Negative y is towards us."""
    v = np.array([x, y, z], float)
    return v / np.linalg.norm(v)


def pose(**given):
    base = {"waist": d(0, 1), "torso": d(0, 1), "head": d(0, 1), "shoulders": d(1, 0), "hips": d(1, 0),
            "back_upper_l": d(-.72, -.62, .20), "back_fore_l": d(-.38, .92, -.10), "back_hand_l": d(-.05, 1, -.10),
            "back_upper_r": d(.72, -.62, .20), "back_fore_r": d(.45, .88, -.10), "back_hand_r": d(.45, .90, -.10),
            "foot_l": d(-.60, -.12, -.80), "foot_r": d(.60, -.12, -.80)}
    return base | given


# Read by eye from the Kadavul bronzes (names are the boxes in read_bronzes.py).
# Depth (y) cannot be seen in one photo, so it is an informed guess.
POSES = {
    "a4": pose(front_upper_l=d(-.28, -.95), front_fore_l=d(-.05, -1, -.12), front_hand_l=d(0, -1, -.05),
               front_upper_r=d(.28, -.95), front_fore_r=d(.05, -1, -.12), front_hand_r=d(0, -1, -.05),
               thigh_l=d(-.05, -1, -.03), shin_l=d(0, -1, .04), thigh_r=d(.05, -1, -.03), shin_r=d(0, -1, .04)),
    "a3": pose(front_upper_l=d(-.70, -.70, .05), front_fore_l=d(.45, -.72, -.45), front_hand_l=d(.75, -.45, -.30),
               front_upper_r=d(.72, -.66, -.10), front_fore_r=d(-.72, .25, -.62), front_hand_r=d(-.75, .55, -.25),
               thigh_l=d(-.62, -.52, -.58), shin_l=d(.42, -.88, .22), thigh_r=d(.62, -.52, -.58), shin_r=d(-.42, -.88, .22)),
    "c3": pose(torso=d(-.10, 1), head=d(.06, 1),
               front_upper_l=d(-.45, -.88, -.08), front_fore_l=d(-.34, -.92, -.18), front_hand_l=d(-.25, -.95, -.10),
               front_upper_r=d(.97, .02, -.22), front_fore_r=d(.86, .42, -.25), front_hand_r=d(.72, -.68, -.12),
               thigh_l=d(.62, .02, -.76), shin_l=d(.74, -.62, -.18), foot_l=d(.80, -.18, -.50),
               thigh_r=d(.20, -.88, -.42), shin_r=d(-.22, -.92, .30)),
    "c4": pose(waist=d(.05, 1), torso=d(.06, 1), head=d(.10, 1),
               front_upper_l=d(-.76, -.62, -.10), front_fore_l=d(-.82, -.54, -.15), front_hand_l=d(-.45, -.88, -.05),
               front_upper_r=d(.97, -.12, -.15), front_fore_r=d(.92, .34, -.12), front_hand_r=d(.72, -.66, -.10),
               thigh_l=d(-.52, -.72, -.42), shin_l=d(.18, -.96, .20), thigh_r=d(.30, -.86, -.38), shin_r=d(-.46, -.86, .20)),
}


def joints(p):
    """End position of every bone, with the pelvis at the origin."""
    at = {"pelvis": np.zeros(3)}
    for side, sign in (("l", -1), ("r", 1)):
        at[f"hip_{side}"] = sign * 0.095 * p["hips"] - np.array([0, 0, 0.04])
    for name in ("waist", "torso"):
        at[name] = at[BONES[name][0]] + BONES[name][1] * p[name]
    for side, sign in (("l", -1), ("r", 1)):
        base = at["torso"] + sign * 0.185 * p["shoulders"] - 0.055 * p["torso"]
        at[f"shoulder_front_{side}"] = base + np.array([0, -0.02, 0])
        at[f"shoulder_back_{side}"] = base + np.array([0, 0.055, 0.01])
    for name, (start, length) in BONES.items():
        if name not in at:
            at[name] = at[start] + length * p[name]
    return at


def blend(p, q, t):
    """Turn every bone from pose p to pose q along the shortest arc."""
    result = {}
    for name in p:
        a, b = p[name], q[name]
        angle = np.arccos(np.clip(a @ b, -1, 1))
        if angle < 1e-4:
            result[name] = b
        elif angle > np.pi - 1e-3:
            # Opposite directions have no shortest arc: go round the front.
            middle = d(0, 0, -1) if abs(a[1]) < 0.9 else d(0, 1)
            return_a, return_b = (a, middle) if t < 0.5 else (middle, b)
            half, u = np.arccos(np.clip(return_a @ return_b, -1, 1)), 2 * t if t < 0.5 else 2 * t - 1
            v = np.sin((1 - u) * half) * return_a + np.sin(u * half) * return_b
            result[name] = v / np.linalg.norm(v)
        else:
            v = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)
            result[name] = v / np.linalg.norm(v)
    return result


def ground(at):
    """Pelvis position that puts the lowest foot on the floor.

    Balance: the pelvis stays above whichever feet carry the weight.
    """
    soles = {s: min(at[f"shin_{s}"][2] - 0.045, at[f"foot_{s}"][2] - 0.025) for s in "lr"}
    lowest = min(soles.values())
    weight = {s: np.exp(-(soles[s] - lowest) / 0.05) for s in "lr"}
    foot = sum(weight[s] * at[f"shin_{s}"] for s in "lr") / sum(weight.values())
    return np.array([-foot[0], 0.0, -lowest])


def perform(order, step=1.1, hold=0.5, still=1.0, fps=24):
    """Frames of (pose, pelvis position, how far out of the wall 0..1).

    It is stone, wakes up, dances through the poses, returns and freezes.
    The movement BETWEEN the carved poses is invented, not historical.
    """
    def ease(t):
        return t * t * t * (t * (6 * t - 15) + 10)
    frames = []

    def add(p, out):
        frames.append((p, ground(joints(p)) + np.array([0, -0.42 * out, 0]), out))
    first = POSES[order[0]]
    frames_in = {k: max(1, round(v * fps)) for k, v in (("step", step), ("hold", hold), ("still", still))}
    for _ in range(frames_in["still"]):
        add(first, 0.0)
    stops = [*order, order[0]]
    for i, (a, b) in enumerate(zip(stops, stops[1:])):
        start, end = float(i > 0), float(i < len(stops) - 2)
        for f in range(1, frames_in["step"] + 1):
            t = ease(f / frames_in["step"])
            add(blend(POSES[a], POSES[b], t), start + (end - start) * t)
        for _ in range(frames_in["hold"]):
            add(POSES[b], end)
    for _ in range(frames_in["still"]):
        add(first, 0.0)
    return frames

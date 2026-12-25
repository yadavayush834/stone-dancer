"""Endless believable dance poses for training pictures.

Nothing here is copied from the bronzes the reader is tested on.
"""
from __future__ import annotations

import numpy as np

from .figure import BONES, blend, d, joints, pose

LEGS = {
    # knees bent outwards, feet apart
    "squat": dict(thigh_l=d(-.62, -.52, -.58), shin_l=d(.42, -.88, .22), thigh_r=d(.62, -.52, -.58), shin_r=d(-.42, -.88, .22)),
    # both legs nearly straight
    "stand": dict(thigh_l=d(-.10, -1, -.06), shin_l=d(.02, -1, .06), thigh_r=d(.10, -1, -.06), shin_r=d(-.02, -1, .06)),
    # upright, legs side by side
    "together": dict(thigh_l=d(.03, -1, -.03), shin_l=d(.01, -1, .04), thigh_r=d(-.03, -1, -.03), shin_r=d(-.01, -1, .04)),
    # left leg swung across the body, right leg carries the weight
    "across": dict(thigh_l=d(.62, .02, -.76), shin_l=d(.74, -.62, -.18), foot_l=d(.80, -.18, -.50),
                   thigh_r=d(.20, -.88, -.42), shin_r=d(-.22, -.92, .30)),
    # left foot lifted to the other knee
    "lifted": dict(thigh_l=d(-.78, -.12, -.60), shin_l=d(.88, -.40, -.10), foot_l=d(.75, -.50, -.40),
                   thigh_r=d(.24, -.88, -.40), shin_r=d(-.26, -.92, .28)),
    # left leg kicked up high at the side
    "kick": dict(thigh_l=d(-.80, .10, -.55), shin_l=d(-.25, .95, -.15), foot_l=d(-.20, .85, -.45),
                 thigh_r=d(.16, -.92, -.35), shin_r=d(-.20, -.94, .28)),
    # ankles crossed
    "crossed": dict(thigh_l=d(-.34, -.76, -.55), shin_l=d(.60, -.76, .22), thigh_r=d(.34, -.76, -.55), shin_r=d(-.56, -.72, .40)),
}
LIMBS = [(f"{p}_upper_{s}", f"{p}_fore_{s}") for p in ("front", "back") for s in "lr"]
LEG_PAIRS = [(f"thigh_{s}", f"shin_{s}") for s in "lr"]


def mirror(p):
    """The same pose seen in a mirror."""
    result = {}
    for name, v in p.items():
        flipped = v * np.array([-1, 1, 1])
        if name in ("shoulders", "hips"):
            result[name] = -flipped   # these always point to the viewer's right
        elif name.endswith(("_l", "_r")):
            result[name[:-1] + ("r" if name[-1] == "l" else "l")] = flipped
        else:
            result[name] = flipped
    return result


def bend(a, b):
    """Angle between two bones in degrees. 0 is a straight limb."""
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def believable(p):
    """Rejects broken limbs, hands inside the body and folded-over trunks."""
    if any(bend(p[a], p[b]) > 150 for a, b in LIMBS + LEG_PAIRS):
        return False
    # A knee bends backwards: the lower leg may not swing in front of the thigh line.
    if any((p[b] - p[a])[1] < -0.35 for a, b in LEG_PAIRS):
        return False
    at = joints(p)
    trunk = [at["pelvis"], at["waist"], (at["waist"] + at["torso"]) / 2, at["torso"]]
    for name in (f"{part}_{kind}_{s}" for part in ("front", "back") for kind in ("fore", "hand") for s in "lr"):
        if min(np.linalg.norm((at[name] - t) / (1.25, 0.9, 1)) for t in trunk) < 0.12:
            return False
    return True


def wobble(p, rng, amount):
    """Turn every bone by a small random angle (amount in radians)."""
    result = {}
    for name, v in p.items():
        small = name in ("waist", "torso", "head", "shoulders", "hips")
        w = v + rng.normal(0, amount * (0.45 if small else 1), 3)
        result[name] = w / np.linalg.norm(w)
    return result


def random_arm(rng, side):
    sign = -1 if side == "l" else 1
    upper = d(sign * rng.uniform(.15, 1), rng.uniform(-1, .75), rng.uniform(-.75, .25))
    fore = rng.normal(0, 1, 3) + upper * 0.8 + np.array([0, -.35, .1])
    fore /= np.linalg.norm(fore)
    return upper, fore, loose_hand(fore, rng)


def loose_hand(fore, rng, amount=.45):
    hand = fore + rng.normal(0, amount, 3)
    return hand / np.linalg.norm(hand)


def reach(shoulder, target, elbow_towards, side):
    """Upper arm and forearm directions that bring the wrist to the target."""
    a, b = BONES[f"front_upper_{side}"][1], BONES[f"front_fore_{side}"][1]
    way = target - shoulder
    distance = np.linalg.norm(way)
    way = way / distance
    distance = np.clip(distance, abs(a - b) + .06, (a + b) * .995)
    along = (a * a - b * b + distance * distance) / (2 * distance)
    out = elbow_towards - way * (elbow_towards @ way)
    out /= np.linalg.norm(out)
    elbow = way * along + out * np.sqrt(max(0, a * a - along * along))
    return elbow / a, (way * distance - elbow) / b


def folded_arm(p, rng, side):
    """Hand in front of the chest, belly or face, on the hip, or across to the other side."""
    sign, at = -1 if side == "l" else 1, joints(p)
    goal = rng.choice(["chest", "belly", "hip", "across", "face"], p=(.32, .16, .2, .22, .1))
    target = {"chest": at["torso"] + [sign * rng.uniform(-.08, .12), -rng.uniform(.14, .26), -rng.uniform(.02, .20)],
              "belly": at["waist"] + [sign * rng.uniform(-.08, .12), -rng.uniform(.14, .24), rng.uniform(-.08, .08)],
              "hip": at["pelvis"] + [sign * rng.uniform(.17, .24), -rng.uniform(.0, .12), rng.uniform(-.02, .12)],
              "across": at["torso"] + [-sign * rng.uniform(.10, .42), -rng.uniform(.16, .30), rng.uniform(-.30, .08)],
              "face": at["head"] + [sign * rng.uniform(.02, .16), -rng.uniform(.16, .26), rng.uniform(-.22, .0)]}[goal]
    elbow = np.array([sign * rng.uniform(.4, 1), rng.uniform(-.35, .35), rng.uniform(-1, .1)])
    upper, fore = reach(at[f"shoulder_front_{side}"], target, elbow, side)
    return upper, fore, loose_hand(fore, rng, .55)


def hanging_arm(rng, side):
    sign = -1 if side == "l" else 1
    upper = d(sign * rng.uniform(.05, .4), -1, rng.uniform(-.2, .1))
    fore = d(sign * rng.uniform(-.15, .35), -1, rng.uniform(-.45, 0))
    return upper, fore, loose_hand(fore, rng, .3)


def raised_arm(rng, side):
    """Elbow out, forearm up, as when holding something high."""
    sign = -1 if side == "l" else 1
    upper = d(sign * rng.uniform(.5, 1), rng.uniform(-.9, .3), rng.uniform(-.1, .4))
    fore = d(sign * rng.uniform(-.5, .8), rng.uniform(.3, 1), rng.uniform(-.4, .1))
    return upper, fore, loose_hand(fore, rng)


def random_pose(rng):
    """One believable pose. The generator decides everything, so seeds repeat."""
    kinds = list(LEGS)
    while True:
        p = pose(**LEGS[rng.choice(kinds, p=[{"squat": .22, "stand": .12, "together": .14, "across": .15, "lifted": .15,
                                              "kick": .11, "crossed": .11}[k] for k in kinds])])
        if rng.random() < .35:
            p = blend(p, pose(**LEGS[rng.choice(kinds)]), rng.uniform(.1, .6))
        lean = rng.normal(0, .13)
        p["waist"], p["torso"] = d(lean, 1, rng.normal(0, .05)), d(rng.normal(lean, .10), 1, rng.normal(0, .07))
        def place(part, side, arm):
            for bone, v in zip(("upper", "fore", "hand"), arm):
                p[f"{part}_{bone}_{side}"] = v
        for side in "lr":
            place("back", side, raised_arm(rng, side) if rng.random() < .65 else random_arm(rng, side))
            place("front", side, hanging_arm(rng, side) if rng.random() < .22 else random_arm(rng, side))
        for side in "lr":
            if rng.random() < .42:
                place("front", side, folded_arm(p, rng, side))
        p = wobble(p, rng, 0.10)
        # Keep the shoulder and hip lines square to the trunk.
        for axis, up in (("shoulders", "torso"), ("hips", "waist")):
            v = p[axis] - p[up] * (p[axis] @ p[up])
            p[axis] = v / np.linalg.norm(v)
        if rng.random() < 0.5:
            p = mirror(p)
        if believable(p):
            return p

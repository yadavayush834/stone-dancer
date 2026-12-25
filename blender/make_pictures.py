"""Training pictures: random dancers with the exact place of every joint.

    blender -b --factory-startup --python blender/make_pictures.py -- --count 200 --seed 0 --out output/pictures

Every picture NNNNNN.png has a NNNNNN.json with 27 joints: x, y in pixels and
whether the joint can be seen or is hidden behind something.
Existing pictures are kept, so an interrupted run can be repeated.
"""
import argparse
import json
import sys
from math import cos, radians, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "blender")]

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402

import dance  # noqa: E402
from dancer.figure import KEYPOINTS, ground, joints  # noqa: E402
from dancer.random_pose import random_pose  # noqa: E402

SIZE = 256


def paint(material, rng, dim=1.0):
    """Stone of many colours, bronze or gold."""
    nodes = material.node_tree.nodes
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    ramp = next(n for n in nodes if n.type == "VALTORGB")
    metal = rng.random() < 0.45
    if metal:
        light = np.array([rng.uniform(.55, .95), rng.uniform(.33, .62), rng.uniform(.08, .28)]) * rng.uniform(.5, 1)
        dark = light * rng.uniform(.35, .8)
    else:
        grey = rng.uniform(.12, .6)
        light = np.clip(grey * np.array([1, rng.uniform(.68, 1), rng.uniform(.42, 1)]), 0, 1)
        dark = light * rng.uniform(.25, .7)
    dark, light = dark * dim, light * dim
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*dark, 1), (*light, 1)
    shader.inputs["Metallic"].default_value = float(metal)
    shader.inputs["Roughness"].default_value = rng.uniform(.18, .5) if metal else rng.uniform(.65, 1)
    next(n for n in nodes if n.type == "BUMP").inputs["Strength"].default_value = rng.uniform(0, .25 if metal else 1)


def light_up(lights, world, rng, dark):
    for lamp in lights:
        angle, height = radians(rng.uniform(-80, 80)), rng.uniform(.4, 4)
        lamp.location = (3.2 * sin(angle), -3.2 * cos(angle), height)
        lamp.rotation_euler = (Vector((0, 0, .9)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
        lamp.data.energy, lamp.data.size = rng.uniform(130 if dark else 20, 330), rng.uniform(.1, 2)
        lamp.data.color = (1, rng.uniform(.65, 1), rng.uniform(.4, 1))
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (*rng.uniform(.2, 1, 3), 1)
    background.inputs[1].default_value = rng.uniform(.003, .05) if dark else rng.uniform(.05, .8)


def aim(camera, points, rng, on_floor):
    """Any viewpoint a visitor could have, with the dancer roughly filling the frame."""
    centre = (points.min(0) + points.max(0)) / 2
    yaw, pitch, roll = radians(rng.normal(0, 22)), radians(rng.uniform(-28, 12)), radians(rng.normal(0, 4))
    camera.data.lens = rng.uniform(35, 90)
    reach = np.linalg.norm(points - centre, axis=1).max() * rng.uniform(1.05, 1.5)
    distance = reach / (18 / camera.data.lens)
    if on_floor:
        # From below the floor's edge the feet would be hidden in every picture.
        pitch = max(pitch, -float(np.arcsin(min(1, max(0, centre[2] - .25) / distance))))
    away = np.array([sin(yaw) * cos(pitch), -cos(yaw) * cos(pitch), sin(pitch)])
    camera.location = Vector(centre + away * distance + rng.normal(0, .05, 3))
    turn = Vector(-away).to_track_quat("-Z", "Y")
    camera.rotation_euler = turn.to_euler()
    camera.rotation_euler.rotate_axis("Z", roll)


def visible(scene, graph, camera, point, own_radius):
    """A joint lies inside the stone, so stop the ray one limb thickness early."""
    start = camera.matrix_world.translation
    ray = Vector(point) - start
    hit, *_ = scene.ray_cast(graph, start, ray.normalized(), distance=max(0, ray.length - own_radius))
    return not hit


def props(material):
    """Round pedestal and two things to hold; shown in some pictures."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=.5, depth=1, location=(0, 0, -.5))
    pedestal = bpy.context.object
    bevel = pedestal.modifiers.new("Rim", "BEVEL")
    bevel.width, bevel.segments = .05, 3
    held = []
    for _ in range(2):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1)
        bpy.ops.object.shade_smooth()
        held.append(bpy.context.object)
    for obj in (pedestal, *held):
        obj.data.materials.append(material)
    return pedestal, held


def show(objects, yes):
    for obj in objects:
        obj.hide_render = obj.hide_viewport = not yes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="number of the first picture")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    args.out.mkdir(parents=True, exist_ok=True)
    numbers = [n for n in range(args.seed, args.seed + args.count) if not (args.out / f"{n:06d}.json").exists()]
    if not numbers:
        print("PICTURES OK: nothing left to do")
        return
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    generators = [np.random.default_rng([n, 7]) for n in numbers]
    frames, others = [], []
    for rng in generators:
        p = random_pose(rng)
        # Free standing, touching the wall, or half sunk in it like a relief.
        out = rng.choice([0.0, rng.uniform(.1, .4), 1.0], p=(.3, .3, .4))
        frames.append((p, ground(joints(p)) + np.array([0, -.42 * out, 0]), out))
        # A second statue behind, like the reflections and neighbours in a museum.
        q = p if rng.random() < .5 else random_pose(rng)
        aside = [rng.choice([-1, 1]) * rng.uniform(.25, .9), rng.uniform(.0, .7), rng.uniform(-.12, .12)]
        others.append((q, ground(joints(q)) + np.array(aside), 1.0))
    dancer_stone = dance.stone("Dancer stone", (.2, .1, .1), (.5, .3, .2))
    wall_stone = dance.stone("Wall stone", (.1, .1, .1), (.3, .2, .2))
    other_stone = dance.stone("Other stone", (.1, .1, .1), (.2, .2, .2))
    rig = dance.build_dancer(dancer_stone, frames, coarse=1.5)
    other_rig = dance.build_dancer(other_stone, others, coarse=2.2)

    def flesh(skeleton):
        return [o for o in scene.objects if any(m.type == "ARMATURE" and m.object == skeleton for m in o.modifiers)]
    body, other_body = flesh(rig), flesh(other_rig)
    build = [o.modifiers.new("Build", "DISPLACE") for o in body]
    for modifier in build:
        modifier.mid_level = 0
    pedestal, held = props(dancer_stone)
    dance.build_niche(wall_stone)
    dance.build_stage()
    walls = [o for o in scene.objects if o.name.startswith(("Back", "Floor", "Pillar", "Lintel"))]
    lights = [o for o in scene.objects if o.type == "LIGHT"]
    camera = scene.camera
    dance.use_eevee(scene, 12)
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.image_settings.file_format = "PNG"
    for frame, (n, rng, (p, root, out)) in enumerate(zip(numbers, generators, frames), 1):
        alone = out == 1.0 and rng.random() < 0.8
        paint(dancer_stone, rng)
        paint(wall_stone, rng)
        paint(other_stone, rng, dim=rng.uniform(.08, .6))
        light_up(lights, scene.world, rng, dark=alone and rng.random() < .6)
        for wall in walls:
            show([wall], not (alone or (wall.name.startswith(("Pillar", "Lintel")) and n % 2 == 0)))
        show(other_body, alone and rng.random() < .55)
        # Slim, stocky, short and tall dancers.
        size = np.array([rng.uniform(.88, 1.16), 1, rng.uniform(.90, 1.12)])
        for obj in (rig, *body):
            obj.scale = size
        for modifier in build:
            modifier.strength = rng.uniform(-.007, .012)
        at = {k: (v + root) * size for k, v in joints(p).items()}
        points = np.array([at[name] for name, _ in KEYPOINTS])
        on_pedestal = alone and rng.random() < .5
        show([pedestal], on_pedestal)
        wide = rng.uniform(.5, 1.1)
        pedestal.scale = (wide, wide, rng.uniform(.08, .35))
        pedestal.location = (0, root[1], -pedestal.scale[2] / 2)
        part = rng.choice(["back", "back", "front"])
        for obj, side in zip(held, "lr"):
            show([obj], rng.random() < .3)
            hand = at[f"{part}_hand_{side}"]
            along = hand - at[f"{part}_fore_{side}"]
            obj.location = hand + along / np.linalg.norm(along) * rng.uniform(.02, .06)
            obj.scale = rng.uniform(.025, .065, 3)
        scene.frame_set(frame)   # after all changes, so the shape is built only once
        aim(camera, points, rng, on_floor=not alone or on_pedestal)
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        rows = []
        for (_, radius), point in zip(KEYPOINTS, points):
            x, y, _ = world_to_camera_view(scene, camera, Vector(point))
            inside = 0 <= x <= 1 and 0 <= y <= 1
            buried = not alone and point[1] - radius / 2 > .02   # inside the wall
            rows.append([round(x * SIZE, 2), round((1 - y) * SIZE, 2),
                         int(inside and not buried and visible(scene, graph, camera, point, radius))])
        scene.render.filepath = str((args.out / f"{n:06d}.png").resolve())
        bpy.ops.render.render(write_still=True)
        # Written last, so a picture with a .json is always complete.
        (args.out / f"{n:06d}.json").write_text(json.dumps({"joints": rows, "relief": float(out)}), encoding="utf-8")
    print(f"PICTURES OK: {len(numbers)} new in {args.out}")


main()

"""Build the stone dancer and its niche in Blender, animate and render it.

    blender -b --factory-startup --python blender/dance.py -- --out output/dancer.blend --frames output/frames
Options: --still N (only frame N), --step N (every Nth frame), --engine eevee|cycles
"""
import argparse
import sys
from math import cos, pi, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from dancer.figure import BONES, POSES, joints, perform  # noqa: E402

FPS = 24


def ball(centre, radii, rings=12, segments=20):
    """Ellipsoid in bone space: X right, Y along the bone, Z out of the back."""
    verts = [(centre[0], centre[1] - radii[1], centre[2])]
    for i in range(1, rings):
        a = pi * i / rings
        verts += [(centre[0] + radii[0] * sin(a) * cos(2 * pi * j / segments), centre[1] - radii[1] * cos(a),
                   centre[2] + radii[2] * sin(a) * sin(2 * pi * j / segments)) for j in range(segments)]
    verts.append((centre[0], centre[1] + radii[1], centre[2]))
    faces = [(0, 1 + j, 1 + (j + 1) % segments) for j in range(segments)]
    for i in range(rings - 2):
        for j in range(segments):
            k, m = 1 + i * segments, (j + 1) % segments
            faces.append((k + j, k + segments + j, k + segments + m, k + m))
    last, k = len(verts) - 1, 1 + (rings - 2) * segments
    faces += [(last, k + (j + 1) % segments, k + j) for j in range(segments)]
    return verts, faces


def limb(length, r0, r1, bulge=0.0, flat=1.0, segments=20):
    """Tapered limb with round ends and an optional muscle bulge."""
    verts, faces, rows = [], [], 14
    for i in range(rows + 1):
        a = pi * i / rows
        t = 0.5 - 0.5 * cos(a)
        r = (r0 + (r1 - r0) * t + bulge * sin(pi * min(1, t * 1.4)) ** 2) * min(1.0, 2.2 * sin(a) + 0.02)
        y = -0.6 * r0 + t * (length + 0.6 * (r0 + r1))
        verts += [(r * cos(2 * pi * j / segments), y, flat * r * sin(2 * pi * j / segments)) for j in range(segments)]
    for i in range(rows):
        for j in range(segments):
            m = (j + 1) % segments
            faces.append((i * segments + j, (i + 1) * segments + j, (i + 1) * segments + m, i * segments + m))
    faces += [tuple(range(segments)), tuple(reversed(range(rows * segments, (rows + 1) * segments)))]
    return verts, faces


def ring(y, radius, thick, flat=1.0, centre=(0, 0)):
    """Ornament around a bone."""
    verts, faces, n, m = [], [], 24, 8
    for i in range(n):
        for j in range(m):
            r = radius + thick * cos(2 * pi * j / m)
            a = 2 * pi * i / n
            verts.append((centre[0] + r * cos(a), y + thick * sin(2 * pi * j / m), centre[1] + flat * r * sin(a)))
    for i in range(n):
        for j in range(m):
            a, b = i * m, ((i + 1) % n) * m
            faces.append((a + j, a + (j + 1) % m, b + (j + 1) % m, b + j))
    return verts, faces


def body_parts():
    """(bone, mesh) list. Smooth flesh first, then ornaments."""
    flesh = [("waist", ball((0, .00, 0), (.150, .105, .115))), ("waist", ball((0, .11, 0), (.112, .13, .090))),
             ("torso", ball((0, .13, 0), (.165, .155, .105))), ("torso", ball((0, .03, 0), (.118, .12, .088))),
             ("torso", ball((0, .235, .012), (.185, .058, .068))), ("torso", ball((0, .29, 0), (.052, .075, .052))),
             ("head", ball((0, .125, 0), (.082, .112, .092))), ("head", ball((0, .112, -.090), (.013, .026, .018))),
             ("head", ball((0, .070, -.084), (.026, .008, .010))), ("head", ball((0, .058, -.082), (.021, .008, .010)))]
    for x in (-.034, .034):
        flesh += [("head", ball((x, .130, -.080), (.021, .009, .010))), ("head", ball((x, .152, -.083), (.026, .006, .009)))]
    ornaments = [("waist", ring(-.015, .150, .016, .78)), ("waist", ring(.02, .143, .012, .78)),
                 ("torso", ring(.235, .092, .013, .80)), ("torso", ring(.205, .118, .011, .72)),
                 ("head", ring(.185, .088, .014)), ("head", ring(.225, .076, .014)), ("head", ring(.265, .062, .013)),
                 ("head", ball((0, .25, 0), (.066, .10, .066))), ("head", ball((0, .355, 0), (.026, .040, .026)))]
    ornaments += [("head", ball((x, .07, .005), (.018, .036, .026))) for x in (-.092, .092)]
    # Pleated cloth fanning out below the belt, as on the bronzes.
    for i in range(-4, 5):
        verts, faces = limb(.21 - .006 * i * i, .013, .017)
        lean = i * .085
        ornaments.append(("waist", ([(v[0] * cos(lean) + v[1] * sin(lean) + i * .011, -.01 - v[1] * cos(lean) + v[0] * sin(lean),
                                      v[2] - .112 - .10 * v[1]) for v in verts], [tuple(reversed(f)) for f in faces])))
    for s in "lr":
        flesh += [(f"thigh_{s}", limb(.42, .088, .056, .010)), (f"shin_{s}", limb(.40, .053, .034, .012)),
                  (f"foot_{s}", ball((0, .055, .0), (.040, .115, .030)))]
        ornaments += [(f"thigh_{s}", ring(.235, .083, .010)), (f"thigh_{s}", ring(.215, .086, .008))]
        ornaments += [(f"shin_{s}", ring(.355, .043, .012)), (f"shin_{s}", ring(.325, .043, .009))]
        for p in ("front", "back"):
            flesh += [(f"{p}_upper_{s}", ball((0, .0, 0), (.056, .058, .054))), (f"{p}_upper_{s}", limb(.27, .049, .037, .004)), (f"{p}_fore_{s}", limb(.24, .037, .026, .004)),
                      (f"{p}_hand_{s}", ball((0, .045, 0), (.034, .058, .019)))]
            flesh += [(f"{p}_hand_{s}", ([(x + v[0] * .8, v[1], v[2]) for v in f[0]], f[1]))
                      for x in (-.022, -.007, .008, .022) for f in [ball((0, .098, 0), (.009, .042, .010), 8, 10)]]
            ornaments += [(f"{p}_upper_{s}", ring(.10, .050, .010)), (f"{p}_fore_{s}", ring(.205, .032, .009))]
    return flesh, ornaments


def bone_matrix(p, at, name):
    """Placement of a bone: Y along it, X as close as possible to the body's right."""
    y = Vector(p[name])
    side = "shoulders" if name in ("torso", "head") or name.startswith(("front", "back")) else "hips"
    x = Vector(p[side])
    if abs(x.dot(y)) > 0.95:
        x = Vector((0, 0, 1))
    x = (x - y * x.dot(y)).normalized()
    m = Matrix((x, y, x.cross(y))).transposed().to_4x4()
    m.translation = Vector(at[BONES[name][0]])
    return m


def build_dancer(material, frames, coarse=1.0):
    data = bpy.data.armatures.new("Skeleton")
    rig = bpy.data.objects.new("Skeleton", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (_, length) in BONES.items():
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = (0, 0, 0), (0, length, 0)
    bpy.ops.object.mode_set(mode="OBJECT")
    rest = {name: data.bones[name].matrix_local.inverted() for name in BONES}
    previous = {}
    for f, (p, root, _) in enumerate(frames, 1):
        at = {k: v + root for k, v in joints(p).items()}
        for name in BONES:
            bone = rig.pose.bones[name]
            bone.rotation_mode = "QUATERNION"
            place, turn, _ = (rest[name] @ bone_matrix(p, at, name)).decompose()
            if name in previous and previous[name].dot(turn) < 0:
                turn.negate()
            previous[name] = turn
            bone.location, bone.rotation_quaternion = place, turn
            bone.keyframe_insert("location", frame=f)
            bone.keyframe_insert("rotation_quaternion", frame=f)
    rig.hide_render = True
    for label, parts, voxel in zip(("Body", "Ornaments"), body_parts(), (.0085, .0065)):
        verts, faces, groups = [], [], {}
        for bone, (v, f) in parts:
            offset = len(verts)
            # Meshes are modelled in bone space, which is also the rest pose.
            # Parts are drawn with Z out of the back, but the bone's Z faces the
            # viewer, so they are mirrored front to back here.
            verts += [tuple(data.bones[bone].matrix_local @ Vector((c[0], c[1], -c[2]))) for c in v]
            faces += [tuple(i + offset for i in reversed(face)) for face in f]
            groups.setdefault(bone, []).extend(range(offset, len(verts)))
        mesh = bpy.data.meshes.new(label)
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(material)
        obj = bpy.data.objects.new(label, mesh)
        bpy.context.scene.collection.objects.link(obj)
        for bone, index in groups.items():
            obj.vertex_groups.new(name=bone).add(index, 1.0, "REPLACE")
        obj.modifiers.new("Skeleton", "ARMATURE").object = rig
        remesh = obj.modifiers.new("Carve in one piece", "REMESH")
        remesh.mode, remesh.voxel_size, remesh.use_smooth_shade = "VOXEL", voxel * coarse, True
        smooth = obj.modifiers.new("Wear", "SMOOTH")
        smooth.factor, smooth.iterations = 0.5, 6 if label == "Body" else 2
    return rig


def stone(name, dark, light):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 0.88
    coords, noise, ramp = (tree.nodes.new(f"ShaderNode{t}") for t in ("TexCoord", "TexNoise", "ValToRGB"))
    grain, bump = tree.nodes.new("ShaderNodeTexNoise"), tree.nodes.new("ShaderNodeBump")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 5, 8
    grain.inputs["Scale"].default_value, grain.inputs["Detail"].default_value = 70, 6
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.35, 0.006
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.3, 0.7
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*dark, 1), (*light, 1)
    for a, b in ((coords.outputs["Object"], noise.inputs["Vector"]), (coords.outputs["Object"], grain.inputs["Vector"]),
                 (noise.outputs[0], ramp.inputs[0]), (ramp.outputs[0], shader.inputs["Base Color"]),
                 (grain.outputs[0], bump.inputs["Height"]), (bump.outputs[0], shader.inputs["Normal"])):
        tree.links.new(a, b)
    return material


def block(name, x0, x1, y0, y1, z0, z1, material):
    verts = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bevel = obj.modifiers.new("Worn edges", "BEVEL")
    bevel.width, bevel.segments = 0.012, 2
    bpy.context.scene.collection.objects.link(obj)


def build_niche(material):
    """The dancer starts half sunk into the back wall, like a relief."""
    block("Back wall", -2.6, 2.6, .02, .5, -.3, 3.2, material)
    block("Floor", -2.6, 2.6, -1.3, .1, -.90, 0, material)
    for sign, side in ((-1, "left"), (1, "right")):
        def across(a, b):
            return sorted((sign * a, sign * b))
        block(f"Pillar {side}", *across(.90, 1.06), -.16, .1, .12, 1.98, material)
        block(f"Pillar foot {side}", *across(.86, 1.10), -.22, .1, 0, .13, material)
        block(f"Pillar top {side}", *across(.86, 1.10), -.22, .1, 1.97, 2.08, material)
    for i, (reach, z0, z1) in enumerate(((1.14, 2.08, 2.20), (1.22, 2.20, 2.27), (1.08, 2.27, 2.37))):
        block(f"Lintel {i + 1}", -reach, reach, -.20 - .04 * (i == 1), .1, z0, z1, material)


def build_stage():
    scene = bpy.context.scene

    def light(name, kind, energy, colour, place, target=(0, 0, 1), size=1.0):
        data = bpy.data.lights.new(name, kind)
        data.energy, data.color = energy, colour
        if kind == "AREA":
            data.size = size
        obj = bpy.data.objects.new(name, data)
        obj.location = place
        obj.rotation_euler = (Vector(target) - Vector(place)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(obj)
    light("Lamp", "AREA", 260, (1, .74, .48), (-2.3, -2.4, 2.9), size=.7)
    light("Moon", "AREA", 45, (.55, .68, 1), (2.8, -2.6, 2.0), size=1.6)
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    world.use_nodes = True
    scene.world = world
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value, background.inputs[1].default_value = (.10, .09, .12, 1), .6
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.lens = 62
    camera.location = (.45, -5.2, 1.30)
    camera.rotation_euler = (Vector((0, 0, 1.06)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera


def use_eevee(scene, samples):
    names = [i.identifier for i in scene.render.bl_rna.properties["engine"].enum_items]
    scene.render.engine = next((n for n in names if "EEVEE" in n), "BLENDER_EEVEE")
    scene.eevee.taa_render_samples = samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--still", type=int, nargs="*")
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    parser.add_argument("--poses", nargs="+", choices=list(POSES), default=["a4", "a3", "c3", "c4"])
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    frames = perform(args.poses, fps=FPS)
    scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, len(frames)
    build_dancer(stone("Dancer stone", (.20, .13, .085), (.50, .35, .23)), frames)
    build_niche(stone("Wall stone", (.13, .085, .06), (.34, .235, .16)))
    build_stage()
    if args.engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 24, True
        scene.render.threads_mode, scene.render.threads = "FIXED", 4
    else:
        use_eevee(scene, 24)
    scene.render.resolution_x, scene.render.resolution_y = 600, 640
    scene.render.image_settings.file_format = "PNG"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
    if args.frames:
        args.frames.mkdir(parents=True, exist_ok=True)
        for f in args.still or range(1, len(frames) + 1, args.step):
            scene.frame_set(f)
            scene.render.filepath = str((args.frames / f"{f:04d}.png").resolve())
            bpy.ops.render.render(write_still=True)
    print(f"DANCER OK: {len(frames)} frames, engine {scene.render.engine}")


if __name__ == "__main__":
    main()

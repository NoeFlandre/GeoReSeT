# ruff: noqa: INP001  (a script Blender runs, not a package)
"""Render the Corpus as a globe of H3 cells, each raised by its sentence count, with Blender (Cycles).

Reads ``cells.npz`` (from ``cells.py``) and renders either one still (``--still``) or a seamless turntable
loop of PNG frames (``--frames N``) that ``Makefile`` encodes to MP4 and WebM. Colours are those of the
card map: the blue ramp on the cells, grey land, paper background, under the Standard view transform so
the paper stays exactly #fcfcfb.

    blender -b -P figures/corpus-globe/globe.py -- --cells cells.npz --still still.png
    blender -b -P figures/corpus-globe/globe.py -- --cells cells.npz --frames 288 --loop frames/
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np

LAND_LIFT = 0.0008  # grey land sits just above the sea
SRGB_KNEE = 0.04045  # below it, sRGB is linear


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Turn sRGB (0-1) into linear values, as Blender's colour attributes and shaders expect."""
    c = np.asarray(c, np.float64)
    return np.where(c <= SRGB_KNEE, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def unit_vectors(corners: np.ndarray) -> np.ndarray:
    """(lat, lon) degrees to points on the unit sphere, z to the North Pole."""
    lat, lon = np.radians(corners[:, 0]), np.radians(corners[:, 1])
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def shrunk(points: np.ndarray, sizes: np.ndarray, gap: float) -> np.ndarray:
    """Each cell's corners moved ``gap`` (a fraction) toward its centre, back onto the unit sphere."""
    if gap == 0:
        return points
    cell = np.repeat(np.arange(len(sizes)), sizes)
    centres = np.add.reduceat(points, np.concatenate(([0], np.cumsum(sizes)[:-1]))) / sizes[:, None]
    moved = points + gap * (centres[cell] - points)
    return moved / np.linalg.norm(moved, axis=1, keepdims=True)


def prisms(corners: np.ndarray, sizes: np.ndarray, top: np.ndarray, base: float, gap: float = 0.0) -> tuple:
    """Vertices, face loops and face sizes of one prism per cell, from radius ``base`` up to its ``top``.

    Each cell's top face comes first (one per cell, in order), then one side quad per corner. With
    ``top`` equal to ``base`` the sides are skipped: flat tiles. ``gap`` leaves a seam between cells.
    """
    n_corners = len(corners)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    cell = np.repeat(np.arange(len(sizes)), sizes)
    points = shrunk(unit_vectors(corners), sizes, gap)
    upper = points * top[cell, None]
    tops_loops, tops_sizes = np.arange(n_corners), sizes
    if np.allclose(top, base):
        return upper, tops_loops, tops_sizes
    lower = points * base
    following = np.arange(n_corners) + 1
    last = starts + sizes - 1
    following[last] = starts
    i = np.arange(n_corners)
    sides = np.column_stack((i, following, n_corners + following, n_corners + i)).ravel()
    verts = np.concatenate((upper, lower))
    loops = np.concatenate((tops_loops, sides))
    face_sizes = np.concatenate((tops_sizes, np.full(n_corners, 4)))
    return verts, loops, face_sizes


def mesh_object(name: str, verts: np.ndarray, loops: np.ndarray, face_sizes: np.ndarray) -> bpy.types.Object:
    """A mesh object from flat arrays, built with foreach_set (fast for millions of faces)."""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
    mesh.polygons.add(len(face_sizes))
    starts = np.concatenate(([0], np.cumsum(face_sizes)[:-1]))
    mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def material(
    name: str, colour: np.ndarray | None = None, attribute: str | None = None, glow: float = 0.0
) -> bpy.types.Material:
    """A matte material, its colour a constant or a face attribute, with a little ``glow`` of its own colour.

    The glow keeps the ramp's colours close to the card map's in shadow.
    """
    mat = bpy.data.materials.new(name)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.2
    if attribute:
        source = nodes.new("ShaderNodeAttribute")
        source.attribute_name = attribute
        links.new(source.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(source.outputs["Color"], bsdf.inputs["Emission Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        bsdf.inputs["Emission Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def face_colours(obj: bpy.types.Object, rgb: np.ndarray, sizes: np.ndarray) -> None:
    """Colour each cell's top and side faces with its linear ``rgb``, as the face attribute ``colour``."""
    per_face = np.concatenate((rgb, np.repeat(rgb, sizes, axis=0)))
    rgba = np.column_stack((per_face, np.ones(len(per_face)))).astype(np.float32)
    obj.data.attributes.new("colour", "FLOAT_COLOR", "FACE").data.foreach_set("color", rgba.ravel())


def build(cells: Path, height: float, gap: float) -> tuple[bpy.types.Object, np.ndarray]:
    """The globe under one empty: the sea, the grey land, and a prism per cell with sentences."""
    data = np.load(cells)
    meta = json.loads(str(data["meta"]))
    paper, land = srgb_to_linear(meta["paper"]), srgb_to_linear(meta["land"])
    globe = bpy.data.objects.new("globe", None)
    bpy.context.scene.collection.objects.link(globe)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=1.0)
    sea = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    sea.data.materials.append(material("sea", paper, glow=0.45))

    land_sizes, ground = data["land_sizes"], 1 + LAND_LIFT
    tiles = mesh_object(
        "land", *prisms(data["land_corners"], land_sizes, np.full(len(land_sizes), ground), ground, gap)
    )
    tiles.data.materials.append(material("land", land, glow=0.45))

    counts, sizes = data["counts"], data["sizes"]
    top = 1 + LAND_LIFT + height * np.log1p(counts) / np.log1p(counts.max())
    cells_obj = mesh_object("cells", *prisms(data["corners"], sizes, top, 1.0, gap))
    face_colours(cells_obj, srgb_to_linear(data["rgb"]), sizes)
    cells_obj.data.materials.append(material("cells", attribute="colour", glow=0.45))

    for obj in (sea, tiles, cells_obj):
        obj.parent = globe
    return globe, paper


def world(paper: np.ndarray) -> None:
    """Soft white light from all around; the camera sees the paper colour exactly."""
    w = bpy.data.worlds.new("paper")
    bpy.context.scene.world = w
    nodes, links = w.node_tree.nodes, w.node_tree.links
    nodes.clear()
    light = nodes.new("ShaderNodeBackground")
    light.inputs["Strength"].default_value = 0.35
    seen = nodes.new("ShaderNodeBackground")
    seen.inputs["Color"].default_value = (*paper, 1.0)
    path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(light.outputs["Background"], mix.inputs[1])
    links.new(seen.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])


def stage(size: tuple[int, int], samples: int, tilt: float) -> None:
    """Camera, key light and Cycles settings."""
    scene = bpy.context.scene
    tilt_rad = math.radians(tilt)
    distance = 3.7
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens = 50
    camera = bpy.data.objects.new("camera", cam_data)
    camera.location = (distance * math.cos(tilt_rad), 0.0, distance * math.sin(tilt_rad))
    camera.rotation_euler = (math.pi / 2 - tilt_rad, 0.0, math.pi / 2)
    scene.collection.objects.link(camera)
    scene.camera = camera

    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 1.6
    sun_data.angle = math.radians(8)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(55), math.radians(-20), math.radians(-35))
    scene.collection.objects.link(sun)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def main() -> None:
    """Build the globe from the arguments, then render the still, the loop or both."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--still", type=Path, help="render one PNG here")
    parser.add_argument("--loop", type=Path, help="render the turntable's PNG frames into this folder")
    parser.add_argument("--frames", type=int, default=288, help="frames in one full turn")
    parser.add_argument("--size", type=int, nargs=2, default=(2000, 2000), metavar=("W", "H"))
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--height", type=float, default=0.05, help="tallest cell, in Earth radii")
    parser.add_argument("--gap", type=float, default=0.0, help="seam between cells, a fraction of their size")
    parser.add_argument("--tilt", type=float, default=22.0, help="camera latitude, degrees")
    parser.add_argument("--centre", type=float, default=15.0, help="longitude facing the camera in the still")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    globe, paper = build(args.cells, args.height, args.gap)
    world(paper)
    stage(tuple(args.size), args.samples, args.tilt)
    scene = bpy.context.scene
    if args.still:
        globe.rotation_euler.z = math.radians(-args.centre)
        scene.render.filepath = str(args.still)
        bpy.ops.render.render(write_still=True)
    if args.loop:
        for frame in range(args.frames):  # one full turn, west to east; frame N would equal frame 0
            globe.rotation_euler.z = math.radians(-args.centre) + 2 * math.pi * frame / args.frames
            scene.render.filepath = str(args.loop / f"{frame:04d}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

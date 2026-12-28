# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in a fresh background Blender process (5.3+).

render(scene) must write a full 360 x 180, left-over-right PNG and return
its absolute path. The scene has colored, unlit markers at known bearings.
"""
from math import asin, cos, pi, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import sys

import bmesh
import bpy
import numpy as np


WIDTH = 1536  # per eye
IPD = 0.064
DISTANCE = 1.45
START, END = 56, 78
# (longitude, elevation) in degrees. Longitude 180 wraps across the image.
MARKERS = (
    (0, 0), (90, 0), (-90, 0), (180, 0),
    (45, 0), (-45, 0), (135, 0), (-135, 0),
    (109, -55), (157, -60), (-110, -67), (30, 67),
    (0, 80), (180, -80),
)


def make_scene():
    scene = bpy.data.scenes.new("Stereo test")
    scene.world = bpy.data.worlds.new("Black")
    for node in scene.world.node_tree.nodes:
        if node.type == "BACKGROUND":
            node.inputs["Strength"].default_value = 0
    scene.view_settings.view_transform = 'Standard'
    r = scene.render
    r.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = 4
    r.resolution_x, r.resolution_y = WIDTH, WIDTH // 2
    r.resolution_percentage = 100
    r.use_multiview = True
    r.views_format = 'STEREO_3D'
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    r.image_settings.views_format = 'STEREO_3D'
    r.image_settings.stereo_3d_format.display_mode = 'TOPBOTTOM'
    r.image_settings.stereo_3d_format.use_squeezed_frame = False

    camera = bpy.data.cameras.new("Center")
    camera.type = 'PANO'
    camera.panorama_type = 'EQUIRECTANGULAR'
    stereo = camera.stereo
    stereo.convergence_mode = 'PARALLEL'
    stereo.interocular_distance = IPD
    stereo.use_spherical_stereo = True
    stereo.use_pole_merge = True
    stereo.pole_merge_angle_from = radians(START)
    stereo.pole_merge_angle_to = radians(END)
    scene.camera = bpy.data.objects.new("Center", camera)
    scene.collection.objects.link(scene.camera)
    scene.camera.rotation_euler.x = pi / 2  # forward +Y, up +Z

    sphere = bmesh.new()
    bmesh.ops.create_icosphere(sphere, subdivisions=3, radius=DISTANCE * radians(1))
    for i, (lon, lat) in enumerate(MARKERS):
        mesh = bpy.data.meshes.new("Marker")
        sphere.to_mesh(mesh)
        obj = bpy.data.objects.new(f"Marker {lon} {lat}", mesh)
        scene.collection.objects.link(obj)
        a, b = radians(lon), radians(lat)
        obj.location = (DISTANCE * sin(a) * cos(b), DISTANCE * cos(a) * cos(b),
                        DISTANCE * sin(b))
        mat = bpy.data.materials.new("Emission")
        if not mat.node_tree:
            mat.use_nodes = True
        tree = mat.node_tree
        emit = tree.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = [(1, .3, 0, 1), (0, 1, .6, 1),
                                              (.2, .3, 1, 1)][i % 3]
        output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL')
        tree.links.new(emit.outputs[0], output.inputs["Surface"])
        mesh.materials.append(mat)
    sphere.free()
    return scene


def centroid(eye, x, y):
    # Wrap the X window so the rear marker works even at the seam.
    u = np.arange(round(x) - 48, round(x) + 48)
    v = np.arange(round(y) - 16, round(y) + 16)
    w = eye[np.ix_(v, u % WIDTH)]
    w[w < .1] = 0
    assert w.sum() > 12, f"Missing marker at ({x}, {y})"
    return np.array([w.sum(0) @ (u + .5), w.sum(1) @ (v + .5)]) / w.sum()


def check(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        assert tuple(image.size) == (WIDTH, WIDTH), tuple(image.size)
        pixels = np.empty(WIDTH * WIDTH * image.channels, np.float32)
        image.pixels.foreach_get(pixels)
        # Blender pixels start at the bottom. Screen Y increases downwards.
        eyes = pixels.reshape(WIDTH, WIDTH, -1)[::-1, :, :3].max(axis=2)
        left, right = np.split(eyes, 2)
    finally:
        bpy.data.images.remove(image)

    failures = []
    for lon, lat in MARKERS:
        x, y = WIDTH * (.5 + lon / 360), WIDTH * (.25 - lat / 360)
        l, r = centroid(left, x, y), centroid(right, x, y)
        dx, dy = l - r
        # A tangential half-baseline subtends asin(half_ipd / horizontal_range).
        f = min(1, max(0, (abs(lat) - START) / (END - START)))
        half_ipd = .5 * IPD * cos(f * pi / 2)
        expected = WIDTH / pi * asin(half_ipd / (DISTANCE * cos(radians(lat))))
        row = f"({lon:4}, {lat:3}) dx {dx:6.2f} (expected {expected:5.2f}), dy {dy:5.2f}"
        print(row)
        if abs(dx - expected) > 2 or abs(dy) > 1.5 or max(abs((l + r) / 2 - (x, y))) > 2:
            failures.append(row)
    assert not failures, "\n".join(failures)


def main(render):
    window = bpy.context.window
    previous = window.scene
    try:
        window.scene = scene = make_scene()
        bpy.context.view_layer.update()
        check(render(scene))
    finally:
        window.scene = previous

if __name__ == '__main__':
    # Load the checkout under a temporary package name. Do not change
    # user preferences or require the add-on to be installed.
    init = Path(__file__).resolve().parent / '__init__.py'
    spec = importlib.util.spec_from_file_location("eevr_test", init)
    addon = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    addon.register()

    def render(scene):
        scene.eeVR.fovModeEnum = '360'
        assert not addon.use_spherical(bpy.context)
        scene.eeVR.use_spherical = True
        assert addon.use_spherical(bpy.context)
        camera = scene.camera
        path = Path(work) / 'pair.png'
        previous = scene.render.filepath
        groups = len(bpy.data.node_groups)
        addon.spherical.render_pair(scene, path)
        assert scene.camera == camera and scene.render.use_multiview
        assert scene.render.filepath == previous
        assert len(bpy.data.node_groups) == groups
        assert not any(obj.modifiers for obj in scene.objects)
        return path

    try:
        with TemporaryDirectory() as work:
            main(render)
    finally:
        addon.unregister()

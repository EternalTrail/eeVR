# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental omnidirectional stereo by projecting geometry before rasterization."""
from contextlib import contextmanager
from datetime import datetime
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import bpy
from mathutils import Vector


def _projection(tree, camera):
    """Build the per-vertex inverse of a parallel spherical stereo camera."""
    make = tree.nodes.new
    tree.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    def op(kind, *args, mode=None, out=0):
        node = make(kind)
        if mode:
            node.operation = mode
        for socket, arg in zip(node.inputs, args):
            if isinstance(arg, bpy.types.NodeSocket):
                tree.links.new(arg, socket)
            elif arg is not None:
                socket.default_value = arg
        return node.outputs[out]

    def scalar(operation, a, b=None):
        return op('ShaderNodeMath', a, b, mode=operation)

    def vector(operation, a, b=None):
        if operation == 'SCALE':
            return op('ShaderNodeVectorMath', a, None, None, b, mode=operation)
        index = 1 if operation in {'DOT_PRODUCT', 'LENGTH'} else 0
        return op('ShaderNodeVectorMath', a, b, mode=operation, out=index)

    source = make('NodeGroupInput')
    result = make('NodeGroupOutput')
    matrix = op('GeometryNodeObjectInfo', op('GeometryNodeSelfObject'), out='Transform')
    inv = op('FunctionNodeInvertMatrix', matrix)
    world = op('FunctionNodeTransformPoint', op('GeometryNodeInputPosition'), matrix)
    origin = camera.matrix_world.translation
    up = camera.matrix_world.to_quaternion() @ Vector((0, 1, 0))
    point = vector('SUBTRACT', world, origin)
    tangent = vector('CROSS_PRODUCT', up, point)
    plane = vector('CROSS_PRODUCT', tangent, up)
    radius = vector('LENGTH', tangent)
    eye = make('ShaderNodeValue').outputs[0]
    stereo = camera.data.stereo
    offset = eye

    # Latitude affects the eye offset in the pole merge band. A second pass
    # evaluates latitude from the eye rather than the center of the head.
    if stereo.use_pole_merge:
        height = scalar('ABSOLUTE', vector('DOT_PRODUCT', point, up))
        start, end = stereo.pole_merge_angle_from, stereo.pole_merge_angle_to
        dist = radius
        for iteration in range(2):
            angle = scalar('ARCTAN2', height, dist)
            t = scalar('SUBTRACT', angle, start)
            t = scalar('MULTIPLY', t, pi / (2 * max(end - start, 1e-6)))
            t = scalar('MINIMUM', scalar('MAXIMUM', t, 0.0), pi / 2)
            offset = scalar('MULTIPLY', eye, scalar('COSINE', t))
            if iteration == 0:
                r2 = scalar('MULTIPLY', radius, radius)
                d2 = scalar('MULTIPLY', offset, offset)
                dist = scalar('SQRT', scalar('MAXIMUM', scalar('SUBTRACT', r2, d2), 0.0))

    # The tangent at the *projected* longitude is perpendicular to the ray.
    # The planar component rotates by asin(offset/radius) and contracts by
    # its cosine. The component along camera up stays unchanged.
    sine = scalar('DIVIDE', offset, radius)
    sine = scalar('MAXIMUM', -1.0, scalar('MINIMUM', sine, 1.0))
    square = scalar('MULTIPLY', sine, sine)
    cosine = scalar('SQRT', scalar('SUBTRACT', 1.0, square))
    turn = vector('SCALE', tangent, scalar('MULTIPLY', sine, cosine))
    delta = vector('SUBTRACT', turn, vector('SCALE', plane, square))
    local = op('FunctionNodeTransformDirection', delta, inv)
    geometry = op('GeometryNodeRealizeInstances', source.outputs[0])
    warped = op('GeometryNodeSetPosition', geometry, None, None, local)
    tree.links.new(warped, result.inputs[0])
    return eye


@contextmanager
def projection(scene, camera):
    tree = bpy.data.node_groups.new('eeVR spherical projection', 'GeometryNodeTree')
    added = []
    try:
        eye = _projection(tree, camera)
        for obj in list(scene.objects):
            if obj.type not in {'MESH', 'CURVE'} or obj.hide_render:
                continue
            if not obj.is_editable:
                raise ValueError("Read-only geometry: " + obj.name)
            previous = obj.modifiers.active
            modifier = obj.modifiers.new("eeVR spherical projection", 'NODES')
            added.append((obj, modifier, previous))
            modifier.node_group = tree
        yield eye
    finally:
        for obj, modifier, previous in reversed(added):
            obj.modifiers.remove(modifier)
            if previous is not None:
                obj.modifiers.active = previous
        bpy.data.node_groups.remove(tree)


def available(scene):
    props = scene.eeVR
    return (bpy.app.version >= (5, 3, 0) and scene.render.engine == 'BLENDER_EEVEE'
            and scene.render.use_multiview and props.renderModeEnum == 'EQUI'
            and props.fovModeEnum == '360' and abs(props.get_hfov() - 2 * pi) < 1e-5
            and abs(props.get_vfov() - pi) < 1e-5)


def validation_error(scene):
    r = scene.render
    im = r.image_settings
    if not scene.camera or scene.camera.type != 'CAMERA':
        return "Set a scene camera"
    camera = scene.camera.data
    if camera.type != 'PANO' or camera.panorama_type != 'EQUIRECTANGULAR':
        return "Use a panoramic equirectangular camera"
    limits = (camera.longitude_min, camera.longitude_max, camera.latitude_min, camera.latitude_max)
    if any(abs(a - b) > 1e-5 for a, b in zip(limits, (-pi, pi, -pi / 2, pi / 2))):
        return "Use full 360 by 180 camera coverage"
    if camera.stereo.use_pole_merge and (
            camera.stereo.pole_merge_angle_from >= camera.stereo.pole_merge_angle_to):
        return "Choose an increasing pole merge range"
    if camera.stereo.convergence_mode != 'PARALLEL':
        return "Use parallel stereo convergence"
    width = r.resolution_x * r.resolution_percentage // 100
    height = r.resolution_y * r.resolution_percentage // 100
    if width != 2 * height or r.pixel_aspect_x != r.pixel_aspect_y or r.use_border:
        return "Set a 2:1 per-eye frame, square pixels, no crop"
    if im.file_format != 'PNG' or im.color_depth != '8' or im.color_mode != 'RGB':
        return "Select RGB 8-bit PNG"
    if im.stereo_3d_format.display_mode != 'TOPBOTTOM':
        return "Select top/bottom stereo"
    if im.stereo_3d_format.use_squeezed_frame:
        return "Disable squeezed stereo"
    if r.use_sequencer and scene.sequence_editor and len(scene.sequence_editor.strips):
        return "Disable sequencer rendering"
    return None


def _has_file_output(group, visited):
    if not group or group in visited:
        return False
    visited.add(group)
    for node in group.nodes:
        if node.mute:
            continue
        if node.bl_idname == 'CompositorNodeOutputFile':
            return True
        if node.type == 'GROUP' and _has_file_output(node.node_tree, visited):
            return True
    return False


def _preflight(scene):
    # File Output nodes ignore render.filepath and would write twice.
    if scene.render.use_compositing:
        seen = set()
        for effect in scene.compositor_effects:
            if effect.enable_for_render and _has_file_output(effect.node_group, seen):
                raise ValueError("Mute compositor File Output nodes before rendering both eyes")
    for obj in scene.objects:
        if obj.hide_render:
            continue
        if obj.instance_type != 'NONE' or obj.type not in {
            'MESH', 'CURVE', 'EMPTY', 'CAMERA', 'LIGHT', 'ARMATURE', 'LATTICE',
            'SPEAKER', 'LIGHT_PROBE',
        }:
            raise ValueError("Unsupported object or instancer: " + obj.name)


def _pack(bottom, top, path):
    """Stack two display-referred PNGs without a second view transform."""
    result = None
    try:
        for index, filename in enumerate((bottom, top)):
            image = bpy.data.images.load(str(filename), check_existing=False)
            try:
                image.colorspace_settings.name = 'Non-Color'
                w, h = image.size
                if index == 0:
                    result = bpy.data.images.new('eeVR stereo', w, 2 * h, alpha=False)
                    result.colorspace_settings.name = 'Non-Color'
                    pixels = np.empty((2, w * h * 4), dtype=np.float32)
                if tuple(result.size) != (w, 2 * h):
                    raise ValueError("The two views have different dimensions")
                image.pixels.foreach_get(pixels[index])
            finally:
                bpy.data.images.remove(image)
        result.pixels.foreach_set(pixels.ravel())
        result.file_format = 'PNG'
        result.filepath_raw = str(path)
        result.save()
    finally:
        if result is not None:
            bpy.data.images.remove(result)


def render_pair(scene, destination):
    """Render one frame. All temporary data is released before frame changes."""
    if not available(scene):
        raise ValueError("Enable EEVEE 360 x 180 equirectangular stereo")
    error = validation_error(scene)
    if error:
        raise ValueError(error)
    _preflight(scene)
    camera = scene.camera
    half = camera.data.stereo.interocular_distance * 0.5
    r = scene.render
    previous = r.filepath, r.use_multiview, r.use_file_extension
    with TemporaryDirectory(prefix="eevr-") as work:
        left, right = (Path(work) / name for name in ('L.png', 'R.png'))
        try:
            r.use_multiview = False
            r.use_file_extension = True
            with projection(scene, camera) as eye:
                for filename, offset in ((left, -half), (right, half)):
                    eye.default_value = offset
                    r.filepath = str(filename)
                    status = bpy.ops.render.render(scene=scene.name, write_still=True)
                    if 'FINISHED' not in status or not filename.is_file():
                        raise RuntimeError("Rendering an eye failed or was cancelled")
        finally:
            r.filepath, r.use_multiview, r.use_file_extension = previous
        if scene.eeVR.isTopRightEye:
            left, right = right, left
        _pack(right, left, destination)


class SphericalRenderer:
    def __init__(self, context, is_animation=False, folder=''):
        self.scene = context.scene
        self.is_animation = is_animation
        base = bpy.path.abspath(context.preferences.filepaths.render_output_directory)
        self.directory = Path(base) / folder
        if is_animation and folder:
            self.directory.mkdir(parents=True, exist_ok=False)

    def render_and_save(self):
        scene = self.scene
        if self.is_animation:
            name = f"frame{scene.frame_current:06d}.png"
        else:
            now = datetime.now().strftime('%Y-%m-%d-%H-%M-%S-%f')
            name = f"{Path(bpy.data.filepath).stem} {now}.png"
        self.directory.mkdir(exist_ok=True, parents=True)
        path = self.directory / name
        render_pair(scene, path)
        print(f"eeVR: saved {path}")
        if self.is_animation:
            scene.frame_set(scene.frame_current + scene.frame_step)

    def clean_up(self, context):
        # render_pair restores the scene for each frame, including on cancel.
        pass

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import re
import shutil
import tempfile

import numpy as np
import torch

from pxr import Usd, UsdGeom, UsdRender, Gf, Sdf

from kaolin.render.camera import Camera, CameraExtrinsics, PinholeIntrinsics, OrthographicIntrinsics

from ..camera import _to_camera_list
from .utils import _get_stage_from_maybe_file, get_scene_paths, create_stage
from .transform import set_local_to_world_transform

logger = logging.getLogger(__name__)

__all__ = [
    'add_camera',
    'export_cameras',
    'get_camera_scene_paths',
    'get_camera_time_samples',
    'import_cameras',
]

# Lens distortion schema used by Omniverse RTX and 3DGRUT to store exact pinhole intrinsics and the image size.
_LENS_PREFIX = 'omni:lensdistortion'
_PINHOLE_MODEL = 'opencvPinhole'
_PINHOLE_API_SCHEMA = 'OmniLensDistortionOpenCvPinholeAPI'
_PINHOLE_DISTORTION_ATTRS = ('k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2', 's1', 's2', 's3', 's4')
# Attributes of pinhole cameras written by earlier versions of 3DGRUT and Omniverse
_LEGACY_MODEL_ATTR = 'cameraProjectionType'
_LEGACY_PINHOLE_MODEL = 'pinholeOpenCV'
_LEGACY_PINHOLE_ATTRS = {'fx': 'openCVFx', 'fy': 'openCVFy', 'cx': 'fthetaCx', 'cy': 'fthetaCy'}
_LEGACY_IMAGE_SIZE_ATTRS = ('fthetaWidth', 'fthetaHeight')
_LEGACY_PINHOLE_DISTORTION_ATTRS = ('fthetaPolyA', 'fthetaPolyB', 'fthetaPolyC', 'fthetaPolyD', 'fthetaPolyE',
                                    'fthetaPolyF', 'p0', 'p1', 's0', 's1', 's2', 's3')
# Lens models of the cameras without distortion, which are described by the standard USD camera attributes
_STANDARD_MODELS = (None, '', 'pinhole', UsdGeom.Tokens.perspective)
# Image size of cameras that have no lens distortion schema (e.g. orthographic); the USD camera schema itself
# only stores the aspect ratio.
_IMAGE_SIZE_ATTR = 'kaolin:imageSize'
# USD default horizontal aperture, in tenths of a scene unit; focal length and vertical aperture derive from it.
_HORIZONTAL_APERTURE = 20.955
# Orthographic apertures are measured in tenths of a scene unit.
_ORTHO_APERTURE_SCALE = 10.


class _UnsupportedCameraError(ValueError):
    """Raised for cameras that cannot be represented by a kaolin Camera, e.g. fisheye cameras."""


def _is_default_time(time):
    return time is None or Usd.TimeCode(time).IsDefault()


def _to_time(time):
    """Converts a time (None, number, scalar array or tensor, or time code) to the default time code or a float."""
    if time is None:
        return Usd.TimeCode.Default()
    if isinstance(time, Usd.TimeCode):
        return time if time.IsDefault() else time.GetValue()
    return float(time)


def _set_attrs(prim, specs, times):
    """Author attributes, statically if their value is the same for all cameras, else at each time.

    Args:
        prim (Usd.Prim): prim to author.
        specs (dict): attribute name to ``(Sdf.ValueTypeName, list of per-camera python values)``.
        times (list): one time code per camera.
    """
    for name, (value_type, values) in specs.items():
        attr = prim.GetAttribute(name)
        if not attr:
            attr = prim.CreateAttribute(name, value_type)
        if all(value == values[0] for value in values):
            attr.Set(values[0])
        else:
            for value, time in zip(values, times):
                attr.Set(value, time)


def _values(cameras, name):
    """Value of a field of the intrinsics of each camera, as python floats."""
    return [getattr(camera.intrinsics, name).detach().double().cpu().item() for camera in cameras]


def _pinhole_attr_specs(cameras):
    """Attributes describing the pinhole intrinsics of a list of single cameras with the same image size,
    as the standard USD camera attributes and as the ``omni:lensdistortion:opencvPinhole`` attributes
    authored by 3DGRUT."""
    width, height = cameras[0].width, cameras[0].height
    fx, fy = _values(cameras, 'focal_x'), _values(cameras, 'focal_y')
    # Principal point in pixels from the top left corner of the image (OpenCV / COLMAP convention).
    cx = [width / 2. + x0 for x0 in _values(cameras, 'x0')]
    cy = [height / 2. - y0 for y0 in _values(cameras, 'y0')]

    # Standard attributes, for viewers that do not read the lens distortion schema.
    h_aperture = _HORIZONTAL_APERTURE
    focal_length = [x * h_aperture / width for x in fx]
    v_aperture = [f * height / y for f, y in zip(focal_length, fy)]
    float_type = Sdf.ValueTypeNames.Float
    specs = {
        'focalLength': (float_type, focal_length),
        'horizontalAperture': (float_type, [h_aperture] * len(fx)),
        'verticalAperture': (float_type, v_aperture),
        'horizontalApertureOffset': (float_type, [(width / 2. - x) * h_aperture / width for x in cx]),
        'verticalApertureOffset': (float_type, [(y - height / 2.) * v / height for y, v in zip(cy, v_aperture)]),
    }
    prefix = f'{_LENS_PREFIX}:{_PINHOLE_MODEL}'
    specs.update({
        f'{_LENS_PREFIX}:model': (Sdf.ValueTypeNames.Token, [_PINHOLE_MODEL] * len(fx)),
        f'{prefix}:imageSize': (Sdf.ValueTypeNames.Int2, [Gf.Vec2i(width, height)] * len(fx)),
        f'{prefix}:fx': (float_type, fx),
        f'{prefix}:fy': (float_type, fy),
        f'{prefix}:cx': (float_type, cx),
        f'{prefix}:cy': (float_type, cy),
    })
    specs.update({f'{prefix}:{name}': (float_type, [0.] * len(fx)) for name in _PINHOLE_DISTORTION_ATTRS})
    return specs


def _ortho_attr_specs(cameras):
    """Attributes describing the orthographic intrinsics of a list of single cameras with the same image size."""
    width, height = cameras[0].width, cameras[0].height
    # The kaolin orthographic view spans [-fov_distance, fov_distance] vertically.
    v_aperture = [2. * _ORTHO_APERTURE_SCALE * d for d in _values(cameras, 'fov_distance')]
    float_type = Sdf.ValueTypeNames.Float
    return {
        'horizontalAperture': (float_type, [v * width / height for v in v_aperture]),
        'verticalAperture': (float_type, v_aperture),
        'horizontalApertureOffset': (float_type, [0.] * len(v_aperture)),
        'verticalApertureOffset': (float_type, [0.] * len(v_aperture)),
        _IMAGE_SIZE_ATTR: (Sdf.ValueTypeNames.Int2, [Gf.Vec2i(width, height)] * len(v_aperture)),
    }


def _shared_fields(camera):
    """Fields that all the cameras written to one prim must share."""
    return type(camera.intrinsics), camera.width, camera.height, camera.near, camera.far


def _get_attr_specs(cameras):
    """Attributes describing the intrinsics of a list of single cameras written to one prim,
    see :func:`_set_attrs`. Raises an error if the cameras cannot be written to USD."""
    for i, camera in enumerate(cameras):
        if _shared_fields(camera) != _shared_fields(cameras[0]):
            raise ValueError(f'Camera {i} cannot be written to the same prim as camera 0: the cameras of a moving '
                             'camera must have the same lens type, image size and clipping planes')
    intrinsics = cameras[0].intrinsics
    if isinstance(intrinsics, PinholeIntrinsics):
        specs = _pinhole_attr_specs(cameras)
        projection = UsdGeom.Tokens.perspective
    elif isinstance(intrinsics, OrthographicIntrinsics):
        specs = _ortho_attr_specs(cameras)
        projection = UsdGeom.Tokens.orthographic
    else:
        raise ValueError(f'Unsupported camera intrinsics {type(intrinsics).__name__}: '
                         'only pinhole and orthographic cameras can be written to USD')
    clipping_range = Gf.Vec2f(float(intrinsics.near), float(intrinsics.far))
    specs['projection'] = (Sdf.ValueTypeNames.Token, [projection] * len(cameras))
    specs['clippingRange'] = (Sdf.ValueTypeNames.Float2, [clipping_range] * len(cameras))
    return specs


def _resolve_times(num_cameras, time):
    """Returns one time code per camera of a prim."""
    if torch.is_tensor(time) or isinstance(time, np.ndarray):
        time = time.tolist()
    if isinstance(time, (list, tuple)):
        times = [_to_time(t) for t in time]
        if len(times) != num_cameras:
            raise ValueError(f'Length of time ({len(times)}) must match the number of cameras ({num_cameras})')
        if len({None if _is_default_time(t) else t for t in times}) != num_cameras:
            raise ValueError('The cameras of a moving camera must be written at distinct times')
    elif num_cameras == 1:
        times = [_to_time(time)]
    elif time is None:
        times = [float(i) for i in range(num_cameras)]
    else:
        raise ValueError(f'A list of {num_cameras} cameras requires one time per camera, got time={time}')
    if num_cameras > 1 and any(_is_default_time(t) for t in times):
        raise ValueError('A moving camera cannot be written at the default time')
    return times


def add_camera(stage, scene_path, camera, time=None):
    r"""Add a camera as a ``UsdGeom.Camera`` to an existing USD stage.

    The camera pose is authored as the transform of the prim, and its intrinsics as the standard
    USD camera attributes. Pinhole intrinsics are also authored, together with the image size, as the
    ``omni:lensdistortion:opencvPinhole`` attributes read by Omniverse RTX and written by
    `3DGRUT <https://github.com/nv-tlabs/3dgrut>`_, so that cameras are interchangeable with these tools.

    A list of cameras is written to a single prim as a camera moving over time, with one time sample per
    camera: this is the layout of 3DGRUT, where each prim is a physical camera and each time sample one of
    its images. The cameras of the list must have the same lens type, image size and clipping planes.
    Intrinsics that are shared by all the cameras of the list are written once, at the default time.
    See :func:`import_cameras` for the conventions of the pose and of the principal point.

    Only the camera is written, in the stage's current edit target. The rest of the stage is left as it is,
    including its playback range (start and end time codes). The caller controls when the edits are saved.

    Args:
        stage (Usd.Stage): Stage onto which to add the camera.
        scene_path (str):
            Absolute path of the camera within the USD file scene. Must be a valid ``Sdf.Path``.
            A ``ValueError`` is raised if a prim already exists at this path: to replace a camera,
            remove it first with ``stage.RemovePrim(scene_path)``.
        camera (kaolin.render.camera.Camera or list of kaolin.render.camera.Camera):
            The camera to write, or the list of the cameras of a moving camera, with pinhole or
            orthographic intrinsics. A batched camera is written as the list of its cameras.
        time (convertible to float or list of float, optional):
            Time at which to set the camera, or one distinct time per camera for a list.
            By default, a single camera is written at the default time and a list of
            :math:`\text{num_cameras}` cameras at times :math:`0, ..., \text{num_cameras} - 1`.

    Returns:
        (Usd.Prim): The generated camera Prim.

    Example:
        >>> camera = Camera.from_args(eye=torch.tensor([0., 0., 3.]), at=torch.zeros(3),
        ...                           up=torch.tensor([0., 1., 0.]), fov=0.8,
        ...                           width=640, height=480)
        >>> stage = create_stage('./new_scene.usd')
        >>> prim = add_camera(stage, '/World/Cameras/camera_0', camera)
        >>> stage.Save()
    """
    cameras = _to_camera_list(camera)
    if len(cameras) == 0:
        raise ValueError('At least one camera must be provided')
    specs = _get_attr_specs(cameras)
    times = _resolve_times(len(cameras), time)

    if stage.GetPrimAtPath(scene_path):
        raise ValueError(f'Prim already exists at {scene_path}; to replace it, remove it first with '
                         'stage.RemovePrim(scene_path).')

    prim = UsdGeom.Camera.Define(stage, scene_path).GetPrim()
    if isinstance(cameras[0].intrinsics, PinholeIntrinsics):
        prim.AddAppliedSchema(_PINHOLE_API_SCHEMA)
    _set_attrs(prim, specs, times)

    # USD cameras look down -Z with +Y up, like kaolin cameras: the pose is the inverse of the view matrix.
    for single_camera, sample_time in zip(cameras, times):
        pose = single_camera.extrinsics.inv_view_matrix()[0].detach().double().cpu()
        set_local_to_world_transform(stage, prim, pose, sample_time)
    return prim


def _intrinsics_key(camera):
    """Cameras with the same key have the same intrinsics, and are written to the same prim."""
    return _shared_fields(camera) + tuple(camera.intrinsics.params.detach().double().cpu().reshape(-1).tolist())


def export_cameras(file_path, scene_paths=None, cameras=None, up_axis='Y', times=None):
    r"""Export one or more cameras to a new USD file.

    The cameras are added to the USD stage and represented by ``UsdGeom.Camera`` prims, see :func:`add_camera`.
    The stage is then saved to disk.

    By default the file has the layout of `3DGRUT <https://github.com/nv-tlabs/3dgrut>`_ files, where each
    prim is a physical camera and each of its time samples one of its images: the cameras that have the same
    intrinsics (lens, image size and clipping planes) are written to the same prim, as one camera moving over
    time, and each camera is written at the time that is its index in ``cameras``.
    :func:`import_cameras` reads the cameras back in the same order. A single camera is written
    at the default time, as a camera that does not move.
    The playback range of the file (start and end time codes) is set to the first and last time of the cameras.

    Args:
        file_path (str or os.PathLike): Path to the new USD file (\*.usd, \*.usda, \*.usdc).
        scene_paths (list of str, optional):
            Absolute path of the prim of each camera within the USD file scene. Must be valid ``Sdf.Path``.
            The cameras with the same scene path are written as one camera moving over time, and must have the
            same lens type, image size and clipping planes.
            Default: ``/World/Cameras/camera_0``, ``/World/Cameras/camera_1``, etc., with one prim for
            the cameras that have the same intrinsics.
        cameras (kaolin.render.camera.Camera or list of kaolin.render.camera.Camera):
            The camera(s) to write. A batched camera is written as the list of its cameras.
        up_axis (str, optional): Specify the stage up axis. Choose from ``['Y', 'Z']``.
        times (list of float or float, optional):
            The time at which to write each camera, or the time of a single camera.
            The cameras of a prim must have distinct times.
            Default: the index of each camera in ``cameras``, or the default time for a single camera.

    Raises:
        FileExistsError: The file already exists. To add cameras, open the stage and use :func:`add_camera`.
        ValueError: The file is a usdz package (\*.usdz), which cannot be written.

    Example:
        >>> cameras = [Camera.from_args(eye=torch.rand(3) + 2., at=torch.zeros(3),
        ...                             up=torch.tensor([0., 1., 0.]), fov=0.8,
        ...                             width=640, height=480) for _ in range(3)]
        >>> export_cameras('./cameras.usd', cameras=cameras)
        >>> len(import_cameras('./cameras.usd'))
        3
    """
    if cameras is None:
        raise ValueError('cameras must be provided')
    file_path = os.fspath(file_path)
    cameras = _to_camera_list(cameras)
    if isinstance(scene_paths, str):
        scene_paths = [scene_paths] * len(cameras)
    if scene_paths is None:
        prims = {}
        scene_paths = [prims.setdefault(_intrinsics_key(camera), f'/World/Cameras/camera_{len(prims)}')
                       for camera in cameras]
    if torch.is_tensor(times) or isinstance(times, np.ndarray):
        times = times.tolist()
    if times is None:
        times = [None] if len(cameras) == 1 else list(range(len(cameras)))
    elif not isinstance(times, (list, tuple)):
        times = [times]
    if len(scene_paths) != len(cameras) or len(times) != len(cameras):
        raise ValueError(f'scene_paths ({len(scene_paths)}), cameras ({len(cameras)}) and '
                         f'times ({len(times)}) must have the same length')
    if os.path.splitext(file_path)[1].lower() == '.usdz':
        raise ValueError('Cameras cannot be exported to a usdz package: export them to a usd, usda or usdc file')
    if os.path.lexists(file_path):
        raise FileExistsError(f'{file_path} already exists. Open the stage and use add_camera to add a camera.')

    # The cameras and times of each prim, in the order of the first camera of the prims
    prims = {}
    for scene_path, camera, time in zip(scene_paths, cameras, times):
        prim_cameras, prim_times = prims.setdefault(str(scene_path), ([], []))
        prim_cameras.append(camera)
        prim_times.append(time)

    # USD saves by filename. Build the scene privately so the final write can use exclusive creation.
    with tempfile.TemporaryDirectory() as directory:
        scene_file = os.path.join(directory, os.path.basename(file_path))
        stage = create_stage(scene_file, up_axis)
        try:
            for scene_path, (prim_cameras, prim_times) in prims.items():
                single = len(prim_cameras) == 1
                add_camera(stage, scene_path, prim_cameras[0] if single else prim_cameras,
                           time=prim_times[0] if single else prim_times)
            # Playback range of the new file, as in 3DGRUT files: the frames of its cameras
            frames = [t for scene_path in prims for t in get_camera_time_samples(stage, scene_path)]
            if frames:
                stage.SetStartTimeCode(min(frames))
                stage.SetEndTimeCode(max(frames))
            stage.Save()
        finally:
            del stage
        with open(scene_file, 'rb') as source, open(file_path, 'xb') as destination:
            shutil.copyfileobj(source, destination)

    # A stage of a deleted file with the same name may still be open: make it show the new file
    layer = Sdf.Layer.Find(file_path)
    if layer:
        layer.Reload(force=True)


def get_camera_scene_paths(file_path_or_stage, scene_path=None):
    r"""Returns all camera scene paths contained in specified file. Assumes that cameras
    are exported as ``UsdGeom.Camera``.

    Args:
        file_path_or_stage (str or Usd.Stage):
            Path to usd file (\*.usd, \*.usda, \*.usdc, \*.usdz) or :class:`Usd.Stage`.
        scene_path (str, optional): If specified, only return paths under this scene path prefix.

    Returns:
        (list of str): List of filtered scene paths.

    Example:
        >>> cameras = [Camera.from_args(eye=torch.rand(3) + 2., at=torch.zeros(3),
        ...                             up=torch.tensor([0., 1., 0.]), fov=0.8,
        ...                             width=640, height=480) for _ in range(3)]
        >>> scene_paths = [f'/World/Cameras/camera_{i}' for i in range(3)]
        >>> export_cameras('./camera_paths.usd', scene_paths=scene_paths, cameras=cameras)
        >>> get_camera_scene_paths('./camera_paths.usd')
        ['/World/Cameras/camera_0', '/World/Cameras/camera_1', '/World/Cameras/camera_2']
    """
    scene_path_regex = f'{re.escape(scene_path.rstrip("/"))}(/|$)' if scene_path is not None else None
    stage = _get_stage_from_maybe_file(file_path_or_stage)
    return get_scene_paths(stage, prim_types=['Camera'], scene_path_regex=scene_path_regex)


def _get_camera_time_samples(prim):
    times = set()
    for attr in prim.GetAttributes():
        times.update(attr.GetTimeSamples())
    # The pose is also animated by the transforms of the ancestors
    ancestor = prim.GetParent()
    while ancestor and not ancestor.IsPseudoRoot():
        xformable = UsdGeom.Xformable(ancestor)
        if xformable:
            for op in xformable.GetOrderedXformOps():
                times.update(op.GetAttr().GetTimeSamples())
        ancestor = ancestor.GetParent()
    return sorted(times)


def get_camera_time_samples(file_path_or_stage, scene_path):
    r"""Returns the times at which a camera is authored, including the times at which its pose
    is animated by a parent prim.

    These are the times of the cameras returned by :func:`import_cameras` when no time is specified,
    for example the image indices of a camera exported by 3DGRUT.

    Args:
        file_path_or_stage (str or Usd.Stage):
            Path to usd file (\*.usd, \*.usda, \*.usdc, \*.usdz) or :class:`Usd.Stage`.
        scene_path (str): Absolute path of the camera within the USD file scene.

    Returns:
        (list of float): The sorted time samples, empty for a static camera.
    """
    stage = _get_stage_from_maybe_file(file_path_or_stage)
    prim = stage.GetPrimAtPath(scene_path)
    if not prim or not prim.IsA(UsdGeom.Camera):
        raise ValueError(f'Prim at {scene_path} is not a Camera')
    return _get_camera_time_samples(prim)


def _get_render_product_resolutions(stage):
    """Returns the resolution of the cameras that are rendered by a ``UsdRender.Product``, by camera path."""
    resolutions = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdRender.Product):
            product = UsdRender.Product(prim)
            resolution = product.GetResolutionAttr().Get(Usd.TimeCode.EarliestTime())
            if resolution is not None:
                for camera_path in product.GetCameraRel().GetTargets():
                    resolutions.setdefault(camera_path, (int(resolution[0]), int(resolution[1])))
    return resolutions


def _get_view_matrix(prim, time):
    """Returns the world to camera matrix of a camera prim, as a :math:`(4, 4)` double tensor."""
    transform = Gf.Matrix4d(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time))
    # USD matrices are transposed: the rows of the upper 3x3 matrix are the axes of the camera
    axes = np.array(transform, dtype=np.float64)[:3, :3]
    scales = np.linalg.norm(axes, axis=1)
    if np.any(scales < 1e-12) or abs(np.linalg.det(axes / scales[:, None])) < 1e-6:
        raise ValueError(f'Camera {prim.GetPath()} has a degenerate transform')
    # A camera is rigid: its transform may be scaled (e.g. a change of units on a parent prim), sheared
    # (e.g. a rotation under a non uniform scale) or mirrored. Conform it like USD does to compute the
    # frustum of the camera, see GfFrustum::SetPositionAndRotationFromMatrix.
    transform.Orthonormalize(False)
    pose = np.array(transform, dtype=np.float64).T
    rotation = pose[:3, :3]
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1.
    view_matrix = np.eye(4)
    view_matrix[:3, :3] = rotation.T
    view_matrix[:3, 3] = -rotation.T @ pose[:3, 3]
    return torch.from_numpy(view_matrix)


def _get_camera(prim, time, width=None, height=None, get_product_resolutions=dict, warn=True):
    """Reads a single camera from a camera prim at the given time.

    Args:
        prim (Usd.Prim): the camera prim.
        time (convertible to float): time at which to read the camera.
        width (int, optional): requested image width.
        height (int, optional): requested image height.
        get_product_resolutions (callable): returns the resolutions of the render products, by camera path;
            only called for cameras that do not store their image size.
        warn (bool): if True, warn about the camera properties that are ignored.

    Returns:
        (Camera): a single camera.

    Raises:
        _UnsupportedCameraError: if the camera has a lens model that cannot be represented.
    """
    path = prim.GetPath()
    usd_camera = UsdGeom.Camera(prim)

    def _get(name):
        attr = prim.GetAttribute(name)
        return attr.Get(time) if attr else None

    is_ortho = usd_camera.GetProjectionAttr().Get(time) == UsdGeom.Tokens.orthographic

    # Calibrated pinhole intrinsics and image size, from the lens distortion schema or the legacy attributes
    model = _get(f'{_LENS_PREFIX}:model')
    legacy_model = _get(_LEGACY_MODEL_ATTR)
    calibration, size, distortion = {}, None, ()
    if is_ortho:
        size = _get(_IMAGE_SIZE_ATTR)
    elif model not in _STANDARD_MODELS:
        if model != _PINHOLE_MODEL:
            raise _UnsupportedCameraError(f'Unsupported lens model "{model}" for camera {path}: '
                                          'only pinhole and orthographic cameras can be read')
        prefix = f'{_LENS_PREFIX}:{_PINHOLE_MODEL}'
        calibration = {name: _get(f'{prefix}:{name}') for name in ('fx', 'fy', 'cx', 'cy')}
        size = _get(f'{prefix}:imageSize')
        distortion = [_get(f'{prefix}:{name}') for name in _PINHOLE_DISTORTION_ATTRS]
    elif legacy_model not in _STANDARD_MODELS:
        if legacy_model != _LEGACY_PINHOLE_MODEL:
            raise _UnsupportedCameraError(f'Unsupported lens model "{legacy_model}" for camera {path}: '
                                          'only pinhole and orthographic cameras can be read')
        calibration = {name: _get(attr_name) for name, attr_name in _LEGACY_PINHOLE_ATTRS.items()}
        size = [_get(name) for name in _LEGACY_IMAGE_SIZE_ATTRS]
        size = None if None in size else size
        distortion = [_get(name) for name in _LEGACY_PINHOLE_DISTORTION_ATTRS]
    if None in calibration.values():
        calibration = {}

    # Image size: explicit arguments, then the size stored on the camera, then a render product
    if size is None:
        size = _get(_IMAGE_SIZE_ATTR)
    if size is None:
        size = get_product_resolutions().get(path)
    if (width is None) != (height is None):
        raise ValueError('width and height must be specified together')
    if size is not None:
        calibrated_width, calibrated_height = int(size[0]), int(size[1])
    elif width is not None:
        calibrated_width, calibrated_height = width, height
    else:
        raise ValueError(f'The image size of camera {path} is not stored in the USD file; '
                         'specify the width and height arguments')
    if width is None:
        width, height = calibrated_width, calibrated_height

    clipping_range = usd_camera.GetClippingRangeAttr().Get(time)
    # Shortest decimal representation of the single precision values, e.g. 0.1 and not 0.10000000149
    near, far = (float(str(np.float32(value))) for value in clipping_range)
    h_aperture = usd_camera.GetHorizontalApertureAttr().Get(time)
    v_aperture = usd_camera.GetVerticalApertureAttr().Get(time)

    if is_ortho:
        # kaolin orthographic cameras are centered and have square pixels
        offsets = [usd_camera.GetHorizontalApertureOffsetAttr().Get(time),
                   usd_camera.GetVerticalApertureOffsetAttr().Get(time)]
        is_centered = all(abs(offset) <= 1e-6 * v_aperture for offset in offsets)
        has_square_pixels = abs(h_aperture * height - v_aperture * width) <= 1e-3 * v_aperture * width
        if not is_centered or not has_square_pixels:
            raise _UnsupportedCameraError(
                f'Unsupported orthographic camera {path}: its {h_aperture:g} x {v_aperture:g} aperture is off-center '
                f'(offsets {offsets[0]:g}, {offsets[1]:g}) or does not have the aspect ratio of its '
                f'{width} x {height} image')
        intrinsics = OrthographicIntrinsics.from_frustum(
            width=width, height=height, fov_distance=v_aperture / (2. * _ORTHO_APERTURE_SCALE),
            near=near, far=far)
    else:
        if calibration:
            fx, fy, cx, cy = (calibration[name] for name in ('fx', 'fy', 'cx', 'cy'))
            if warn and any(distortion):
                logger.warning(f'Ignoring the lens distortion of camera {path}, '
                               'which is not supported by kaolin cameras')
        else:
            # Standard USD camera attributes; the aperture is mapped to the whole image
            focal_length = usd_camera.GetFocalLengthAttr().Get(time)
            fx = focal_length * calibrated_width / h_aperture
            fy = focal_length * calibrated_height / v_aperture
            if warn and abs(fx - fy) > 1e-3 * fx:
                logger.warning(f'The aperture of camera {path} ({h_aperture:g} x {v_aperture:g}) does not have the '
                               f'aspect ratio of its {calibrated_width} x {calibrated_height} image: it is read '
                               f'with non square pixels (focal_x={fx:g}, focal_y={fy:g})')
            cx = calibrated_width * (0.5 - usd_camera.GetHorizontalApertureOffsetAttr().Get(time) / h_aperture)
            cy = calibrated_height * (0.5 + usd_camera.GetVerticalApertureOffsetAttr().Get(time) / v_aperture)
        # Intrinsics are calibrated for an image size; scale them if another one is requested
        scale_x, scale_y = width / calibrated_width, height / calibrated_height
        fx, fy, cx, cy = fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y
        intrinsics = PinholeIntrinsics.from_focal(
            width=width, height=height, focal_x=fx, focal_y=fy,
            x0=cx - width / 2., y0=height / 2. - cy, near=near, far=far)

    extrinsics = CameraExtrinsics.from_view_matrix(_get_view_matrix(prim, time))
    return Camera(extrinsics=extrinsics, intrinsics=intrinsics)


def _import_cameras(stage, scene_paths, times, width, height, skip_unsupported):
    """Reads the cameras at ``scene_paths``, as a list of (scene path, list of times, list of single cameras)."""
    if torch.is_tensor(times) or isinstance(times, np.ndarray):
        times = times.tolist()
    if not isinstance(times, (list, tuple)):
        times = [times] * len(scene_paths)
    elif len(times) != len(scene_paths):
        raise ValueError(f'Length of times ({len(times)}) must match length of scene_paths ({len(scene_paths)})')
    times = [None if time is None else _to_time(time) for time in times]

    product_resolutions = None

    def _get_product_resolutions():
        # Traverses the stage, at most once and only if a camera does not store its image size
        nonlocal product_resolutions
        if product_resolutions is None:
            product_resolutions = _get_render_product_resolutions(stage)
        return product_resolutions

    output = []
    for scene_path, time in zip(scene_paths, times):
        prim = stage.GetPrimAtPath(scene_path)
        if not prim or not prim.IsA(UsdGeom.Camera):
            raise ValueError(f'Prim at {scene_path} is not a Camera')
        if time is None:
            sample_times = _get_camera_time_samples(prim) or [Usd.TimeCode.Default()]
        else:
            sample_times = [time]
        try:
            cameras = [_get_camera(prim, t, width, height, _get_product_resolutions, warn=(i == 0))
                       for i, t in enumerate(sample_times)]
        except _UnsupportedCameraError as e:
            if not skip_unsupported:
                raise
            logger.warning(f'{e}. Skipping this camera.')
            continue
        output.append((str(scene_path), sample_times, cameras))
    return output


def import_cameras(file_path_or_stage, scene_paths=None, times=None, return_list=True,
                   width=None, height=None):
    r"""Import cameras from a USD file.

    Each ``UsdGeom.Camera`` prim is read as a :class:`~kaolin.render.camera.Camera`, with its
    local-to-world transform as pose. A camera that moves over time is read as one camera per time sample,
    unless a time is specified: this is the layout of
    `3DGRUT <https://github.com/nv-tlabs/3dgrut>`_ exports, where each prim is a physical camera and each
    time sample one of its images.

    When all the cameras of the file are read (``scene_paths`` and ``times`` are not specified), the list is
    sorted by time, then by scene path: cameras written by :func:`export_cameras` are read in the order they
    were written, and the cameras of a 3DGRUT file in the order of their images.
    Otherwise the cameras are in the order of ``scene_paths``, each camera prim contributing its cameras
    in the order of their times.

    Pinhole intrinsics and the image size are read from the ``omni:lensdistortion:opencvPinhole``
    attributes written by kaolin, 3DGRUT and Omniverse (or from the ``pinholeOpenCV`` attributes written
    by their earlier versions), ignoring any lens distortion. Cameras without
    these attributes are read from the standard USD camera attributes; as those only define the
    aspect ratio of the image, the image size is then taken from the ``UsdRender.Product`` of the camera,
    if any, or must be specified with ``width`` and ``height``. The aperture is mapped to the whole image:
    if their aspect ratios differ, the camera has non square pixels and a warning is logged.
    As cameras are rigid, any scale or shear of
    their transform is removed, as USD does to compute their frustum.

    Fisheye and other non pinhole cameras are not supported, nor are orthographic cameras that are
    off-center or have non square pixels: they are skipped with a warning when importing all the cameras
    of the file, and raise an error if they are requested with ``scene_paths``.

    .. note::
        USD cameras look down their -Z axis with +Y up, like kaolin cameras. The principal point of pinhole
        cameras is stored in pixels from the top left corner of the image, as in OpenCV and COLMAP:
        ``cx = width / 2 + x0`` and ``cy = height / 2 - y0``, where ``x0`` and ``y0`` are the offsets of the
        principal point of the kaolin camera, as used by its projection matrix and its ray generation.

    Args:
        file_path_or_stage (Usd.Stage or str):
            Path to usd file (\*.usd, \*.usda, \*.usdc, \*.usdz) or :class:`Usd.Stage`.
        scene_paths (list of str, optional):
            Scene path(s) within the USD file indicating which camera(s) to import. A scene path can be
            repeated, to read a camera at several ``times``. Default: import all the supported cameras in the file.
        times (list of float or float, optional):
            Time(s) at which to read each camera. By default, or where ``None``, all the time samples
            of the camera are read, see :func:`get_camera_time_samples`. A time is a USD time, not the
            index of an image: between the time samples of a moving camera, USD interpolates its pose,
            which is then not the pose of one of its images. A moving camera has no pose
            at the default time.
        return_list (bool, optional): If ``True`` (default), return the ``list`` of all the cameras,
            as single :class:`~kaolin.render.camera.Camera`. If ``False``, return a ``dict`` keyed by
            scene path, of the list of the cameras of each camera prim, in the order of their times
            (see :func:`get_camera_time_samples`).
        width (int, optional):
            Width of the camera images. By default the width stored in the USD file. If the file stores
            another image size, the intrinsics are scaled to the specified one.
        height (int, optional): Height of the camera images, to be specified together with ``width``.

    Returns:
        (list or dict):
            Either a list of single cameras (when ``return_list=True``, the default), or a
            ``dict[str, list[Camera]]`` keyed by scene path (when ``return_list=False``).

    Example:
        >>> cameras = [Camera.from_args(eye=torch.rand(3) + 2., at=torch.zeros(3),
        ...                             up=torch.tensor([0., 1., 0.]), fov=0.8,
        ...                             width=640, height=480) for _ in range(3)]
        >>> export_cameras('./camera_list.usd', cameras=cameras)
        >>> len(import_cameras('./camera_list.usd'))
        3
        >>> # The three cameras have the same intrinsics: they are written as one camera moving over time
        >>> cameras = import_cameras('./camera_list.usd', return_list=False)
        >>> [(scene_path, len(prim_cameras)) for scene_path, prim_cameras in cameras.items()]
        [('/World/Cameras/camera_0', 3)]
    """
    stage = _get_stage_from_maybe_file(file_path_or_stage)
    read_all = scene_paths is None and times is None
    skip_unsupported = scene_paths is None
    if scene_paths is None:
        scene_paths = get_camera_scene_paths(stage)
    if not return_list and len({str(scene_path) for scene_path in scene_paths}) != len(scene_paths):
        raise ValueError('scene_paths must be unique to return a dictionary; use return_list=True')
    output = _import_cameras(stage, scene_paths, times, width, height, skip_unsupported)
    if not return_list:
        return {scene_path: cameras for scene_path, _, cameras in output}
    entries = [(time, camera) for _, sample_times, cameras in output for time, camera in zip(sample_times, cameras)]
    if read_all:
        # Cameras that do not move (default time) first; the sort is stable, so ties keep the scene path order
        entries.sort(key=lambda entry: -float('inf') if _is_default_time(entry[0]) else float(entry[0]))
    return [camera for _, camera in entries]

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

""":class:`kaolin.render.camera.Camera` objects can be read from and written to USD, COLMAP and JSON files,
for example to keep the cameras of a scene alongside its Gaussian splats in a USD file:

.. code-block:: python

    import kaolin

    # Cameras of a COLMAP reconstruction, one per image, sorted by image name
    cameras, image_names = kaolin.io.camera.import_colmap_cameras('./scene/sparse/0', return_names=True)

    # gaussians is a kaolin.rep.GaussianSplatModel
    stage = kaolin.io.usd.create_stage('./scene.usdc')
    kaolin.io.usd.add_gaussiancloud(stage, '/World/Gaussians/gaussian_0', gaussians.positions,
                                    gaussians.orientations, gaussians.scales, gaussians.opacities,
                                    gaussians.sh_coeff)
    stage.Save()
    # Cameras are written to a new file. To add them to the scene above instead, see kaolin.io.usd.add_camera
    kaolin.io.usd.export_cameras('./cameras.usdc', cameras=cameras)

    # The cameras are read in the same order: cameras[i] is the camera of image_names[i]
    cameras = kaolin.io.usd.import_cameras('./cameras.usdc')

Cameras are read and written as lists of single :class:`~kaolin.render.camera.Camera` objects; a batched camera
given to an exporter is written as the list of its cameras.

In USD files, cameras are stored as ``UsdGeom.Camera`` prims, using the same layout as
`3DGRUT <https://github.com/nv-tlabs/3dgrut>`_ checkpoints so that files can be exchanged with 3DGRUT and
Omniverse / Isaac: each prim is a physical camera that moves over time, with one time sample per image, and pinhole
intrinsics are stored both as standard USD camera attributes and as ``omni:lensdistortion:opencvPinhole`` attributes.
:func:`kaolin.io.usd.export_cameras` writes the cameras that have the same intrinsics to the same prim.
Image names are not stored in the USD file: as in 3DGRUT checkpoints, the time of each camera is the index of
its image. Checkpoints exported by 3DGRUT are read the same way, except for their lens distortion, which is
ignored, and their fisheye cameras, which are skipped.
See :ref:`kaolin.io.usd<kaolin.io.usd>` for the USD camera functions.
"""

import json
import logging
import os
import struct

import numpy as np
import torch

from kaolin.math import quat as quat_ops
from kaolin.render.camera import Camera, PinholeIntrinsics, kaolin_camera_to_opencv, opencv_camera_to_kaolin

logger = logging.getLogger(__name__)

__all__ = [
    'import_cameras',
    'import_json_cameras',
    'export_json_cameras',
    'import_colmap_cameras',
    'export_colmap_cameras',
]

_USD_EXTENSIONS = ['usd', 'usda', 'usdc', 'usdz']
_COLMAP_FILENAMES = ['cameras.bin', 'cameras.txt', 'images.bin', 'images.txt']

# COLMAP camera models: id -> (name, number of parameters). Only the perspective models can be read,
# their parameters start with the focal length(s) and the principal point, followed by the distortion.
_COLMAP_MODELS = {
    0: ('SIMPLE_PINHOLE', 3),
    1: ('PINHOLE', 4),
    2: ('SIMPLE_RADIAL', 4),
    3: ('RADIAL', 5),
    4: ('OPENCV', 8),
    5: ('OPENCV_FISHEYE', 8),
    6: ('FULL_OPENCV', 12),
    7: ('FOV', 5),
    8: ('SIMPLE_RADIAL_FISHEYE', 4),
    9: ('RADIAL_FISHEYE', 5),
    10: ('THIN_PRISM_FISHEYE', 12),
}
_COLMAP_MODEL_IDS = {name: model_id for model_id, (name, _) in _COLMAP_MODELS.items()}
_COLMAP_SINGLE_FOCAL_MODELS = ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL', 'RADIAL')
_COLMAP_DUAL_FOCAL_MODELS = ('PINHOLE', 'OPENCV', 'FULL_OPENCV')


def _to_camera_list(cameras):
    """Returns the cameras as a list of single cameras.

    Args:
        cameras (Camera or list of Camera): a camera or a list of cameras; batched cameras are split.

    Returns:
        (list of Camera): the single cameras, in order.
    """
    if isinstance(cameras, Camera):
        cameras = [cameras]
    elif not isinstance(cameras, (list, tuple)):
        raise TypeError(f'cameras must be a kaolin Camera or a list of them, got {type(cameras)}')
    output = []
    for camera in cameras:
        if not isinstance(camera, Camera):
            raise TypeError(f'cameras must be a kaolin Camera or a list of them, got a list with {type(camera)}')
        output.extend([camera] if len(camera) == 1 else [camera[i] for i in range(len(camera))])
    return output


def _extension(path):
    return os.path.splitext(path)[1][1:].lower()


def _is_colmap_path(path):
    return os.path.isdir(path) or os.path.basename(path) in _COLMAP_FILENAMES


def import_cameras(path):
    """ Automatically selects appropriate reader and reads cameras from file.
    Supported formats: USD, JSON and COLMAP. For more fine-grained control over format-specific imports,
    refer to :func:`kaolin.io.usd.import_cameras`, :func:`import_json_cameras` and :func:`import_colmap_cameras`.

    Args:
        path (str): path to a USD or JSON file, or to a COLMAP reconstruction directory.

    Returns:
        (list of kaolin.render.camera.Camera): The cameras, as single cameras; empty if no cameras are found.
    """
    if not os.path.exists(path):
        raise RuntimeError(f'Input path does not exist: {path}')

    extension = _extension(path)
    if _is_colmap_path(path):
        cameras = import_colmap_cameras(path)
    elif extension == 'json':
        cameras = import_json_cameras(path)
    elif extension in _USD_EXTENSIONS:
        try:
            from . import usd
        except ImportError:
            raise ImportError("Cannot use usd import features, usd-core is not installed")
        cameras = usd.import_cameras(path)
    else:
        raise ValueError(f'Unsupported camera filename extension {extension}')
    return cameras


# ----------------------------------------------------------------------------------------------------------------
# JSON
# ----------------------------------------------------------------------------------------------------------------

def import_json_cameras(path):
    """Reads cameras from a JSON file written by :func:`export_json_cameras`, i.e. containing a list of the
    dictionaries returned by :meth:`Camera.as_dict() <kaolin.render.camera.Camera.as_dict>`, or one of them.

    Args:
        path (str): path to the JSON file.

    Returns:
        (list of kaolin.render.camera.Camera): The cameras, as single cameras.
    """
    with open(path, 'r') as f:
        content = json.load(f)
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        raise ValueError(f'Expected a camera dictionary or a list of them in {path}')
    return _to_camera_list([Camera.from_dict(camera_dict) for camera_dict in content])


def export_json_cameras(path, cameras):
    """Writes cameras to a JSON file, as the list of the dictionaries returned by
    :meth:`Camera.as_dict() <kaolin.render.camera.Camera.as_dict>` for each camera.

    Args:
        path (str): path to the JSON file.
        cameras (kaolin.render.camera.Camera or list of kaolin.render.camera.Camera):
            The camera(s) to write. A batched camera is written as the list of its cameras.

    Raises:
        FileExistsError: The JSON file already exists.
    """
    if os.path.lexists(path):
        raise FileExistsError(f'{path} already exists.')
    encoded = json.dumps([camera.as_dict() for camera in _to_camera_list(cameras)], indent=2)
    with open(path, 'x') as f:
        f.write(encoded)


# ----------------------------------------------------------------------------------------------------------------
# COLMAP
# ----------------------------------------------------------------------------------------------------------------

def _find_colmap_files(path):
    """Returns the paths to the ``cameras`` and ``images`` files of a COLMAP reconstruction,
    which are in the same directory and in the same (binary or text) format."""
    if os.path.isfile(path):
        # A file of the reconstruction: the reconstruction of its directory, in its format
        directories, extensions = [os.path.dirname(path)], [os.path.splitext(path)[1]]
    else:
        # Reconstructions are usually stored in <dataset>/sparse/0
        directories = [path, os.path.join(path, 'sparse', '0'), os.path.join(path, 'sparse')]
        extensions = ['.bin', '.txt']
    for directory in directories:
        for extension in extensions:
            file_paths = [os.path.join(directory, name + extension) for name in ('cameras', 'images')]
            if all(os.path.isfile(file_path) for file_path in file_paths):
                return file_paths
    raise FileNotFoundError('No COLMAP cameras and images files, in binary (.bin) or text (.txt) format, '
                            f'found in {" or ".join(directories)}')


def _read_colmap_text_lines(path):
    """Returns the lines of a COLMAP text file, without their surrounding whitespace and without the comments."""
    with open(path, 'r', encoding='utf-8') as f:
        return [line for line in (line.strip() for line in f) if not line.startswith('#')]


def _read_colmap_cameras(path):
    """Returns dict of camera id to (model name, width, height, parameters)."""
    cameras = {}
    if path.endswith('.txt'):
        for line in _read_colmap_text_lines(path):
            tokens = line.split()
            if len(tokens) == 0:
                continue
            cameras[int(tokens[0])] = (tokens[1], int(tokens[2]), int(tokens[3]), [float(x) for x in tokens[4:]])
    else:
        with open(path, 'rb') as f:
            num_cameras, = struct.unpack('<Q', f.read(8))
            for _ in range(num_cameras):
                camera_id, model_id, width, height = struct.unpack('<iiQQ', f.read(24))
                if model_id not in _COLMAP_MODELS:
                    raise ValueError(f'Unknown COLMAP camera model id {model_id} in {path}')
                name, num_params = _COLMAP_MODELS[model_id]
                params = struct.unpack(f'<{num_params}d', f.read(8 * num_params))
                cameras[camera_id] = (name, width, height, list(params))
    return cameras


def _read_colmap_images(path):
    """Returns dict of image name to (camera id, qvec as (w, x, y, z), tvec), the world to camera pose."""
    images = {}
    if path.endswith('.txt'):
        lines = iter(_read_colmap_text_lines(path))
        for line in lines:
            if line == '':
                continue
            tokens = line.split(maxsplit=9)
            if len(tokens) != 10:
                raise ValueError(f'Invalid image description in {path}: "{line}"')
            values = [float(x) for x in tokens[1:8]]
            images[tokens[9]] = (int(tokens[8]), values[:4], values[4:])
            # Each image is described by two lines, the second is the possibly empty list of its 2D points
            if len(next(lines, '').split()) % 3 != 0:
                raise ValueError(f'Invalid 2D points of image {tokens[9]} in {path}: '
                                 'expected a line of (X, Y, POINT3D_ID) triplets after the image')
    else:
        with open(path, 'rb') as f:
            num_images, = struct.unpack('<Q', f.read(8))
            for _ in range(num_images):
                values = struct.unpack('<i7di', f.read(64))
                name = b''
                char = f.read(1)
                while char not in (b'\x00', b''):
                    name += char
                    char = f.read(1)
                num_points, = struct.unpack('<Q', f.read(8))
                f.seek(24 * num_points, os.SEEK_CUR)
                images[name.decode('utf-8')] = (values[8], list(values[1:5]), list(values[5:8]))
    return images


def import_colmap_cameras(path, return_names=False):
    r"""Reads the cameras of a `COLMAP <https://colmap.github.io/format.html>`_ sparse reconstruction,
    in binary or text format.

    One camera is returned for each registered image. Only perspective camera models are supported, and
    their distortion parameters are ignored: the cameras match undistorted images. As COLMAP does not define
    clipping planes, the cameras have the default ones.

    .. note::
        COLMAP cameras look down their +Z axis with +Y down, and kaolin cameras down their -Z axis with +Y up:
        the view matrix of the returned cameras is the COLMAP world to camera transform with flipped Y and Z
        axes. The COLMAP principal point ``(cx, cy)``, in pixels from the top left corner of the image,
        is ``cx = width / 2 + x0`` and ``cy = height / 2 - y0``, where ``x0`` and ``y0`` are the offsets of the
        principal point of the kaolin camera, as used by its projection matrix and its ray generation.

    Args:
        path (str):
            path to the directory containing the ``cameras`` and ``images`` files of the reconstruction,
            in binary (``.bin``) or text (``.txt``) format, or to a dataset directory containing them in
            ``sparse/0``; the binary files are read if the directory contains both formats. Alternatively,
            path to one of the files of the reconstruction, which is then read in the format of this file.

        return_names (bool, optional): If True, also return the name of the image of each camera.

    Returns:
        (list of kaolin.render.camera.Camera or tuple):
            The camera of each image, as single cameras sorted by image name. If ``return_names`` is True,
            a tuple of this list and of the list of the image names, in the same order.

    Example:
        >>> cameras = [Camera.from_args(eye=torch.rand(3) + 2., at=torch.zeros(3),
        ...                             up=torch.tensor([0., 1., 0.]), fov=0.8,
        ...                             width=640, height=480) for _ in range(3)]
        >>> export_colmap_cameras('./scene/sparse/0', cameras)
        >>> cameras, image_names = import_colmap_cameras('./scene', return_names=True)
        >>> len(cameras)
        3
        >>> image_names
        ['image_000000.png', 'image_000001.png', 'image_000002.png']
    """
    cameras_path, images_path = _find_colmap_files(path)
    colmap_cameras = _read_colmap_cameras(cameras_path)
    colmap_images = _read_colmap_images(images_path)

    intrinsics = {}
    for camera_id, (model, width, height, params) in colmap_cameras.items():
        if model in _COLMAP_SINGLE_FOCAL_MODELS:
            fx, fy, (cx, cy), distortion = params[0], params[0], params[1:3], params[3:]
        elif model in _COLMAP_DUAL_FOCAL_MODELS:
            fx, fy, (cx, cy), distortion = params[0], params[1], params[2:4], params[4:]
        else:
            # Only an error if an image is taken with this camera
            continue
        if any(d != 0 for d in distortion):
            logger.warning(f'Ignoring the distortion of the {model} COLMAP camera {camera_id}, '
                           'which is not supported by kaolin cameras')
        # COLMAP cameras follow the OpenCV convention
        intrinsics[camera_id] = dict(width=width, height=height,
                                     K=torch.tensor([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], dtype=torch.float64))

    names = sorted(colmap_images.keys())
    cameras = []
    for name in names:
        camera_id, qvec, tvec = colmap_images[name]
        if camera_id not in colmap_cameras:
            raise ValueError(f'Image {name} refers to missing COLMAP camera {camera_id}')
        if camera_id not in intrinsics:
            raise ValueError(f'Unsupported COLMAP camera model {colmap_cameras[camera_id][0]} of image {name}: '
                             'only perspective models can be read')
        # COLMAP quaternions are (w, x, y, z), kaolin.math.quat uses (x, y, z, w)
        w, x, y, z = qvec
        view_matrix = torch.eye(4, dtype=torch.float64)
        view_matrix[:3, :3] = quat_ops.rot33_from_quat(torch.tensor([[x, y, z, w]], dtype=torch.float64))[0]
        view_matrix[:3, 3] = torch.tensor(tvec, dtype=torch.float64)
        cameras.append(opencv_camera_to_kaolin(view_matrix=view_matrix, **intrinsics[camera_id]).float())
    return (cameras, names) if return_names else cameras


def _encode_colmap_files(colmap_cameras, colmap_images, binary):
    """Returns the content of the ``cameras``, ``images`` and (empty) ``points3D`` files of a COLMAP
    reconstruction, without writing anything to disk.

    Args:
        colmap_cameras (dict): ``(width, height, fx, fy, cx, cy)`` to camera id.
        colmap_images (list): ``(image id, qvec, tvec, camera id, name)`` of each image.
        binary (bool): If True, the content of binary files, else of text files.

    Returns:
        (dict of str to bytes): the content of each file, by name (``cameras``, ``images``, ``points3D``).
    """
    if binary:
        cameras = [struct.pack('<Q', len(colmap_cameras))]
        for (width, height, *params), camera_id in colmap_cameras.items():
            cameras.append(struct.pack('<iiQQ4d', camera_id, _COLMAP_MODEL_IDS['PINHOLE'], width, height, *params))
        images = [struct.pack('<Q', len(colmap_images))]
        for image_id, qvec, tvec, camera_id, name in colmap_images:
            images.append(struct.pack('<i7di', image_id, *qvec, *tvec, camera_id))
            # The name ends with a zero byte, and is followed by the number of 2D points (none)
            images.append(name.encode('utf-8') + b'\x00' + struct.pack('<Q', 0))
        return {'cameras': b''.join(cameras), 'images': b''.join(images), 'points3D': struct.pack('<Q', 0)}

    cameras = ['# Camera list with one line of data per camera:\n'
               '#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n'
               f'# Number of cameras: {len(colmap_cameras)}\n']
    for (width, height, *params), camera_id in colmap_cameras.items():
        cameras.append(f'{camera_id} PINHOLE {width} {height} {" ".join(repr(p) for p in params)}\n')
    images = ['# Image list with two lines of data per image:\n'
              '#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n'
              '#   POINTS2D[] as (X, Y, POINT3D_ID)\n'
              f'# Number of images: {len(colmap_images)}\n']
    for image_id, qvec, tvec, camera_id, name in colmap_images:
        # The second line of each image is its list of 2D points, which is empty
        images.append(f'{image_id} {" ".join(repr(v) for v in qvec + tvec)} {camera_id} {name}\n\n')
    points = ['# 3D point list with one line of data per point:\n'
              '#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n'
              '# Number of points: 0\n']
    return {'cameras': ''.join(cameras).encode('utf-8'), 'images': ''.join(images).encode('utf-8'),
            'points3D': ''.join(points).encode('utf-8')}


def export_colmap_cameras(path, cameras, image_names=None, binary=False):
    r"""Writes cameras as a `COLMAP <https://colmap.github.io/format.html>`_ sparse reconstruction.

    The ``cameras`` and ``images`` files are written to the directory, as well as an empty ``points3D``
    file, as expected by COLMAP readers. Each camera is written as an image; cameras with the same intrinsics
    and image size share one COLMAP ``PINHOLE`` camera.

    Existing files are never overwritten or deleted: an error is raised if the directory already contains
    COLMAP files (``cameras``, ``images``, ``points3D``, ``rigs`` or ``frames``, in binary or text format).
    Write to a new directory, or delete these files first.

    Args:
        path (str): path to the directory to write to; it is created if needed.
        cameras (kaolin.render.camera.Camera or list of kaolin.render.camera.Camera):
            The camera(s) to write. A batched camera is written as the list of its cameras.
            Only pinhole cameras are supported.
        image_names (list of str, optional):
            Name of the image of each camera.
            Default: ``image_000000.png``, ``image_000001.png``, etc.
        binary (bool): If True, write binary ``.bin`` files. If False (default), write text ``.txt`` files.
    """
    cameras = _to_camera_list(cameras)
    if image_names is None:
        image_names = [f'image_{i:06d}.png' for i in range(len(cameras))]
    if len(image_names) != len(cameras):
        raise ValueError(f'Number of image names ({len(image_names)}) must match '
                         f'the number of cameras ({len(cameras)})')
    if len(set(image_names)) != len(image_names):
        raise ValueError('Image names must be unique')

    colmap_cameras = {}   # (width, height, fx, fy, cx, cy) -> camera id
    colmap_images = []    # (image id, qvec, tvec, camera id, name)
    for i, (camera, name) in enumerate(zip(cameras, image_names)):
        if not isinstance(camera.intrinsics, PinholeIntrinsics):
            raise ValueError(f'Unsupported camera intrinsics {type(camera.intrinsics).__name__}: '
                             'only pinhole cameras can be written to COLMAP')
        # COLMAP cameras follow the OpenCV convention
        opencv = kaolin_camera_to_opencv(camera.cpu().double())
        K, view_matrix = opencv['K'][0].detach(), opencv['view_matrix'][0].detach().numpy()
        key = (camera.width, camera.height, K[0, 0].item(), K[1, 1].item(), K[0, 2].item(), K[1, 2].item())
        camera_id = colmap_cameras.setdefault(key, len(colmap_cameras) + 1)
        rotation = view_matrix[:3, :3]
        if np.linalg.det(rotation) < 0:
            raise ValueError(f'The view matrix of camera {name} is mirrored, which cannot be written to COLMAP')
        # kaolin.math.quat uses (x, y, z, w), COLMAP quaternions are (w, x, y, z), written with w >= 0
        x, y, z, w = quat_ops.quat_unit_positive(quat_ops.quat_from_rot33(torch.from_numpy(rotation)[None]))[0].tolist()
        tvec = view_matrix[:3, 3]
        colmap_images.append((i + 1, [w, x, y, z], tvec.tolist(), camera_id, name))

    # The directory must not contain COLMAP files yet. They would be mixed with the written files:
    # - The same files in the other format (.bin / .txt): a reader could load them instead of the new files.
    # - The rigs and frames files, written by recent versions of COLMAP: when they exist, COLMAP takes
    #   the pose of each image from them, and ignores the poses written here.
    for name in ('cameras', 'images', 'points3D', 'rigs', 'frames'):
        for extension in ('.bin', '.txt'):
            file_path = os.path.join(path, name + extension)
            if os.path.lexists(file_path):
                raise FileExistsError(f'{file_path} already exists: cameras cannot be written to a directory '
                                      'that contains COLMAP files. Write to a new directory, or delete them first.')

    # Build the content of the files in memory first: if a camera or an image name cannot be written,
    # this raises an error before any file is created.
    contents = _encode_colmap_files(colmap_cameras, colmap_images, binary)
    os.makedirs(path, exist_ok=True)
    for name, file_content in contents.items():
        with open(os.path.join(path, name + ('.bin' if binary else '.txt')), 'xb') as f:
            f.write(file_content)

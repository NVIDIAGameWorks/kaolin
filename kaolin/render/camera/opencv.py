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

from __future__ import annotations

import torch

from .camera import Camera
from .extrinsics import CameraExtrinsics
from .intrinsics_pinhole import PinholeIntrinsics


__all__ = ["kaolin_camera_to_opencv", "opencv_camera_to_kaolin"]


def _flip_yz(view_matrix):
    """OpenCV cameras look down their +Z axis with +Y down, kaolin cameras down their -Z axis with +Y up:
    the view matrix of one is the view matrix of the other with flipped Y and Z axes."""
    flip = torch.eye(4, device=view_matrix.device, dtype=view_matrix.dtype)
    flip[1, 1] = -1
    flip[2, 2] = -1
    return flip @ view_matrix


def kaolin_camera_to_opencv(kal_camera: Camera):
    """Convert Kaolin :ref:`Camera <kaolin.render.camera.Camera>` to camera parameters in the
    `OpenCV`_ convention, which is also the convention of COLMAP. Batched conversion is supported.
    Only Pinhole camera model is covered.

    OpenCV cameras look down their +Z axis, with +X right and +Y down, and their principal point
    ``(cx, cy)`` is in pixels from the top left corner of the image: ``cx = width / 2 + x0`` and
    ``cy = height / 2 - y0``, where ``x0`` and ``y0`` are the principal point offsets of the kaolin camera.

    Args:
        kal_camera (Camera): camera to convert.

    Returns:
        (dict):
            A dict with the following keys:

            * ``"K"`` (torch.Tensor): intrinsics matrix of shape :math:`(C, 3, 3)`,
              ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``.
            * ``"view_matrix"`` (torch.Tensor): world to camera matrix of shape :math:`(C, 4, 4)`.
            * ``"width"`` (int): image width from the source camera.
            * ``"height"`` (int): image height from the source camera.

            ``C`` is the number of cameras.

    Raises:
        RuntimeError: if ``kal_camera`` does not use a pinhole intrinsics model.

    .. _OpenCV:
        https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """
    if not isinstance(kal_camera.intrinsics, PinholeIntrinsics):
        raise RuntimeError(f'Only pinhole camera is supported, not {kal_camera}')

    K = torch.zeros((len(kal_camera), 3, 3), device=kal_camera.device, dtype=kal_camera.dtype)
    K[:, 0, 0] = kal_camera.focal_x.reshape(-1)
    K[:, 1, 1] = kal_camera.focal_y.reshape(-1)
    K[:, 0, 2] = kal_camera.width / 2.0 + kal_camera.x0.reshape(-1)
    K[:, 1, 2] = kal_camera.height / 2.0 - kal_camera.y0.reshape(-1)
    K[:, 2, 2] = 1.0

    return {"K": K, "view_matrix": _flip_yz(kal_camera.extrinsics.view_matrix()),
            "width": kal_camera.width, "height": kal_camera.height}


def opencv_camera_to_kaolin(K, view_matrix, width: int, height: int,
                            near: float = None, far: float = None) -> Camera:
    """Convert camera parameters in the `OpenCV`_ convention, which is also the convention of COLMAP,
    to Kaolin :ref:`Camera <kaolin.render.camera.Camera>`. Batched conversion is supported.

    See :func:`kaolin_camera_to_opencv` for the conventions. Lens distortion is not part of the conversion:
    the camera matches undistorted images. The skew of ``K`` is ignored.

    Args:
        K (torch.Tensor): intrinsics matrix of shape :math:`(C, 3, 3)` or :math:`(3, 3)`.
        view_matrix (torch.Tensor): world to camera matrix of shape :math:`(C, 4, 4)` or :math:`(4, 4)`.
        width (int): image width.
        height (int): image height.
        near (optional, float): near clipping plane. Default: the default of the kaolin pinhole camera.
        far (optional, float): far clipping plane. Default: the default of the kaolin pinhole camera.

    Returns:
        (Camera): converted Kaolin camera, with the device and dtype of ``view_matrix``.

    .. _OpenCV:
        https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
    """
    K = K.reshape(-1, 3, 3)
    view_matrix = view_matrix.reshape(-1, 4, 4)
    if len(K) != len(view_matrix):
        raise ValueError(f'K ({len(K)}) and view_matrix ({len(view_matrix)}) must have the same number of cameras')

    extrinsics = CameraExtrinsics.from_view_matrix(_flip_yz(view_matrix))

    clipping = {name: value for name, value in (('near', near), ('far', far)) if value is not None}
    intrinsics = PinholeIntrinsics.cat([
        PinholeIntrinsics.from_focal(width=width, height=height,
                                     focal_x=k[0, 0].item(), focal_y=k[1, 1].item(),
                                     x0=k[0, 2].item() - width / 2.0, y0=height / 2.0 - k[1, 2].item(),
                                     dtype=view_matrix.dtype, device=view_matrix.device, **clipping)
        for k in K])

    return Camera(extrinsics=extrinsics, intrinsics=intrinsics)

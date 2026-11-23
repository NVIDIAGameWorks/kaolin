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

import pytest
import torch

from kaolin.render.camera import Camera, kaolin_camera_to_opencv, opencv_camera_to_kaolin


def make_camera(seed=0, width=640, height=480, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    camera = Camera.from_args(eye=torch.rand(3, generator=generator) * 4. - 2.,
                              at=torch.rand(3, generator=generator) * 0.5,
                              up=torch.tensor([0., 1., 0.]),
                              fov=0.5 + torch.rand(1, generator=generator).item(),
                              width=width, height=height, dtype=dtype)
    camera.x0 = torch.rand(1, generator=generator) * 20. - 10.
    camera.y0 = torch.rand(1, generator=generator) * 20. - 10.
    return camera


def opencv_project(K, view_matrix, points):
    """Pixel coordinates of world points, from the top left corner of the image (OpenCV pinhole model)."""
    points = points @ view_matrix[:3, :3].T + view_matrix[:3, 3]
    pixels = (points / points[:, 2:]) @ K.T
    return pixels[:, :2], points[:, 2]


def kaolin_project(camera, points):
    """Pixel coordinates of world points, from the top left corner of the image (kaolin projection)."""
    ndc = camera.transform(points).reshape(-1, 3)
    return torch.stack([(ndc[:, 0] + 1.) * camera.width / 2., (1. - ndc[:, 1]) * camera.height / 2.], dim=-1)


class TestOpenCVConversion:
    def test_values(self):
        """A camera 5 units in front of the origin, checked by hand."""
        camera = Camera.from_args(eye=torch.tensor([0., 0., 5.]), at=torch.zeros(3), up=torch.tensor([0., 1., 0.]),
                                  focal_x=500., width=640, height=480)
        camera.x0 = torch.tensor([10.])
        camera.y0 = torch.tensor([-20.])
        opencv = kaolin_camera_to_opencv(camera)
        assert opencv['width'] == 640 and opencv['height'] == 480
        # Principal point from the top left corner: 640 / 2 + 10 and 480 / 2 - (-20)
        assert torch.allclose(opencv['K'], torch.tensor([[[500., 0., 330.], [0., 500., 260.], [0., 0., 1.]]]))
        # The origin is 5 units along the +Z axis of the camera, and +Y of the world is -Y (up) in the image
        assert torch.allclose(opencv['view_matrix'], torch.tensor([[[1., 0., 0., 0.],
                                                                    [0., -1., 0., 0.],
                                                                    [0., 0., -1., 5.],
                                                                    [0., 0., 0., 1.]]]))
        # The point (1, 2, 0) is right of and above the image center: 330 + 500 * 1 / 5 and 260 - 500 * 2 / 5
        pixels, depth = opencv_project(opencv['K'][0], opencv['view_matrix'][0], torch.tensor([[1., 2., 0.]]))
        assert torch.allclose(pixels, torch.tensor([[430., 60.]]))
        assert torch.allclose(depth, torch.tensor([5.]))

    @pytest.mark.parametrize('seed', [0, 1, 2])
    def test_same_projection(self, seed):
        """Points project to the same pixels with the kaolin camera and with its OpenCV parameters."""
        camera = make_camera(seed, dtype=torch.float64)
        opencv = kaolin_camera_to_opencv(camera)
        points = torch.rand(20, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) * 0.5
        pixels, depth = opencv_project(opencv['K'][0], opencv['view_matrix'][0], points)
        assert (depth > 0).all()
        assert torch.allclose(pixels, kaolin_project(camera, points), atol=1e-8)

    @pytest.mark.parametrize('batched', [False, True])
    def test_roundtrip(self, batched):
        camera = Camera.cat([make_camera(seed) for seed in range(3)]) if batched else make_camera()
        opencv = kaolin_camera_to_opencv(camera)
        assert opencv['K'].shape == (len(camera), 3, 3)
        assert opencv['view_matrix'].shape == (len(camera), 4, 4)
        converted = opencv_camera_to_kaolin(**opencv, near=camera.near, far=camera.far)
        assert len(converted) == len(camera)
        assert converted.dtype == camera.dtype
        assert (converted.width, converted.height) == (camera.width, camera.height)
        assert (converted.near, converted.far) == (camera.near, camera.far)
        assert torch.allclose(converted.view_matrix(), camera.view_matrix(), atol=1e-6)
        assert torch.allclose(converted.intrinsics.params, camera.intrinsics.params, atol=1e-4)

    def test_single_camera_shapes(self):
        """A single camera can be given without the camera dimension, with the default clipping planes."""
        camera = make_camera()
        opencv = kaolin_camera_to_opencv(camera)
        converted = opencv_camera_to_kaolin(opencv['K'][0], opencv['view_matrix'][0], camera.width, camera.height)
        assert len(converted) == 1
        assert torch.allclose(converted.view_matrix(), camera.view_matrix(), atol=1e-6)
        assert (converted.near, converted.far) == (camera.near, camera.far)

    def test_errors(self):
        ortho = Camera.from_args(eye=torch.tensor([0., 0., 5.]), at=torch.zeros(3), up=torch.tensor([0., 1., 0.]),
                                 width=64, height=48, fov_distance=1.)
        with pytest.raises(RuntimeError, match='Only pinhole'):
            kaolin_camera_to_opencv(ortho)
        with pytest.raises(ValueError, match='same number of cameras'):
            opencv_camera_to_kaolin(torch.eye(3).repeat(2, 1, 1), torch.eye(4), 64, 48)

# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

import os
import torch
import math
import kaolin
from kaolin import _C
from kaolin.ops.conversions import gs_to_voxelgrid
from kaolin.ops.spc import (
    point_dtype_for_level, quantize_points, unbatched_points_to_octree, scan_octrees,
    generate_points, unbatched_get_level_points)

class TestGaussiansConversions:
    @pytest.fixture(autouse=True)
    def xyz(self):
        return torch.tensor([
            [0.5, 0.5, 0.5],
            [0.5, 0.5, -0.5],
            [0.5, -0.5, 0.5],
            [0.5, -0.5, -0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [-0.5, -0.5, -0.5]
        ], dtype=torch.float, device='cuda')

    @pytest.fixture(autouse=True)
    def scales(self):
        return torch.tensor([
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05],
            [0.2, 0.05, 0.05]
        ], dtype=torch.float, device='cuda')

    @pytest.fixture(autouse=True)
    def rots(self):
        theta0 = math.acos(1 / math.sqrt(3)) / 2
        theta1 = math.acos(-1 / math.sqrt(3)) / 2
        c = 1 / math.sqrt(2)
        return torch.tensor([
            [math.cos(theta0), 0, c * math.sin(theta0), -c * math.sin(theta0)],
            [math.cos(theta1), 0, c * math.sin(theta1),  c * math.sin(theta1)],
            [math.cos(theta0), 0, c * math.sin(theta0),  c * math.sin(theta0)],
            [math.cos(theta1), 0, c * math.sin(theta1), -c * math.sin(theta1)],
            [math.cos(theta1), 0, c * math.sin(theta1), -c * math.sin(theta1)],
            [math.cos(theta0), 0, c * math.sin(theta0),  c * math.sin(theta0)],
            [math.cos(theta1), 0, c * math.sin(theta1),  c * math.sin(theta1)],
            [math.cos(theta0), 0, c * math.sin(theta0), -c * math.sin(theta0)]
        ], dtype=torch.float, device='cuda')

    @pytest.fixture(autouse=True)
    def opacities(self):
        return torch.tensor([
            [1.0],
            [0.8],
            [0.6],
            [0.4],
            [0.2],
            [0.1],
            [0.05],
            [0.01]
        ], dtype=torch.float, device='cuda')

    def test_gs_to_voxelgrid_0(self, xyz, scales, rots, opacities):
        voxels, merged_opacities = kaolin.ops.conversions.gs_to_voxelgrid(
            xyz, scales, rots, opacities, level=0, iso=11.345, tol=1. / 8., step=10)
        assert torch.equal(
            voxels, torch.tensor([[0, 0, 0]], device='cuda', dtype=torch.int16))
        assert torch.allclose(
            merged_opacities, torch.tensor([0.0678], device='cuda', dtype=torch.float),
            atol=1e-4, rtol=1e-4
        )

    def test_gs_to_voxelgrid_1(self, xyz, scales, rots, opacities):
        voxels, merged_opacities = kaolin.ops.conversions.gs_to_voxelgrid(
            xyz, scales, rots, opacities, level=1, iso=11.345, tol=1. / 8., step=10)
        assert torch.equal(
            voxels,
            torch.tensor([
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1]
            ], device='cuda', dtype=torch.int16))
        assert torch.allclose(
            merged_opacities,
            torch.tensor([
                0.0004, 0.0018, 0.0036, 0.0072,
                0.0144, 0.0216, 0.0288, 0.0359
            ], device='cuda', dtype=torch.float),
            atol=1e-4, rtol=1e-4
        )

    def test_gs_to_voxelgrid_large(self, xyz, scales, rots, opacities):
        voxels, merged_opacities = kaolin.ops.conversions.gs_to_voxelgrid(
            xyz, scales, rots, opacities, level=7, iso=11.345, tol=1. / 8., step=10)
        expected = torch.load(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir,
            os.pardir, 'samples', 'ops', 'conversions', 'gs_to_voxelgrid_large.pt'
        ))
        assert torch.allclose(voxels, expected['voxels'])
        assert torch.allclose(merged_opacities, expected['merged_opacities'], atol=1e-4, rtol=1e-4)

        

# ---------------------------------------------------------------------------------------
# int32 (int3) point coordinates: identical to int16 where both fit, and correct for
# octrees deeper than 15 levels (up to 21).
# ---------------------------------------------------------------------------------------

def _scan(octree):
    return scan_octrees(octree, torch.tensor([len(octree)], dtype=torch.int32))

def _as_set(points):
    return set(map(tuple, points.long().cpu().tolist()))


@pytest.mark.parametrize('level', [1, 4, 9, 14])
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
class TestInt16Int32Identity:
    """The int32 path must reproduce the int16 path exactly where int16 can hold the level."""

    @pytest.fixture(autouse=True)
    def cloud(self):
        g = torch.Generator(device='cpu').manual_seed(0)
        d = torch.randn(8000, 3, generator=g)
        d = d / d.norm(dim=1, keepdim=True) * 0.8
        return d.clamp(-1, 1).cuda()

    @pytest.fixture(autouse=True)
    def spc16(self, cloud, level):
        points = quantize_points(cloud, level, dtype=torch.int16)
        octree = unbatched_points_to_octree(points, level)
        _, pyramid, exsum = _scan(octree)
        ph = generate_points(octree, pyramid, exsum, point_dtype=torch.int16)
        return octree, pyramid, exsum, ph

    def test_integrate_gs(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        lp = unbatched_get_level_points(ph16, pyramid[0], level).contiguous()
        g = torch.Generator(device='cpu').manual_seed(3)
        means = (torch.rand(5, 3, generator=g) * 1.2 - 0.6).cuda()
        cov_inv = torch.tensor([[400., 0., 0., 400., 0., 400.]], device='cuda').repeat(5, 1)
        opacities = torch.rand(5, generator=g).cuda()
        gaus_id = torch.randint(0, 5, (len(lp),), generator=g).cuda()
        v16 = _C.ops.conversions.integrate_gs_cuda(lp, gaus_id, means, cov_inv, opacities, level, 4)
        v32 = _C.ops.conversions.integrate_gs_cuda(lp.int().contiguous(), gaus_id, means, cov_inv,
                                                   opacities, level, 4)
        assert torch.equal(v16, v32)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
class TestDeepGsToVoxelgrid:
    def test_gs_to_voxelgrid(self):
        xyz = torch.tensor([[0.2, -0.1, 0.3], [-0.4, 0.25, 0.05]], device='cuda')
        scales = torch.tensor([[2e-4, 1e-4, 3e-4], [1e-4, 1e-4, 1e-4]], device='cuda')
        rots = torch.tensor([[1., 0., 0., 0.], [0.9, 0.1, 0.3, 0.2]], device='cuda')
        opacities = torch.tensor([0.9, 0.5], device='cuda')
        prev = None
        for level in (15, 16):
            points, opacity = gs_to_voxelgrid(xyz, scales, rots, opacities, level)
            assert points.dtype == point_dtype_for_level(level)
            assert len(points) > 0 and len(opacity) == len(points)
            centers = (points.double() + 0.5) / 2 ** level * 2 - 1
            # all voxels lie within the gaussians' iso extent (+ a voxel)
            reach = (11.345 ** 0.5) * scales.max().item() + 2.0 / 2 ** level
            dist = torch.cdist(centers, xyz.double()).min(dim=1).values
            assert (dist <= reach * 3 ** 0.5).all()
            if prev is not None:
                parents = torch.div(points.long(), 2, rounding_mode='floor')
                assert _as_set(parents) <= prev
            prev = _as_set(points)
        with pytest.raises(RuntimeError):
            _C.ops.conversions.gs_to_spc_cuda(xyz, scales, rots, 11.345, 0.125, 16, torch.int16)

    @pytest.mark.parametrize('num', [0, 2])
    @pytest.mark.parametrize('level', [8, 16])
    def test_gs_to_voxelgrid_empty(self, num, level):
        # gaussians entirely outside the [-1, 1] cube (or none at all) hit no voxel
        xyz = torch.full((num, 3), 5.0, device='cuda')
        scales = torch.full((num, 3), 1e-3, device='cuda')
        rots = torch.tensor([[1., 0., 0., 0.]], device='cuda').repeat(num, 1)
        opacities = torch.full((num,), 0.5, device='cuda')
        outs = _C.ops.conversions.gs_to_spc_cuda(
            xyz, scales, rots, 11.345, 0.125, level, point_dtype_for_level(level))
        assert [o.shape for o in outs] == [(0, 3), (0,), (0,), (num, 6)]
        assert [o.dtype for o in outs[:3]] == [point_dtype_for_level(level), torch.long, torch.bool]
        points, opacity = gs_to_voxelgrid(xyz, scales, rots, opacities, level)
        assert points.shape == (0, 3) and points.dtype == point_dtype_for_level(level)
        assert opacity.shape == (0,) and opacity.dtype == torch.float
        # opacities are still validated when nothing is hit
        with pytest.raises(RuntimeError):
            gs_to_voxelgrid(xyz, scales, rots, torch.full((num + 1,), 0.5, device='cuda'), level)
        with pytest.raises(RuntimeError):
            gs_to_voxelgrid(xyz, scales, rots, opacities.double(), level)
        torch.cuda.synchronize()

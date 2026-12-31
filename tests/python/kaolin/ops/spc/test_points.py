# Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES.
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

import math
import pytest
import os
import itertools

import torch

from kaolin import _C
from kaolin.utils.testing import check_allclose
from kaolin.ops.spc import points_to_morton, morton_to_points, points_to_corners, \
                           coords_to_trilinear_coeffs, quantize_points, unbatched_query, \
                           scan_octrees, unbatched_points_to_octree, generate_points, \
                           unbatched_make_trinkets, unbatched_make_dual, unbatched_interpolate_trilinear
import warnings
from kaolin.ops.spc import point_dtype_for_level, unbatched_get_level_points

class TestPoints:
    @pytest.fixture(autouse=True)
    def points(self):
        return torch.tensor([
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 3],
            [0, 1, 0]], device='cuda', dtype=torch.int16)

    @pytest.fixture(autouse=True)
    def morton(self):
        return torch.tensor([0, 1, 8, 9, 2], device='cuda', dtype=torch.long)

    def test_quantize_points(self):
        x = torch.tensor([
            [-1.1, -1.1, -1.1],
            [-1., -1., -1.],
            [0., 0., 0.],
            [0.1, 0.3, 0.6],
            [0.1, -1.1, 1.1],
            [0.1, -1., 1.],
            [1., 1., 1.],
            [1.1, 1.1, 1.1]], device='cuda', dtype=torch.float)

        points = quantize_points(x, 3)
        expected_points = torch.tensor([
            [0, 0, 0],
            [0, 0, 0],
            [4, 4, 4],
            [4, 5, 6],
            [4, 0, 7],
            [4, 0, 7],
            [7, 7, 7],
            [7, 7, 7]], device='cuda', dtype=torch.int16)

        assert torch.equal(points, expected_points)
    def test_points_to_morton(self, points, morton):
        assert torch.equal(points_to_morton(points), morton)

    def test_morton_to_points(self, morton, points):
        assert torch.equal(morton_to_points(morton), points)

    def test_points_to_corners(self, points):
        expected_corners = []
        for offset in itertools.product([0, 1], repeat=3):
            expected_corners.append(points + torch.tensor([offset], device='cuda', dtype=torch.int16))
        expected_corners = torch.stack(expected_corners, dim=-2)
        assert torch.equal(points_to_corners(points), expected_corners)

    def test_coords_to_trilinear_coeffs(self, points):
        w = torch.rand(points.shape, device='cuda')
        x = points + w
        expected_coeffs = torch.stack([
            (1 - w[:, 0]) * (1 - w[:, 1]) * (1 - w[:, 2]),
            (1 - w[:, 0]) * (1 - w[:, 1]) * w[:, 2],
            (1 - w[:, 0]) * w[:, 1] * (1 - w[:, 2]),
            (1 - w[:, 0]) * w[:, 1] * w[:, 2],
            w[:, 0] * (1 - w[:, 1]) * (1 - w[:, 2]),
            w[:, 0] * (1 - w[:, 1]) * w[:, 2],
            w[:, 0] * w[:, 1] * (1 - w[:, 2]),
            w[:, 0] * w[:, 1] * w[:, 2]
        ], dim=-1)

        level = 3
        coords = (x / (2 ** level)) * 2.0 - 1.0
        check_allclose(coords_to_trilinear_coeffs(coords, points, level), expected_coeffs, rtol=1e-4, atol=1e-4)

    def test_interpolate_trilinear_forward(self, points):
        w = torch.rand(points.shape, device='cuda')
        x = torch.cat([
            points + w,
            -torch.rand((4, 3), device='cuda')
        ], dim=0)

        level = 3

        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        point_hierarchy = generate_points(octree, pyramid, prefix)

        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)

        coords = (x / (2 ** level)) * 2.0 - 1.0
        pidx = unbatched_query(octree, prefix, coords, level, with_parents=False)

        feats = torch.rand([pyramid_dual[0, level], 16], device='cuda')

        corner_feats = feats.index_select(0, trinkets[pidx].view(-1)).view(-1, 8, 16)
        coeffs = coords_to_trilinear_coeffs(coords, points, level)
        expected_results = (corner_feats * coeffs[..., None]).sum(-2)
        expected_results[points.shape[0]:] = 0.

        results = unbatched_interpolate_trilinear(
            coords[:, None], pidx.int(), point_hierarchy, trinkets, feats, level
        )[:, 0]

        check_allclose(results, expected_results, rtol=1e-5, atol=1e-5)

    def test_interpolate_trilinear_forward_dtypes(self, points):
        w = torch.rand(points.shape, device='cuda')
        x = torch.cat([
            points + w,
            -torch.rand((4, 3), device='cuda')
        ], dim=0)

        level = 3

        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        point_hierarchy = generate_points(octree, pyramid, prefix)

        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)

        coords = (x / (2**level)) * 2.0 - 1.0
        pidx = unbatched_query(octree, prefix, coords, level, with_parents=False)

        feats = torch.rand([pyramid_dual[0, level], 16], device='cuda')

        results_float = unbatched_interpolate_trilinear(coords[:, None], pidx.int(), point_hierarchy, trinkets, feats, level)[:, 0]
        results_double = unbatched_interpolate_trilinear(coords[:, None], pidx.int(), point_hierarchy, trinkets, feats.double(), level)[:, 0]
        results_half = unbatched_interpolate_trilinear(coords[:, None], pidx.int(), point_hierarchy, trinkets, feats.half(), level)[:, 0]

        check_allclose(results_float, results_double.float(), rtol=1e-4, atol=1e-4)
        check_allclose(results_float.half(), results_half, rtol=1e-3, atol=1e-3)

    def test_interpolate_trilinear_backward(self, points):
        w = torch.rand(points.shape, device='cuda')
        x = torch.cat([
            points + w,
            -torch.rand((4, 3), device='cuda')
        ], dim=0)

        level = 3

        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        point_hierarchy = generate_points(octree, pyramid, prefix)

        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)

        coords = (x / (2 ** level)) * 2.0 - 1.0
        pidx = unbatched_query(octree, prefix, coords, level, with_parents=False)

        feats = torch.rand([pyramid_dual[0, level], 16], device='cuda')
        feats.requires_grad_(True)
        if feats.grad is not None:
            feats.grad.detach()
            feats.grad.zero_()

        corner_feats = feats.index_select(0, trinkets[pidx].view(-1)).view(-1, 8, 16)
        coeffs = coords_to_trilinear_coeffs(coords, points, level)
        expected_results = (corner_feats * coeffs[..., None]).sum(-2)
        expected_results[points.shape[0]:] = 0.

        loss = expected_results.sum()
        loss.backward()
        expected_grad = feats.grad.clone()
        
        if feats.grad is not None:
            feats.grad.detach_()
            feats.grad.zero_()

        results = unbatched_interpolate_trilinear(
            coords[:, None], pidx.int(), point_hierarchy, trinkets, feats, level
        )[:, 0]
        loss = results.sum()
        loss.backward()
        grad = feats.grad.clone()

        check_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)

    def test_interpolate_trilinear_by_coords_backward(self, points):
        w = torch.rand(points.shape, device='cuda')
        x = torch.cat([
            points + w,
            -torch.rand((4, 3), device='cuda')
        ], dim=0)

        level = 3

        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        point_hierarchy = generate_points(octree, pyramid, prefix)

        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(
            point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)

        coords = (x / (2 ** level)) * 2.0 - 1.0
        pidx = unbatched_query(octree, prefix, coords, level, with_parents=False)
        feats = torch.rand([pyramid_dual[0, level], 16], device='cuda')

        # w is the relative position inside a cell
        w = w.detach()
        w.requires_grad_(True)
        if w.grad is not None:
            w.grad.detach()
            w.grad.zero_()

        # (5, 8, 16)
        corner_feats = feats.index_select(0, trinkets[pidx].view(-1)).view(-1, 8, 16)
        corner_feats[points.shape[0]:] = 0.

        # (5, 8)
        expected_coeffs = torch.cat([torch.stack([
                (1 - w[:, 0]) * (1 - w[:, 1]) * (1 - w[:, 2]),
                (1 - w[:, 0]) * (1 - w[:, 1]) * w[:, 2],
                (1 - w[:, 0]) * w[:, 1] * (1 - w[:, 2]),
                (1 - w[:, 0]) * w[:, 1] * w[:, 2],
                w[:, 0] * (1 - w[:, 1]) * (1 - w[:, 2]),
                w[:, 0] * (1 - w[:, 1]) * w[:, 2],
                w[:, 0] * w[:, 1] * (1 - w[:, 2]),
                w[:, 0] * w[:, 1] * w[:, 2]
            ], dim=-1),
            torch.zeros((4, 8), device='cuda', dtype=torch.float)
        ], dim=0)
        expected_coeffs = expected_coeffs.requires_grad_(True)  # prevents element0 error
        expected_results = (corner_feats * expected_coeffs[..., None]).sum(1)
        expected_results[points.shape[0]:] = 0.

        loss = expected_results.sum()
        loss.backward()
        expected_grad = torch.zeros_like(x)
        expected_grad[:points.shape[0]] = w.grad.clone()

        coords.requires_grad_(True)
        if coords.grad is not None:
            coords.grad.detach()
            coords.grad.zero_()
        results = unbatched_interpolate_trilinear(
            coords[:, None], pidx.int(), point_hierarchy, trinkets, feats, level)
        loss = results[:, 0].sum()
        loss.backward()
        coords_grad = coords.grad.clone()

        assert torch.allclose(coords_grad, expected_grad, rtol=1e-4, atol=1e-3)

    def test_interpolate_trilinear_by_coords_toggleable(self, points):
        # Test that features only grad does not generate coords grad
        w = torch.rand(points.shape, device='cuda')
        x = torch.cat([
            points + w,
            -torch.rand((4, 3), device='cuda')
        ], dim=0)


        level = 3

        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        point_hierarchy = generate_points(octree, pyramid, prefix)

        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)

        coords = (x / (2 ** level)) * 2.0 - 1.0
        pidx = unbatched_query(octree, prefix, coords, level, with_parents=False)
        feats = torch.rand([pyramid_dual[0, level], 16], device='cuda')

        feats.requires_grad_(True)
        coords.requires_grad_(False)
        results = unbatched_interpolate_trilinear(coords[:, None], pidx.int(), point_hierarchy, trinkets, feats, level)
        loss = results[:, 0].sum()
        loss.backward()

        assert coords.grad is None


def test_empty_inputs():
    # empty inputs must not launch zero-block kernels: the launch error stayed pending and the next
    # CUB call (scan_octrees here) exited the process with status 1 and no message
    from kaolin.ops.spc import unbatched_query_adaptive
    octree = unbatched_points_to_octree(
        torch.tensor([[0, 0, 0], [1, 1, 1]], device='cuda', dtype=torch.int16), 1)
    length = torch.tensor([len(octree)], dtype=torch.int32)
    _, _, exsum = scan_octrees(octree, length)
    points = torch.empty((0, 3), device='cuda', dtype=torch.int16)
    assert points_to_morton(points).shape == (0,)
    assert morton_to_points(torch.empty(0, device='cuda', dtype=torch.long)).shape == (0, 3)
    assert points_to_corners(points).shape == (0, 8, 3)
    assert coords_to_trilinear_coeffs(torch.empty((0, 3), device='cuda'), points, 1).shape == (0, 8)
    assert unbatched_query(octree, exsum, torch.empty((0, 3), device='cuda'), 1).shape == (0,)
    assert unbatched_query_adaptive(octree, exsum, points,
                                    torch.empty(0, device='cuda', dtype=torch.uint8)).shape == (0,)
    assert unbatched_points_to_octree(points, 3).shape == (0,)
    assert unbatched_points_to_octree(torch.empty((0, 3), device='cuda', dtype=torch.int32), 3).shape == (0,)
    assert _C.ops.spc.morton_to_octree(torch.empty(0, device='cuda', dtype=torch.long), 3).shape == (0,)
    level, _, _ = scan_octrees(octree, length)
    assert level == 1
    torch.cuda.synchronize()

# ---------------------------------------------------------------------------------------
# int32 (int3) point coordinates: identical to int16 where both fit, and correct for
# octrees deeper than 15 levels (up to 21).
# ---------------------------------------------------------------------------------------

MAX16 = _C.ops.spc.MAX_LEVELS_INT16
MAX32 = _C.ops.spc.MAX_LEVELS_INT32

def _ref_morton(p):
    """Python morton code of a non-negative integer point (x in the highest bit)."""
    x, y, z = (int(v) for v in p)
    code = 0
    for i in range(MAX32):
        code |= ((x >> i) & 1) << (3 * i + 2)
        code |= ((y >> i) & 1) << (3 * i + 1)
        code |= ((z >> i) & 1) << (3 * i)
    return code

def _scan(octree):
    return scan_octrees(octree, torch.tensor([len(octree)], dtype=torch.int32))

def _random_points(level, num, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    pts = torch.randint(0, 2 ** level, (num, 3), generator=g, dtype=torch.int64)
    return pts.to(torch.int32).cuda()

def _as_set(points):
    return set(map(tuple, points.long().cpu().tolist()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_point_dtype_for_level():
    assert MAX16 == 15 and MAX32 == 21
    assert point_dtype_for_level(0) == torch.int16
    assert point_dtype_for_level(15) == torch.int16
    assert point_dtype_for_level(16) == torch.int32
    assert point_dtype_for_level(21) == torch.int32
    assert point_dtype_for_level(14, dual=True) == torch.int16
    assert point_dtype_for_level(15, dual=True) == torch.int32
    assert point_dtype_for_level(20, dual=True) == torch.int32
    with pytest.raises(ValueError):
        point_dtype_for_level(22)
    with pytest.raises(ValueError):
        point_dtype_for_level(21, dual=True)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_quantize_points_dtype_checks():
    x = torch.rand(10, 3, device='cuda') * 2 - 1
    assert quantize_points(x, 15).dtype == torch.int16
    assert quantize_points(x, 16).dtype == torch.int32
    assert quantize_points(x, 4, dtype=torch.int32).dtype == torch.int32
    with pytest.raises(ValueError):
        quantize_points(x, 16, dtype=torch.int16)
    with pytest.raises(TypeError):
        quantize_points(x, 4, dtype=torch.float32)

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

    def test_points_and_octree(self, cloud, level):
        q16 = quantize_points(cloud, level, dtype=torch.int16)
        q32 = quantize_points(cloud, level, dtype=torch.int32)
        assert q16.dtype == torch.int16 and q32.dtype == torch.int32
        assert torch.equal(q16.int(), q32)
        m16, m32 = points_to_morton(q16), points_to_morton(q32)
        assert torch.equal(m16, m32)
        assert torch.equal(morton_to_points(m16), q16[...])
        assert torch.equal(morton_to_points(m32, dtype=torch.int32), q32)
        assert torch.equal(unbatched_points_to_octree(q16, level),
                           unbatched_points_to_octree(q32, level))

    def test_corners(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        c16, c32 = points_to_corners(ph16), points_to_corners(ph16.int())
        assert c32.dtype == torch.int32
        assert torch.equal(c16.int(), c32)

    def test_interpolate_trilinear(self, spc16, level):
        if level > 4:
            pytest.skip('dual / trinkets tested at shallow levels')
        octree, pyramid, exsum, ph16 = spc16
        phd16, pyd16 = unbatched_make_dual(ph16, pyramid[0])
        phd32, pyd32 = unbatched_make_dual(ph16.int(), pyramid[0])
        t16, _ = unbatched_make_trinkets(ph16, pyramid[0], phd16, pyd16)
        t32, _ = unbatched_make_trinkets(ph16.int(), pyramid[0], phd32, pyd32)
        # trilinear interpolation inside the leaves
        lp = unbatched_get_level_points(ph16, pyramid[0], level)
        pidx = torch.arange(int(pyramid[0, 1, level]), int(pyramid[0, 1, level + 1]),
                            device='cuda', dtype=torch.int32)
        coords = ((lp.float()[:, None] + torch.rand(len(lp), 3, 3, device='cuda'))
                  / 2 ** level) * 2 - 1
        feats = torch.randn(len(phd16), 4, device='cuda')
        assert torch.equal(
            unbatched_interpolate_trilinear(coords, pidx, ph16, t16, feats, level),
            unbatched_interpolate_trilinear(coords, pidx, ph16.int(), t32, feats, level))

    def test_trilinear_coeffs(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        lp = unbatched_get_level_points(ph16, pyramid[0], level)
        coords = (lp.float() + torch.rand(len(lp), 3, device='cuda')) / 2 ** level * 2 - 1
        assert torch.equal(coords_to_trilinear_coeffs(coords, lp, level),
                           coords_to_trilinear_coeffs(coords, lp.int(), level))

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
class TestMorton21:
    def test_extremes(self):
        m = 2 ** MAX32 - 1
        pts = torch.tensor([[m, m, m], [m, 0, 0], [0, m, 0], [0, 0, m], [m, 0, m], [1, m, 2],
                            [0, 0, 0], [m - 1, 2 ** 20, 3]], device='cuda', dtype=torch.int32)
        codes = points_to_morton(pts)
        assert codes.tolist() == [_ref_morton(p) for p in pts.tolist()]
        assert int(codes[0]) == 2 ** 63 - 1     # 63 bits: still positive as int64
        assert (codes >= 0).all()
        assert torch.equal(morton_to_points(codes, dtype=torch.int32), pts)

    def test_sort_order(self):
        pts = _random_points(MAX32, 2000, seed=4)
        codes = points_to_morton(pts)
        ref = [_ref_morton(p) for p in pts.tolist()]
        assert codes.tolist() == ref
        # signed int64 sort == unsigned order, since bit 63 is never set
        order = torch.sort(codes).indices.cpu().tolist()
        assert [ref[i] for i in order] == sorted(ref)

    def test_int16_truncates_deep_codes(self):
        # documented: int16 morton_to_points only reads 15 levels of the code, and warns
        # when the dtype was left to its default
        code = torch.tensor([_ref_morton((2 ** 16 + 3, 5, 2 ** 15 + 1))], device='cuda')
        assert morton_to_points(code, dtype=torch.int32).tolist() == [[2 ** 16 + 3, 5, 2 ** 15 + 1]]
        with pytest.warns(UserWarning, match='dtype=torch.int32'):
            assert morton_to_points(code).tolist() == [[3, 5, 1]]
        with warnings.catch_warnings():
            warnings.simplefilter('error')  # an explicit int16, or a level-15 code: no warning
            assert morton_to_points(code, dtype=torch.int16).tolist() == [[3, 5, 1]]
            level15 = torch.tensor([_ref_morton((2 ** 15 - 1, 0, 2 ** 15 - 1))], device='cuda')
            assert morton_to_points(level15).tolist() == [[2 ** 15 - 1, 0, 2 ** 15 - 1]]

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_points_to_octree_level21():
    level = MAX32
    pts = _random_points(level, 3000, seed=5)
    octree = unbatched_points_to_octree(pts, level)
    max_level, pyramid, exsum = _scan(octree)
    assert max_level == level
    ph = generate_points(octree, pyramid, exsum)
    assert ph.dtype == torch.int32
    leaves = unbatched_get_level_points(ph, pyramid[0], level)
    assert _as_set(leaves) == _as_set(pts)
    morton = points_to_morton(leaves)
    assert (morton[1:] > morton[:-1]).all()
    with pytest.raises(RuntimeError):
        unbatched_points_to_octree(pts.short(), level)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_trilinear_coeffs_precision_level21():
    # offsets inside voxels near the far corner, where float32 coords_ would lose 1/8 voxel
    level = MAX32
    g = torch.Generator(device='cpu').manual_seed(9)
    points = (2 ** level - 1 - torch.randint(0, 1000, (500, 3), generator=g)).to(torch.int32).cuda()
    frac = torch.rand(500, 3, generator=g, dtype=torch.float64).cuda()
    coords = ((points.double() + frac) / 2 ** level * 2 - 1).float()
    # exact offsets of the given float32 coords
    x = 2 ** level * (coords.double() * 0.5 + 0.5) - points.double()
    _x = 1 - x
    expected = torch.stack([
        _x[:, 0] * _x[:, 1] * _x[:, 2], _x[:, 0] * _x[:, 1] * x[:, 2],
        _x[:, 0] * x[:, 1] * _x[:, 2], _x[:, 0] * x[:, 1] * x[:, 2],
        x[:, 0] * _x[:, 1] * _x[:, 2], x[:, 0] * _x[:, 1] * x[:, 2],
        x[:, 0] * x[:, 1] * _x[:, 2], x[:, 0] * x[:, 1] * x[:, 2]], dim=1)
    coeffs = coords_to_trilinear_coeffs(coords, points, level)
    assert torch.allclose(coeffs.double(), expected, atol=1e-6)
    # the forward interpolation kernel forms the offsets in double too: one-hot corner
    # features make the interpolated values the coefficients themselves
    trinkets = torch.arange(8, dtype=torch.int32, device='cuda').repeat(500, 1)
    pidx = torch.arange(500, dtype=torch.int32, device='cuda')
    feats = torch.eye(8, device='cuda')
    interp = _C.ops.spc.interpolate_trilinear_cuda(coords[:, None].contiguous(), pidx, points,
                                                   trinkets, feats, level)[:, 0]
    assert torch.allclose(interp.double(), expected, atol=1e-6)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_points_to_octree_checks():
    pts = _random_points(8, 100, seed=10)
    with pytest.raises(RuntimeError, match='Nx3'):
        _C.ops.spc.points_to_octree(pts[:, :2].contiguous(), 8)
    with pytest.raises(RuntimeError, match='contiguous'):
        _C.ops.spc.points_to_octree(pts.t().contiguous().t(), 8)
    with pytest.raises(RuntimeError, match='CUDA'):
        _C.ops.spc.points_to_octree(pts.cpu(), 8)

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

"""Bayesian-fusion reconstruction (bf_recon) and its subdivide/compactify ops on int16
and int32 points. The int32 path must give exactly the int16 result at a level both
dtypes hold; past level 15 only int32 is valid."""

import pytest
import torch

import kaolin.ops.spc as spc
from kaolin import _C
from kaolin.ops.spc import bf_recon as bf
from kaolin.ops.spc.raytraced_spc_dataset import RayTracedSPCDataset

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')

_POINT_DTYPES = [torch.int16, torch.int32]


def _subdivide_reference(points, occupancies):
    """children (2p + offset, in morton order) of the occupied points, and their indices"""
    kept = torch.nonzero(occupancies).squeeze(1)
    offsets = torch.tensor([[i >> 2, (i >> 1) & 1, i & 1] for i in range(8)],
                           device=points.device, dtype=torch.long)
    children = (2 * points[kept].long()).unsqueeze(1) + offsets.unsqueeze(0)
    return children.reshape(-1, 3).to(points.dtype), kept


@pytest.mark.parametrize('dtype', _POINT_DTYPES)
@pytest.mark.parametrize('level', [3, 14, 20])
def test_subdivide_compactify(dtype, level):
    if dtype == torch.int16 and level > 14:  # children at level + 1 must fit int16
        pytest.skip('int16 points hold levels up to 15')
    g = torch.Generator(device='cpu').manual_seed(level)
    points = torch.randint(0, 2 ** level, (500, 3), generator=g, dtype=torch.long)
    points = points.to(dtype).cuda().contiguous()
    occupancies = torch.randint(0, 2, (500,), generator=g, dtype=torch.int32).cuda()
    occupancies[0] = 1  # at least one point is kept
    insum = _C.ops.spc.inclusive_sum(occupancies)

    children, nvsum = _C.ops.spc.subdivide(points, insum)
    ref_children, kept = _subdivide_reference(points, occupancies)
    assert children.dtype == dtype
    assert torch.equal(children, ref_children)
    assert torch.equal(nvsum.long(), kept)

    compact, nvsum = _C.ops.spc.compactify(points, insum)
    assert compact.dtype == dtype
    assert torch.equal(compact, points[kept])
    assert torch.equal(nvsum, kept)


def _sphere_shell_octree(level):
    """octree of a thin spherical shell of radius 0.6 in [-1, 1]^3"""
    res = 2 ** level
    idx = torch.arange(res, device='cuda')
    grid = torch.stack(torch.meshgrid(idx, idx, idx, indexing='ij'), dim=-1).reshape(-1, 3)
    centers = (grid.float() + 0.5) * (2.0 / res) - 1.0
    shell = (centers.norm(dim=1) - 0.6).abs() < (2.0 / res)
    return spc.unbatched_points_to_octree(grid[shell].to(torch.int16).contiguous(), level)


@pytest.fixture(scope='module')
def dataset():
    octree = _sphere_shell_octree(6)
    # six views along the axes, tilted slightly so no view direction is parallel to up
    eyes = torch.tensor([[3., 0.1, 0.2], [-3., 0.2, 0.1], [0.1, 3., 0.2],
                         [0.2, -3., 0.1], [0.1, 0.2, 3.], [0.2, 0.1, -3.]], device='cuda')
    return RayTracedSPCDataset(eyes.contiguous(), octree.contiguous(), res=7)


def _force_point_dtype(monkeypatch, dtype):
    # bf_recon picks the dtype by level (int16 up to 15); force it to test int32 at a
    # level int16 also holds, where both must give identical results
    monkeypatch.setattr(spc, 'point_dtype_for_level', lambda level, dual=False: dtype)


def _identical(a, b):
    # exact equality; NaN matches NaN (a few normals are NaN for either dtype)
    if a.is_floating_point():
        return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)
    return torch.equal(a, b)


def _run_bf(data, level):
    # fresh batches: processFrame modifies its input depth map in place
    batches = [data[i] for i in range(len(data))]
    assert all(b[9] for b in batches)  # every view sees the shell
    spc0 = bf.processFrame(batches[0], level, 0.0005)
    single = dict(spc0)
    for batch in batches[1:]:
        spc0 = bf.fuseBF(spc0, bf.processFrame(batch, level, 0.0005))
    extracted = bf.extractBQ(spc0)
    return single, spc0, extracted


def test_bf_recon_int32_matches_int16(dataset, monkeypatch):
    level = 6
    _force_point_dtype(monkeypatch, torch.int16)
    single16, fused16, extracted16 = _run_bf(dataset, level)
    _force_point_dtype(monkeypatch, torch.int32)
    single32, fused32, extracted32 = _run_bf(dataset, level)

    # processFrame (oracleB, subdivide, oracleB_final, compactify, colorsB_final, ...)
    # and fuseBF (merge_empty, bq_merge, ...): every output is identical
    for one, other in ((single16, single32), (fused16, fused32)):
        assert one.keys() == other.keys()
        for key in one:
            if torch.is_tensor(one[key]):
                assert _identical(one[key], other[key]), key
            else:
                assert one[key] == other[key], key
    assert fused16['level'] == level and fused16['octree'].numel() > 0
    # extractBQ (bq_touch, bq_extract, bq_touch_extract, ...)
    for one, other in zip(extracted16, extracted32):
        assert _identical(one, other)


def test_bf_recon_end_to_end(dataset):
    # the public entry point, at the default (int16) dtype
    octree, empty, colors, normals = bf.bf_recon(dataset, final_level=6, sigma=0.0005)
    assert octree is not None and octree.numel() > 0
    assert empty.shape == octree.shape
    level, _, _ = spc.scan_octrees(octree, torch.tensor([len(octree)], dtype=torch.int32))
    assert level == 6

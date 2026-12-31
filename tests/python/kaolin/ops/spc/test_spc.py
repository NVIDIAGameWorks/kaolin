# Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES.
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
import warnings

import torch
from kaolin.ops.spc.uint8 import bits_to_uint8, uint8_bits_sum, uint8_to_bits
from kaolin.ops.random import random_spc_octrees
from kaolin.rep import Spc

from kaolin.ops.spc import scan_octrees, generate_points, to_dense, feature_grids_to_spc
from kaolin.ops.spc import unbatched_query, unbatched_query_adaptive, unbatched_points_to_octree
from kaolin.ops.spc import unbatched_get_level_points, unbatched_make_dual, unbatched_make_trinkets
from kaolin.ops.spc import unbatched_make_dual_octree
from kaolin.ops.spc import points_to_corners, points_to_morton

from kaolin.utils.testing import FLOAT_TYPES, with_seed, check_tensor
from kaolin import _C
from kaolin.ops.spc import point_dtype_for_level, quantize_points, morton_to_points

@pytest.mark.parametrize('device', ['cuda'])
class TestSimpleBase:
    @pytest.fixture(autouse=True)
    def octrees(self, device):
        bits_t = torch.tensor([
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0],

            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1],  [0, 1, 0, 1, 0, 1, 0, 1]],
            device='cuda', dtype=torch.float)
        return bits_to_uint8(torch.flip(bits_t, dims=(-1,)))

    @pytest.fixture(autouse=True)
    def lengths(self):
        return torch.tensor([6, 5], dtype=torch.int)

    def test_scan_octrees(self, octrees, lengths):
        expected_pyramids = torch.tensor(
            [[[1, 2, 3, 3, 0], [0, 1, 3, 6, 9]],
             [[1, 1, 3, 13, 0], [0, 1, 2, 5, 18]]], dtype=torch.int32)
        expected_exsum = torch.tensor(
            [2, 4, 5, 6, 7, 8, 1, 4, 5, 13, 17],
            dtype=torch.int32, device='cuda')
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        assert max_level == 3
        assert torch.equal(pyramids, expected_pyramids)
        assert torch.equal(exsum, expected_exsum)

    def test_generate_points(self, octrees, lengths):
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        expected_point_hierarchies = torch.tensor([
            [0, 0, 0],
            [0, 0, 0], [1, 0, 0],
            [0, 0, 1], [0, 1, 0], [3, 0, 1],
            [1, 1, 3], [1, 3, 1], [6, 1, 3],

            [0, 0, 0],
            [1, 1, 1],
            [3, 2, 2], [3, 2, 3], [3, 3, 2],
            [7, 4, 5], [6, 4, 6], [6, 4, 7], [6, 5, 6], [6, 5, 7], [7, 4, 6], \
                [7, 4, 7], [7, 5, 6], [7, 5, 7], [6, 6, 4], [6, 7, 4], \
                [7, 6, 4], [7, 7, 4]
            ], device='cuda', dtype=torch.int16)

        point_hierarchies = generate_points(octrees, pyramids, exsum)

        assert torch.equal(point_hierarchies, expected_point_hierarchies)


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('max_level', [1, 4])
@pytest.mark.parametrize('batch_size', [1, 3])
class TestBase:
    @pytest.fixture(autouse=True)
    def octrees_and_lengths(self, batch_size, max_level, device):
        return random_spc_octrees(batch_size, max_level, device)

    @pytest.fixture(autouse=True)
    def octrees(self, octrees_and_lengths):
        return octrees_and_lengths[0]

    @pytest.fixture(autouse=True)
    def lengths(self, octrees_and_lengths):
        return octrees_and_lengths[1]

    def test_scan_octrees(self, octrees, lengths, max_level):
        # Naive implementation
        num_childrens_per_node = uint8_bits_sum(octrees).cpu()
        octree_start_idx = 0
        num_childrens_per_level = []
        levels_first_idx = []
        expected_exsum = torch.zeros((num_childrens_per_node.shape[0], ),
                                     dtype=torch.int32)
        for bs, length in enumerate(lengths):
            cur_num_childrens_per_node = \
                num_childrens_per_node[octree_start_idx:octree_start_idx + length]
            num_childrens_per_level.append([1])
            levels_first_idx.append([0])
            for i in range(max_level):
                cur_idx = levels_first_idx[-1][-1]
                cur_num_childrens = num_childrens_per_level[-1][-1]
                num_childrens_per_level[-1].append(int(torch.sum(
                    cur_num_childrens_per_node[cur_idx:cur_idx + cur_num_childrens])))
                levels_first_idx[-1].append(cur_idx + cur_num_childrens)
            levels_first_idx[-1].append(levels_first_idx[-1][-1] +
                                        num_childrens_per_level[-1][-1])
            num_childrens_per_level[-1].append(0);
            # current exsum layout: per-octree inclusive cumsum, length num_bytes
            expected_exsum[octree_start_idx:octree_start_idx + length] = \
                torch.cumsum(cur_num_childrens_per_node, dim=0)
            octree_start_idx += length
        num_childrens_per_level = torch.tensor(num_childrens_per_level, dtype=torch.int32)
        levels_first_idx = torch.tensor(levels_first_idx, dtype=torch.int32)
        expected_pyramids = torch.stack([num_childrens_per_level, levels_first_idx], dim=1)
        expected_exsum = expected_exsum.cuda()

        out_level, pyramids, exsum = scan_octrees(octrees, lengths)

        assert out_level == max_level
        assert torch.equal(pyramids, expected_pyramids)
        assert torch.equal(exsum, expected_exsum)

    def test_generate_points(self, octrees, lengths, max_level):
        out_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        expected_point_hierarchies = []
        bits_t = uint8_to_bits(octrees).reshape(-1, 2, 2, 2).cpu()
        octree_first_idx = 0
        for bs, length in enumerate(lengths):
            expected_point_hierarchies.append(torch.tensor([[0, 0, 0]], dtype=torch.long))
            cur_bits_t = bits_t[octree_first_idx:octree_first_idx + length]
            offsets = torch.tensor([[0,0,0]], dtype=torch.int32)
            for i in range(max_level):
                next_offset = []
                cur_level_num_nodes = pyramids[bs, 0, i]
                level_first_idx = pyramids[bs, 1, i]
                for cur_level_node_idx in range(cur_level_num_nodes):
                    node_bits = cur_bits_t[level_first_idx + cur_level_node_idx]
                    offset = offsets[cur_level_node_idx]
                    point_coords = torch.nonzero(node_bits, as_tuple=False) + offset.unsqueeze(0)
                    expected_point_hierarchies.append(point_coords)
                    next_offset.append(point_coords * 2)
                offsets = torch.cat(next_offset, dim=0)
            octree_first_idx += length
        expected_point_hierarchies = torch.cat(expected_point_hierarchies,
                                               dim=0).cuda().short()
        assert torch.equal(point_hierarchies, expected_point_hierarchies)


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('max_level', [4, 6, 1])
@pytest.mark.parametrize('batch_size', [1])
class TestTrinkets:
    @pytest.fixture(autouse=True)
    def octrees_and_lengths(self, batch_size, max_level, device):
        return random_spc_octrees(batch_size, max_level, device)

    @pytest.fixture(autouse=True)
    def octrees(self, octrees_and_lengths):
        return octrees_and_lengths[0]

    @pytest.fixture(autouse=True)
    def lengths(self, octrees_and_lengths):
        return octrees_and_lengths[1]

    def test_unbatched_make_trinkets(self, octrees, lengths, max_level):
        out_level, pyramid, exsum = scan_octrees(octrees, lengths)
        point_hierarchy = generate_points(octrees, pyramid, exsum)
        pyramid = pyramid[0]
        point_hierarchy_dual, pyramid_dual = unbatched_make_dual(point_hierarchy, pyramid)
        trinkets, parents = unbatched_make_trinkets(point_hierarchy, pyramid, point_hierarchy_dual, pyramid_dual)
        
        for i in range(0, max_level+1):
            _idx = pyramid_dual[1, i] + unbatched_get_level_points(trinkets, pyramid, i)
            pts = point_hierarchy_dual.index_select(0, _idx.view(-1)).view(-1, 8, 3)
            expected_pts = points_to_corners(unbatched_get_level_points(point_hierarchy, pyramid, i))
            assert torch.equal(pts, expected_pts)

        assert parents[0] == -1

        for i in range(1, max_level+1):
            parent = point_hierarchy.index_select(0, unbatched_get_level_points(parents, pyramid, i))
        assert torch.equal(parent, torch.div(unbatched_get_level_points(point_hierarchy, pyramid, i), 2, rounding_mode='trunc'))


class TestQuery:
    def test_query(self):
        points = torch.tensor(
            [[3,2,0],
             [3,1,1],
             [0,0,0],
             [3,3,3]], device='cuda', dtype=torch.short)
        level = 2
        resolution = 2**level
        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)

        query_points = torch.tensor(
            [[3,2,0],
             [3,1,1],
             [0,0,0],
             [3,3,3],
             [2,2,2],
             [1,1,1]], device='cuda', dtype=torch.short)
        query_coords_float = (2.0 * (query_points.float() / resolution) - 1.0)
        query_coords_int = query_points

        point_hierarchy = generate_points(octree, pyramid, prefix)

        results_float = unbatched_query(octree, prefix, query_coords_float, 2)
        results_int = unbatched_query(octree, prefix, query_coords_int, 2)

        expected_results = torch.tensor(
            [7,6,5,8,-1,-1], dtype=torch.long, device='cuda')

        assert torch.equal(expected_results, results_float)
        assert torch.equal(expected_results, results_int)
        assert torch.equal(point_hierarchy[results_float[:-2]], query_points[:-2])
        assert torch.equal(point_hierarchy[results_int[:-2]], query_points[:-2])

    def test_query_flooredge(self):
        points = torch.tensor(
            [[0,0,0]], device='cuda', dtype=torch.short)
        level = 1
        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)
        query_coords = torch.tensor(
            [[-3.0,-3.0,-3.0],
             [-2.5,-2.5,-2.5],
             [2.5,2.5,2.5],
             [3.0,3.0,3.0],
             [0.0,0.0,0.0],
             [0.5,0.5,0.5]], device='cuda', dtype=torch.float)
        results = unbatched_query(octree, prefix, query_coords, 0)
        expected_results = torch.tensor(
            [-1,-1,-1,-1,0,0], dtype=torch.long, device='cuda')
        assert torch.equal(expected_results, results)

    def test_query_multiscale(self):
        points = torch.tensor(
            [[3,2,0],
             [3,1,1],
             [0,0,0],
             [3,3,3]], device='cuda', dtype=torch.short)
        level = 3
        resolution = 2**level
        octree = unbatched_points_to_octree(points, level)
        length = torch.tensor([len(octree)], dtype=torch.int32)
        _, pyramid, prefix = scan_octrees(octree, length)

        query_points = torch.tensor(
            [[3,2,0],
             [3,1,1],
             [0,0,0],
             [0,4,4],
             [3,3,3],
             [2,2,2],
             [1,1,1],
             [16,16,16]], device='cuda', dtype=torch.short)
        query_coords_float = (2.0 * (query_points.float() / resolution) - 1.0)
        query_coords_int = query_points

        point_hierarchy = generate_points(octree, pyramid, prefix)

        expected_results0 = unbatched_query(octree, prefix, query_coords_float, 0)
        expected_results1 = unbatched_query(octree, prefix, query_coords_float, 1)
        expected_results2 = unbatched_query(octree, prefix, query_coords_float, 2)
        expected_results3 = unbatched_query(octree, prefix, query_coords_float, 3)

        results03_float = unbatched_query(octree, prefix, query_coords_float, level, with_parents=True)
        results02_float = unbatched_query(octree, prefix, query_coords_float, level-1, with_parents=True)

        assert torch.equal(expected_results0, results03_float[:,0])
        assert torch.equal(expected_results1, results03_float[:,1])
        assert torch.equal(expected_results2, results03_float[:,2])
        assert torch.equal(expected_results3, results03_float[:,3])
        
        assert torch.equal(expected_results0, results02_float[:,0])
        assert torch.equal(expected_results1, results02_float[:,1])
        assert torch.equal(expected_results2, results02_float[:,2])
        
        expected_results3 = unbatched_query(octree, prefix, query_coords_int, 3)

        results03_int = unbatched_query(octree, prefix, query_coords_int, level, with_parents=True)

        assert torch.equal(expected_results3, results03_int[:,3])

class TestToDense:
    @pytest.mark.parametrize('with_spc_to_dict', [False, True])
    def test_simple(self, with_spc_to_dict):
        bits_t = torch.tensor([
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0],

            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1],  [0, 1, 0, 1, 0, 1, 0, 1]],
            device='cuda', dtype=torch.float)
        octrees = bits_to_uint8(torch.flip(bits_t, dims=(-1,)))
        lengths = torch.tensor([6, 5], dtype=torch.int)
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        coalescent_features = torch.tensor([
            1., 2., 3.,
            4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.
        ], device='cuda', dtype=torch.float).reshape(-1, 1)

        feat_idx = torch.tensor([
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 6, 7, 6, 6, 6, 6, 7, 7, 7, 7, 6, 6, 7, 7],
            [1, 3, 1, 4, 4, 4, 5, 5, 4, 4, 5, 5, 6, 7, 6, 7],
            [3, 1, 3, 5, 6, 7, 6, 7, 6, 7, 6, 7, 4, 4, 4, 4]
        ], dtype=torch.long)

        expected_feature_grids = torch.zeros((2, 1, 8, 8, 8), dtype=torch.float, device='cuda')
        expected_feature_grids[feat_idx[0], :, feat_idx[1], feat_idx[2], feat_idx[3]] = coalescent_features
        if with_spc_to_dict:
            feature_grids = to_dense(**Spc(octrees, lengths).to_dict(),
                                     input=coalescent_features)
        else:
            feature_grids = to_dense(point_hierarchies, pyramids, coalescent_features, max_level)

        assert torch.equal(feature_grids, expected_feature_grids)

    @pytest.mark.parametrize('max_level', [1, 4])
    @pytest.mark.parametrize('batch_size', [1, 3])
    @pytest.mark.parametrize('feature_dim', [1, 4])
    def test_to_dense(self, batch_size, max_level, feature_dim):
        octrees, lengths = random_spc_octrees(batch_size, max_level, 'cuda')

        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        in_num_nodes = torch.sum(pyramids[:, 0, -2])
        coalescent_features = torch.rand((in_num_nodes, feature_dim), device='cuda',
                                         requires_grad=True)
        expected_size = 2 ** max_level
        feat_idx = []
        bs_start_idx = 0
        for bs in range(batch_size):
            start_idx = pyramids[bs, 1, -2] + bs_start_idx
            num_points = pyramids[bs, 0, -2]
            feat_idx.append(torch.nn.functional.pad(
                point_hierarchies[start_idx:start_idx + num_points],
                (1, 0), value=bs))
            bs_start_idx += pyramids[bs, 1, -1]
        feat_idx = torch.cat(feat_idx, dim=0).permute(1, 0).long()
        expected_feature_grids = torch.zeros((batch_size, feature_dim, expected_size,
                                              expected_size, expected_size), device='cuda')
        expected_feature_grids[feat_idx[0], :, feat_idx[1], feat_idx[2], feat_idx[3]] = coalescent_features

        # test forward
        feature_grids = to_dense(point_hierarchies, pyramids, coalescent_features, max_level)
        assert torch.equal(expected_feature_grids, feature_grids)

        grad_out = torch.rand_like(feature_grids)
        feature_grids.backward(grad_out)
        octrees, lengths, coalescent_expected_grad = feature_grids_to_spc(
            grad_out, torch.any(feature_grids != 0, dim=1))
        assert torch.equal(coalescent_features.grad, coalescent_expected_grad)

@pytest.mark.parametrize('device,height,width,depth,threshold', [
                         ('cpu', 2, 2, 2, 0.1),
                         ('cuda', 2, 2, 2, 0.1),
                         ('cuda', 113, 251, 251, 0.9)])
@pytest.mark.parametrize('batch_size', [1, 5])
@pytest.mark.parametrize('feature_dim', [1, 3])
@pytest.mark.parametrize('dtype', [torch.float])
class TestCycleConversionsFeatureGrids:
    @pytest.fixture(autouse=True)
    def expected_out_size(self, height, width, depth):
        max_level = math.ceil(math.log2(max(height, width, depth)))
        return 2 ** max_level

    @pytest.fixture(autouse=True)
    def sparsity_masks(self, batch_size, height, width, depth,
                       threshold, device):
        # We want the array to be quite sparse so even at high level
        # (near the root) there is sparsity
        return torch.rand(batch_size, height, width, depth,
                          device=device) > threshold

    @pytest.fixture(autouse=True)
    def feature_grids(self, batch_size, feature_dim, height,
                      width, depth, dtype, device):
        return torch.rand((
            batch_size,
            feature_dim,
            height,
            width,
            depth,
        ), dtype=dtype, device=device)

    @pytest.fixture(autouse=True)
    def sparse_feature_grids(self, feature_grids, sparsity_masks):
        return feature_grids * sparsity_masks.unsqueeze(1)

    @pytest.fixture(autouse=True)
    def expected_out_feature_grids(self, sparse_feature_grids, batch_size,
                                   feature_dim, height, width, depth,
                                   expected_out_size):
        out = torch.zeros((batch_size, feature_dim, expected_out_size,
                           expected_out_size, expected_out_size),
                          device='cuda',
                          dtype=sparse_feature_grids.dtype)
        out[:, :, :height, :width, :depth] = sparse_feature_grids
        return out

    def test_feature_grids_to_spc(self, sparse_feature_grids,
                                  expected_out_feature_grids,
                                  device):
        octrees, lengths, features = feature_grids_to_spc(
            sparse_feature_grids)
        assert octrees.device.type == device
        assert features.device.type == device
        octrees = octrees.cuda()
        features = features.cuda()
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        out_feature_grids = to_dense(point_hierarchies, pyramids, features, max_level)

        assert torch.equal(out_feature_grids, expected_out_feature_grids)

    def test_feature_grids_to_spc_with_masks(self, feature_grids, sparsity_masks,
                                             expected_out_feature_grids, device):
        octrees, lengths, features = feature_grids_to_spc(feature_grids,
                                                          sparsity_masks)
        assert octrees.device.type == device
        assert features.device.type == device
        octrees = octrees.cuda()
        features = features.cuda()
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        out_feature_grids = to_dense(point_hierarchies, pyramids, features, max_level)

        assert torch.equal(out_feature_grids, expected_out_feature_grids)

    def test_zeros(self, batch_size, feature_dim,
                   height, width, depth, dtype, device):
        feature_grids = torch.zeros((batch_size, feature_dim, height, width, depth),
                                    dtype=dtype, device=device)
        octrees, lengths, features = feature_grids_to_spc(feature_grids)
        assert torch.equal(octrees, torch.zeros((batch_size), dtype=torch.uint8,
                                                device=device))
        assert torch.equal(lengths, torch.ones((batch_size), dtype=torch.int,
                                               device='cpu'))
        assert torch.equal(features, torch.empty((0, feature_dim), dtype=dtype,
                                                 device=device))

    def test_ones(self, batch_size, feature_dim,
                  height, width, depth, dtype, device):
        feature_grids = torch.ones((batch_size, feature_dim, height, width, depth),
                                   dtype=dtype, device=device)
        octrees, lengths, features = feature_grids_to_spc(feature_grids)
        assert octrees.device.type == device
        assert features.device.type == device
        octrees = octrees.cuda()
        features = features.cuda()
        max_level, pyramids, exsum = scan_octrees(octrees, lengths)
        point_hierarchies = generate_points(octrees, pyramids, exsum)
        out_feature_grids = to_dense(point_hierarchies, pyramids, features, max_level)
        assert torch.all(out_feature_grids[:, :, :height, :width, :depth] == 1)
        assert torch.all(out_feature_grids[:, :, height:] == 0)
        assert torch.all(out_feature_grids[:, :, :, width:] == 0)
        assert torch.all(out_feature_grids[..., depth:] == 0)


def test_make_dual_octree_single_voxel():
    # the dual of the level-0 octree [0] is the root voxel's 8 corners: one full byte
    octree = torch.tensor([0], dtype=torch.uint8, device='cuda')
    level, pyramid, exsum = scan_octrees(octree, torch.tensor([1], dtype=torch.int32))
    assert level == 0
    dual = unbatched_make_dual_octree(octree, pyramid[0], exsum)
    assert dual.tolist() == [255]
    dlevel, _, _ = scan_octrees(dual, torch.tensor([1], dtype=torch.int32))
    assert dlevel == 1


@pytest.mark.parametrize('device', ['cuda'])
@pytest.mark.parametrize('max_level', [2, 4, 6])
class TestAdaptiveQueryAndDual:
    """Adaptive per-query lookup (point and morton input) and the dual octree builder."""

    @pytest.fixture(autouse=True)
    def octree_data(self, device, max_level):
        octrees, lengths = random_spc_octrees(1, max_level, device)
        octree = octrees  # single octree
        level, pyramid, exsum = scan_octrees(octree, lengths)
        points = generate_points(octree, pyramid, exsum)
        return octree, level, pyramid, exsum, points

    def test_adaptive_query_point_matches_unbatched_query(self, octree_data, max_level):
        octree, level, pyramid, exsum, points = octree_data
        # query the actual finest-level points; all should be found, plus a bogus miss
        finest = unbatched_get_level_points(points, pyramid[0], level)
        query = torch.cat([finest, torch.full((1, 3), (1 << level) + 5,
                                              device=finest.device, dtype=finest.dtype)], dim=0)
        levels = torch.full((query.shape[0],), level, device=query.device, dtype=torch.uint8)
        adaptive = unbatched_query_adaptive(octree, exsum, query, levels)
        ref = unbatched_query(octree, exsum, query, level)
        assert torch.equal(adaptive, ref)
        assert adaptive[-1].item() == -1  # out-of-range query misses

    def test_adaptive_query_morton_matches_point(self, octree_data, max_level):
        octree, level, pyramid, exsum, points = octree_data
        query = unbatched_get_level_points(points, pyramid[0], level)
        levels = torch.full((query.shape[0],), level, device=query.device, dtype=torch.uint8)
        by_point = unbatched_query_adaptive(octree, exsum, query, levels)
        mortons = points_to_morton(query.contiguous())
        by_morton = unbatched_query_adaptive(octree, exsum, mortons, levels)
        assert torch.equal(by_point, by_morton)

    def test_adaptive_query_per_level(self, octree_data, max_level):
        # querying a finest point at the parent level resolves the parent node
        octree, level, pyramid, exsum, points = octree_data
        finest = unbatched_get_level_points(points, pyramid[0], level)[:1]
        parent_level = max(level - 1, 0)
        levels = torch.tensor([parent_level], device=finest.device, dtype=torch.uint8)
        pidx = unbatched_query_adaptive(octree, exsum, finest, levels)
        ref = unbatched_query(octree, exsum, finest, parent_level)
        assert torch.equal(pidx, ref)

    def test_make_dual_octree_matches_make_dual(self, octree_data, max_level):
        # the dual octree is a valid octree one level deeper, and its level l+1 nodes are
        # exactly the corners of the primal level-l voxels (random, non-uniform octrees)
        octree, level, pyramid, exsum, points = octree_data
        dual = unbatched_make_dual_octree(octree, pyramid[0], exsum)
        assert dual.dtype == torch.uint8
        dlen = torch.tensor([len(dual)], dtype=torch.int32)
        dlevel, dpyramid, dexsum = scan_octrees(dual, dlen)
        assert dlevel == level + 1
        dpoints = generate_points(dual, dpyramid, dexsum)
        phd, pyd = unbatched_make_dual(points, pyramid[0])
        for l in range(level + 1):
            assert torch.equal(unbatched_get_level_points(dpoints, dpyramid[0], l + 1),
                               unbatched_get_level_points(phd, pyd, l)), l

    def test_make_dual_octree_bad_pyramid_raises(self, octree_data, max_level):
        octree, level, pyramid, exsum, points = octree_data
        with pytest.raises(RuntimeError, match='pyramid'):
            unbatched_make_dual_octree(octree, pyramid, exsum)  # batched (1, 2, L+2)
        with pytest.raises(RuntimeError, match='pyramid'):
            unbatched_make_dual_octree(octree, pyramid[0, :, :1].contiguous(), exsum)

    def test_adaptive_query_beyond_octree_depth_returns_minus_one(self, octree_data, max_level):
        # Regression for the dropped `max_ord` bounds guard in identify(): querying at a
        # level DEEPER than the octree (as SVAdaptive.subdividing does, looking up newly
        # subdivided points in the pre-subdivision octree) must return -1, not a garbage
        # out-of-range pidx. Unbounded, the descent read octree[ord]/prefix_sum[ord-1] past
        # the array and returned a too-large index -> downstream out-of-bounds indexing.
        octree, level, pyramid, exsum, points = octree_data
        finest = unbatched_get_level_points(points, pyramid[0], level)
        assert finest.shape[0] > 0
        for extra in (1, 2):
            q_level = level + extra
            # same spatial path as a real finest voxel, pushed `extra` levels finer so it
            # addresses a node deeper than the octree can possibly contain.
            deep = (finest.long() << extra).to(finest.dtype).contiguous()
            levels = torch.full((deep.shape[0],), q_level, device=deep.device, dtype=torch.uint8)
            by_point = unbatched_query_adaptive(octree, exsum, deep, levels)
            by_morton = unbatched_query_adaptive(octree, exsum, points_to_morton(deep), levels)
            assert (by_point == -1).all(), (extra, by_point[by_point != -1][:8])
            assert (by_morton == -1).all(), (extra, by_morton[by_morton != -1][:8])

    def test_adaptive_query_morton_high_bits_return_minus_one(self, octree_data, max_level):
        # a morton code with bits above 3*level lies outside [0, 2^level)^3: like an
        # out-of-range point it must miss, not resolve to the node of its low bits
        octree, level, pyramid, exsum, points = octree_data
        mortons = points_to_morton(unbatched_get_level_points(points, pyramid[0], level).contiguous())
        levels = torch.full((mortons.shape[0],), level, device=mortons.device, dtype=torch.uint8)
        assert (unbatched_query_adaptive(octree, exsum, mortons, levels) >= 0).all()
        for bit in (3 * level, 60, 62):
            bad = mortons | (1 << bit)
            assert (unbatched_query_adaptive(octree, exsum, bad, levels) == -1).all(), bit

    def test_adaptive_query_bad_shapes_raise(self, octree_data, max_level):
        octree, level, pyramid, exsum, points = octree_data
        finest = unbatched_get_level_points(points, pyramid[0], level).contiguous()
        n = finest.shape[0]
        levels = torch.full((n,), level, device=finest.device, dtype=torch.uint8)
        # int32 points passed flat: would be read as n int3 points, out of bounds
        flat = finest.int().reshape(-1)
        with pytest.raises(RuntimeError, match='shape'):
            unbatched_query_adaptive(octree, exsum, flat, torch.cat([levels] * 3))
        # int64 points of shape (n, 3): would be taken as morton codes
        with pytest.raises(RuntimeError, match='shape'):
            unbatched_query_adaptive(octree, exsum, finest.long(), levels)
        # one level per query
        with pytest.raises(RuntimeError, match='query_levels'):
            unbatched_query_adaptive(octree, exsum, finest, torch.cat([levels, levels]))


@pytest.mark.parametrize('device', ['cuda'])
class TestNonUniformScan:
    """scan_octrees / generate_points on non-uniform octrees, where a zero byte
    marks a terminal (childless) node. Covers the [0] single-voxel base case,
    intermediate zero bytes, and an optional trailing all-leaf level."""

    def test_single_voxel_base_case(self, device):
        # [0] is the minimal octree: a single voxel (root, no children) at level 0.
        octree = torch.tensor([0], dtype=torch.uint8, device=device)
        lengths = torch.tensor([1], dtype=torch.int)
        level, pyramid, exsum = scan_octrees(octree, lengths)
        assert level == 0
        assert torch.equal(pyramid, torch.eye(2, dtype=torch.int32).unsqueeze(0))
        assert torch.equal(exsum, torch.zeros(1, dtype=torch.int32, device=device))
        # one point at the origin, no expansion loop. The current-layout exsum
        # (length 1 == num_bytes) must not be misread as legacy, so no
        # DeprecationWarning should fire.
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            points = generate_points(octree, pyramid, exsum)
        assert torch.equal(points, torch.zeros((1, 3), dtype=torch.int16, device=device))

    def test_intermediate_zero_bytes_terminate_early(self, device):
        # root (0xFF) -> 8 level-1 nodes; the first is internal (0x01, one child
        # at level 2, the deepest/omitted level), the other 7 are early leaves
        # (zero bytes). Intermediate zero bytes must be stored and scanned.
        octree = torch.tensor([0xFF, 0x01, 0, 0, 0, 0, 0, 0, 0],
                              dtype=torch.uint8, device=device)
        lengths = torch.tensor([9], dtype=torch.int)
        level, pyramid, exsum = scan_octrees(octree, lengths)
        assert level == 2
        # counts: 1 root, 8 at level 1, 1 at level 2; offsets are the inclusive sum
        expected_pyramid = torch.tensor([[[1, 8, 1, 0], [0, 1, 9, 10]]], dtype=torch.int32)
        assert torch.equal(pyramid, expected_pyramid)
        # inclusive popcount prefix sum: 0xFF->8, 0x01->9, zeros keep it at 9
        expected_exsum = torch.tensor([8, 9, 9, 9, 9, 9, 9, 9, 9],
                                      dtype=torch.int32, device=device)
        assert torch.equal(exsum, expected_exsum)
        # every node (leaves included) gets a point: 1 + 8 + 1 = 10
        points = generate_points(octree, pyramid, exsum)
        assert points.shape == (10, 3)

    def test_trailing_all_leaf_level_optional(self, device):
        # Storing the deepest (all-leaf) level as trailing zero bytes is optional:
        # it yields the same scan as omitting it. The loop terminates either way.
        baked = torch.tensor([0xFF, 0, 0, 0, 0, 0, 0, 0], dtype=torch.uint8, device=device)
        canonical = torch.tensor([0xFF], dtype=torch.uint8, device=device)
        level_b, pyramid_b, _ = scan_octrees(baked, torch.tensor([8], dtype=torch.int))
        level_c, pyramid_c, _ = scan_octrees(canonical, torch.tensor([1], dtype=torch.int))
        assert level_b == level_c == 1
        assert torch.equal(pyramid_b, pyramid_c)

    @pytest.mark.parametrize('depths', [(2, 1), (1, 2), (2, 2, 1)])
    def test_mixed_depth_batch_raises(self, device, depths):
        # the pyramid layout has one max_level per batch
        trees = {1: [0x81], 2: [0x81, 0x02, 0x40]}
        octrees = torch.tensor(sum((trees[d] for d in depths), []),
                               dtype=torch.uint8, device=device)
        lengths = torch.tensor([len(trees[d]) for d in depths], dtype=torch.int)
        with pytest.raises(RuntimeError, match='same depth'):
            scan_octrees(octrees, lengths)

# ---------------------------------------------------------------------------------------
# int32 (int3) point coordinates: identical to int16 where both fit, and correct for
# octrees deeper than 15 levels (up to 21).
# ---------------------------------------------------------------------------------------

MAX16 = _C.ops.spc.MAX_LEVELS_INT16
MAX32 = _C.ops.spc.MAX_LEVELS_INT32

def _scan(octree):
    return scan_octrees(octree, torch.tensor([len(octree)], dtype=torch.int32))

def _random_points(level, num, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    pts = torch.randint(0, 2 ** level, (num, 3), generator=g, dtype=torch.int64)
    return pts.to(torch.int32).cuda()

def _single_path_octree(level):
    """Octree with one node per level; level l takes child (3 * l + 5) % 8."""
    children = [(3 * l + 5) % 8 for l in range(level)]
    octree = torch.tensor([1 << c for c in children], dtype=torch.uint8, device='cuda')
    code = 0
    for c in children:
        code = 8 * code + c
    return octree, code


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_generate_points_dtype_checks():
    octree, _ = _single_path_octree(16)
    _, pyramid, exsum = _scan(octree)
    with pytest.raises(ValueError):
        generate_points(octree, pyramid, exsum, point_dtype=torch.int16)
    with pytest.raises(RuntimeError):
        _C.ops.spc.generate_points_cuda(octree, pyramid, exsum, torch.int16)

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

    def test_generate_points(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        ph32 = generate_points(octree, pyramid, exsum, point_dtype=torch.int32)
        assert ph32.dtype == torch.int32
        assert torch.equal(ph16.int(), ph32)
        # default is int16 at these levels
        assert generate_points(octree, pyramid, exsum).dtype == torch.int16

    def test_queries(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        ph32 = ph16.int()
        g = torch.Generator(device='cpu').manual_seed(1)
        levels = torch.randint(0, level + 2, (len(ph16),), generator=g).to(torch.uint8).cuda()
        expected = unbatched_query_adaptive(octree, exsum, ph16, levels)
        assert torch.equal(unbatched_query_adaptive(octree, exsum, ph32, levels), expected)
        # integer query coords go through floats: int16 and int32 must agree
        lp16 = unbatched_get_level_points(ph16, pyramid[0], level)
        assert torch.equal(unbatched_query(octree, exsum, lp16, level),
                           unbatched_query(octree, exsum, lp16.int(), level))

    def test_dual_and_trinkets(self, spc16, level):
        octree, pyramid, exsum, ph16 = spc16
        if level <= 4:
            phd16, pyd16 = unbatched_make_dual(ph16, pyramid[0])
            phd32, pyd32 = unbatched_make_dual(ph16.int(), pyramid[0])
            assert phd32.dtype == torch.int32
            assert torch.equal(phd16.int(), phd32) and torch.equal(pyd16, pyd32)
            t16, p16 = unbatched_make_trinkets(ph16, pyramid[0], phd16, pyd16)
            t32, p32 = unbatched_make_trinkets(ph16.int(), pyramid[0], phd32, pyd32)
            assert torch.equal(t16, t32) and torch.equal(p16, p32)

    def test_to_dense(self, spc16, level):
        if level > 5:
            pytest.skip('dense grid too large')
        octree, pyramid, exsum, ph16 = spc16
        feats = torch.randn(int(pyramid[0, 0, level]), 3, device='cuda')
        assert torch.equal(to_dense(ph16, pyramid, feats, level),
                           to_dense(ph16.int(), pyramid, feats, level))

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
@pytest.mark.parametrize('level', [15, 16, 18, 21])
def test_scan_generate_deep(level):
    octree, code = _single_path_octree(level)
    max_level, pyramid, exsum = _scan(octree)
    assert max_level == level
    assert pyramid.shape == (1, 2, level + 2)
    assert pyramid[0, 0, :level + 1].tolist() == [1] * (level + 1)
    ph = generate_points(octree, pyramid, exsum)
    assert ph.dtype == point_dtype_for_level(level)
    assert ph.shape == (level + 1, 3)
    expected = morton_to_points(torch.tensor([code], device='cuda'), dtype=torch.int32)[0]
    assert torch.equal(ph[-1].int(), expected)
    # each level's point is its child's point halved
    assert torch.equal(ph[:-1].long(), torch.div(ph[1:].long(), 2, rounding_mode='floor'))
    spc = Spc(octrees=octree, lengths=torch.tensor([len(octree)], dtype=torch.int32))
    assert spc.point_hierarchies.dtype == ph.dtype
    assert torch.equal(spc.point_hierarchies, ph)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_scan_too_deep():
    octree, _ = _single_path_octree(MAX32 + 1)
    with pytest.raises(RuntimeError, match='deeper than the maximum'):
        _scan(octree)

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
class TestDual:
    def test_dual_octree_limits(self):
        octree, _ = _single_path_octree(MAX32 - 1)
        _, pyramid, exsum = _scan(octree)
        dual = unbatched_make_dual_octree(octree, pyramid[0], exsum)
        dual_level, dual_pyramid, _ = _scan(dual)
        assert dual_level == MAX32
        assert int(dual_pyramid[0, 0, MAX32]) == 8     # the 8 corners of the deepest voxel
        octree, _ = _single_path_octree(MAX32)
        _, pyramid, exsum = _scan(octree)
        with pytest.raises(RuntimeError):
            unbatched_make_dual_octree(octree, pyramid[0], exsum)

    def test_make_dual_limits(self):
        for level, dtype, ok in [(14, torch.int16, True), (15, torch.int16, False),
                                 (15, torch.int32, True), (20, torch.int32, True),
                                 (21, torch.int32, False)]:
            octree, _ = _single_path_octree(level)
            _, pyramid, exsum = _scan(octree)
            ph = generate_points(octree, pyramid, exsum, point_dtype=dtype)
            if ok:
                phd, pyd = unbatched_make_dual(ph, pyramid[0])
                assert phd.dtype == dtype
                assert int(pyd[0, level]) == 8
            else:
                with pytest.raises(ValueError):
                    unbatched_make_dual(ph, pyramid[0])

    @pytest.mark.parametrize('level', [12, 18, 20])
    def test_dual_octree_matches_corners(self, level):
        # the dual octree's level l+1 nodes are the corners of the primal level-l voxels
        pts = _random_points(level, 40, seed=6)
        octree = unbatched_points_to_octree(pts, level)
        _, pyramid, exsum = _scan(octree)
        ph = generate_points(octree, pyramid, exsum, point_dtype=torch.int32)
        dual = unbatched_make_dual_octree(octree, pyramid[0], exsum)
        dual_level, dual_pyramid, dual_exsum = _scan(dual)
        assert dual_level == level + 1
        dual_ph = generate_points(dual, dual_pyramid, dual_exsum, point_dtype=torch.int32)
        phd, pyd = unbatched_make_dual(ph, pyramid[0])
        for l in range(level + 1):
            assert torch.equal(unbatched_get_level_points(dual_ph, dual_pyramid[0], l + 1),
                               unbatched_get_level_points(phd, pyd, l))

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
class TestDeepQueries:
    level = 18

    @pytest.fixture(autouse=True)
    def deep_spc(self):
        pts = _random_points(self.level, 200, seed=7)
        octree = unbatched_points_to_octree(pts, self.level)
        _, pyramid, exsum = _scan(octree)
        ph = generate_points(octree, pyramid, exsum)
        assert ph.dtype == torch.int32
        return octree, pyramid, exsum, ph

    def test_query_adaptive(self, deep_spc):
        octree, pyramid, exsum, ph = deep_spc
        levels = torch.cat([torch.full((int(pyramid[0, 0, l]),), l, dtype=torch.uint8)
                            for l in range(self.level + 1)]).cuda()
        expected = torch.arange(len(ph), device='cuda')
        assert torch.equal(unbatched_query_adaptive(octree, exsum, ph, levels), expected)
        assert torch.equal(unbatched_query_adaptive(octree, exsum, points_to_morton(ph), levels),
                           expected)
        # too deep for the octree, and beyond the SPC limit
        assert (unbatched_query_adaptive(octree, exsum, ph, torch.full_like(levels, 19)) == -1).all()
        assert (unbatched_query_adaptive(octree, exsum, ph, torch.full_like(levels, 40)) == -1).all()

    def test_query_float(self, deep_spc):
        octree, pyramid, exsum, ph = deep_spc
        leaves = unbatched_get_level_points(ph, pyramid[0], self.level)
        centers = ((leaves.double() + 0.5) / 2 ** self.level * 2 - 1).float()
        expected = torch.arange(int(pyramid[0, 1, self.level]), int(pyramid[0, 1, self.level + 1]),
                                device='cuda')
        assert torch.equal(unbatched_query(octree, exsum, centers, self.level), expected)
        parents = unbatched_query(octree, exsum, centers, self.level, with_parents=True)
        assert torch.equal(parents[:, -1], expected)
        outside = torch.tensor([[1., 1., 1.], [1.5, 0., 0.], [0., -1.01, 0.]], device='cuda')
        assert (unbatched_query(octree, exsum, outside, self.level) == -1).all()

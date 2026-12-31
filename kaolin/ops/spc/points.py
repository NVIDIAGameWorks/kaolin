# Copyright (c) 2021,22 NVIDIA CORPORATION & AFFILIATES.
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


__all__ = [
    'point_dtype_for_level',
    'points_to_morton',
    'morton_to_points',
    'points_to_corners',
    'unbatched_interpolate_trilinear',
    'coords_to_trilinear',
    'coords_to_trilinear_coeffs',
    'unbatched_points_to_octree',
    'quantize_points',
    'create_dense_spc'
]

import warnings
import numpy as np
import torch

from kaolin import _C

def _point_max_levels(dtype):
    return {torch.int16: _C.ops.spc.MAX_LEVELS_INT16,
            torch.int32: _C.ops.spc.MAX_LEVELS_INT32}.get(dtype)

def point_dtype_for_level(level, dual=False):
    r"""Returns the point coordinate dtype for an octree of a given level.

    :ref:`Point hierarchies<spc_points>` hold integer coordinates in :math:`[0, 2^\text{level})`.
    They are ``torch.int16`` by default, which holds levels up to 15. Deeper octrees, up to
    level 21, need ``torch.int32`` coordinates. 21 levels is the limit of SPC: the
    :ref:`morton codes<spc_points>` of level 21 use 63 bits, so they stay positive as int64.

    This is the choice made when an SPC op is given ``point_dtype=None`` (the default).

    Args:
        level (int): The deepest level of the octree.
        dual (bool): If True, choose for the dual of the octree (the corners of its voxels,
                     as in :func:`unbatched_make_dual`), which needs one more level.
                     Default: False.

    Returns:
        (torch.dtype): ``torch.int16`` if it can hold the level, else ``torch.int32``.

    Raises:
        ValueError: If the level is deeper than 21 (20 with ``dual``).

    Examples:
        >>> point_dtype_for_level(15)
        torch.int16
        >>> point_dtype_for_level(15, dual=True)
        torch.int32
    """
    needed = level + 1 if dual else level
    if needed <= _C.ops.spc.MAX_LEVELS_INT16:
        return torch.int16
    if needed <= _C.ops.spc.MAX_LEVELS_INT32:
        return torch.int32
    raise ValueError(f"level {level}{' (dual)' if dual else ''} is deeper than SPC supports: "
                     f"the maximum is {_C.ops.spc.MAX_LEVELS_INT32 - (1 if dual else 0)}")

def _check_point_dtype(dtype, level, caller, dual=False):
    """Raises if ``dtype`` is not a point dtype that can hold ``level`` (+1 if ``dual``)."""
    max_levels = _point_max_levels(dtype)
    if max_levels is None:
        raise TypeError(f"{caller}: point coordinates must be torch.int16 or torch.int32, "
                        f"got {dtype}")
    needed = level + 1 if dual else level
    if needed > max_levels:
        raise ValueError(f"{caller}: {dtype} points hold up to level {max_levels}, but level "
                         f"{needed}{' (the dual of level %d)' % level if dual else ''} is "
                         f"needed; use torch.int32 points")

def _resolve_point_dtype(dtype, level, caller, dual=False):
    """``None`` -> :func:`point_dtype_for_level`; an explicit dtype is checked instead."""
    if dtype is None:
        return point_dtype_for_level(level, dual=dual)
    _check_point_dtype(dtype, level, caller, dual=dual)
    return dtype

def quantize_points(x, level, dtype=None):
    r"""Quantize :math:`[-1, 1]` float coordinates in to
    :math:`[0, (2^{level})-1]` integer coords.

    If a point is out of the range :math:`[-1, 1]` it will be clipped to it.

    Args:
        x (torch.Tensor): Floating point coordinates,
                          must be of last dimension 3.
        level (int): Level of the grid
        dtype (torch.dtype, optional): ``torch.int16`` or ``torch.int32``.
                                       Default: chosen by :func:`point_dtype_for_level`.

    Returns
        (torch.ShortTensor or torch.IntTensor): Quantized 3D points, of same shape than x.
    """
    dtype = _resolve_point_dtype(dtype, level, "quantize_points")
    res = 2 ** level
    qpts = torch.floor(torch.clamp(res * (x + 1.0) / 2.0, 0, res - 1.)).to(dtype)
    return qpts

def unbatched_points_to_octree(points, level, sorted=False):
    r"""Convert (quantized) 3D points to an octree.

    This function assumes that the points are all in the same frame of reference
    of :math:`[0, 2^level]`. Note that SPC.points does not satisfy this constraint.

    Args:
        points (torch.ShortTensor or torch.IntTensor):
            Quantized 3d points. This is not exactly like SPC points hierarchies
            as this is only the data for a specific level,
            of shape :math:`(\text{num_points}, 3)`.
            ``torch.int16`` points hold levels up to 15, ``torch.int32`` up to 21.
        level (int): Max level of octree, and the level of the points.
        sorted (bool): True if the points are unique and sorted in morton order.
                       Default=False.

    Returns:
        (torch.ByteTensor):
            the generated octree,
            of shape :math:`(2^\text{level}, 2^\text{level}, 2^\text{level})`.
    """
    if not sorted:
        unique = torch.unique(points.contiguous(), dim=0).contiguous()
        morton = torch.sort(points_to_morton(unique).contiguous())[0]
        points = morton_to_points(morton.contiguous(), dtype=points.dtype)
    return _C.ops.spc.points_to_octree(points.contiguous(), level)

def points_to_morton(points):
    r"""Convert (quantized) 3D points to morton codes.

    Args:
        points (torch.ShortTensor or torch.IntTensor):
            Quantized 3D points. This is not exactly like SPC points hierarchies
            as this is only the data for a specific level,
            of shape :math:`(\text{num_points}, 3)`.

    Returns:
        (torch.LongTensor):
            The morton code of the points,
            of shape :math:`(\text{num_points})`

    Examples:
        >>> inputs = torch.tensor([
        ...     [0, 0, 0],
        ...     [0, 0, 1],
        ...     [0, 0, 2],
        ...     [0, 0, 3],
        ...     [0, 1, 0]], device='cuda', dtype=torch.int16)
        >>> points_to_morton(inputs)
        tensor([0, 1, 8, 9, 2], device='cuda:0')
    """
    shape = list(points.shape)[:-1]
    points = points.reshape(-1, 3)
    return _C.ops.spc.points_to_morton_cuda(points.contiguous()).reshape(*shape)

def morton_to_points(morton, dtype=None):
    r"""Convert morton codes to points.

    Args:
        morton (torch.LongTensor): The morton codes of quantized 3D points,
                                   of shape :math:`(\text{num_points})`.
        dtype (torch.dtype, optional):
            ``torch.int16`` or ``torch.int32``. Morton codes don't record their level, so
            this is not chosen automatically: ``torch.int16`` (the default) holds codes
            of levels up to 15 and drops the higher bits of deeper codes, with a warning
            when ``dtype`` is not given; use ``torch.int32`` (up to level 21) for those.
            See :func:`point_dtype_for_level`.

    Returns:
        (torch.ShortTensor or torch.IntTensor):
            The points quantized coordinates,
            of shape :math:`(\text{num_points}, 3)`.

    Examples:
        >>> inputs = torch.tensor([0, 1, 8, 9, 2], device='cuda')
        >>> morton_to_points(inputs)
        tensor([[0, 0, 0],
                [0, 0, 1],
                [0, 0, 2],
                [0, 0, 3],
                [0, 1, 0]], device='cuda:0', dtype=torch.int16)
    """
    shape = list(morton.shape)
    shape.append(3)
    morton = morton.reshape(-1)
    if dtype is None:
        dtype = torch.int16
        # int16 points hold levels up to 15, i.e. 3 * 15 morton bits
        if morton.numel() > 0 and \
                int(morton.max()) >> (3 * _C.ops.spc.MAX_LEVELS_INT16) != 0:
            warnings.warn(
                "morton_to_points: some codes are deeper than level "
                f"{_C.ops.spc.MAX_LEVELS_INT16}, which int16 points can't hold, so their high "
                "bits are dropped; pass dtype=torch.int32 (see point_dtype_for_level).",
                stacklevel=2)
    return _C.ops.spc.morton_to_points_cuda(morton.contiguous(), dtype).reshape(*shape)

def points_to_corners(points):
    r"""Calculates the corners of the points assuming each point is the 0th bit corner.

    Args:
        points (torch.ShortTensor or torch.IntTensor):
            Quantized 3D points, of shape :math:`(\text{num_points}, 3)`.
            The corners of level-:math:`l` points need level :math:`l + 1`, which
            the points' dtype must hold (``torch.int16``: :math:`l \leq 14`,
            ``torch.int32``: :math:`l \leq 20`).

    Returns:
        (torch.ShortTensor or torch.IntTensor):
            Quantized 3D new points, of the same dtype as ``points``,
            of shape :math:`(\text{num_points}, 8, 3)`.

    Examples:
        >>> inputs = torch.tensor([
        ...     [0, 0, 0],
        ...     [0, 2, 0]], device='cuda', dtype=torch.int16)
        >>> points_to_corners(inputs)
        tensor([[[0, 0, 0],
                 [0, 0, 1],
                 [0, 1, 0],
                 [0, 1, 1],
                 [1, 0, 0],
                 [1, 0, 1],
                 [1, 1, 0],
                 [1, 1, 1]],
        <BLANKLINE>
                [[0, 2, 0],
                 [0, 2, 1],
                 [0, 3, 0],
                 [0, 3, 1],
                 [1, 2, 0],
                 [1, 2, 1],
                 [1, 3, 0],
                 [1, 3, 1]]], device='cuda:0', dtype=torch.int16)
    """
    shape = list(points.shape)
    shape.insert(-1, 8)
    return _C.ops.spc.points_to_corners_cuda(points.contiguous()).reshape(*shape)

def _local_voxel_coords(coords, points, level):
    """In-voxel offsets :math:`2^l (c / 2 + 1/2) - p` of normalized coords in their voxels.

    In float32, :math:`2^l (c / 2 + 1/2)` is rounded to :math:`2^{l - 24}` of a voxel (1/8 at
    level 21), so past level 15 the offsets are formed exactly in float64, then rounded.
    """
    if level > _C.ops.spc.MAX_LEVELS_INT16:
        local = (2 ** level) * (coords.double() * 0.5 + 0.5) - points.double()
        return local.to(coords.dtype)
    return (2 ** level) * (coords * 0.5 + 0.5) - points

class InterpolateTrilinear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, coords, pidx, point_hierarchy, trinkets, feats, level):

        feats_out = _C.ops.spc.interpolate_trilinear_cuda(coords.contiguous(), pidx.contiguous(),
                                                          point_hierarchy.contiguous(), trinkets.contiguous(),
                                                          feats.contiguous(), level)

        ctx.save_for_backward(coords, pidx, point_hierarchy, trinkets, feats)
        ctx.level = level
        ctx.feats_shape = feats.shape
        ctx.coords_shape = coords.shape
        return feats_out

    @staticmethod
    def backward(ctx, grad_output):
        coords, pidx, point_hierarchy, trinkets, feats = ctx.saved_tensors

        level = ctx.level
        mask = pidx > -1
        selected_points = point_hierarchy.index_select(0, pidx[mask])
        selected_trinkets = trinkets.index_select(0, pidx[mask])

        is_needs_grad_by_coords = ctx.needs_input_grad[0]
        is_needs_grad_by_features = ctx.needs_input_grad[4]

        grad_feats = None
        if is_needs_grad_by_features:
            # TODO(ttakikawa): Write a fused kernel
            grad_feats = torch.zeros(ctx.feats_shape, device=grad_output.device, dtype=grad_output.dtype)
            coeffs = coords_to_trilinear_coeffs(coords[mask], selected_points[:, None].repeat(1, coords.shape[1], 1), level).type(grad_output.dtype)
            grad_per_corner = (coeffs[..., None] * grad_output[mask][..., None, :]).sum(1)
            grad_feats.index_add_(0, selected_trinkets.reshape(-1),
                                  grad_per_corner.reshape(-1, ctx.feats_shape[-1]).to(grad_feats.dtype))

        # TODO (operel): May want to reimplement with CUDA
        grad_coords = None
        if is_needs_grad_by_coords:
            # Let N be the number of intersected cells in a batch (e.g. pidx > -1)
            # Let D be the features dimensionality
            # Shape (N, 3), quantized xyz coords of intersected cells in range [0, 2^lod]
            points_ = selected_points[:, None].repeat(1, coords.shape[1], 1).reshape(-1, 3)
            # Shape (N, 3), local cell coordinates in range [0.0, 1.0]
            x_ = _local_voxel_coords(coords[mask].reshape(-1, 3), points_, level)
            # Shape (N, 3), 1.0 - local cell coordinates in range [0.0, 1.0]
            _x = 1.0 - x_
            # Shape (N, 8 x 3) tensor of @(coeffs)/@(xyz) where
            # coeffs is the tensor of c000, c001, .. c111, the trilinear interp coefficients
            # (see coords_to_trilinear_coeffs), and xyz is the coords
            grad_coeffs_by_xyz = torch.stack([
                -_x[:, 1] * _x[:, 2],      -_x[:, 0] * _x[:, 2],      -_x[:, 0] * _x[:, 1],
                -_x[:, 1] * x_[:, 2],      -_x[:, 0] * x_[:, 2],       _x[:, 0] * _x[:, 1],
                -x_[:, 1] * _x[:, 2],      _x[:, 0] * _x[:, 2],       -_x[:, 0] * x_[:, 1],
                -x_[:, 1] * x_[:, 2],      _x[:, 0] * x_[:, 2],       _x[:, 0] * x_[:, 1],
                _x[:, 1] * _x[:, 2],       -x_[:, 0] * _x[:, 2],      -x_[:, 0] * _x[:, 1],
                _x[:, 1] * x_[:, 2],       -x_[:, 0] * x_[:, 2],       x_[:, 0] * _x[:, 1],
                 x_[:, 1] * _x[:, 2],       x_[:, 0] * _x[:, 2],      -x_[:, 0] * x_[:, 1],
                 x_[:, 1] * x_[:, 2],       x_[:, 0] * x_[:, 2],       x_[:, 0] * x_[:, 1]
            ], dim=1).to(dtype=grad_output.dtype, device=grad_output.device)
            # Shape (N, 8, 3) tensor of @(coeffs)/@(xyz)
            grad_coeffs_by_xyz = grad_coeffs_by_xyz.reshape(-1, 8, 3)
            # Shape (N, D, 8) tensor of @(feats_out)/@(coeffs)
            grad_fout_by_coeffs = feats[selected_trinkets.long()].permute(0, 2, 1)
            # Shape (N, D, 3) tensor of @(feats_out)/@(xyz), after applying chain rule
            _grad_fout_by_xyz = grad_fout_by_coeffs @ grad_coeffs_by_xyz
            # Shape (N, 1, 3) tensor of @(out)/@(xyz) applying chain rule again
            grad_fout_by_xyz = torch.zeros(
                (grad_output.shape[0], *_grad_fout_by_xyz.shape[1:]),
                device='cuda', dtype=_grad_fout_by_xyz.dtype)
            grad_fout_by_xyz[mask] = _grad_fout_by_xyz
            grad_coords = grad_output @ grad_fout_by_xyz
        return grad_coords, None, None, None, grad_feats, None

def unbatched_interpolate_trilinear(coords, pidx, point_hierarchy, trinkets, feats, level):
    r"""Performs trilinear interpolation on a SPC feature grid.

    Args:
        coords (torch.FloatTensor): 3D coordinates of shape
                                    :math:`(\text{num_coords}, \text{num_samples}, 3)`
                                    in normalized space [-1, 1]. ``num_samples`` indicates the number of
                                    coordinates that are grouped inside the same SPC node for performance
                                    optimization purposes. In many cases the ``pidx`` is
                                    generated from :func:`kaolin.ops.spc.unbatched_query`
                                    and so the ``num_samples`` will be 1.

        pidx (torch.IntTensor): Index to the point hierarchy which contains the voxel
                                which the coords exists in. Tensor of shape
                                :math:`(\text{num_coords})`.
                                This can be computed with :func:`kaolin.ops.spc.unbatched_query`.


        point_hierarchy (torch.ShortTensor or torch.IntTensor):
            The point hierarchy of shape :math:`(\text{num_points}, 3)`.
            See :ref:`point_hierarchies <spc_points>` for a detailed description.

        trinkets (torch.IntTensor): An indirection pointer (in practice, an index) to the feature
                                    tensor of shape :math:`(\text{num_points}, 8)`.

        feats (torch.Tensor): Floating point feature vectors to interpolate of shape
                              :math:`(\text{num_feats}, \text{feature_dim})`.

        level (int): The level of SPC to interpolate on.

    Returns:
        (torch.FloatTensor):
            Interpolated feature vectors of shape :math:`(\text{num_voxels}, \text{num_samples}, \text{feature_dim})`.
    """
    return InterpolateTrilinear.apply(coords, pidx, point_hierarchy, trinkets, feats, level)

def coords_to_trilinear(coords, points, level):
    r"""Calculates the coefficients for trilinear interpolation.

    .. deprecated:: 0.11.0
       This function is deprecated. Use :func:`coords_to_trilinear_coeffs`.

    This calculates coefficients with respect to the dual octree, which represent the corners of the octree
    where the features are stored.

    To interpolate with the coefficients, do:
    ``torch.sum(features * coeffs, dim=-1)``
    with ``features`` of shape :math:`(\text{num_points}, 8)`

    Args:
        coords (torch.FloatTensor): 3D coordinates of shape :math:`(\text{num_coords}, 3)`
                                    in normalized space [-1, 1].
        points (torch.ShortTensor or torch.IntTensor):
            Quantized 3D points (the 0th bit of the voxel x is in),
            of shape :math:`(\text{num_points}, 3)`.
        level (int): The level of SPC to interpolate on.

    Returns:
        (torch.FloatTensor):
            The trilinear interpolation coefficients of shape :math:`(\text{num_points}, 8)`.
    """
    warnings.warn("coords_to_trilinear is deprecated, "
                  "please use kaolin.ops.spc.coords_to_trilinear_coeffs instead",
                  DeprecationWarning, stacklevel=2)
    return coords_to_trilinear_coeffs(coords, points, level)

def coords_to_trilinear_coeffs(coords, points, level):
    r"""Calculates the coefficients for trilinear interpolation.

    This calculates coefficients with respect to the dual octree, which represent the corners of the octree
    where the features are stored.

    To interpolate with the coefficients, do:
    ``torch.sum(features * coeffs, dim=-1)``
    with ``features`` of shape :math:`(\text{num_points}, 8)`

    Args:
        coords (torch.FloatTensor): 3D coordinates of shape :math:`(\text{num_coords}, 3)`
                                    in normalized space [-1, 1].
        points (torch.ShortTensor or torch.IntTensor):
            Quantized 3D points (the 0th bit of the voxel x is in),
            of shape :math:`(\text{num_points}, 3)`.
        level (int): The level of SPC to interpolate on.

    Returns:
        (torch.FloatTensor):
            The trilinear interpolation coefficients of shape :math:`(\text{num_coords}, 8)`.
    """
    shape = list(coords.shape)
    shape[-1] = 8
    points = points.reshape(-1, 3)
    coords = coords.reshape(-1, 3)
    if level > _C.ops.spc.MAX_LEVELS_INT16:
        # the kernel subtracts points from coords_: hand it the in-voxel offsets instead
        coords_ = _local_voxel_coords(coords, points, level)
        points = torch.zeros_like(points)
    else:
        coords_ = (2 ** level) * (coords * 0.5 + 0.5)

    return _C.ops.spc.coords_to_trilinear_cuda(
        coords_.contiguous(), points.contiguous()).reshape(*shape)


def create_dense_spc(level, device):
    """Creates a dense SPC model

    Args:
        level (int): The level at which the octree will be initialized to.
        device (torch.device): Torch device to keep the spc octree

    Returns:
        (torch.ByteTensor): the octree tensor
    """
    lengths = torch.tensor([sum(8 ** l for l in range(level))], dtype=torch.int32)
    octree = torch.full((lengths,), 255, device=device, dtype=torch.uint8)
    return octree, lengths

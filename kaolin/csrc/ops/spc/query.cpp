// Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//    http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/ATen.h>

#include "../../check.h"
#include "../../spc_math.h"

namespace kaolin {

#ifdef WITH_CUDA

void query_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level);

void query_multiscale_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level);

void query_cuda_impl_empty(
    at::Tensor octree,
    at::Tensor empty,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level);

void query_adaptive_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query,
    at::Tensor query_levels,
    at::Tensor pidx);

#endif // WITH_CUDA

at::Tensor query_cuda(   
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level) {
#ifdef WITH_CUDA
  at::TensorArg octree_arg{octree, "octree", 1};
  at::TensorArg prefix_sum_arg{prefix_sum, "prefix_sum", 2};
  at::TensorArg query_coords_arg{query_coords, "query_coords", 3};
  at::checkAllSameGPU(__func__, {octree_arg, prefix_sum_arg, query_coords_arg});
  at::checkAllContiguous(__func__,  {octree_arg, prefix_sum_arg, query_coords_arg});
  at::checkScalarType(__func__, octree_arg, at::kByte);
  at::checkScalarType(__func__, prefix_sum_arg, at::kInt);
  at::checkScalarTypes(__func__, query_coords_arg, {at::kHalf, at::kFloat, at::kDouble});

  int num_query = query_coords.size(0);
  at::Tensor pidx = at::full({ num_query }, -1, octree.options().dtype(at::kInt));
  if (octree.numel() > 0 && num_query > 0)  // a zero-block launch is an error
    query_cuda_impl(octree, prefix_sum, query_coords, pidx, target_level);
  return pidx;
#else
  KAOLIN_NO_CUDA_ERROR(__func__);
#endif  // WITH_CUDA

}

at::Tensor query_multiscale_cuda(   
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level) {
#ifdef WITH_CUDA
  at::TensorArg octree_arg{octree, "octree", 1};
  at::TensorArg prefix_sum_arg{prefix_sum, "prefix_sum", 2};
  at::TensorArg query_coords_arg{query_coords, "query_coords", 3};
  at::checkAllSameGPU(__func__, {octree_arg, prefix_sum_arg, query_coords_arg});
  at::checkAllContiguous(__func__,  {octree_arg, prefix_sum_arg, query_coords_arg});
  at::checkScalarType(__func__, octree_arg, at::kByte);
  at::checkScalarType(__func__, prefix_sum_arg, at::kInt);
  at::checkScalarTypes(__func__, query_coords_arg, {at::kHalf, at::kFloat, at::kDouble});

  int num_query = query_coords.size(0);
  at::Tensor pidx = at::full({ num_query, target_level + 1 }, -1, octree.options().dtype(at::kInt));
  if (octree.numel() > 0 && num_query > 0)  // a zero-block launch is an error
    query_multiscale_cuda_impl(octree, prefix_sum, query_coords, pidx, target_level);
  return pidx;
#else
  KAOLIN_NO_CUDA_ERROR(__func__);
#endif  // WITH_CUDA

}

// empty version
at::Tensor query_cuda_empty(
    at::Tensor octree,
    at::Tensor empty,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level) {
#ifdef WITH_CUDA
  at::TensorArg octree_arg{octree, "octree", 1};
  at::TensorArg empty_arg{empty, "empty", 2};
  at::TensorArg prefix_sum_arg{prefix_sum, "prefix_sum", 3};
  at::TensorArg query_coords_arg{query_coords, "query_coords", 4};
  at::checkAllSameGPU(__func__, {octree_arg, empty_arg, prefix_sum_arg, query_coords_arg});
  at::checkAllContiguous(__func__,  {octree_arg, empty_arg, prefix_sum_arg, query_coords_arg});
  at::checkScalarType(__func__, octree_arg, at::kByte);
  at::checkScalarType(__func__, empty_arg, at::kByte);
  at::checkScalarType(__func__, prefix_sum_arg, at::kInt);
  at::checkScalarTypes(__func__, query_coords_arg, {at::kHalf, at::kFloat, at::kDouble});

  int num_query = query_coords.size(0);
  at::Tensor pidx = at::full({ num_query }, -1, octree.options().dtype(at::kInt));
  if (octree.numel() > 0 && num_query > 0)  // a zero-block launch is an error
    query_cuda_impl_empty(octree, empty, prefix_sum, query_coords, pidx, target_level);
  return pidx;
#else
  KAOLIN_NO_CUDA_ERROR(__func__);
#endif  // WITH_CUDA

}

// adaptive version: per-query level, integer point or morton-code input
at::Tensor query_adaptive_cuda(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query,
    at::Tensor query_levels) {
#ifdef WITH_CUDA
  at::TensorArg octree_arg{octree, "octree", 1};
  at::TensorArg prefix_sum_arg{prefix_sum, "prefix_sum", 2};
  at::TensorArg query_arg{query, "query", 3};
  at::TensorArg query_levels_arg{query_levels, "query_levels", 4};
  at::checkAllSameGPU(__func__, {octree_arg, prefix_sum_arg, query_arg, query_levels_arg});
  at::checkAllContiguous(__func__,  {octree_arg, prefix_sum_arg, query_arg, query_levels_arg});
  at::checkScalarType(__func__, octree_arg, at::kByte);
  at::checkScalarType(__func__, prefix_sum_arg, at::kInt);
  at::checkScalarTypes(__func__, query_arg, {at::kShort, at::kInt, at::kLong});
  at::checkScalarType(__func__, query_levels_arg, at::kByte);
  // the dtype selects the form: int16/int32 points (N, 3) or int64 morton codes (N)
  if (query.scalar_type() == at::kLong) {
    TORCH_CHECK(query.dim() == 1, "unbatched_query_adaptive: morton-code queries (int64) "
                "must be of shape (num_query), got ", query.sizes());
  } else {
    TORCH_CHECK(query.dim() == 2 && query.size(1) == 3, "unbatched_query_adaptive: point "
                "queries (int16/int32) must be of shape (num_query, 3), got ", query.sizes());
  }
  int64_t num_query = query.size(0);
  TORCH_CHECK(query_levels.dim() == 1 && query_levels.size(0) == num_query,
              "unbatched_query_adaptive: query_levels must be of shape (", num_query,
              "), got ", query_levels.sizes());
  at::Tensor pidx = at::full({ num_query }, -1, octree.options().dtype(at::kLong));
  if (octree.numel() > 0 && num_query > 0)  // a zero-block launch is an error
    query_adaptive_cuda_impl(octree, prefix_sum, query, query_levels, pidx);
  return pidx;
#else
  KAOLIN_NO_CUDA_ERROR(__func__);
#endif  // WITH_CUDA

}

} // namespace kaolin


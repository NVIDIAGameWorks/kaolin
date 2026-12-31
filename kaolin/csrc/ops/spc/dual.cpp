// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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
#ifdef WITH_CUDA
#include "../../spc_math.h"
#endif

namespace kaolin {

#ifdef WITH_CUDA

at::Tensor make_dual_octree_cuda_impl(
    at::Tensor octree,
    at::Tensor pyramid,
    at::Tensor exsum);

#endif // WITH_CUDA

// Builds the dual octree (the octree whose nodes are the corners of the primal
// voxels) of `octree`, on the GPU. The result is one level deeper than the input
// and returned as a packed byte octree, like the input. `pyramid` is the CPU
// pyramid for one octree (shape (2, max_level + 2)); `exsum` is the inclusive
// prefix sum from scan_octrees.
at::Tensor make_dual_octree_cuda(
    at::Tensor octree,
    at::Tensor pyramid,
    at::Tensor exsum) {
#ifdef WITH_CUDA
  at::TensorArg octree_arg{octree, "octree", 1};
  at::TensorArg exsum_arg{exsum, "exsum", 3};
  at::checkAllSameGPU(__func__, {octree_arg, exsum_arg});
  at::checkAllContiguous(__func__, {octree_arg, exsum_arg});
  at::checkScalarType(__func__, octree_arg, at::kByte);
  at::checkScalarType(__func__, exsum_arg, at::kInt);
  // Only the pyramid's shape is used (it gives the level count), not its data.
  at::TensorArg pyramid_arg{pyramid, "pyramid", 2};
  at::checkScalarType(__func__, pyramid_arg, at::kInt);
  TORCH_CHECK(pyramid.dim() == 2 && pyramid.size(0) == 2 && pyramid.size(1) >= 2,
              "make_dual_octree: pyramid must be of shape (2, max_level + 2) for one octree, "
              "got ", pyramid.sizes());
  // The dual of a level-L octree has L+1 levels (its corners need L+1 bits).
  const int64_t level = pyramid.size(1) - 2;
  TORCH_CHECK(level + 1 <= KAOLIN_SPC_MAX_LEVELS_INT32,
              "make_dual_octree: the dual of a level-", level, " octree has ", level + 1,
              " levels, above the maximum of ", KAOLIN_SPC_MAX_LEVELS_INT32);

  return make_dual_octree_cuda_impl(octree, pyramid, exsum);
#else
  KAOLIN_NO_CUDA_ERROR(__func__);
#endif  // WITH_CUDA
}

}  // namespace kaolin

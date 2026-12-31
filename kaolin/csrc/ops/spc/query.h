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

#ifndef KAOLIN_OPS_SPC_QUERY_H_
#define KAOLIN_OPS_SPC_QUERY_H_

#ifdef WITH_CUDA
#include "../../spc_math.h"
#endif

#include <ATen/ATen.h>

namespace kaolin {

at::Tensor query_cuda(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level);

at::Tensor query_multiscale_cuda(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level);

at::Tensor query_cuda_empty(
    at::Tensor octree,
    at::Tensor empty,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    uint32_t target_level);

at::Tensor query_adaptive_cuda(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query,
    at::Tensor query_levels);

}


// namespace kaolin

#endif // KAOLIN_OPS_SPC_QUERY_H_


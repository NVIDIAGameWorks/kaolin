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


#include <cub/device/device_scan.cuh>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include "../../spc_math.h"
#include "../../spc_utils.cuh"
#include "../../utils.h"

namespace kaolin {

// The float-query kernels quantize to int3 whatever the octree depth: wide enough for any
// level, and out-of-range coordinates stay out of range instead of saturating onto a voxel.
template<typename scalar_t>
__global__ void query_cuda_kernel(
    const scalar_t* query_coords, // sample locations [n, 3]
    const int32_t* prefix_sum,
    const uchar* octree,
    const uint32_t level,
    int32_t* pidx,
    const int64_t n
) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int stride = blockDim.x*gridDim.x;
    if (idx > n) return;
        
    float resolution = 0.5f*exp2f(static_cast<float>(level));

    for (int i=idx; i<n; i+=stride) {
        int3 point = make_point_data<int3>(
            floor(resolution * (query_coords[i*3 + 0] + 1.0f)),
            floor(resolution * (query_coords[i*3 + 1] + 1.0f)),
            floor(resolution * (query_coords[i*3 + 2] + 1.0f))
        );
        pidx[i] = identify(point, level, prefix_sum, octree);
    }
}

template<typename scalar_t>
__global__ void query_multiscale_cuda_kernel(
    const scalar_t* query_coords, // sample locations [n, 3]
    const int32_t* prefix_sum,
    const uchar* octree,
    const uint32_t level,
    int32_t* pidx,
    const int64_t n
) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int stride = blockDim.x*gridDim.x;
    if (idx > n) return;
    
    int32_t resolution = 1 << level;

    for (int i=idx; i<n; i+=stride) {
        int3 point = make_point_data<int3>(
            resolution * (query_coords[i*3 + 0] * 0.5 + 0.5),
            resolution * (query_coords[i*3 + 1] * 0.5 + 0.5),
            resolution * (query_coords[i*3 + 2] * 0.5 + 0.5)
        );
        identify_multiscale(point, level, prefix_sum, octree, pidx + (i*(level+1)));
    }
}

void query_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level) {

    int32_t num_query = query_coords.size(0);
    
    const int threads = 256;
    const int blocks = (num_query + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query_coords.scalar_type(), "query_cuda", ([&] {
        const at::cuda::OptionalCUDAGuard device_guard(at::device_of(pidx));
        auto stream = at::cuda::getCurrentCUDAStream();
        query_cuda_kernel<<<blocks, threads, 0, stream>>>(
            query_coords.data_ptr<scalar_t>(),
            prefix_sum.data_ptr<int>(),
            octree.data_ptr<uchar>(),
            target_level,
            pidx.data_ptr<int>(),
            num_query
        );
    }));
}

void query_multiscale_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level) {

    int32_t num_query = query_coords.size(0);
    
    const int threads = 256;
    const int blocks = (num_query + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query_coords.scalar_type(), "query_multiscale_cuda", ([&] {
        const at::cuda::OptionalCUDAGuard device_guard(at::device_of(pidx));
        auto stream = at::cuda::getCurrentCUDAStream();
        query_multiscale_cuda_kernel<<<blocks, threads, 0, stream>>>(
            query_coords.data_ptr<scalar_t>(),
            prefix_sum.data_ptr<int>(),
            octree.data_ptr<uchar>(),
            target_level,
            pidx.data_ptr<int>(),
            num_query
        );
    }));
}


template<typename scalar_t>
__global__ void query_cuda_kernel_empty(
    const scalar_t* query_coords, // sample locations [n, 3]
    const int32_t* prefix_sum,
    const uchar* octree,
    const uchar* empty,
    const uint32_t level,
    int32_t* pidx,
    const int64_t n
) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int stride = blockDim.x*gridDim.x;
    if (idx > n) return;

    int32_t resolution = 1 << level;

    for (int i=idx; i<n; i+=stride) {
        int3 point = make_point_data<int3>(
            floor(resolution * (query_coords[i*3 + 0] * 0.5 + 0.5)),
            floor(resolution * (query_coords[i*3 + 1] * 0.5 + 0.5)),
            floor(resolution * (query_coords[i*3 + 2] * 0.5 + 0.5))
        );
        pidx[i] = identify(point, level, prefix_sum, octree, empty);
    }
}

void query_cuda_impl_empty(
    at::Tensor octree,
    at::Tensor empty,
    at::Tensor prefix_sum,
    at::Tensor query_coords,
    at::Tensor pidx,
    uint32_t target_level) {

    int32_t num_query = query_coords.size(0);

    const int threads = 256;
    const int blocks = (num_query + threads - 1) / threads;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query_coords.scalar_type(), "query_cuda", ([&] {
        const at::cuda::OptionalCUDAGuard device_guard(at::device_of(pidx));
        auto stream = at::cuda::getCurrentCUDAStream();
        query_cuda_kernel_empty<<<blocks, threads, 0, stream>>>(
            query_coords.data_ptr<scalar_t>(),
            prefix_sum.data_ptr<int>(),
            octree.data_ptr<uchar>(),
            empty.data_ptr<uchar>(),
            target_level,
            pidx.data_ptr<int>(),
            num_query
        );
    }));
}

// Adaptive query: each query is resolved at its own level (query_levels), given
// either as integer octree points (short3 / int3) or as packed morton codes. Returns
// the index into the point hierarchy, or -1 if the node does not exist.
template<typename point_t>
__global__ void query_points_adaptive_cuda_kernel(
    const point_t* query_points,
    const uint8_t* query_levels,
    const int32_t* prefix_sum,
    const uchar* octree,
    int64_t* pidx,
    const int64_t n,
    const int32_t max_ord
) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int stride = blockDim.x*gridDim.x;
    for (int64_t i=idx; i<n; i+=stride) {
        // no octree is deeper than KAOLIN_SPC_MAX_LEVELS_INT32 (and deeper shifts would be UB)
        const uint32_t level = query_levels[i];
        pidx[i] = level > KAOLIN_SPC_MAX_LEVELS_INT32 ? -1 :
            identify(query_points[i], level, prefix_sum, octree, max_ord);
    }
}

__global__ void query_mortons_adaptive_cuda_kernel(
    const morton_code* query_mortons,
    const uint8_t* query_levels,
    const int32_t* prefix_sum,
    const uchar* octree,
    int64_t* pidx,
    const int64_t n,
    const int32_t max_ord
) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int stride = blockDim.x*gridDim.x;
    for (int64_t i=idx; i<n; i+=stride) {
        const uint32_t level = query_levels[i];
        pidx[i] = level > KAOLIN_SPC_MAX_LEVELS_INT32 ? -1 :
            identify(query_mortons[i], level, prefix_sum, octree, max_ord);
    }
}

void query_adaptive_cuda_impl(
    at::Tensor octree,
    at::Tensor prefix_sum,
    at::Tensor query,
    at::Tensor query_levels,
    at::Tensor pidx) {

    int64_t num_query = query.size(0);
    // Bound the descent by the number of octree bytes so queries at a level deeper than
    // the octree (e.g. adaptive subdivision lookups) return -1 instead of reading OOB.
    const int32_t max_ord = (int32_t)octree.size(0);

    const int threads = 256;
    const int blocks = (num_query + threads - 1) / threads;
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(pidx));
    auto stream = at::cuda::getCurrentCUDAStream();

    if (query.scalar_type() != at::kLong) {  // integer points [n, 3]
        KAOLIN_DISPATCH_POINT_TYPES(query.scalar_type(), point_t, "query_adaptive_cuda", [&] {
            query_points_adaptive_cuda_kernel<<<blocks, threads, 0, stream>>>(
                reinterpret_cast<point_t*>(query.data_ptr()),
                query_levels.data_ptr<uint8_t>(),
                prefix_sum.data_ptr<int>(),
                octree.data_ptr<uchar>(),
                pidx.data_ptr<int64_t>(),
                num_query,
                max_ord
            );
        });
    } else {  // packed morton codes [n] (at::kLong)
        query_mortons_adaptive_cuda_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<morton_code*>(query.data_ptr<int64_t>()),
            query_levels.data_ptr<uint8_t>(),
            prefix_sum.data_ptr<int>(),
            octree.data_ptr<uchar>(),
            pidx.data_ptr<int64_t>(),
            num_query,
            max_ord
        );
    }
}

}  // namespace kaolin

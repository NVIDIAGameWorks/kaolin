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

#define CUB_NS_PREFIX namespace kaolin {
#define CUB_NS_POSTFIX }
#define CUB_NS_QUALIFIER ::kaolin::cub

#include <stdio.h>
#include <vector>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#define CUB_STDERR
#include <cub/device/device_scan.cuh>

#include "../../spc_math.h"
#include "../../spc_utils.cuh"

namespace kaolin {

#define DUAL_NUM_THREADS 256

// A dual node (a corner of the primal grid) is occupied at level `level` if any of
// the (up to 8) primal voxels incident to that corner exists. The corner's morton
// code is converted to a point, and each incident voxel is looked up with identify().
// Points are int3 so corners of primal levels up to 20 (dual level 21) fit.
__global__ void dual_decide_cuda_kernel(
    const uint32_t num,
    const morton_code* __restrict__ nuggets_in,
    const uint8_t* __restrict__ octree,
    const int32_t* __restrict__ exsum,
    const uint32_t level,
    uint32_t* info)
{
    uint32_t tidx = blockDim.x * blockIdx.x + threadIdx.x;

    if (tidx < num)
    {
        int3 p = to_point<int3>(nuggets_in[tidx]);

        uint32_t out = 0;
        for (int j = 0; j < 8; ++j) {
            int3 q = make_point_data<int3>(
                p.x - ((j & 4) >> 2),
                p.y - ((j & 2) >> 1),
                p.z - ((j & 1) >> 0));

            if (identify(q, level, exsum, octree) != -1)
            {
                out = 1;
                break;
            }
        }

        info[tidx] = out;
    }
}

__global__ void dual_subdivide_cuda_kernel(
    const uint32_t num,
    const morton_code* __restrict__ nuggets_in,
    morton_code* __restrict__ nuggets_out,
    const uint32_t* __restrict__ info,
    const uint32_t* __restrict__ prefix_sum)
{
    uint32_t tidx = blockDim.x * blockIdx.x + threadIdx.x;

    if (tidx < num && info[tidx])
    {
        morton_code m = nuggets_in[tidx] << 3;
        uint32_t base_idx = tidx == 0 ? 0 : prefix_sum[tidx - 1];
        for (int j = 0; j < 8; ++j)
        {
            nuggets_out[8 * base_idx + j] = m + j;
        }
    }
}

__global__ void dual_write_node_data(
  const uint32_t num_nodes,
  const uint32_t* info,
  uint8_t* octree)
{
  int tidx = blockDim.x * blockIdx.x + threadIdx.x;

  if (tidx < num_nodes)
  {
    uint8_t code = 0;
    for (int k = 0; k < 8; k++)
        if (info[8 * tidx + k] == 1)
            code |= 0x1 << k;

    octree[tidx] = code;
  }
}

at::Tensor make_dual_octree_cuda_impl(
    at::Tensor octree,
    at::Tensor pyramid,
    at::Tensor exsum)
{
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(octree));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // only the pyramid's shape is used: the primal octree's level count
    const uint32_t level = pyramid.size(1) - 2;

    at::Tensor info = at::empty({0}, octree.options().dtype(at::kInt));
    at::Tensor prefix_sum = at::empty({0}, octree.options().dtype(at::kInt));
    at::Tensor temp_storage = at::empty({0}, octree.options().dtype(at::kByte));

    // local GPU storage; nuggets are morton codes of dual-node candidates
    at::Tensor nuggets[2];
    nuggets[0] = at::arange(64, octree.options().dtype(at::kLong));
    nuggets[1] = at::empty({0}, octree.options().dtype(at::kLong));

    // one byte tensor per dual octree level (the final size isn't known a priori)
    std::vector<at::Tensor> olevels;
    olevels.reserve(level + 1);
    // level zero is always full - by construction
    olevels.push_back(at::full({1}, 255, octree.options().dtype(at::kByte)));

    uint32_t num = 64;
    uint32_t curr_buf = 0;
    for (uint32_t l = 1; l <= level; l++)
    {
        info.resize_(num);
        prefix_sum.resize_(num);
        uint32_t* d_info = reinterpret_cast<uint32_t*>(info.data_ptr<int>());
        uint32_t* d_prefix_sum = reinterpret_cast<uint32_t*>(prefix_sum.data_ptr<int>());
        const uint32_t blocks = (num + DUAL_NUM_THREADS - 1) / DUAL_NUM_THREADS;

        dual_decide_cuda_kernel<<<blocks, DUAL_NUM_THREADS, 0, stream>>>(
            num,
            static_cast<morton_code*>(nuggets[curr_buf].data_ptr()),
            octree.data_ptr<uint8_t>(),
            exsum.data_ptr<int>(),
            l,
            d_info);

        const uint32_t num_nodes = num >> 3;
        at::Tensor bytes = at::empty({num_nodes}, octree.options().dtype(at::kByte));
        dual_write_node_data<<<blocks, DUAL_NUM_THREADS, 0, stream>>>(
            num_nodes, d_info, bytes.data_ptr<uint8_t>());
        olevels.push_back(bytes);

        if (l == level)
            break;  // the final level's nodes are written; there is nothing to subdivide

        // local compaction prefix sum of the occupied candidates
        uint64_t temp_storage_bytes = get_cub_storage_bytes(
            NULL, d_info, d_prefix_sum, num, stream);
        temp_storage.resize_({(int64_t)temp_storage_bytes});
        AT_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            (void*)temp_storage.data_ptr<uint8_t>(), temp_storage_bytes,
            d_info, d_prefix_sum, num, stream));
        uint32_t cnt = 0;
        AT_CUDA_CHECK(cudaMemcpyAsync(&cnt, d_prefix_sum + num - 1, sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, stream));
        AT_CUDA_CHECK(cudaStreamSynchronize(stream));

        if (cnt == 0)
            break;  // nothing occupied: no deeper levels (not reached from a valid octree)

        const uint32_t next_buf = (curr_buf + 1) % 2;
        nuggets[next_buf].resize_(8 * cnt);
        dual_subdivide_cuda_kernel<<<blocks, DUAL_NUM_THREADS, 0, stream>>>(
            num,
            static_cast<morton_code*>(nuggets[curr_buf].data_ptr()),
            static_cast<morton_code*>(nuggets[next_buf].data_ptr()),
            d_info,
            d_prefix_sum);

        curr_buf = next_buf;
        num = 8 * cnt;
    }
    AT_CUDA_CHECK(cudaGetLastError());

    // concatenate the levels into one octree (on the current stream)
    return at::cat(olevels);
}

}  // namespace kaolin

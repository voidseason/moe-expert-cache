#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define MOE_HOST_DEVICE __host__ __device__
#else
#define MOE_HOST_DEVICE
#endif


namespace moe_cache::bench {
    // 一个权重元素使用 32 位无符号整数。
    using Word = std::uint32_t;

    // CPU 和 GPU 使用相同的规则处理一个元素
    MOE_HOST_DEVICE Word compute_word(Word value, int rounds)
    {
        for (int i = 0; i < rounds; ++i)
            value = value * 2u + 1u;
        return value;
    }

    // CPU版本
    // weights 指向 CPU 内存中的权重。
    // count   是权重元素个数。
    // rounds  是每个元素额外计算的轮数。
    Word reference_checksum(const Word* weights, std::size_t count, int rounds)
    {
        Word sum = 0;
        for (std::size_t i = 0; i < count; ++i) {
            sum += compute_word(weights[i] + static_cast<Word>(i), rounds);
        }
        return sum;
    }
#ifdef __CUDACC__
    // GPU版本(单线程遍历所有权重)
    // weights 指向 GPU 显存中的权重。
    // result  指向 GPU 显存中本次访问的结果位置。

    __global__ void checksum_expert(const Word* weight,std::size_t count,int round,Word* result)
    {
        if(blockIdx.x!=0||threadIdx.x!=0) return;

        Word sum = 0;
        for (std::size_t i = 0; i < count; ++i) {
            sum += compute_word(weight[i] + static_cast<Word>(i), round);
        }
        *result = sum;
    }

    // Day 11 补充实验：每个线程跨步读取，再把每个块的部分和累加到本次访问的结果。
    // 与 CPU 一样按 uint32_t 自然溢出，改变加法顺序不改变最终值。
    constexpr int checksum_threads = 256;
    __global__ void parallel_checksum(const Word* weights, std::size_t count,
                                      int rounds, Word* result)
    {
        __shared__ Word sums[checksum_threads];
        const unsigned tid = threadIdx.x;
        const std::size_t stride = blockDim.x * gridDim.x;
        Word sum = 0;
        for (std::size_t i = blockIdx.x * blockDim.x + tid; i < count; i += stride)
            sum += compute_word(weights[i] + static_cast<Word>(i), rounds);

        // 没有分到元素的线程也要参与同步，贡献值为 0。
        sums[tid] = sum;
        for (unsigned half = checksum_threads / 2; half > 0; half /= 2)
        {
            __syncthreads();
            if (tid < half)
                sums[tid] += sums[tid + half];
        }
        if (tid == 0)
            atomicAdd(result, sums[0]);
    }
#endif
} // namespace moe_cache::bench
#undef MOE_HOST_DEVICE


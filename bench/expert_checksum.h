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
#endif
} // namespace moe_cache::bench
#undef MOE_HOST_DEVICE


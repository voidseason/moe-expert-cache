#include "moe_cache/trace.h"
#include "moe_cache/expert_cache.h"
#include "moe_cache/async_loader.h"
#include "moe_cache/types.h"
#include "expert_checksum.h"
#include "bench_args.h"

#include <cuda_runtime.h>
#include <iostream>
#include <unordered_map>
#include <cstdint>
#include <random>

int main(int argc,char *argv[])
{

    if(argc!=6)
    {
        std::cerr << "Usage: " << "pipline_bench <trace_file> <gpu_slots> <cache_policy> <cuda_compute_mode> <stageing_slots>" << std::endl;
        return 1;
    }
    std::string trace_file = argv[1];
    std::size_t gpu_slots = 0;
    std::size_t staging_slots = 0;
    try
    {
        // 槽位数必须是完整的正整数，拒绝负数、零、溢出和多余字符。
        gpu_slots = positive_arg(argv[2], "gpu_slots");
        staging_slots = positive_arg(argv[5], "staging_slots");
    }
    catch (const std::invalid_argument& error)
    {
        std::cerr << "参数错误: " << error.what() << std::endl;
        return 1;
    }
    moe_cache::Policy cache_policy = static_cast<moe_cache::Policy>(std::stoi(argv[3]));
    moe_cache::TransferMode cuda_compute_mode = static_cast<moe_cache::TransferMode>(std::stoi(argv[4]));
    const int rounds = 2;

    // 1.读取轨迹
    auto trace = moe_cache::read_trace(trace_file);

    // 2.准备模拟权重和参考值

    // 假设每个专家有 4 个 uint32_t 权重
    const std::size_t words_per_expert = 4;
    std::unordered_map<
        moe_cache::ExpertKey,
        std::vector<std::uint32_t>,
        moe_cache::ExpertHash>weight_map;

    // 生成随机数种子
    std::mt19937 generator(42);
    // 生成随机数
    std::uniform_int_distribution<std::uint32_t> distribution(1, 100);   
    for(auto& key:trace)
    {
        // 如果 key 已经存在，就跳过，继续使用之前的权重。
        if (weight_map.find(key) != weight_map.end())
        {
            continue;
        }
        
        std::vector<std::uint32_t> weights(words_per_expert);
        for (auto& weight : weights)
        {
            weight = distribution(generator);
        }
        weight_map.emplace(key, std::move(weights));
    }


    // 3.逐条访问并提交GPU
    moe_cache::AsyncLoader loader(gpu_slots, words_per_expert * sizeof(std::uint32_t), staging_slots, cuda_compute_mode);
    moe_cache::ExpertCache cache(gpu_slots,cache_policy);

    // 为每次访问准备一个 uint32_t 结果位置。
    moe_cache::DeviceBuffer output(
        trace.size() * sizeof(std::uint32_t));
    // 得到指向 GPU 结果数组的指针。
    auto *device_results = static_cast<std::uint32_t *>(output.data());

    // 4.提交GPU
    for(std::size_t i =0; i<trace.size(); ++i)
    {
        const auto& key = trace[i];
        moe_cache::Access access = cache.access(key);
        if(!access.hit)
        {
            loader.load(access.slot,weight_map.at(key).data());
        }
        const std::uint32_t *device = static_cast<const std::uint32_t*>(loader.wait_ready(access.slot));
        moe_cache::check_cuda(cudaGetLastError(), "launch checksum");
        moe_cache::bench::checksum_expert<<<1, 1, 0, loader.compute_stream()>>>(device, words_per_expert, rounds, device_results+i);
        loader.mark_used(access.slot);
    }

    // 5.CPU计算参考值
    std::unordered_map<
        moe_cache::ExpertKey,
        std::uint32_t,
        moe_cache::ExpertHash>
        expected;

    for (const auto &item : weight_map)
    {
        const auto &key = item.first;
        const auto &weights = item.second;
        // 用 weights.data()、weights.size() 和 rounds
        // 计算这个专家的 CPU 参考值，然后保存到 expected。
        expected[key] = moe_cache::bench::reference_checksum(weights.data(), weights.size(), rounds);
    }

    loader.synchronize();

    std::vector<std::uint32_t> results(trace.size());
    moe_cache::check_cuda(cudaMemcpy(results.data(), device_results, trace.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "copy checksum results to host");
    ;

    // 6.验证结果
    for (std::size_t i =0; i<trace.size(); ++i)
    {
        const auto &key = trace[i];
        const auto &expected_value = expected.at(key);
        const auto &result = results[i];
        if (result != expected_value)
        {
            std::cerr << "Error: Expected " << expected_value << " but got " << result << std::endl;
            return 1;
        }
    }
    std::cout << "All results match." << std::endl;
}

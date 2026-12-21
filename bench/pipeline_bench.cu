#include "moe_cache/trace.h"
#include "moe_cache/expert_cache.h"
#include "moe_cache/async_loader.h"
#include "moe_cache/types.h"
#include "expert_checksum.h"
#include "bench_args.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// 每个专家对应一份保存在 CPU 内存中的模拟权重
using WeightMap = std::unordered_map<
    moe_cache::ExpertKey,
    std::vector<std::uint32_t>,
    moe_cache::ExpertHash>;

// 每个专家对应一个由 CPU 算出的参考校验值
using ExpectedMap = std::unordered_map<
    moe_cache::ExpertKey,
    std::uint32_t,
    moe_cache::ExpertHash>;

// 保存一轮实验的校验状态和统计结果。
struct RunResult
{
    bool passed;
    moe_cache::Stats stats;
    std::size_t h2d_bytes;
    double elapsed_ms;
};

// 运行一轮实验。校验失败时保留本轮统计，调用方决定如何处理。
RunResult run_once(
    const std::vector<moe_cache::ExpertKey> &trace,
    const WeightMap &weight_map,
    const ExpectedMap &expected,
    std::size_t gpu_slots,
    std::size_t staging_slots,
    moe_cache::Policy cache_policy,
    moe_cache::TransferMode cuda_compute_mode,
    std::size_t words_per_expert,
    int rounds, unsigned blocks)
{
    // 计算每个专家权重块的字节数，并检查乘法溢出
    const std::size_t block_bytes = byte_count(words_per_expert,sizeof(std::uint32_t));

    // 每一轮都创建新的加载器和缓存，保证从空缓存开始
    moe_cache::AsyncLoader loader(gpu_slots,block_bytes,staging_slots,cuda_compute_mode);

    moe_cache::ExpertCache cache(gpu_slots, cache_policy);

    // 每次访问对应一个 uint32_t 结果
    const std::size_t output_bytes = byte_count(trace.size(),sizeof(std::uint32_t));

    moe_cache::DeviceBuffer output(output_bytes);

    auto *device_results = static_cast<std::uint32_t *>(output.data());
    // 并行版用 atomicAdd 合并各块，每轮在计时前把所有访问的初值设为 0。
    if (blocks)
    {
        moe_cache::check_cuda(cudaMemsetAsync(device_results, 0, output_bytes,
                                               loader.compute_stream()), "zero checksums");
        loader.synchronize();
    }

    // 统计从空缓存开始的这一轮访问。
    moe_cache::Stats stats;

    // 计时包含缓存查询、工作提交和等待 GPU 完成。
    const auto begin = std::chrono::steady_clock::now();

    // 按轨迹顺序提交本轮 GPU 工作
    for (std::size_t i = 0; i < trace.size(); ++i)
    {
        const auto &key = trace[i];

        // 缓存返回专家对应的槽位和本次访问是否命中
        const moe_cache::Access access = cache.access(key);
        stats.record(access);

        if (!access.hit)
        {
            // 未命中时，从 CPU 权重区向对应 GPU 槽位提交拷贝
            const auto &weights = weight_map.at(key);
            loader.load(access.slot, weights.data());
        }

        // 双流模式下，在计算流中安排等待权重拷贝完成
        const auto *device_weights =
            static_cast<const std::uint32_t *>(
                loader.wait_ready(access.slot));

        // 无论缓存是否命中，每次访问都提交一次校验计算。
        if (blocks)
            moe_cache::bench::parallel_checksum<<<blocks, moe_cache::bench::checksum_threads,
                0, loader.compute_stream()>>>(device_weights, words_per_expert, rounds, device_results + i);
        else
            moe_cache::bench::checksum_expert<<<1,1,0,loader.compute_stream()>>>(device_weights,words_per_expert,rounds,device_results + i);

        // 检查本次核函数启动是否出错。
        moe_cache::check_cuda(
            cudaGetLastError(),
            "launch checksum");

        // 在这次计算之后记录 consumed 事件
        loader.mark_used(access.slot);
    }

    // 等待本轮已提交的拷贝和计算完成
    loader.synchronize();

    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();

    // 每次未命中上传一个完整权重块。
    // 未命中次数不超过 trace.size()，因此可安全转换为 size_t。
    const std::size_t h2d_bytes =
        byte_count(static_cast<std::size_t>(stats.misses), block_bytes);

    // 将 GPU 每次访问的校验结果复制回 CPU
    std::vector<std::uint32_t> results(trace.size());

    moe_cache::check_cuda(cudaMemcpy(results.data(),device_results,output_bytes,cudaMemcpyDeviceToHost),"copy checksum results to host");

    // 根据每次访问的专家键，找到对应的 CPU 参考值
    for (std::size_t i = 0; i < trace.size(); ++i)
    {
        const auto &key = trace[i];

        const std::uint32_t expected_value = expected.at(key);
        const std::uint32_t actual_value = results[i];

        if (actual_value != expected_value)
        {
            std::cerr
                << "第 " << (i + 1) << " 次访问校验失败"
                << "，layer = " << key.layer
                << "，expert = " << key.expert
                << "，预期 = " << expected_value
                << "，实际 = " << actual_value
                << '\n';

            return {false, stats, h2d_bytes, elapsed_ms};
        }
    }

    return {true, stats, h2d_bytes, elapsed_ms};
}

int main(int argc, char *argv[])
{
    if (argc != 7 && argc != 8)
    {
        std::cerr
            << "Usage: " << argv[0]
            << " <trace_file> <gpu_slots> <cache_policy>"
            << " <cuda_compute_mode> <staging_slots> <block_bytes> [checksum_blocks]\n"
            << "  checksum_blocks: 0 = single thread, 1..4096 = parallel, with warmup\n"
            << "  cache_policy:      0 = none, 1 = lru, 2 = lfu\n"
            << "  cuda_compute_mode: 0 = serial, 1 = overlap, 2 = both\n"
            << "  gpu_slots and staging_slots must be positive integers.\n"
            << "  block_bytes must be a positive multiple of 4.\n"
            << "Example: " << argv[0]
            << " data/sample.csv 2 1 2 1 65536\n";

        return 1;
    }

    try
    {
        // 1. 解析命令行参数
        const std::string trace_file = argv[1];
        // 省略最后一项时保持原有计时行为和 14 列 CSV。
        const bool experiment = argc == 8;
        const auto blocks = experiment && std::string(argv[7]) != "0"
            ? positive_arg(argv[7], "checksum_blocks") : 0;
        if (blocks > 4096)
            throw std::invalid_argument("checksum_blocks 不能超过 4096");

        const std::size_t gpu_slots =
            positive_arg(argv[2], "gpu_slots");

        const std::size_t staging_slots =
            positive_arg(argv[5], "staging_slots");

        // 一个权重元素是 uint32_t，因此每块必须由完整元素组成。
        const std::size_t block_bytes =
            positive_arg(argv[6], "block_bytes");
        if (block_bytes % sizeof(std::uint32_t) != 0)
        {
            throw std::invalid_argument("block_bytes 必须是 4 的倍数");
        }
        // 检查两个槽位池的字节数是否能用 size_t 表示。
        byte_count(gpu_slots, block_bytes);
        byte_count(staging_slots, block_bytes);

        // 当前版本只接受明确列出的策略和运行模式
        moe_cache::Policy cache_policy;

        const std::string policy_arg = argv[3];

        if (policy_arg == "0")
        {
            cache_policy = moe_cache::Policy::none;
        }
        else if (policy_arg == "1")
        {
            cache_policy = moe_cache::Policy::lru;
        }
        else if (policy_arg == "2")
        {
            cache_policy = moe_cache::Policy::lfu;
        }
        else
        {
            std::cerr << "cache_policy 必须是 0、1 或 2\n";
            return 1;
        }

        // both 是基准程序的运行安排，不传给 AsyncLoader。
        const std::string mode_arg = argv[4];
        if (mode_arg != "0" && mode_arg != "1" && mode_arg != "2")
        {
            std::cerr << "cuda_compute_mode 必须是 0、1 或 2\n";
            return 1;
        }

        // 按命令行指定的字节数，为每个专家分配对应数量的权重元素。
        const std::size_t words_per_expert = block_bytes / sizeof(std::uint32_t);
        const int rounds = 2;

        // 2. 读取专家访问轨迹
        const auto trace = moe_cache::read_trace(trace_file);

        // 3. 为轨迹中出现的每个不同专家生成一份模拟权重
        WeightMap weight_map;

        std::mt19937 generator(42);

        std::uniform_int_distribution<std::uint32_t> distribution(1,100);

        for (const auto &key : trace)
        {
            // 同一个专家再次出现时，继续使用已有权重
            if (weight_map.find(key) != weight_map.end())
            {
                continue;
            }

            // 每个不同专家各存一块，检查累计权重字节数的乘法溢出。
            byte_count(weight_map.size() + 1, block_bytes);
            std::vector<std::uint32_t> weights(words_per_expert);

            for (auto &weight : weights)
            {
                weight = distribution(generator);
            }

            weight_map.emplace(key, std::move(weights));
        }

        // 4. 为每个不同专家计算 CPU 参考值
        ExpectedMap expected;

        for (const auto &item : weight_map)
        {
            const auto &key = item.first;
            const auto &weights = item.second;

            expected.emplace(key,moe_cache::bench::reference_checksum(weights.data(),weights.size(),rounds));
        }

        // 5. 使用同一份轨迹和权重，独立运行三轮。
        // run_once 每次都会创建新的缓存和加载器。
        const std::size_t repeats = 3;
        // 每次只向 run_once 传入一种实际模式。
        const auto run_and_report = [&](moe_cache::TransferMode mode, std::size_t repeat) -> bool
        {
            const char *mode_name = mode == moe_cache::TransferMode::serial ? "serial" : "overlap";
            RunResult result;
            try
            {
                result = run_once(
                    trace,
                    weight_map,
                    expected,
                    gpu_slots,
                    staging_slots,
                    cache_policy,
                    mode,
                    words_per_expert,
                    rounds, static_cast<unsigned>(blocks));
            }
            catch (const std::exception &error)
            {
                std::cerr << "第 " << repeat << " 轮 " << mode_name
                          << " 运行失败：" << error.what() << '\n';
                return false;
            }

            if (!result.passed)
            {
                std::cerr << "第 " << repeat << " 轮 " << mode_name
                          << " 校验失败，停止实验。\n";
                return false;
            }

            // 只有校验通过，才输出一行 CSV。错误信息保留在标准错误中。
            if (repeat == 0) return true; // 预热同样校验，但不写入统计。
            std::cout << mode_name << ','
                      << moe_cache::policy_name(cache_policy) << ','
                      << repeat << ','
                      << gpu_slots << ','
                      << block_bytes << ','
                      << rounds << ','
                      << staging_slots << ','
                      << trace.size() << ','
                      << result.stats.hits << ','
                      << result.stats.misses << ','
                      << result.stats.evictions << ','
                      << result.stats.hit_rate() << ','
                      << result.h2d_bytes << ','
                      << result.elapsed_ms;
            if (experiment) std::cout << ',' << blocks;
            std::cout << '\n';
            return true;
        };

        if (experiment)
        {
            if (mode_arg != "1" && !run_and_report(moe_cache::TransferMode::serial, 0)) return 1;
            if (mode_arg != "0" && !run_and_report(moe_cache::TransferMode::overlap, 0)) return 1;
        }
        // 表头只输出一次，后续每个成功的 run_once 输出一行。
        std::cout << std::setprecision(9)
                  << "mode,policy,repeat,slots,block_bytes,rounds,staging_slots,"
                     "accesses,hits,misses,evictions,hit_rate,h2d_bytes,elapsed_ms";
        if (experiment) std::cout << ",checksum_blocks";
        std::cout << '\n';
        for (std::size_t i = 0; i < repeats; ++i)
        {
            const std::size_t repeat = i + 1;
            if (mode_arg == "0")
            {
                if (!run_and_report(moe_cache::TransferMode::serial, repeat)) return 1;
            }
            else if (mode_arg == "1")
            {
                if (!run_and_report(moe_cache::TransferMode::overlap, repeat)) return 1;
            }
            else if (i % 2 == 0)
            {
                // 第 1、3 轮先跑单流。
                if (!run_and_report(moe_cache::TransferMode::serial, repeat)) return 1;
                if (!run_and_report(moe_cache::TransferMode::overlap, repeat)) return 1;
            }
            else
            {
                // 第 2 轮先跑双流。
                if (!run_and_report(moe_cache::TransferMode::overlap, repeat)) return 1;
                if (!run_and_report(moe_cache::TransferMode::serial, repeat)) return 1;
            }
        }
        return 0;
    }
    catch (const std::exception &error)
    {
        // 包括参数、轨迹文件和 CUDA 调用中报告的异常。
        std::cerr << "程序运行失败：" << error.what() << '\n';
        return 1;
    }
}

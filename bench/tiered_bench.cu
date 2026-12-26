#include "tiered_bench_common.h"
#include "moe_cache/async_loader.h"
#include "moe_cache/trace.h"
#include "expert_checksum.h"

#include <chrono>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using namespace moe_cache;
    using namespace moe_cache::bench;
    constexpr int checksum_rounds = 8;

    // 使用独立加载器预热，正式回放的缓存和事件状态仍从空开始
    void warmup(const Config& config, std::size_t staging_slots, TransferMode mode)
    {
        std::vector<Word> weights(config.block_bytes / sizeof(Word), 0);
        DeviceBuffer result(sizeof(Word));
        AsyncLoader loader(config.l1_slots, config.block_bytes, staging_slots, mode);
        loader.load(0, weights.data());
        const auto* device_weights = static_cast<const Word*>(loader.wait_ready(0));
        checksum_expert<<<1, 1, 0, loader.compute_stream()>>>(
            device_weights, weights.size(), checksum_rounds, static_cast<Word*>(result.data()));
        check_cuda(cudaGetLastError(), "launch warmup checksum");
        loader.mark_used(0);
        loader.synchronize();
    }

    void run_once(const Config& config, const std::vector<ExpertKey>& trace,
                  std::size_t staging_slots, TransferMode mode, std::size_t repeat)
    {
        const std::size_t output_bytes = byte_count(trace.size(), sizeof(Word));
        // 输出缓冲区先于 loader 创建，异常退出时流先同步再释放输出
        DeviceBuffer output(output_bytes);
        auto* device_results = static_cast<Word*>(output.data());
        SyntheticWeightStore store(config.block_bytes);
        AsyncLoader loader(config.l1_slots, config.block_bytes, staging_slots, mode);
        TieredCache cache(config.l1_slots, config.l1_policy, config.l2_slots, config.l2_policy,
                          store, [&](std::size_t slot, const WeightWord* source) {
                              loader.load(slot, source);
                          });

        // 墙钟时间包含缓存查询、提交工作及最终同步，不包含结果复制和校验
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < trace.size(); ++i)
        {
            const auto entry = cache.access(trace[i]);
            const auto* weights = static_cast<const Word*>(loader.wait_ready(entry.slot));
            checksum_expert<<<1, 1, 0, loader.compute_stream()>>>(
                weights, store.words(), checksum_rounds, device_results + i);
            check_cuda(cudaGetLastError(), "launch tiered checksum");
            loader.mark_used(entry.slot);
        }
        loader.synchronize();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        const auto stats = collect_stats(cache, config.block_bytes);

        // 结果与 CPU 参考值逐次核对，参考读取不计入回放统计
        std::vector<Word> actual(trace.size());
        check_cuda(cudaMemcpy(actual.data(), device_results, output_bytes, cudaMemcpyDeviceToHost),
                   "copy checksum results to host");
        std::vector<Word> expected_weights(store.words());
        for (std::size_t i = 0; i < trace.size(); ++i)
        {
            store.read(trace[i], expected_weights.data());
            const auto expected = reference_checksum(expected_weights.data(), expected_weights.size(), checksum_rounds);
            if (actual[i] != expected)
                throw std::runtime_error("checksum mismatch at access " + std::to_string(i + 1) +
                    ", layer=" + std::to_string(trace[i].layer) + ", expert=" + std::to_string(trace[i].expert) +
                    ", expected=" + std::to_string(expected) + ", actual=" + std::to_string(actual[i]));
        }

        std::cout << (mode == TransferMode::serial ? "serial" : "overlap") << ',' << repeat << ','
                  << trace.size() << ',' << config.l1_slots << ',' << config.l2_slots << ','
                  << policy_name(config.l1_policy) << ',' << policy_name(config.l2_policy) << ','
                  << config.block_bytes << ',' << staging_slots << ','
                  << stats.l1.hits << ',' << stats.l1.misses << ',' << stats.l1.evictions << ','
                  << stats.l2.hits << ',' << stats.l2.misses << ',' << stats.l2.evictions << ','
                  << stats.source_bytes << ',' << stats.upload_bytes << ',' << elapsed_ms << ",yes\n";
    }
}

int main(int argc, char* argv[])
{
    try
    {
        if (argc < 7 || argc > 10)
            throw std::invalid_argument("usage: tiered_bench TRACE L1_SLOTS L2_SLOTS L1_POLICY L2_POLICY BLOCK_BYTES [serial|overlap|both] [STAGING_SLOTS] [REPEATS]");
        // 仅将前七项交给公共解析器，保持 CPU 回放参数不变
        const auto config = parse_config(7, argv);
        const std::string_view mode = argc >= 8 ? argv[7] : "serial";
        // mode模式
        if (mode != "serial" && mode != "overlap" && mode != "both")
            throw std::invalid_argument("mode must be serial, overlap or both");
        // L1的中转槽位
        const std::size_t staging_slots = argc >= 9 ? positive_arg(argv[8], "STAGING_SLOTS") : 2;
        // repeat重复次数
        const std::size_t repeats = argc >= 10 ? positive_arg(argv[9], "REPEATS") : 1;
        byte_count(staging_slots, config.block_bytes);
        const auto trace = read_trace(argv[1]);
        if (trace.empty()) 
            throw std::invalid_argument("trace is empty");

        if (mode != "overlap") warmup(config, staging_slots, TransferMode::serial);
        if (mode != "serial") warmup(config, staging_slots, TransferMode::overlap);
        std::cout << "mode,repeat,accesses,l1_slots,l2_slots,l1_policy,l2_policy,block_bytes,staging_slots,"
                     "l1_hits,l1_misses,l1_evictions,l2_hits,l2_misses,l2_evictions,source_bytes,upload_bytes,elapsed_ms,verified\n";
        for (std::size_t r = 0; r < repeats; ++r)
        {
            // both 模式交替顺序，每轮独立创建空缓存和加载器。
            if (mode == "both" && r % 2 == 1)
                run_once(config, trace, staging_slots, TransferMode::overlap, r + 1);
            if (mode != "overlap")
                run_once(config, trace, staging_slots, TransferMode::serial, r + 1);
            if (mode == "overlap" || (mode == "both" && r % 2 == 0))
                run_once(config, trace, staging_slots, TransferMode::overlap, r + 1);
        }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "tiered_bench: " << error.what() << '\n';
        return 1;
    }
}

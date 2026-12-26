#include "tiered_bench_common.h"
#include "expert_checksum.h"
#include "moe_cache/trace.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv)
{
    try
    {
        using namespace moe_cache;
        using namespace moe_cache::bench;

        const auto config = parse_config(argc, argv);
        const auto trace = read_trace(argv[1]);
        SyntheticWeightStore store(config.block_bytes);

        // CPU 用每个模拟 L1 槽的校验和代表其内容，不进行 GPU 上传。
        constexpr int rounds = 8;
        std::vector<Word> slots(config.l1_slots);
        std::vector<Word> actual;
        actual.reserve(trace.size());
        TieredCache cache(config.l1_slots, config.l1_policy,
                          config.l2_slots, config.l2_policy, store,
                          [&](std::size_t slot, const WeightWord* source) {
                              slots.at(slot) = reference_checksum(source, store.words(), rounds);
                          });

        for (const auto& key : trace)
        {
            const auto access = cache.access(key);
            actual.push_back(slots.at(access.slot));
        }
        const auto stats = collect_stats(cache, config.block_bytes);

        // 在回放结束后独立生成参考值，这些读取不计入上面的逻辑读取量。
        std::vector<WeightWord> expected(store.words());
        for (std::size_t i = 0; i < trace.size(); ++i)
        {
            store.read(trace[i], expected.data());
            if (actual[i] != reference_checksum(expected.data(), expected.size(), rounds))
                throw std::runtime_error("checksum mismatch at access " + std::to_string(i + 1));
        }

        std::cout << "accesses,l1_hits,l1_misses,l1_evictions,l2_hits,l2_misses,l2_evictions,source_bytes,upload_bytes,verified\n";
        std::cout << trace.size() << ',' << stats.l1.hits << ',' << stats.l1.misses << ','
                  << stats.l1.evictions << ',' << stats.l2.hits << ',' << stats.l2.misses << ','
                  << stats.l2.evictions << ',' << stats.source_bytes << ',' << stats.upload_bytes
                  << ",yes\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "host_cache_bench: " << error.what() << '\n';
        return 1;
    }
}

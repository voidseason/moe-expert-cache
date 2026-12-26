#pragma once

#include "bench_args.h"
#include "moe_cache/tiered_cache.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>


namespace moe_cache::bench
{
    struct Config {
    std::size_t l1_slots;
    std::size_t l2_slots;
    Policy l1_policy;
    Policy l2_policy;
    std::size_t block_bytes;
    };

    inline Config parse_config(int argc, char** argv)
    {
        // 当前只接受轨迹路径和五个运行参数。
        if (argc != 7)
            throw std::invalid_argument("expected TRACE L1_SLOTS L2_SLOTS L1_POLICY L2_POLICY BLOCK_BYTES");

        Config c{
            positive_arg(argv[2], "L1_SLOTS"),
            positive_arg(argv[3], "L2_SLOTS"),
            parse_policy(argv[4]),
            parse_policy(argv[5]),
            positive_arg(argv[6], "BLOCK_BYTES")
        };

        // 每个块必须包含完整的权重元素。
        if (c.block_bytes % sizeof(WeightWord) != 0)
            throw std::invalid_argument("BLOCK_BYTES must be a multiple of sizeof(WeightWord)");

        // 检查容量与块大小相乘时是否溢出。
        byte_count(c.l1_slots, c.block_bytes);
        byte_count(c.l2_slots, c.block_bytes);
        return c;
    }

    struct ReplayStats {
        Stats l1;
        Stats l2;
        std::size_t source_bytes;
        std::size_t upload_bytes;
    };

    // 统计仅适用于没有中途异常的完整回放。
    inline ReplayStats collect_stats(const TieredCache& cache, std::size_t block_bytes)
    {
        const auto& l1 = cache.l1_stats();
        const auto& l2 = cache.l2_stats();
        // 用减法检查相等关系，避免 hits + misses 发生整数溢出。
        if (l2.hits > l1.misses || l2.misses != l1.misses - l2.hits)
            throw std::logic_error("L2 accesses do not match L1 misses");

        if (l1.misses > std::numeric_limits<std::size_t>::max() ||
            l2.misses > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("miss count does not fit in size_t");

        return {l1, l2,
                byte_count(static_cast<std::size_t>(l2.misses), block_bytes),
                byte_count(static_cast<std::size_t>(l1.misses), block_bytes)};
    }
}

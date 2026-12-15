#pragma once

#include <cstdint>
#include <functional>

namespace moe_cache{

    struct ExpertKey{
        uint32_t layer;
        uint32_t expert;
        bool operator==(const ExpertKey& other) const{
            return layer == other.layer && expert == other.expert;
        }
    };
    
    struct ExpertHash{
        std::size_t operator()(const ExpertKey &key) const noexcept{
            const auto packed = (std::uint64_t) (key.layer) << 32 | key.expert;
            return std::hash<uint64_t>{}(packed);
        }
    };

    // 单次访问回执
    struct Access{
        std::size_t slot;   // 缓存槽位（下标）
        bool hit;    // 是否命中缓存块
        bool evicted; // 是否被驱逐出缓存
    };

    // 缓存计数器
    struct Stats{
        uint64_t hits = 0; //累计命中次数
        uint64_t misses = 0; //累计未命中次数
        uint64_t evictions = 0; //累计淘汰次数

        void record(const Access& access) noexcept
        {
            hits += access.hit ? 1 : 0;
            misses += !access.hit ? 1 : 0;
            evictions += access.evicted ? 1 : 0;
        }
        // 命中率
        // 命中率
        double hit_rate() const noexcept
        {
            if (hits + misses == 0)
            {
                return 0.0;
            }
            return static_cast<double>(hits) / (hits + misses);
        }
    };
};



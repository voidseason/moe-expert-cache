#pragma once
#include "moe_cache/expert_cache.h"
#include "moe_cache/host_cache.h"

#include <functional>

namespace moe_cache
{
    // 回调需在返回前用完 L2 指针。AsyncLoader::load 会先复制到自己的锁页缓冲区。
    using Upload = std::function<void(std::size_t slot, const WeightWord *source)>;

    class TieredCache
    {
        public:
            TieredCache(std::size_t l1_slots, Policy l1_policy, std::size_t l2_slots, Policy l2_policy,
                        WeightStore &store, Upload upload);

            Access access(ExpertKey key);
            const Stats &l1_stats() const noexcept { return device_stats_; }
            const Stats &l2_stats() const noexcept { return host_.stats(); }

        private:
            ExpertCache device_;
            HostCache host_;
            Upload upload_;
            Stats device_stats_;
    };
}
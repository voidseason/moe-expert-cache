#pragma once
#include "types.h"
#include "moe_cache/expert_cache.h"
#include "moe_cache/weight_store.h"

#include <vector>
#include <cstddef>


namespace moe_cache
{

    struct HostBlock
    {
        Access access;
        const WeightWord* data;
    };
    class HostCache
    {
    public:
        HostCache(std::size_t slots, Policy policy, WeightStore &store);
        // 返回的权重指针由 HostCache 管理，调用方应在下一次 get() 前使用完
        // store 必须比 HostCache 活得更久
        HostBlock get(ExpertKey key);
        const Stats &stats() const noexcept { return stats_; }

    private:
        WeightStore &store_;
        ExpertCache index_;
        std::vector<std::vector<WeightWord>> blocks_;
        std::vector<WeightWord> incoming_;
        Stats stats_;
    };
}

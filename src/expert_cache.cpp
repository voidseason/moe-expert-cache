#include "moe_cache/expert_cache.h"

#include <stdexcept>
#include <tuple>

namespace moe_cache
{
    Policy parse_policy(std::string_view name)
    {
        if (name == "none")
            return Policy::none;
        if (name == "lru")
            return Policy::lru;
        if (name == "lfu")
            return Policy::lfu;
        throw std::invalid_argument("policy must be none, lru or lfu");
    }

    std::string_view policy_name(Policy policy)
    {
        switch (policy)
        {
        case Policy::none:
            return "none";
        case Policy::lru:
            return "lru";
        case Policy::lfu:
            return "lfu";
        }
        throw std::invalid_argument("unknown policy");
    }

    bool ExpertCache::Rank::operator<(const Rank &other) const noexcept
    {
        if (frequency != other.frequency)
            return frequency < other.frequency;
        return last_use < other.last_use;
    }

    // 释放内存和析构以及标准容器的clear都是noexcept的
    void ExpertCache::clear() noexcept
    {
        index_.clear();
        ranks_.clear();
        used_ = next_ = 0;
        clock_ = 0;
    }



    ExpertCache::ExpertCache(std::uint64_t capacity, Policy policy)
        : policy_(policy)
    {
        if (capacity == 0)
            throw std::invalid_argument("capacity must be positive");
        slots_.resize(capacity);
        if (policy != Policy::none)
            index_.reserve(capacity);
    }

    Access ExpertCache::access(ExpertKey key)
    {
        if (policy_ == Policy::none)
        {
            // 基线依旧循环使用同样数量的 GPU 槽位。每条请求都重新加载权重。
            const auto slot = next_;
            next_ = (next_ + 1) % slots_.size();
            return {slot, false, false};
        }

        ++clock_;

        const auto found = index_.find(key);
        if(found != index_.end())
        {
            auto& rank = slots_[found->second].rank;
            ranks_.erase(rank);
            if (policy_ == Policy::lfu) ++rank.frequency;
            rank.last_use = clock_;
            ranks_.insert(rank);
            return {found->second, true, false};
        }

        const bool full = used_ == slots_.size();
        auto slot = used_;
        if(full)
        {
            const auto replace = ranks_.begin();
            slot = replace->slot;
            index_.erase(slots_[slot].key);
            ranks_.erase(replace);
        }
        else
        {
            ++used_;
        }

        const Rank rank{policy_ == Policy::lfu ? 1U : 0U, clock_, slot};
        slots_[slot] = {key, rank};
        index_.emplace(key, slot);
        ranks_.insert(rank);
        return {slot, false, full};
    }
}
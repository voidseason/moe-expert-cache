#pragma once

#include "moe_cache/types.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <string_view>
#include <unordered_map>
#include <vector>



namespace moe_cache
{

    enum class Policy
    {
        none,
        lru,
        lfu,
    };
    Policy parse_policy(std::string_view name);
    std::string_view policy_name(Policy policy);

    class ExpertCache
    {
        // 全是RAII的元素，不需要析构函数
        public:
            ExpertCache(std::uint64_t capacity, Policy policy);
            // 暴露contains方法，用于探测专家是否在缓存中，bench可用
            bool contains(ExpertKey key) const { return index_.find(key) != index_.end(); }
            void clear() noexcept;
            Access access(ExpertKey key);
        private:
            struct Rank{
                std::uint64_t frequency;
                std::uint64_t last_use;
                std::size_t slot;
                // 非内联函数，同时Rank属于内部类，无法被外部访问，所以.cpp实现也合理
                bool operator<(const Rank& other) const noexcept;
            };
            struct Slot{
                ExpertKey key{};
                Rank rank{};    // {}为默认构造函数，初始化为0，防止未定义行为
            };
            Policy policy_;
            std::unordered_map<ExpertKey, std::size_t, ExpertHash> index_;
            std::set<Rank> ranks_;
            std::vector<Slot> slots_;
            std::uint64_t clock_ = 0; // 类似时钟，用于记录每次访问的时间
            std::uint64_t next_ = 0; // 下一个空槽位的索引
            std::uint64_t used_ = 0; // 已使用的槽位数量
    };
}


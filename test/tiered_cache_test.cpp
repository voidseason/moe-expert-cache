#include "moe_cache/tiered_cache.h"
#include "moe_cache/weight_store.h"
#include "moe_cache/host_cache.h"

#include <gtest/gtest.h>
#include <vector>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace moe_cache
{
    // 模拟读取到一半发生异常，确保旧块与旧索引保持一致。
    class TestStore : public WeightStore
    {
    public:
        TestStore() : WeightStore(8) {}
        bool fail = false;
        int reads = 0;
        void read(ExpertKey key, WeightWord *out) override
        {
            ++reads;
            out[0] = key.layer;
            if (fail)
                throw std::runtime_error("injected read error");
            out[1] = key.expert;
        }
    };

    // 参考模型用线性扫描选取淘汰对象，不调用被测的 ExpertCache。
    class ReferenceCache
    {
    public:
        ReferenceCache(std::size_t capacity, Policy policy)
            : slots_(capacity), policy_(policy) {}

        Access access(ExpertKey key)
        {
            if (policy_ == Policy::none)
            {
                const auto slot = next_;
                next_ = (next_ + 1) % slots_.size();
                return {slot, false, false};
            }

            ++clock_;
            for (std::size_t i = 0; i < slots_.size(); ++i)
            {
                auto& slot = slots_[i];
                if (slot.occupied && slot.key == key)
                {
                    ++slot.frequency;
                    slot.last_use = clock_;
                    return {i, true, false};
                }
            }

            for (std::size_t i = 0; i < slots_.size(); ++i)
            {
                if (!slots_[i].occupied)
                {
                    slots_[i] = {true, key, 1, clock_};
                    return {i, false, false};
                }
            }

            // LFU 先比较频率，频率相同时淘汰最久未使用的专家。
            std::size_t victim = 0;
            for (std::size_t i = 1; i < slots_.size(); ++i)
            {
                const auto& candidate = slots_[i];
                const auto& current = slots_[victim];
                if ((policy_ == Policy::lfu && candidate.frequency < current.frequency) ||
                    ((policy_ == Policy::lru || candidate.frequency == current.frequency) &&
                     candidate.last_use < current.last_use))
                    victim = i;
            }
            slots_[victim] = {true, key, 1, clock_};
            return {victim, false, true};
        }

    private:
        struct Slot
        {
            bool occupied = false;
            ExpertKey key{};
            std::uint64_t frequency = 0;
            std::uint64_t last_use = 0;
        };
        std::vector<Slot> slots_;
        Policy policy_;
        std::size_t next_ = 0;
        std::uint64_t clock_ = 0;
    };

    // 验证两层策略和容量的 81 组组合，比较独立模型、数据与统计。
    TEST(TieredCacheTest, HandlesPolicyAndCapacityCombinations)
    {
        const std::array<Policy, 3> policies{Policy::none, Policy::lru, Policy::lfu};
        const ExpertKey a{0, 1}, b{0, 2}, c{1, 1};
        const std::array<ExpertKey, 12> trace{a, b, a, c, b, a, b, c, c, a, b, a};
        std::size_t combinations = 0;

        for (const auto l1_policy : policies)
            for (const auto l2_policy : policies)
                for (std::size_t l1_capacity = 1; l1_capacity <= 3; ++l1_capacity)
                    for (std::size_t l2_capacity = 1; l2_capacity <= 3; ++l2_capacity)
                    {
                        ++combinations;
                        SCOPED_TRACE(std::string("L1=") + std::string(policy_name(l1_policy)) +
                                     ", L2=" + std::string(policy_name(l2_policy)) +
                                     ", L1 slots=" + std::to_string(l1_capacity) +
                                     ", L2 slots=" + std::to_string(l2_capacity));

                        TestStore store;
                        std::vector<std::array<WeightWord, 2>> device(l1_capacity);
                        std::size_t uploads = 0;
                        TieredCache cache(l1_capacity, l1_policy, l2_capacity, l2_policy, store,
                            [&](std::size_t slot, const WeightWord* source) {
                                ASSERT_LT(slot, device.size());
                                ASSERT_NE(source, nullptr);
                                device[slot] = {source[0], source[1]};
                                ++uploads;
                            });
                        ReferenceCache reference_l1(l1_capacity, l1_policy);
                        ReferenceCache reference_l2(l2_capacity, l2_policy);
                        std::uint64_t l1_hits = 0, l1_misses = 0, l1_evictions = 0;
                        std::uint64_t l2_hits = 0, l2_misses = 0, l2_evictions = 0;

                        for (std::size_t i = 0; i < trace.size(); ++i)
                        {
                            SCOPED_TRACE(std::string("访问序号=") + std::to_string(i + 1));
                            const auto expected = reference_l1.access(trace[i]);
                            if (expected.hit)
                                ++l1_hits;
                            else
                            {
                                ++l1_misses;
                                const auto host_result = reference_l2.access(trace[i]);
                                if (host_result.hit) ++l2_hits;
                                else ++l2_misses;
                                if (host_result.evicted) ++l2_evictions;
                            }
                            if (expected.evicted) ++l1_evictions;

                            const auto actual = cache.access(trace[i]);
                            EXPECT_EQ(actual.hit, expected.hit);
                            EXPECT_EQ(actual.evicted, expected.evicted);
                            EXPECT_EQ(actual.slot, expected.slot);
                            ASSERT_LT(actual.slot, device.size());
                            EXPECT_EQ(device[actual.slot][0], trace[i].layer);
                            EXPECT_EQ(device[actual.slot][1], trace[i].expert);
                        }

                        const auto& l1 = cache.l1_stats();
                        const auto& l2 = cache.l2_stats();
                        EXPECT_EQ(l1.hits, l1_hits);
                        EXPECT_EQ(l1.misses, l1_misses);
                        EXPECT_EQ(l1.evictions, l1_evictions);
                        EXPECT_EQ(l2.hits, l2_hits);
                        EXPECT_EQ(l2.misses, l2_misses);
                        EXPECT_EQ(l2.evictions, l2_evictions);
                        EXPECT_EQ(l2.hits + l2.misses, l1.misses);
                        EXPECT_EQ(uploads, l1_misses);
                        EXPECT_EQ(static_cast<std::uint64_t>(store.reads), l2_misses);
                    }
        EXPECT_EQ(combinations, 81U);
    }
    
    // 验证 L1 未命中时复用 L2 权重，以及后续 L1 命中时无需上传
    TEST(TieredCacheTest, ReusesWeightsFromL2)
    {
        // 1.准备权重源
        TestStore store;

        // 2.模拟 L1 的一个槽位，每块有两个 WeightWord
        std::array<WeightWord, 2> l1_slot{};
        int uploads = 0;

        // 3.创建两级缓存
        TieredCache cache(
            1, Policy::lru, // L1：1 个槽
            2, Policy::lru, // L2：2 个槽
            store,
            [&](std::size_t slot, const WeightWord *source)
            {
                // L1 只有一个槽，所以槽位编号应当是 0
                EXPECT_EQ(slot, 0U);

                // 模拟把一整块权重上传到 L1
                l1_slot[0] = source[0];
                l1_slot[1] = source[1];
                ++uploads;
            });
        
        const ExpertKey a{0, 1};
        const ExpertKey b{0, 2};

        // 4.访问 a
        const auto first_a = cache.access(a);
        EXPECT_FALSE(first_a.hit);
        EXPECT_EQ(store.reads, 1);
        EXPECT_EQ(l1_slot[0], a.layer);
        EXPECT_EQ(l1_slot[1], a.expert);
        
        // 5.访问 b
        const auto first_b = cache.access(b);
        EXPECT_FALSE(first_b.hit);
        EXPECT_EQ(store.reads, 2);
        EXPECT_EQ(l1_slot[0], b.layer);
        EXPECT_EQ(l1_slot[1], b.expert);

        // 6.再次访问a
        const auto second_a = cache.access(a);
        EXPECT_FALSE(second_a.hit);
        EXPECT_EQ(store.reads, 2);    // L2命中，无需再读取权重源
        EXPECT_EQ(uploads, 3);   // L1未命中，任需要上传
        EXPECT_EQ(l1_slot[0], a.layer);  
        EXPECT_EQ(l1_slot[1], a.expert);
         
        // 7. 再访问一次 A：这次应当直接命中 L1。
        const auto third_a = cache.access(a);
        EXPECT_TRUE(third_a.hit);
        EXPECT_EQ(store.reads, 2);
        EXPECT_EQ(uploads, 3);

        // 8. 检查整条轨迹结束后的两层统计。
        EXPECT_EQ(cache.l1_stats().hits, 1U);
        EXPECT_EQ(cache.l1_stats().misses, 3U);

        EXPECT_EQ(cache.l2_stats().hits, 1U);
        EXPECT_EQ(cache.l2_stats().misses, 2U);
    }

    // 验证权重源读取到一半失败时，L2 的旧专家仍可命中且数据完整。
    TEST(HostCacheTest, PreservesOldBlockAfterReadFailure)
    {
        // 1.准备权重源
        TestStore store;
        // 2.模拟L2缓存，1个槽位
        HostCache cache(1, Policy::lru, store);

        const ExpertKey a{0, 1};
        // B 的第一个元素与 A 不同，以便发现错误地覆盖了 A 的情况
        const ExpertKey b{1, 2};
        // 3.访问a
        const auto first_a = cache.get(a);
        EXPECT_FALSE(first_a.access.hit);
        EXPECT_EQ(store.reads, 1);
        ASSERT_NE(first_a.data, nullptr);
        EXPECT_EQ(first_a.data[0], a.layer);
        EXPECT_EQ(first_a.data[1], a.expert);

        // 4.访问b,并设置fail,达到读取到一半发生异常，确保旧块与旧索引保持一致
        store.fail = true;
        EXPECT_THROW(cache.get(b), std::runtime_error);
        EXPECT_EQ(store.reads, 2);

        // 5.再次访问a,应当直接命中L2,无需再读取权重源
        const auto second_a = cache.get(a);
        EXPECT_TRUE(second_a.access.hit);
        EXPECT_EQ(store.reads, 2);
        ASSERT_NE(second_a.data, nullptr);
        EXPECT_EQ(second_a.data[0], a.layer);
        EXPECT_EQ(second_a.data[1], a.expert);

        // 6. 恢复权重源后重试 B，B 仍未驻留，需要重新读取
        store.fail = false;
        const auto third_b = cache.get(b);
        EXPECT_FALSE(third_b.access.hit);
        EXPECT_EQ(store.reads, 3);
        ASSERT_NE(third_b.data, nullptr);
        EXPECT_EQ(third_b.data[0], b.layer);
        EXPECT_EQ(third_b.data[1], b.expert);
    }
    // A 访问两次后，B 更新得更近。加入 C 时 LRU 会淘汰 A
    TEST(HostCacheTest, LruEvictsLeastRecentlyUsed)
    {
        TestStore store;
        HostCache cache(2, Policy::lru, store);
        const ExpertKey a{0, 1}, b{0, 2}, c{1, 3};

        EXPECT_FALSE(cache.get(a).access.hit);
        EXPECT_TRUE(cache.get(a).access.hit);
        EXPECT_FALSE(cache.get(b).access.hit);
        const auto inserted_c = cache.get(c);
        EXPECT_FALSE(inserted_c.access.hit);
        EXPECT_TRUE(inserted_c.access.evicted);

        const auto result = cache.get(a);
        EXPECT_FALSE(result.access.hit);
        EXPECT_EQ(store.reads, 4);
        ASSERT_NE(result.data, nullptr);
        EXPECT_EQ(result.data[0], a.layer);
        EXPECT_EQ(result.data[1], a.expert);
    }

    // A 的访问频率高于 B。加入 C 时 LFU 会淘汰 B
    TEST(HostCacheTest, LfuEvictsLeastFrequentlyUsed)
    {
        TestStore store;
        HostCache cache(2, Policy::lfu, store);
        const ExpertKey a{0, 1}, b{0, 2}, c{1, 3};

        EXPECT_FALSE(cache.get(a).access.hit);
        EXPECT_TRUE(cache.get(a).access.hit);
        EXPECT_FALSE(cache.get(b).access.hit);
        const auto inserted_c = cache.get(c);
        EXPECT_FALSE(inserted_c.access.hit);
        EXPECT_TRUE(inserted_c.access.evicted);

        const auto result = cache.get(a);
        EXPECT_TRUE(result.access.hit);
        EXPECT_EQ(store.reads, 3);
        ASSERT_NE(result.data, nullptr);
        EXPECT_EQ(result.data[0], a.layer);
        EXPECT_EQ(result.data[1], a.expert);
    }

    // 验证上传中途失败后 L1 不会误命中，重试可复用 L2 权重。
    TEST(TieredCacheTest, ClearsL1AfterUploadFailure)
    {
        // 1.准备权重源
        TestStore store;
        // 2.模拟 L1 的一个槽位，每块有两个 WeightWord
        std::array<WeightWord, 2> l1_slot{};
        bool upload_fail = false;

        // 3.创建两级缓存
        TieredCache cache(
            1, Policy::lru, // L1：1 个槽
            2, Policy::lru, // L2：2 个槽
            store,
            [&](std::size_t slot, const WeightWord *source)
            {
                // L1 只有一个槽，所以槽位编号应当是 0
                EXPECT_EQ(slot, 0U);

                // 模拟把一整块权重上传到 L1
                l1_slot[0] = source[0];
                if (upload_fail)
                    throw std::runtime_error("upload failed");
                l1_slot[1] = source[1];
            });
        
            const ExpertKey a{0, 1};
            const ExpertKey b{1, 2};

            //4.访问 a
            const auto first_a = cache.access(a);
            EXPECT_FALSE(first_a.hit);
            EXPECT_EQ(store.reads, 1);
            EXPECT_EQ(l1_slot[0], a.layer);
            EXPECT_EQ(l1_slot[1], a.expert);

            // 5.访问b
            upload_fail = true;
            EXPECT_THROW(cache.access(b), std::runtime_error);
            EXPECT_EQ(store.reads, 2);
            // 上次失败后，B的第一部分写入，但是第二部分仍是A的旧值
            // 同时上传失败，会导致L1缓存调用内部clear()
            EXPECT_EQ(l1_slot[0], b.layer);
            EXPECT_EQ(l1_slot[1], a.expert);

            // 设置upload_fail=False，重新访问b
            upload_fail = false;
            EXPECT_FALSE(cache.access(b).hit);
            EXPECT_EQ(store.reads, 2);
            EXPECT_EQ(l1_slot[0], b.layer);
            EXPECT_EQ(l1_slot[1], b.expert);
    }
}



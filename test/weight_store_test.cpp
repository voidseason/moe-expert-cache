#include "moe_cache/expert_cache.h"
#include "moe_cache/weight_store.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

/*
测试模拟权重源的块大小、非法参数和确定性，
也测试 ExpertCache 的 contains() 与 clear()。
*/

namespace
{
    using moe_cache::ExpertCache;
    using moe_cache::ExpertKey;
    using moe_cache::Policy;
    using moe_cache::SyntheticWeightStore;
    using moe_cache::WeightWord;

    // 检查字节数和权重元素数量
    TEST(WeightStoreTest, ReportsBlockSizeAndWordCount)
    {
        SyntheticWeightStore store(16);
        EXPECT_EQ(store.block_bytes(), 16U);
        EXPECT_EQ(store.words(), 4U);
    }

    // 检查不合法的块大小
    TEST(WeightStoreTest,RejectsInvalidBlockSize)
    {
        EXPECT_THROW(SyntheticWeightStore(0), std::invalid_argument);
        EXPECT_THROW(SyntheticWeightStore(7), std::invalid_argument);
    }

    // 同一个专家重复读取时，结果应保持一致
    TEST(SyntheticWeightStoreTest, GeneratesDeterministicWeights)
    {
        SyntheticWeightStore store(16);

        const ExpertKey a{0, 1};
        const ExpertKey b{0, 2};

        // 使用不同的初始值，帮助检查读取是否填充了整个缓冲区。
        std::vector<WeightWord> first(store.words(), 0);
        std::vector<WeightWord> other(store.words(), 0);
        std::vector<WeightWord> second(store.words(), 1);

        store.read(a, first.data());
        store.read(b, other.data());
        store.read(a, second.data());

        EXPECT_EQ(first, second);

        // 检查所选的 A、B 样例生成不同的数据。
        // 不同 key 在理论上仍可能产生相同结果。
        EXPECT_NE(first, other);
    }

    // contains 只能查询，不能改变 LRU 淘汰顺序。
    TEST(ExpertCacheTest, ContainsDoesNotUpdateLruOrder)
    {
        ExpertCache cache(2, Policy::lru);

        const ExpertKey a{0, 1};
        const ExpertKey b{0, 2};
        const ExpertKey c{0, 3};

        cache.access(a);
        cache.access(b);

        EXPECT_TRUE(cache.contains(a));

        const auto result = cache.access(c);

        EXPECT_FALSE(result.hit);
        EXPECT_TRUE(result.evicted);

        // A 仍然是最久未使用的专家，应被淘汰。
        EXPECT_FALSE(cache.contains(a));
        EXPECT_TRUE(cache.contains(b));
        EXPECT_TRUE(cache.contains(c));
    }

    // clear 后缓存应恢复为空，并能重新使用槽位。
    TEST(ExpertCacheTest, ClearResetsCacheState)
    {
        ExpertCache cache(2, Policy::lru);

        const ExpertKey a{0, 1};
        const ExpertKey b{0, 2};
        const ExpertKey c{0, 3};

        cache.access(a);
        cache.access(b);

        cache.clear();

        EXPECT_FALSE(cache.contains(a));
        EXPECT_FALSE(cache.contains(b));

        const auto result = cache.access(c);

        EXPECT_FALSE(result.hit);
        EXPECT_FALSE(result.evicted);
        EXPECT_EQ(result.slot, 0U);
        EXPECT_TRUE(cache.contains(c));
    }
}
#include "moe_cache/tiered_cache.h"

#include <stdexcept>
#include <utility>


namespace moe_cache
{
    TieredCache::TieredCache(std::size_t l1_slots, Policy l1_policy, std::size_t l2_slots, Policy l2_policy,
                             WeightStore &store, Upload upload)
        : device_(l1_slots, l1_policy), host_(l2_slots, l2_policy, store), upload_(std::move(upload))
    {
        if (!upload_)
            throw std::invalid_argument("upload callback is required");
    }

    Access TieredCache::access(ExpertKey key)
    {
        // 底层读取可能失败，拿到完整块之后才允许 L1 淘汰旧专家
        const WeightWord *source = nullptr;
        if (!device_.contains(key))
            source = host_.get(key).data;

        const auto entry = device_.access(key);
        device_stats_.record(entry);
        if (!entry.hit)
        {
            try
            {
                upload_(entry.slot, source);
            }
            catch (...)
            {
                // 回调可能已经覆盖显存。保守地让 L1 全部失效，保留已读好的 L2
                // CUDA 运行时错误仍应终止当前轮次，重新创建加载器
                device_.clear();
                throw;
            }
        }
        return entry;
    }
}
#include "moe_cache/host_cache.h"

#include <limits>
#include <stdexcept>

namespace moe_cache
{
    namespace
    {
        std::size_t checked_slots(std::size_t slots, std::size_t bytes)
        {
            // 除驻留槽位外，还要一块临时空间用于完整读取后再替换。
            if (slots >= std::numeric_limits<std::size_t>::max() / bytes)
            {
                throw std::overflow_error("host cache byte count overflow");
            }
            return slots;
        }
    }
    HostCache::HostCache(std::size_t slots, Policy policy, WeightStore &store)
        : store_(store), index_(checked_slots(slots, store.block_bytes()), policy),
          blocks_(slots), incoming_(store.words())
    {
        for (auto &block : blocks_)
            block.resize(store.words());
    }

    // 
    HostBlock HostCache::get(ExpertKey key)
    {
        if(!index_.contains(key))
        {
            store_.read(key, incoming_.data());
        }
        const auto entry = index_.access(key);
        auto &block = blocks_[entry.slot];
        if (!entry.hit)
            block.swap(incoming_);
        stats_.record(entry);
        return {entry, block.data()};
    }
}

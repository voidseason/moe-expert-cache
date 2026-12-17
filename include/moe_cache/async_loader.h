#pragma once

#include "cuda_resources.h"

#include <stddef.h>
#include <vector>

/*
事件	属于哪里	记录位置	谁需要等它
transferred	每个锁页中转槽	该槽的 H2D 拷贝之后	CPU 下一次重写这个中转槽之前
ready	每个 GPU 显存槽	新权重拷贝到该显存槽之后	计算流读取这个槽之前
consumed	每个 GPU 显存槽	使用该槽的计算之后	拷贝流覆盖这个槽之前
*/


/*
未来可能的优化：
    可以搞一个独立的优化器，随时从多个槽位里挑选已经空闲的槽位，
    而不是每次load的时候，都是直接下一个中转槽位
    因为有时候下一个中转槽位可能刚被使用，导致等待时间过长（具体还得看测试以及性能分析）
*/

namespace moe_cache
{

    enum class TransferMode { serial, overlap };
    
    // 一个主机线程按轨迹提交工作，专家计算统一提交到同一条计算流。
    // 对于每次访问，调用方依次安排 load（仅缺页）、wait_ready、计算、mark_used。
    class AsyncLoader
    {
    public:
        AsyncLoader(std::size_t slots, std::size_t block_bytes, std::size_t staging_slots, TransferMode mode);
        // 把 source 的权重经锁页缓冲搬到显存槽位 slot
        void load(std::size_t slot, const void *source);
        
        const void* wait_ready(std::size_t slot);
        // 在计算提交后记录事件，供后续覆盖该槽位时等待。
        void mark_used(std::size_t slot);
        void synchronize() const;
        // 让调用方把后续计算提交到同一条 CUDA Stream。
        cudaStream_t compute_stream() const noexcept
        {
            return compute_.get();
        }
        struct SlotEvents{
            CudaEvent ready;
            CudaEvent consumed;
            // 布尔值只用于避免第一次使用时等待尚未记录过的事件
            bool loaded = false;
            bool used = false;
        };

        // 为了防止上一个页锁内存，GPU还在读
        // 标志位,同时需要事件来判断是否GPU读完了或者同步等待完成
        // 才能覆盖该显存中转槽位
        struct StagingSlot
        {
            CudaEvent transferred;
            bool busy = false;
        };

    private:
        std::size_t block_bytes_;
        TransferMode mode_;
        DeviceBuffer device_;
        PinnedBuffer pinned_;
        std::vector<SlotEvents> slots_;
        std::vector<StagingSlot> staging_;
        std::size_t next_staging_ = 0;
        double host_wait_ms_ = 0.0;

        // 流最后构造、最先析构，因此析构等待发生在显存和锁页内存释放之前。
        CudaStream copy_;
        CudaStream compute_;
    };
}

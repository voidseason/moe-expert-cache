#include "moe_cache/async_loader.h"

#include <chrono>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace moe_cache
{
    namespace
    {
        inline std::size_t pool_bytes(std::size_t slots, std::size_t block_bytes)
        {
            if(slots ==0 || block_bytes ==0)
            {
                throw std::invalid_argument("slots or block_bytes is invalid");
            }
            // 检查内存是否足够
            if(slots > std::numeric_limits<std::size_t>::max() / block_bytes)
            {
                throw std::overflow_error("pool_bytes overflow");
            }
            return slots * block_bytes;
        }
    }

    AsyncLoader::AsyncLoader(std::size_t slots, std::size_t block_bytes, std::size_t staging_slots, TransferMode mode)
        : block_bytes_(block_bytes), mode_(mode), device_(pool_bytes(slots, block_bytes)),
          pinned_(pool_bytes(staging_slots, block_bytes)), slots_(slots), staging_(staging_slots) {}

    // 把 source 的权重经锁页缓冲搬到显存槽位 slot
    void AsyncLoader::load(std::size_t slot, const void *source)
    {
        if(source == nullptr)
        {
            throw std::invalid_argument("source is nullptr");
        }
        // 调用at会自动检查 slot 是否超出范围，超出范围会抛出异常
        auto& dest = slots_.at(slot);
        auto& staging_slot = staging_.at(next_staging_);
        // void*不能直接进行指针加法，因为void*是无类型指针，不清楚加1应该移动多少字节
        auto *host = static_cast<unsigned char *>(pinned_.data()) + next_staging_ * block_bytes_;
        next_staging_ = (next_staging_ + 1) % staging_.size();

        if(staging_slot.busy)
        {
            // 非阻塞查询是否完成
            const auto status = cudaEventQuery(staging_slot.transferred.get());
            // 未完成，等待完成
            if (status == cudaErrorNotReady)
            {
                const auto begin = std::chrono::steady_clock::now();
                check_cuda(cudaEventSynchronize(staging_slot.transferred.get()), "wait for staging slot");
                host_wait_ms_ += std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
            }
            else
            {
                check_cuda(status, "query staging slot");
            }
        }
        std::memcpy(host, source, block_bytes_);

        const auto stream = mode_ == TransferMode::serial ? compute_.get() : copy_.get();

        if(mode_ == TransferMode::overlap && dest.used)
        {
            // 等待槽位的计算完成
            check_cuda(cudaStreamWaitEvent(stream, dest.consumed.get(), 0), "wait for expert consumed before replacing expert");
        }
        auto *device_slot_location = static_cast<unsigned char *>(device_.data()) + slot * block_bytes_;
        check_cuda(cudaMemcpyAsync(device_slot_location, host, block_bytes_, cudaMemcpyHostToDevice, stream), "copy expert weights");
        check_cuda(cudaEventRecord(dest.ready.get(), stream), "record expert ready");
        check_cuda(cudaEventRecord(staging_slot.transferred.get(), stream), "record staging transfer");
        dest.loaded = true;
        staging_slot.busy = true;
    }

    const void* AsyncLoader::wait_ready(std::size_t slot)
    {
        const auto &entry = slots_.at(slot);
        // 当前slot没有加载过权重，直接抛异常
        if (!entry.loaded)
            throw std::logic_error("expert slot has not been loaded");

        if(mode_ == TransferMode::overlap)
        {
            // 等待槽位的拷贝完成
            check_cuda(cudaStreamWaitEvent(compute_.get(), entry.ready.get(), 0), "wait for expert weight load");
        }
        return static_cast<unsigned char *>(device_.data()) + slot * block_bytes_;
    }

    // 外部使用计算流后，需要标记槽位 slot 已被使用
    void AsyncLoader::mark_used(std::size_t slot)
    {
        auto &entry = slots_.at(slot);
        check_cuda(cudaEventRecord(entry.consumed.get(), compute_.get()), "record expert consumed");
        entry.used = true;
    }

    void AsyncLoader::synchronize() const
    {
        check_cuda(cudaStreamSynchronize(copy_.get()), "finish expert transfers");
        check_cuda(cudaStreamSynchronize(compute_.get()), "finish expert computations");
    }
}  // namespace moe_cache
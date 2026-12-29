#pragma once
#include "moe_cache/weight_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/*
 * 异步分析存储类。
 * 相当于作为一个窗口，每次只读取一个专家的权重。
*/



namespace moe_cache
{

    struct IoConfig
    {
        std::size_t depth = 4;
        std::size_t merge = 4;
        bool direct = false;
    };

    struct IoStats
    {
        std::uint64_t requests = 0;
        std::uint64_t blocks = 0;
        std::uint64_t duplicates = 0;
        std::size_t peak_pending = 0;
        double wait_ms = 0.0f;
    };
    class AsyncFileStore final : public WeightStore
    {
        public:
            AsyncFileStore(const std::string& path,std::size_t bytes,std::size_t experts,IoConfig config);
            ~AsyncFileStore() override;
            // 接收一批已经确定需要从 SSD 读取的专家
            void prepare(const std::vector<ExpertKey> &misses);
            // 从 SSD 读取专家权重
            void read(ExpertKey key,WeightWord* out) override;
            // 获取本轮IO统计信息
            const IoStats& stats() const noexcept;
            // 获取当前使用的文件读取后端名称(例如：overlap、io_uring、async_pread)
            static const char* backend() noexcept;
            // 检查当前窗口是否已经完整消费
            void finish() const;
        private:
            struct Impl;
            std::unique_ptr<Impl> impl_;
    
    };
}
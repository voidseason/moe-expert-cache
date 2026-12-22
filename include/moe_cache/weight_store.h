#pragma once

#include "moe_cache/types.h"

#include <cstdint>
#include <cstddef>
#include <fstream> // std::ifstream
#include <string>  // std::string

namespace moe_cache
{

    using WeightWord = std::uint32_t;

    class WeightStore
    {
        public:
            explicit WeightStore(std::size_t block_bytes);
            virtual ~WeightStore() = default;
            std::size_t block_bytes() const noexcept { return bytes_; }
            std::size_t words() const noexcept { return bytes_ / sizeof(WeightWord); }
            // out由调用者提供，必须能提供words()个元素
            virtual void read(ExpertKey key, WeightWord* out) = 0;
        private:
            const std::size_t bytes_; // 每个专家的权重字节数

    };

    class SyntheticWeightStore final : public WeightStore
    {
        public:
            using WeightStore::WeightStore;
            void read(ExpertKey key, WeightWord* out) override;
    };

    class FileWeightStore final : public WeightStore
    {
        public:
            FileWeightStore(const std::string& path, std::size_t block_bytes, std::size_t experts_per_layer);
            void read(ExpertKey key, WeightWord* out) override;
        private:
            std::ifstream file_;
            std::size_t experts_;
            std::uint64_t layers_;
    };
}
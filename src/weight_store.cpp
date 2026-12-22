#include "moe_cache/weight_store.h"

#include <stdexcept>
#include <limits>
#include <iostream>

namespace moe_cache
{

    namespace{
        WeightWord mix(WeightWord x)
        {
            x ^= x >> 13U;
            x *= 0x85ebca6bU;
            return x ^ (x >> 16U);
        }
    }
    WeightStore::WeightStore(std::size_t block_bytes) : bytes_(block_bytes)
    {
        if (bytes_ == 0 || bytes_ % sizeof(WeightWord) != 0)
        {
            throw std::invalid_argument("block size must be a positive multiple of 4");
        }
    }

    // out由调用者提供，必须能提供words()个元素
    void SyntheticWeightStore::read(ExpertKey key, WeightWord* out)
    {
        const auto seed = mix(key.expert) + mix(key.layer + 0x9e3779b9U);
        for (std::size_t i = 0; i < words(); ++i)
        {
            out[i] = mix(seed + static_cast<WeightWord>(i) * 0x9e3779b9U);
        }
    }

    FileWeightStore::FileWeightStore(const std::string &path, std::size_t bytes, std::size_t experts)
        : WeightStore(bytes), file_(path, std::ios::binary | std::ios::ate), experts_(experts)
    {
        if (!file_.is_open())
        {
            throw std::runtime_error("failed to open weight file "+ path);
        }
        if (experts == 0 || bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        {
            throw std::invalid_argument("invalid weight file geometry");
        }
        const std::streamoff end = file_.tellg();
        if (end <= 0)
        {
            throw std::runtime_error("empty or unreadable weight file");
        }
        const auto size = static_cast<std::uint64_t>(end);
        // 先除后取余，避免直接计算一层的字节数时溢出。
        if (size % bytes != 0 || (size / bytes) % experts != 0)
        {
            throw std::runtime_error("incomplete layer in weight file");
        }
        this->layers_ = size / bytes / experts;
    }   

    void FileWeightStore::read(ExpertKey key, WeightWord* out)
    {
        if (key.layer >= layers_)
        {
            throw std::out_of_range("layer index of range");
        }
        if (key.expert >= experts_)
        {
            throw std::out_of_range("expert index of range");
        }
        // 先检查层号和层内编号，保证乘积小于文件长度，也防止越界编号落到下一层。
        const auto index = static_cast<std::uint64_t>(key.layer) * experts_ + key.expert;
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(index * block_bytes()));
        if (!file_.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(block_bytes())))
        {
            throw std::runtime_error("incomplete read at expert block " + std::to_string(index));
        }
    }
}

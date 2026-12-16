#pragma once
#include <cstddef>
#include <string_view>
#include <stdexcept>
#include <charconv>
#include <string>
#include <limits>

inline std::size_t positive_arg(std::string_view value, const char *name)
{
    std::size_t number = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end || number == 0)
    {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return number;
}

// 数量乘以单位字节数，溢出时抛 std::overflow_error。
inline std::size_t byte_count(std::size_t count, std::size_t bytes)
{
    if (bytes != 0 && count > std::numeric_limits<std::size_t>::max() / bytes)
    {
        throw std::overflow_error("byte count overflows size_t");
    }
    return count * bytes;
}
#pragma once
#include <cstddef>
#include <string_view>
#include <stdexcept>
#include <charconv>
#include <string>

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
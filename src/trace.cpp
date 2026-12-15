#include "moe_cache/trace.h"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace moe_cache
{
    namespace
    {
        // 返回去掉首尾空白后的视图，不拷贝字符。
        std::string_view trim(std::string_view value)
        {
            const std::size_t begin = value.find_first_not_of(" \t\r");
            if (begin == std::string_view::npos)
                return {};
            return value.substr(begin, value.find_last_not_of(" \t\r") - begin + 1);
        }

        // 解析成 32 位无符号整数。必须整个字段都是数字：
        // 负号、小数点、尾部多余字符都会被拒绝。
        std::uint32_t parse_id(std::string_view field)
        {
            field = trim(field);
            if (field.empty())
                throw std::invalid_argument("missing ID");

            std::uint32_t id = 0;
            const auto end = field.data() + field.size();
            // from_chars会支持类型安全/溢出检测，按目标类型精确
            const auto result = std::from_chars(field.data(), end, id);
            if (result.ec != std::errc{} || result.ptr != end)
            {
                throw std::invalid_argument("ID must be a 32-bit unsigned integer");
            }
            return id;
        }

    } // namespace

    std::vector<ExpertKey> read_trace(const std::string &filename)
    {
        std::ifstream file(filename);
        if (!file)
            throw std::runtime_error("cannot open trace: " + filename);

        // 表头必须严格匹配。Windows 编辑器会写入 BOM 和 \r，不去掉就会被误判。
        std::string line;
        if (std::getline(file, line) && line.compare(0, 3, "\xef\xbb\xbf") == 0)
        {
            line.erase(0, 3);
        }
        // std::getline(file, line);
        if (trim(line) != "layer_id,expert_id")
        {
            throw std::runtime_error("trace header must be layer_id,expert_id");
        }

        std::vector<ExpertKey> trace;
        std::size_t line_number = 1; // 表头是第 1 行，报错行号要和编辑器显示的一致
        while (std::getline(file, line))
        {
            ++line_number;
            if (trim(line).empty())
                continue; // 行尾 \r 会让末行变成空串

            const std::size_t comma = line.find(',');
            try
            {
                if (comma == std::string::npos)
                    throw std::invalid_argument("missing comma");
                const std::string_view row = line;
                trace.push_back({parse_id(row.substr(0, comma)), parse_id(row.substr(comma + 1))});
            }
            catch (const std::invalid_argument &error)
            {
                throw std::runtime_error(filename + ":" + std::to_string(line_number) + ": " + error.what());
            }
        }
        // getline 返回 false 可能是读到了文件尾，也可能是读取失败。
        if (!file.eof())
            throw std::runtime_error("failed while reading trace: " + filename);
        if (trace.empty())
            throw std::runtime_error("trace has no access records");
        return trace;
    }

} // namespace moe_cache
#include "moe_cache/weight_store.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

/*
测试文件权重源类FileWeightStore的定位读取、越界处理、不完整文件和文件打开后被截短的情况
*/



namespace
{

void write_fixture(const std::string &path, std::size_t byte_count)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);

    if (!file)
    {
        throw std::runtime_error("无法创建测试文件");
    }

    for (std::size_t i = 0; i < byte_count; ++i)
    {
        file.put(static_cast<char>(i));
    }

    if (!file)
    {
        throw std::runtime_error("写入测试文件失败");
    }
}

// 每个测试使用独立目录，结束后只清理自己创建的文件。
class FileWeightStoreTest : public ::testing::Test
{
protected:
    std::filesystem::path directory;
    std::string path;

    void SetUp() override
    {
        const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
        directory = "file_weight_test_" + std::to_string(id);
        if (!std::filesystem::create_directory(directory))
            throw std::runtime_error("无法创建测试目录");
        path = (directory / "weights.bin").string();
        write_fixture(path, 96);
    }

    void TearDown() override
    {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(directory, error);
    }
};

// 验证可按专家编号读取权重块，并能向文件前方重新定位。
TEST_F(FileWeightStoreTest, ReadsBlocksInReverseOrder)
{
    moe_cache::FileWeightStore store(path, 16, 3);
    std::vector<moe_cache::WeightWord> buffer(store.words());

    // 先读文件末尾的块，再向前定位。
    store.read({1, 2}, buffer.data());
    const auto* bytes = reinterpret_cast<const unsigned char*>(buffer.data());
    for (std::size_t i = 0; i < 16; ++i)
        EXPECT_EQ(bytes[i], 80U + i);

    store.read({0, 1}, buffer.data());
    for (std::size_t i = 0; i < 16; ++i)
        EXPECT_EQ(bytes[i], 16U + i);
}

// 验证越界的层号和专家编号会被拒绝。
TEST_F(FileWeightStoreTest, RejectsOutOfRangeKeys)
{
    moe_cache::FileWeightStore store(path, 16, 3);
    std::vector<moe_cache::WeightWord> buffer(store.words());
    EXPECT_THROW(store.read((moe_cache::ExpertKey{2, 0}), buffer.data()), std::out_of_range);
    EXPECT_THROW(store.read((moe_cache::ExpertKey{0, 3}), buffer.data()), std::out_of_range);
}

// 验证非法专家数、缺失文件、空文件和不完整文件会被拒绝。
TEST_F(FileWeightStoreTest, RejectsInvalidInputs)
{
    EXPECT_THROW(moe_cache::FileWeightStore(path, 16, 0), std::invalid_argument);
    EXPECT_THROW(moe_cache::FileWeightStore(path + ".missing", 16, 3), std::runtime_error);

    // 空文件、不完整的块和不完整的层都不应被接受。
    for (std::size_t size : {0U, 95U, 80U})
    {
        write_fixture(path, size);
        EXPECT_THROW(moe_cache::FileWeightStore(path, 16, 3), std::runtime_error);
    }
}
// 验证文件打开后被截短时，读取不完整权重块会抛异常。
TEST_F(FileWeightStoreTest, ThrowsWhenFileIsTruncatedAfterOpening)
{
    // 构造时文件完整，共两层、每层三个专家。
    moe_cache::FileWeightStore store(path, 16, 3);

    std::vector<moe_cache::WeightWord> buffer(store.words());

    // 将文件从 96 字节截短到 88 字节。
    // 专家 {1, 2} 原来位于第 80～95 字节，
    // 截短后只剩第 80～87 字节，共 8 字节。
    std::error_code error;
    std::filesystem::resize_file(path, 88, error);

    // 确保测试环境真的完成了截短。
    ASSERT_FALSE(error) << "截短测试文件失败：" << error.message();

    // 需要读取 16 字节，实际只剩 8 字节，应抛出异常。
    EXPECT_THROW(
        store.read((moe_cache::ExpertKey{1, 2}), buffer.data()),
        std::runtime_error);
}
} // namespace

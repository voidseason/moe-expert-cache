#pragma once

#include <cstddef>
#include <cstdint> 
#include <memory>  
#include <string>  

namespace moe_cache
{
    // 异步文件读取队列的抽象基类。
    class FileQueue
    {
        public:
            virtual ~FileQueue() = default;

            // 获取当前打开文件的总字节数
            virtual std::uint64_t size() const = 0;

            /*
             * 提交一次异步文件读取请求。
             *
             * id     : 请求的唯一编号，回收完成前不可复用
             * offset : 文件读取的起始字节偏移
             * bytes  : 本次需要读取的字节数
             * out    : 调用者提供的目标缓冲区
             *
             * 注意：
             * 1. submit() 返回不代表读取已经完成
             * 2. 调用者必须保证缓冲区在读取完成前始终有效
             * 3. 在途请求数量不能超过队列深度
             * 4. 提交失败时抛出异常
             */
            virtual void submit(
                std::uint64_t id,
                std::uint64_t offset,
                std::uint64_t bytes,
                std::uint8_t* out) = 0;

            /*
             * 等待并回收一个已经完成的 I/O 请求。
             *
             * preferred : 优先希望等待的请求编号。
             *
             * 返回值：
             * 实际完成并被回收的请求编号。
             *
             * 注意：
             * 1. 允许返回其他已经完成的请求。
             * 2. 如果没有请求完成，可以阻塞等待。
             * 3. 读取失败或实际读取字节数不足时抛出异常。
             */
            virtual std::size_t complete(std::size_t preferred) = 0;
    };
    /*
    * 工厂函数，根据当前操作系统创建对应的文件队列。
    *
    * path   : 权重文件路径。
    * depth  : 最大在途 I/O 请求数量。
    * direct : 是否启用直接 I/O。
    *
    * 返回值：
    * 持有具体文件队列对象的智能指针。
    */
    std::unique_ptr<FileQueue> open_queue(const std::string &path,std::size_t depth,bool direct);
}
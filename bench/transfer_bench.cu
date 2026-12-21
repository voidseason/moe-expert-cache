/*
transfer_bench.cu
* @brief 测试 CUDA 主机到显存的拷贝带宽

transfer_bench 65536 1000      # 64 KiB
transfer_bench 262144 200      # 256 KiB
transfer_bench 4194304 20      # 4 MiB
*/
#include "bench_args.h"
#include "moe_cache/cuda_resources.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char *argv[])
{
    using namespace moe_cache;
    if (argc != 3)
    {
        std::cerr << "Usage: transfer_bench BYTES ITERATIONS\n";
        return 1;
    }

    try
    {
        const auto bytes = positive_arg(argv[1], "BYTES");
        const auto iterations = positive_arg(argv[2], "ITERATIONS");
        const auto total_bytes = byte_count(iterations, bytes);

        PinnedBuffer host(bytes);
        DeviceBuffer device(bytes);
        std::memset(host.data(), 0xa5, bytes);
        CudaStream stream;
        // 计时用的事件必须带计时功能，默认的 cudaEventDisableTiming 不行。
        CudaEvent start(cudaEventDefault);
        CudaEvent finish(cudaEventDefault);

        const auto enqueue_copy = [&]
        {
            check_cuda(cudaMemcpyAsync(device.data(), host.data(), bytes, cudaMemcpyHostToDevice, stream.get()),
                       "copy benchmark block");
        };

        // 预热：首次传输会触发设备端资源分配，这部分开销不能算进计时。
        enqueue_copy();
        check_cuda(cudaStreamSynchronize(stream.get()), "warm up transfer");

        // 正式计时：预热后，提交迭代次数的传输，记录开始和结束时间
        check_cuda(cudaEventRecord(start.get(), stream.get()), "start transfer timing");
        for (std::size_t i = 0; i < iterations; ++i)
            enqueue_copy();
        check_cuda(cudaEventRecord(finish.get(), stream.get()), "finish transfer timing");
        check_cuda(cudaEventSynchronize(finish.get()), "await timed transfers");

        float elapsed_ms = 0;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start.get(), finish.get()), "measure transfer time");
        if (elapsed_ms <= 0)
            throw std::runtime_error("transfer too short to time, increase ITERATIONS");

        // 读回核对放在计时之外：显存里的内容必须和源缓冲一致。
        std::vector<unsigned char> actual(bytes);
        check_cuda(cudaMemcpy(actual.data(), device.data(), bytes, cudaMemcpyDeviceToHost), "read back data");
        if (std::memcmp(actual.data(), host.data(), bytes) != 0)
        {
            throw std::runtime_error("transfer data verification failed");
        }

        // 带宽 = 总字节 / 总毫秒 / 1e6，单位 GB/s。小块会包含提交开销。
        std::cout << "block_bytes,iterations,elapsed_ms,h2d_gb_s\n"
                  << bytes << ',' << iterations << ',' << elapsed_ms << ','
                  << static_cast<double>(total_bytes) / elapsed_ms / 1e6 << '\n';
    }
    catch (const std::exception &error)
    {
        std::cerr << "transfer_bench: " << error.what() << '\n';
        return 1;
    }
}
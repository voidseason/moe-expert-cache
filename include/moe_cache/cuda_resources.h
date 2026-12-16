/*
    封装流、事件、锁页内存和显存的申请与释放。
    全是RAII类，确保资源在使用后被正确释放。
*/
#pragma once
#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace moe_cache{

    // 检查CUDA API调用（提交）是否成功（但是内部不检查是否运行正确）
    inline void check_cuda(cudaError_t status, const char *operation)
    {
        if (status != cudaSuccess)
        {
            throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
        }
    }

    class CudaStream
    {
        public:
            CudaStream()
            {
                check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
            }
            ~CudaStream()
            {
                cudaStreamSynchronize(stream_);
                cudaStreamDestroy(stream_);
            }
            CudaStream(const CudaStream &) = delete;
            CudaStream &operator=(const CudaStream &) = delete;

            cudaStream_t get() const noexcept { return stream_; }

        private:
            cudaStream_t stream_{};
    };

    class CudaEvent
    {
        public:
            explicit CudaEvent(unsigned flags = cudaEventDisableTiming)
            {
                check_cuda(cudaEventCreateWithFlags(&event_, flags), "cudaEventCreateWithFlags");
            }
            ~CudaEvent()
            {
                cudaEventDestroy(event_);
            }
            CudaEvent(const CudaEvent &) = delete;
            CudaEvent &operator=(const CudaEvent &) = delete;
            cudaEvent_t get() const noexcept { return event_; }
        private:
            cudaEvent_t event_{};
    };

    class DeviceBuffer
    {
        public:
            // 必须显示构造，否则可能会导致double free
            explicit DeviceBuffer(std::size_t bytes)
            {
                check_cuda(cudaMalloc(&data_, bytes), "cudaMalloc");
            }
            ~DeviceBuffer()
            {
                cudaFree(data_);
            }
            // 禁止复制构造和赋值
            DeviceBuffer(const DeviceBuffer &) = delete;
            DeviceBuffer &operator=(const DeviceBuffer &) = delete;
            void *data() const noexcept { return data_; }
        private:
            void* data_ = nullptr;
    };
    class PinnedBuffer
    {
        public:
            // 必须显示构造，否则可能会导致double free
            explicit PinnedBuffer(std::size_t bytes)
            {
                check_cuda(cudaMallocHost(&data_, bytes), "cudaMallocHost");
            }
            ~PinnedBuffer()
            {
                cudaFreeHost(data_);
            }
            // 禁止复制构造和赋值
            PinnedBuffer(const PinnedBuffer &) = delete;
            PinnedBuffer &operator=(const PinnedBuffer &) = delete;
            void *data() const noexcept { return data_; }
        private:
            void* data_ = nullptr;
    };
}
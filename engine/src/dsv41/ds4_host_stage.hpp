// Copies between a device and ordinary (pageable) host memory through one page-locked buffer.
// HIP pins the pages of a large pageable copy for its time only; when the kernel moves them meanwhile the copy engine faults
// ("Memory access fault ... Write access to a read-only page") and the process ends.  A conversation's state goes to and from
// std::vectors at every prompt and every change of slot, so those copies take this way.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::ds4 {
class HostStage {
public:
    static constexpr size_t kBytes = (size_t) 8 << 20;
    HostStage() = default;
    HostStage(const HostStage&) = delete;
    HostStage& operator=(const HostStage&) = delete;
    ~HostStage() { release(); }
    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (buf_ != nullptr) cudaFreeHost(buf_);
        buf_ = nullptr;
    }
    // host <- device after the work already on s; the bytes are there on return.  The caller has set s's device
    cudaError_t to_host(void* host, const void* dev, size_t n, cudaStream_t s) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cudaError_t e = room(); e != cudaSuccess) return e;
        for (size_t o = 0; o < n; o += kBytes) {
            const size_t m = std::min(kBytes, n - o);
            cudaError_t e = cudaMemcpyAsync(buf_, (const uint8_t*) dev + o, m, cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
            std::memcpy((uint8_t*) host + o, buf_, m);
        }
        return cudaSuccess;
    }
    // device <- host, in s's order; done on return
    cudaError_t to_device(void* dev, const void* host, size_t n, cudaStream_t s) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cudaError_t e = room(); e != cudaSuccess) return e;
        for (size_t o = 0; o < n; o += kBytes) {
            const size_t m = std::min(kBytes, n - o);
            std::memcpy(buf_, (const uint8_t*) host + o, m);
            cudaError_t e = cudaMemcpyAsync((uint8_t*) dev + o, buf_, m, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }

private:
    cudaError_t room() {
        return buf_ != nullptr ? cudaSuccess : cudaHostAlloc((void**) &buf_, kBytes, cudaHostAllocPortable);
    }
    std::mutex mu_;
    uint8_t* buf_ = nullptr;
};
}  // namespace strata::ds4

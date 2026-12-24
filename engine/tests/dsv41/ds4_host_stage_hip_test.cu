// ds4_host_stage.hpp: the bytes of every size, then two threads (a device each) that copy to and from vectors made and
// freed all the time, for SECONDS (argv[1], 10).  Small on the devices: 24 MB each.
#include "ds4_host_stage.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
using strata::ds4::HostStage;

int main(int argc, char** argv) {
    const int seconds = argc > 1 ? std::atoi(argv[1]) : 10;
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    HostStage stage;   // (one for both devices, as in the engine)
    std::atomic<long> bad{0}, copies{0};
    const auto fill = [](std::vector<uint8_t>& v, uint32_t seed) {
        std::minstd_rand r(seed + 1);
        size_t i = 0;
        for (; i + 4 <= v.size(); i += 4) { const uint32_t x = (uint32_t) r(); std::memcpy(v.data() + i, &x, 4); }
        for (; i < v.size(); ++i) v[i] = (uint8_t) r();
    };
    constexpr size_t kMax = (size_t) 24 << 20;
    const auto work = [&](int di, int secs) {
        CK(cudaSetDevice(di));
        cudaStream_t s;
        uint8_t* dev;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaMalloc((void**) &dev, kMax + 64));
        const auto once = [&](size_t n, size_t shift, uint32_t seed) {
            std::vector<uint8_t> a(n + shift), b(n + shift);
            fill(a, seed);
            CK(cudaMemsetAsync(dev, 0xA5, n + 64, s));
            CK(stage.to_device(dev + shift, a.data() + shift, n, s));
            CK(stage.to_host(b.data() + shift, dev + shift, n, s));
            if (std::memcmp(a.data() + shift, b.data() + shift, n) != 0) ++bad;
            uint8_t end[8];   // (nothing past the end)
            CK(stage.to_host(end, dev + shift + n, 8, s));
            for (uint8_t e : end) bad += e != 0xA5;
            ++copies;
        };
        if (secs == 0) {
            for (size_t n : {(size_t) 1, (size_t) 4095, (size_t) 4097, HostStage::kBytes - 1, HostStage::kBytes, HostStage::kBytes + 1, kMax - 32})
                for (size_t shift : {(size_t) 0, (size_t) 3}) once(n, shift, (uint32_t) n);
        } else {
            std::minstd_rand r((uint32_t) di + 7);
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(secs)) once(1 + (size_t) r() % (kMax - 64), r() % 16, (uint32_t) r());
        }
        CK(cudaFree(dev));
        CK(cudaStreamDestroy(s));
    };
    for (int d = 0; d < nd; ++d) work(d, 0);
    std::printf("sizes: %ld copies there and back, %ld bad\n", copies.load(), bad.load());
    std::vector<std::thread> th;
    for (int d = 0; d < nd; ++d) th.emplace_back(work, d, seconds);
    for (auto& t : th) t.join();
    std::printf("%d devices at once, %d s: %ld copies in all, %ld bad\n%s\n", nd, seconds, copies.load(), bad.load(), bad == 0 ? "ALL PASSED" : "FAILED");
    return bad != 0;
}

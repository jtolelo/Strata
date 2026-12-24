// The token / verify-window experts (ds4_iq's gate_up and down): the lean form against the usual one, bit for bit, on windows of
// 1 to 12 tokens with shared experts.  --bench: the speed of both.
#include "ds4_iq.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace iq = strata::ds4::gguf::iq;
#define CK(call)                                                                                    \
    do {                                                                                            \
        const cudaError_t e_ = (call);                                                              \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "GPU ERROR line %d: %s\n", __LINE__, cudaGetErrorString(e_));      \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

template <class V>
static V* up(const std::vector<V>& v) {
    V* d = nullptr;
    CK(cudaMalloc(&d, v.size() * sizeof(V)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}

// ms a call, the median of 5 batches of n calls
template <class F>
static double time_ms(int n, F f) {
    std::vector<double> v;
    for (int i = 0; i < 4; ++i) f();
    for (int b = 0; b < 5; ++b) {
        CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) f();
        CK(cudaDeviceSynchronize());
        v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n);
    }
    std::sort(v.begin(), v.end());
    return v[2];
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    constexpr int D = 5120, FF = 2304, K = 8, NE = 48;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    int bad = 0;
    const int types[] = {iq::kIQ1_S, iq::kIQ1_M, iq::kIQ2_XXS};
    for (int tg : types) {
        const int td = tg;
        const size_t gu = (size_t) FF * iq::row_bytes(tg, D), dn = (size_t) D * iq::row_bytes(td, FF);
        const size_t o1 = (gu + 255) & ~(size_t) 255, o2 = 2 * o1, stride = (o2 + dn + 255) & ~(size_t) 255;
        std::vector<uint32_t> w(stride * NE / 4);
        for (uint32_t& v : w) v = rng();
        // finite block scales: IQ1_S starts with its F16; IQ1_M spreads its bits over the last 8 bytes (exponent bits cleared)
        uint8_t* b = (uint8_t*) w.data();
        const auto scales = [&](uint8_t* m, int type, size_t bytes) {
            const size_t bb = (size_t) iq::block_bytes(type);
            for (size_t i = 0; i + bb <= bytes; i += bb) {
                if (type != iq::kIQ1_M) m[i + 1] = (uint8_t) (0x20 | (m[i + 1] & 0x83));
                else m[i + 55] = (uint8_t) ((m[i + 55] & 0x0f) | 0x20);
            }
        };
        for (int e = 0; e < NE; ++e) {
            scales(b + (size_t) e * stride, tg, gu);
            scales(b + (size_t) e * stride + o1, tg, gu);
            scales(b + (size_t) e * stride + o2, td, dn);
        }
        uint32_t* dw = up(w);
        for (int T : {1, 2, 4, 6, 12}) {
            const int ent = T * 8;
            std::vector<int8_t> xq((size_t) T * D), hq((size_t) ent * FF);
            std::vector<float> xd((size_t) T * D / 32), hd((size_t) ent * FF / 32);
            for (auto& v : xq) v = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& v : hq) v = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& v : xd) v = 0.01f * (1.0f + std::abs(nd(rng)));
            for (auto& v : hd) v = 0.01f * (1.0f + std::abs(nd(rng)));
            // the groups: each expert once with its entries (token t's pick j = entry 8 t + j), about a sixth of the picks shared
            std::vector<std::vector<int>> of(NE);
            for (int t = 0; t < T; ++t) {
                std::vector<int> p;
                while ((int) p.size() < K) {
                    const int e = bench ? (t * K + (int) p.size()) % NE : (int) (rng() % NE);
                    if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e);
                }
                for (int j = 0; j < K; ++j) of[p[j]].push_back(t * 8 + j);
            }
            std::vector<unsigned long long> gp;
            std::vector<int> gs{0}, ge;
            for (int e = 0; e < NE; ++e) {
                if (of[e].empty()) continue;
                gp.push_back((unsigned long long) (uintptr_t) dw + (size_t) e * stride);
                for (int v : of[e]) ge.push_back(v);
                gs.push_back((int) ge.size());
            }
            std::vector<int> ng{(int) gp.size()};
            iq::Args a{};
            float *h, *part;
            CK(cudaMalloc(&h, (size_t) ent * FF * 4));
            CK(cudaMalloc(&part, (size_t) ent * D * 4));
            a.grp_ptr = up(gp); a.grp_start = up(gs); a.grp_ent = up(ge); a.n_groups = up(ng);
            a.tr[1] = o1; a.tr[2] = o2;
            a.n_embd = D; a.n_ff = FF; a.limit = 10.0f;
            a.xq = up(xq); a.xd = up(xd); a.hq = up(hq); a.hd = up(hd);
            a.h = h; a.part = part; a.tg = tg; a.td = td;
            const int groups = T * K;
            std::vector<float> ref_h, ref_p;
            for (int lean : {0, 1}) {
                iq::lean_force(lean);
                if (bench) {
                    const double g = time_ms(60, [&] { iq::gate_up(a, groups, T, nullptr); }), d = time_ms(60, [&] { iq::down(a, groups, T, nullptr); });
                    std::printf("%-6s T=%-2d %s: gate/up %.1f us, down %.1f us, both %.1f us (%.0f GB/s of weights)\n", iq::name(tg), T, lean ? "lean " : "usual",
                                1000 * g, 1000 * d, 1000 * (g + d), (double) ng[0] * (2.0 * gu + dn) / 1e6 / (g + d));
                    continue;
                }
                std::vector<float> rh((size_t) ent * FF), rp((size_t) ent * D);
                CK(cudaMemset(h, 0x55, rh.size() * 4));
                CK(cudaMemset(part, 0x55, rp.size() * 4));
                if (!iq::gate_up(a, groups, T, nullptr) || !iq::down(a, groups, T, nullptr)) ++bad;
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(rh.data(), h, rh.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rp.data(), part, rp.size() * 4, cudaMemcpyDeviceToHost));
                if (lean == 0) {
                    ref_h = rh;
                    ref_p = rp;
                    double s = 0;
                    for (float v : rp) s += std::abs(v);
                    if (!(s > 0) || !std::isfinite(s)) { std::printf("the reference is not finite\n"); ++bad; }
                    continue;
                }
                const bool ok = std::memcmp(rh.data(), ref_h.data(), rh.size() * 4) == 0 && std::memcmp(rp.data(), ref_p.data(), rp.size() * 4) == 0;
                std::printf("%-6s T=%-2d %2d groups, lean: %s\n", iq::name(tg), T, ng[0], ok ? "the same bits" : "DIFFERENT");
                bad += !ok;
            }
            for (const void* p : {(const void*) a.grp_ptr, (const void*) a.grp_start, (const void*) a.grp_ent, (const void*) a.n_groups, (const void*) a.xq,
                                  (const void*) a.xd, (const void*) a.hq, (const void*) a.hd, (const void*) h, (const void*) part})
                cudaFree((void*) p);
        }
        cudaFree(dw);
    }
    if (bench) return 0;
    std::printf(bad ? "FAILED: %d\n" : "ALL PASSED\n", bad);
    return bad ? 1 : 0;
}

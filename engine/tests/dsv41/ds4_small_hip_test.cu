// ds4_small_hip.inc's kernels against the usual ones, bit for bit, then the time of each: the indexer's scores, the hyper-connections' mix + split and pre-norm.
#include "ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace strata::ds4;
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
static int g_bad = 0;
struct Buf { void* p; size_t n; bool host; };
// the outputs of f with the usual kernels and with the lean ones; then both times
static void check(const char* name, const std::vector<Buf>& out, const std::function<void()>& f) {
    std::vector<std::vector<uint8_t>> ref;
    bool same = true;
    double us[2];
    for (int lean = 0; lean < 2; ++lean) {
        small_lean_force(lean ? 7 : 0);
        for (const Buf& b : out) { if (b.host) std::memset(b.p, 0, b.n); else CK(cudaMemset(b.p, 0, b.n)); }
        CK(cudaDeviceSynchronize());
        f();
        CK(cudaDeviceSynchronize());
        for (size_t i = 0; i < out.size(); ++i) {
            std::vector<uint8_t> v(out[i].n);
            if (out[i].host) std::memcpy(v.data(), out[i].p, out[i].n); else CK(cudaMemcpy(v.data(), out[i].p, out[i].n, cudaMemcpyDeviceToHost));
            if (!lean) ref.push_back(v); else same = same && v == ref[i];
        }
        std::vector<double> t;
        for (int b = 0; b < 5; ++b) {
            CK(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) f();
            CK(cudaDeviceSynchronize());
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
        }
        std::sort(t.begin(), t.end());
        us[lean] = t[2];
    }
    std::printf("%-44s %s  usual %6.1f us, lean %6.1f us\n", name, same ? "the same bits" : "DIFFERENT    ", us[0], us[1]);
    g_bad += !same;
}

// f on inputs that change from call to call (in[i] <- src[i] + a shift), nothing waited for in between, as in a decode: what one launch
// leaves in the caches must not reach the next
struct In { float* p; const float* src; size_t n, shift; };
static void moving(const char* name, const std::vector<In>& in, const std::vector<Buf>& out, const std::function<void()>& f) {
    constexpr int N = 200;
    std::vector<std::vector<uint8_t>> res[2];
    size_t tot = 0;
    for (const Buf& b : out) tot += b.n;
    for (int lean = 0; lean < 2; ++lean) {
        small_lean_force(lean ? 7 : 0);
        char* keep = nullptr;
        CK(cudaMalloc(&keep, tot * N));
        for (const Buf& b : out) CK(cudaMemset(b.p, 0, b.n));
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < N; ++i) {
            for (const In& v : in) CK(cudaMemcpyAsync(v.p, v.src + (size_t) (i % 16) * v.shift, v.n * 4, cudaMemcpyDeviceToDevice, nullptr));
            f();
            size_t at = tot * i;
            for (const Buf& b : out) { CK(cudaMemcpyAsync(keep + at, b.p, b.n, cudaMemcpyDeviceToDevice, nullptr)); at += b.n; }
        }
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < N; ++i) {
            std::vector<uint8_t> v(tot);
            CK(cudaMemcpy(v.data(), keep + tot * i, tot, cudaMemcpyDeviceToHost));
            res[lean].push_back(v);
        }
        cudaFree(keep);
    }
    int d = 0;
    for (int i = 0; i < N; ++i) d += res[0][i] != res[1][i];
    std::printf("%-44s %s (%d of %d calls differ)\n", name, d ? "DIFFERENT" : "the same bits", d, N);
    g_bad += d != 0;
}

int main() {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    const auto normal = [&](size_t n, float s) { std::vector<float> v(n); for (float& f : v) f = s * nd(rng); return v; };
    char nm[96];
    {   // the indexer
        constexpr int H = 32, HD = 128, N = 6000, BLK = 128, CS = 64;
        float *q = up(normal((size_t) kWin * H * HD, 1.0f)), *w = up(normal((size_t) kWin * 64, 0.3f)), *o;
        CK(cudaMalloc(&o, (size_t) kWin * N * 4));
        for (int fmt : {(int) kKvFp4p, (int) kKvBf16}) {
            const size_t rb = kv_row_bytes(fmt, HD);
            std::vector<uint8_t> k(rb * N);
            for (size_t i = 0; i < k.size(); ++i) k[i] = (uint8_t) rng();
            for (int r = 0; r < N; ++r) {
                if (fmt == kKvFp4p) for (int g = 0; g < 4; ++g) k[r * rb + 64 + g] = (uint8_t) (120 + rng() % 12);
                else for (int c = 0; c < HD; ++c) { const float f = nd(rng); std::memcpy(&k[r * rb + 2 * c], (const char*) &f + 2, 2); }
            }
            uint8_t* dk = up(k);
            std::vector<int> cand((size_t) kWin * CS);
            for (int& c : cand) c = (int) (rng() % (N / BLK));
            int* dc = up(cand);
            const float* qs = up(normal((size_t) 40 * H * HD, 1.0f)), *ws = up(normal((size_t) 40 * 64, 0.3f));
            for (int T : {1, 6}) {
                Rows lim{};
                for (int t = 0; t < kWin; ++t) lim.n[t] = 700, lim.k[t] = 1;
                std::snprintf(nm, sizeof nm, "index_score %s T=%d, moving inputs", fmt == kKvFp4p ? "fp4 " : "bf16", T);
                moving(nm, {{q, qs, (size_t) T * H * HD, H * HD}, {w, ws, (size_t) T * 64, 64}}, {{o, (size_t) N * 4 * T, false}},
                       [&] { index_score(q, w, dk, H, HD, T, 700, nullptr, CS, BLK, lim, o, N, nullptr, fmt); });
            }
            for (int T : {1, 6}) for (int n : {40, 700, 5000}) for (int c : {0, 1}) {
                Rows lim{};
                for (int t = 0; t < kWin; ++t) lim.n[t] = c ? N - 200 : n - 3 * t, lim.k[t] = c ? std::max(1, n / BLK) : 1;
                std::snprintf(nm, sizeof nm, "index_score %s T=%d n=%d%s", fmt == kKvFp4p ? "fp4 " : "bf16", T, n, c ? " candidates" : "");
                check(nm, {{o, (size_t) kWin * N * 4, false}}, [&] { index_score(q, w, dk, H, HD, T, n, c ? dc : nullptr, CS, BLK, lim, o, N, nullptr, fmt); });
            }
        }
    }
    {   // the hyper-connections
        constexpr int HC = 4, D = 5120, NM = (2 + HC) * HC;
        float *h = up(normal((size_t) kWin * HC * D, 1.0f)), *fn = up(normal((size_t) NM * HC * D, 0.01f)), *sc = up(normal(3, 1.0f)), *ba = up(normal(32, 0.5f));
        float *wn = up(normal(D, 1.0f)), *mx = up(normal(kWin * 8, 0.5f)), *mix, *pre, *post, *comb, *x;
        unsigned* cnt = up(std::vector<unsigned>(kWin, 0u));
        CK(cudaMalloc(&mix, kWin * 32 * 4)); CK(cudaMalloc(&pre, kWin * 8 * 4)); CK(cudaMalloc(&post, kWin * 8 * 4)); CK(cudaMalloc(&comb, kWin * 64 * 4));
        CK(cudaMalloc(&x, (size_t) kWin * D * 4));
        const float *hs = up(normal((size_t) 40 * HC * D, 1.0f)), *ms = up(normal(40 * 8, 0.5f));
        for (int T : {1, 6}) {
            std::snprintf(nm, sizeof nm, "hc_mix_split T=%d, moving inputs", T);
            moving(nm, {{h, hs, (size_t) T * HC * D, HC * D}}, {{mix, kWin * 32 * 4, false}, {pre, kWin * 8 * 4, false}, {post, kWin * 8 * 4, false}, {comb, kWin * 64 * 4, false}},
                   [&] { hc_mix_split(h, fn, HC * D, NM, T, 1e-6f, mix, cnt, sc, ba, HC, 3, 1e-6f, pre, post, comb, nullptr); });
            std::snprintf(nm, sizeof nm, "hc_pre_norm T=%d, moving inputs", T);
            moving(nm, {{h, hs, (size_t) T * HC * D, HC * D}, {mx, ms, (size_t) T * 8, 8}}, {{x, (size_t) kWin * D * 4, false}},
                   [&] { hc_pre_norm(h, mx, wn, D, HC, T, 1e-6f, x, nullptr); });
        }
        for (int T : {1, 6, (int) kWin}) {
            for (int it : {3, 20}) {
                std::snprintf(nm, sizeof nm, "hc_mix_split T=%d, %d iterations", T, it);
                check(nm, {{mix, kWin * 32 * 4, false}, {pre, kWin * 8 * 4, false}, {post, kWin * 8 * 4, false}, {comb, kWin * 64 * 4, false}},
                      [&] { hc_mix_split(h, fn, HC * D, NM, T, 1e-6f, mix, cnt, sc, ba, HC, it, 1e-6f, pre, post, comb, nullptr); });
            }
            for (int n : {0, 1}) {
                std::snprintf(nm, sizeof nm, "hc_pre_norm T=%d%s", T, n ? "" : " no norm");
                check(nm, {{x, (size_t) kWin * D * 4, false}}, [&] { hc_pre_norm(h, mx, n ? wn : nullptr, D, HC, T, 1e-6f, x, nullptr); });
            }
        }
    }
    std::printf(g_bad ? "FAILED: %d\n" : "ALL PASSED\n", g_bad);
    return g_bad ? 1 : 0;
}

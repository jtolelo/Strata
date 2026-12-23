// The chunked prompt's matrix-core attention against the scalar kernel (a heads_per_block asks for it), and their speed.
#include "ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
static typename V::value_type* up(const V& v) {
    typename V::value_type* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(v[0])));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    constexpr int H = 64, D = 512, WIN = 128, TOPK = 512, NCKV = 8192;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    const size_t rb = kv_row_bytes(kKvFp4, D);
    std::vector<uint8_t> ckv(rb * NCKV);
    for (uint8_t& b : ckv) b = (uint8_t) rng();
    for (int r = 0; r < NCKV; ++r)
        for (int i = 0; i < D / 16; ++i) ckv[r * rb + D / 2 + i] = (uint8_t) (0x18 + rng() % 24);   // (E4M3 scales, finite)
    int bad = 0;
    struct Case { int T, R, t0; long long p0; float sharp; bool f16; };   // f16: queries that FP16 holds exactly
    // a prompt's start (short windows, few or no selected rows), its middle, a layer without selected rows, a sharp softmax (its scores
    // are large, so the queries' rounding to FP16 shows in them: with exact queries only the kernels' own difference is left)
    const Case cases[] = {{300, 2, 0, 0, 1.0f, false}, {512, 1, 256, 6000, 1.0f, false}, {256, 0, 0, 4096, 1.0f, false},
                          {512, 2, 0, 9000, 40.0f, true}, {2048, 1, 0, 8000, 4.0f, false}};
    for (const Case& c : cases) {
        const int rows = c.t0 + c.T;
        std::vector<float> q((size_t) c.T * H * D), sink(H);
        for (float& v : q) {
            v = c.sharp * nd(rng);
            if (c.f16) v = (float) (_Float16) v;
        }
        for (float& v : sink) v = nd(rng);
        std::vector<uint16_t> win((size_t) (WIN + rows) * D);
        for (uint16_t& v : win) {
            const float f = 0.5f * nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t) (u >> 16);
        }
        std::vector<int> sel((size_t) c.T * TOPK);
        for (int t = 0; t < c.T; ++t) {
            const int most = c.R > 0 ? (int) std::max<long long>(1, std::min<long long>(NCKV, (c.p0 + c.t0 + t + 1) / c.R)) : 1;
            for (int i = 0; i < TOPK; ++i) sel[(size_t) t * TOPK + i] = (int) (rng() % (unsigned) most);
        }
        AttnRows ar;
        ar.gen = 1; ar.p0 = c.p0; ar.t0 = c.t0; ar.win = WIN; ar.R = c.R; ar.kcap = TOPK;
        float *dq = up(q), *ds = up(sink), *o;
        uint16_t* dw = up(win); int* dsel = up(sel); uint8_t* dc = up(ckv);
        CK(cudaMalloc(&o, q.size() * 4));
        std::vector<float> r[3];
        double ms[2] = {0, 0};
        for (int m = 0; m < 3; ++m) {   // scalar, matrix, matrix again (the same bits)
            CK(cudaMemset(o, 0xff, q.size() * 4));
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            auto go = [&] { sparse_attn(dq, dw, dc, dsel, TOPK, ar, ds, H, D, c.T, 1.0f / std::sqrt((float) D), o, nullptr, kKvFp4, m == 0 ? 8 : 0); };
            go(); CK(cudaEventRecord(e0)); go(); go(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float t = 0;
            CK(cudaEventElapsedTime(&t, e0, e1));
            if (m < 2) ms[m] = t / 2;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            r[m].resize(q.size());
            CK(cudaMemcpy(r[m].data(), o, q.size() * 4, cudaMemcpyDeviceToHost));
        }
        double s2 = 0, e2 = 0, worst = 0;
        for (size_t i = 0; i < q.size(); i += D) {
            double s = 0, e = 0;
            for (int k = 0; k < D; ++k) { const double a = r[0][i + k], b = r[1][i + k]; s += a * a; e += (a - b) * (a - b); }
            s2 += s; e2 += e;
            const double w = std::sqrt(e / s);
            if (!(w <= worst)) worst = w;   // (NaN: kept)
        }
        const double rel = std::sqrt(e2 / s2);
        const bool same = std::memcmp(r[1].data(), r[2].data(), r[1].size() * 4) == 0, differs = std::memcmp(r[0].data(), r[1].data(), r[1].size() * 4) != 0;
        const bool ok = s2 > 0 && rel < 2e-3 && worst < 2e-2 && same && differs;   // (the same bits as the scalar kernel: the matrix one did not run)
        std::printf("T %4d ratio %d at %5lld: relative error %.2e (worst row %.2e)%s  scalar %7.2f ms  matrix %7.2f ms (%.1fx)  %s\n", c.T, c.R,
                    c.p0 + c.t0, rel, worst, same ? "" : "  NOT REPEATABLE", ms[0], ms[1], ms[0] / ms[1], ok ? "PASS" : "FAIL");
        bad += !ok;
        for (void* p : {(void*) dq, (void*) ds, (void*) dw, (void*) dsel, (void*) dc, (void*) o}) cudaFree(p);
    }
    std::printf(bad ? "FAILED: %d\n" : "ALL PASSED\n", bad);
    return bad ? 1 : 0;
}

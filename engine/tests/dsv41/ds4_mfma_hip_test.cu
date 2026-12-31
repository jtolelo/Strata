// The matrix-core prompt tiles (hipk) against the scalar F32 tiles, for the i-quant types: the same sets, uneven rows an expert.
// --bench / --bench-flat / --bench-skew: their speed at a prompt chunk's rows, uneven / the same for every expert / very uneven.
// "listed": with SetArgs::tiles, only the blocks that have rows - the same bits.
#include "ds4_iq.cuh"

#include <cuda_runtime.h>

#include <cmath>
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

static float half_f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? INFINITY : std::ldexp((float) (m + 1024), e - 25);
    return s ? -v : v;
}
struct Kind { const char* name; int type, bytes; bool d; };   // d: the block starts with its F16 scale

int main(int argc, char** argv) {
    const bool flat = argc > 1 && std::string(argv[1]) == "--bench-flat", skew = argc > 1 && std::string(argv[1]) == "--bench-skew", bench = flat || skew || (argc > 1 && std::string(argv[1]) == "--bench");
    constexpr int D = 4096, FF = 2304;
    const Kind kinds[] = {{"IQ1_S", iq::kIQ1_S, 50, true}, {"IQ1_M", iq::kIQ1_M, 56, false}, {"IQ2_XXS", iq::kIQ2_XXS, 66, true},
                          {"IQ2_XS", iq::kIQ2_XS, 74, true}, {"IQ2_S", iq::kIQ2_S, 82, true}};
    const int NE = bench ? 96 : 9;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    int bad = 0;
    if (!iq::hipk_force(1)) { std::printf("SKIPPED: no matrix-core tiles on this device\n"); return 77; }
    for (const Kind& k : kinds) {
        if (bench && k.type != iq::kIQ1_S && k.type != iq::kIQ2_XXS) continue;
        const size_t gu = (size_t) FF * (D / 256) * k.bytes, dn = (size_t) D * (FF / 256) * k.bytes;
        const size_t o1 = (gu + 255) & ~(size_t) 255, o2 = 2 * o1, stride = (o2 + dn + 255) & ~(size_t) 255;
        std::vector<uint8_t> w(stride * NE);
        for (size_t i = 0; i + 4 <= w.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&w[i], &r, 4); }
        for (int e = 0; e < NE; ++e)
                for (size_t part : {(size_t) 0, o1, o2})
                    for (size_t b = 0; b < (part == o2 ? dn : gu); b += k.bytes) {
                        const uint16_t h = (uint16_t) (0x1400 + (rng() & 0x3ff));   // ~0.001 .. 0.002
                        uint8_t* p = &w[e * stride + part + b];
                        if (k.d) std::memcpy(p, &h, 2);
                        else   // IQ1_M: the scale's nibbles are the top bits of the four words of 3-bit scales
                            for (int i = 0; i < 4; ++i) p[49 + 2 * i] = (uint8_t) ((p[49 + 2 * i] & 0x0f) | (((h >> (4 * i)) & 15) << 4));
                    }
        uint8_t* dw; CK(cudaMalloc(&dw, w.size())); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        for (int mean : bench ? (skew ? std::vector<int>{8, 16, 26, 31} : std::vector<int>{21, 43, 85, 170}) : std::vector<int>{0}) {
            std::vector<int> b(NE + 1, 0);
            const int fixed[9] = {21, 40, 5, 17, 64, 150, 33, 0, 129};
            int mx = 0;
            for (int e = 0; e < NE; ++e) {
                const int r = flat ? mean : bench ? std::min(1024, (int) (mean * (skew ? std::exp(1.5f * nd(rng) - 1.125f) : std::exp(0.8f * nd(rng) - 0.32f)))) : fixed[e];
                b[e + 1] = b[e] + r; mx = std::max(mx, r);
            }
            const int R = b[NE];
            std::vector<float> x((size_t) R * D);
            for (float& v : x) v = nd(rng);
            std::vector<int> ix(R);
            for (int i = 0; i < R; ++i) ix[i] = (int) (((long long) i * 7919) % R);
            float *dx, *dy; int *db, *di; uint16_t *dh, *dh0;
            CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dy, (size_t) R * D * 4)); CK(cudaMalloc(&db, (NE + 1) * 4)); CK(cudaMalloc(&di, R * 4));
            CK(cudaMalloc(&dh, (size_t) R * FF * 2)); CK(cudaMalloc(&dh0, (size_t) R * FF * 2));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, b.data(), (NE + 1) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(di, ix.data(), R * 4, cudaMemcpyHostToDevice));
            iq::SetArgs a{};
            a.wbase = dw; a.stride = stride; a.tr[0] = 0; a.tr[1] = o1; a.tr[2] = o2; a.bounds = db; a.max_rows = mx; a.n_exp = NE;
            a.n_embd = D; a.n_ff = FF; a.limit = 10.0f; a.xf = dx; a.idx = di; a.tg = a.td = k.type;
            iq::SetArgs g = a, d = a;
            g.ldx = D; g.h = dh; g.ldo = FF; d.xh = dh0; d.ldx = FF; d.y = dy; d.ldo = D;
            std::vector<uint16_t> h[3]; std::vector<float> y[3];
            for (int mode = 0; mode < 3; ++mode) {   // 2: the matrix tiles, only the blocks that have rows
                iq::hipk_force(mode > 0);
                g.tiles = d.tiles = mode < 2 ? 0 : iq::set_tiles64(b.data(), NE, 16, 0);   // (16: the light kernels' rows)
                const long long l0 = iq::hipk_launches();
                if (bench) {
                    double ms[2];
                    for (int part = 0; part < 2; ++part) {
                        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                        auto go = [&] { if (part == 0) iq::set_gate_up(g, nullptr); else iq::set_down(d, nullptr); };
                        go(); go(); CK(cudaEventRecord(e0)); for (int i = 0; i < 8; ++i) go();
                        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float t = 0; CK(cudaEventElapsedTime(&t, e0, e1)); ms[part] = t / 8;
                        cudaEventDestroy(e0); cudaEventDestroy(e1);
                    }
                    const double f = 2.0 * R * D * FF;
                    std::printf("%-8s mean rows %3d max %4d  %s  gate/up %7.2f ms %6.1f TF   down %7.2f ms %6.1f TF   both %6.1f TF\n", k.name, mean, mx,
                                mode == 2 ? "listed" : mode ? "matrix" : "scalar", ms[0], 2 * f / ms[0] / 1e9, ms[1], f / ms[1] / 1e9, 3 * f / (ms[0] + ms[1]) / 1e9);
                    continue;
                }
                CK(cudaMemset(dh, 0, (size_t) R * FF * 2)); CK(cudaMemset(dy, 0, (size_t) R * D * 4));
                if (!iq::set_gate_up(g, nullptr)) { std::printf("%s: gate/up not taken\n", k.name); ++bad; }
                if (mode == 0) CK(cudaMemcpy(dh0, dh, (size_t) R * FF * 2, cudaMemcpyDeviceToDevice));   // both downs read the scalar tiles' h
                if (!iq::set_down(d, nullptr)) { std::printf("%s: down not taken\n", k.name); ++bad; }
                CK(cudaDeviceSynchronize());
                h[mode].resize((size_t) R * FF); y[mode].resize((size_t) R * D);
                CK(cudaMemcpy(h[mode].data(), dh, h[mode].size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y[mode].data(), dy, y[mode].size() * 4, cudaMemcpyDeviceToHost));
                if (mode >= 1 && iq::hipk_launches() - l0 != 2) { std::printf("%s: the matrix tiles were not used\n", k.name); ++bad; }
            }
            if (!bench) {
                double sh = 0, eh = 0, sy = 0, ey = 0;
                for (size_t i = 0; i < h[0].size(); ++i) { const double p = half_f(h[0][i]), q = half_f(h[1][i]); sh += p * p; eh += (p - q) * (p - q); }
                for (size_t i = 0; i < y[0].size(); ++i) { const double p = y[0][i], q = y[1][i]; sy += p * p; ey += (p - q) * (p - q); }
                const double rh = std::sqrt(eh / sh), ry = std::sqrt(ey / sy);
                const bool ok = sh > 0 && sy > 0 && rh < 2e-3 && ry < 2e-3;   // (NaN: not ok)
                std::printf("%-8s relative error: gate/up %.2e  down %.2e  (rms h %.3g, y %.3g)  %s\n", k.name, rh, ry, std::sqrt(sh / h[0].size()),
                            std::sqrt(sy / y[0].size()), ok ? "PASS" : "FAIL");
                bad += !ok;
                const bool same = std::memcmp(h[1].data(), h[2].data(), h[1].size() * 2) == 0 && std::memcmp(y[1].data(), y[2].data(), y[1].size() * 4) == 0;
                std::printf("%-8s only the blocks with rows: %s\n", k.name, same ? "the same bits" : "DIFFERENT");
                bad += !same;
            }
            for (void* p : {(void*) dx, (void*) dy, (void*) db, (void*) di, (void*) dh, (void*) dh0}) cudaFree(p);
        }
        cudaFree(dw);
    }
    std::printf(bad ? "FAILED: %d\n" : "ALL PASSED\n", bad);
    return bad ? 1 : 0;
}

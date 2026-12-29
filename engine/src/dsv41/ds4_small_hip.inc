// The decode's one-block kernels for 64-lane waves (gfx90a; DS4_SMALL_LEAN=0 turns them off).  Their time does not grow with the
// tokens: it is latency - loads that wait one for the other, reads of shared memory all lanes make at one address.  Here the
// loads are issued together, and values every lane shares come through scalar loads.  Every sum keeps its order, so the results are the same bits.
#define DS4_K4(p) ((const __attribute__((address_space(4))) float*) (uintptr_t) (p))   // (read-only for the launch: scalar loads)

// index_score_kernel, 64 positions a block, each wave 4 of the heads for all of them: a head's query in scalar loads, the heads'
// dots to shared memory, their weighted sum in the heads' order by wave 0
template <int KF>
__global__ void __launch_bounds__(512) index_score_w64_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                              const uint8_t* __restrict__ kc, int heads, int n,
                                                              const int* __restrict__ cand, int cand_stride, int blk, Rows lim,
                                                              float* __restrict__ out, long long out_stride) {
    constexpr int HD = 128;
    __shared__ float dots[32][64];
    const int lane = threadIdx.x & 63, h0 = 4 * (threadIdx.x >> 6);
    const int t = blockIdx.y, i = blockIdx.x * 64 + lane;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) p = i < n && i < lk * blk ? cand[(size_t) t * cand_stride + i / blk] * blk + i % blk : ln;
    const bool on = i < n && p < ln;
    if (on) {
        const uint8_t* kr = kc + (size_t) p * kv_row_bytes(KF, HD);
        const auto* qs = DS4_K4(q + (size_t) t * heads * HD);
        float kv[HD], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (KF == kKvFp4p) {
            const uint4* r = (const uint4*) kr;
            const uint4 cw[4] = {r[0], r[1], r[2], r[3]};
            const uint32_t sb = *(const uint32_t*) (kr + HD / 2);
#pragma unroll
            for (int x = 0; x < HD; ++x) {
                const uint4 c = cw[x >> 5];
                const int j = (x >> 3) & 3;
                const uint32_t v = j == 0 ? c.x : j == 1 ? c.y : j == 2 ? c.z : c.w;
                kv[x] = e2m1_val14(v >> (4 * (x & 7))) * 16384.0f * ue8m0_val((sb >> (8 * (x >> 5))) & 255u);
            }
        } else {
            const uint2* r = (const uint2*) kr;
            uint2 raw[HD / 4];
#pragma unroll
            for (int x = 0; x < HD / 4; ++x) raw[x] = r[x];
#pragma unroll
            for (int x = 0; x < HD; ++x) {
                const uint32_t v = (x & 2) ? raw[x >> 2].y : raw[x >> 2].x;
                kv[x] = bf16f((uint16_t) ((x & 1) ? v >> 16 : v));
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h0 + h >= heads) break;
#pragma unroll
            for (int x = 0; x < HD; ++x) acc[h] += qs[(h0 + h) * HD + x] * kv[x];
            dots[h0 + h][lane] = acc[h];
        }
    }
    __syncthreads();
    if (threadIdx.x >= 64 || i >= n) return;
    float s = 0.0f;
    if (on) {
        const auto* ws = DS4_K4(w + (size_t) t * 64);
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            s += fmaxf(dots[h][lane], 0.0f) * ws[h];
        }
    }
    (out + (long long) t * out_stride)[i] = on ? s : -INFINITY;
}

// hc_mix_split_kernel with its loads ten rows at a time (hcdim a multiple of kMixChunk * 1024)
constexpr int kMixChunk = 10;
// (no product fused with a sum: what the compiler makes of hc_mix_split_kernel's loop)
__device__ __forceinline__ float mix_dot4(const float4& a, const float4& b, float acc) {
#pragma clang fp contract(off)
    return acc + (a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
}
__global__ void __launch_bounds__(kThreads) hc_mix_split_lean_kernel(const float* __restrict__ h, const float* __restrict__ fn, int hcdim,
                                                                     float eps, float* mixes, unsigned* cnt,
                                                                     const float* __restrict__ scale, const float* __restrict__ base,
                                                                     int hc, int iters, float hc_eps, float* pre, float* post,
                                                                     float* comb) {
    const int m = blockIdx.x, t = blockIdx.y;
    const float4* w = (const float4*) (fn + (size_t) m * hcdim) + threadIdx.x;
    const float4* x = (const float4*) (h + (size_t) t * hcdim) + threadIdx.x;
    float acc = 0.0f, ss = 0.0f;
    for (int k = 0; k < hcdim / 4; k += kThreads * kMixChunk) {
        float4 hs[kMixChunk], ws[kMixChunk];
#pragma unroll
        for (int j = 0; j < kMixChunk; ++j) hs[j] = x[k + j * kThreads], ws[j] = w[k + j * kThreads];
#pragma unroll
        for (int j = 0; j < kMixChunk; ++j) {
            const float4 hv = hs[j], wv = ws[j];
            acc = mix_dot4(hv, wv, acc);
            ss = mix_dot4(hv, hv, ss);
        }
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    __shared__ unsigned last;
    __shared__ float smx[32];
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = acc * rsqrtf(ss / (float) hcdim + eps);
        __threadfence();
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {
        const int n = gridDim.x;
        smx[threadIdx.x] = threadIdx.x < n ? *(const volatile float*) (mixes + (size_t) t * 32 + threadIdx.x) : 0.0f;
        __syncwarp();
        hc_split_body<true>(smx, t, threadIdx.x, scale, base, hc, iters, hc_eps, pre, post, comb);
    }
    if (threadIdx.x == 0) cnt[t] = 0u;
}

// hc_pre_norm_kernel for 4 streams of 5120, its loads together
__global__ void __launch_bounds__(1024) hc_pre_norm_lean_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                                const float* __restrict__ w, int dim, float eps,
                                                                float* __restrict__ x) {
    const int t = blockIdx.x, e = threadIdx.x;
    h += (size_t) t * 4 * dim;
    x += (size_t) t * dim;
    const auto* mx = DS4_K4(mix + (size_t) t * 8);
    float v[5][4], we[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int s = 0; s < 4; ++s) v[j][s] = h[(size_t) s * dim + e + j * 1024];
        we[j] = w != nullptr ? w[e + j * 1024] : 1.0f;
    }
    float r[5], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        // the usual kernel's m0 h0 + m1 h1 + m2 h2 + m3 h3, as the compiler fuses it
        const float a = fmaf(mx[3], v[j][3], fmaf(mx[2], v[j][2], fmaf(mx[0], v[j][0], mx[1] * v[j][1])));
        r[j] = a;
        ss = fmaf(a, a, ss);
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < 5; ++j) x[e + j * 1024] = w != nullptr ? r[j] * inv * we[j] : r[j];
}

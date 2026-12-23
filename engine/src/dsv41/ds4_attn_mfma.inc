// Strata. The chunked prompt's packed-KV attention on the CDNA2 (gfx90a: MI210 / MI250) matrix cores: v_mfma_f32_32x32x8_f16 on 64-lane
// waves, F16 operands, F32 accumulation.  Included by ds4_kernels.cu; the same online softmax over key tiles as sparse_attn_wmma_kernel,
// with all 64 heads of a query in one block, so a decoded key serves every head.
//
// A tile is 32 keys.  Wave w has 32 heads (w & 1) and 256 of the 512 dims (w >> 1): its queries stay in registers, the scores of the two
// dim halves are summed through shared memory, and its 32 heads x 256 dims of the output are 8 accumulators.
// v_mfma_f32_32x32x8_f16: lane l gives 4 of the 8 k (4 (l >> 5) ..) of row / column l & 31, and holds D[8 (r >> 2) + 4 (l >> 5) + (r & 3)]
// [l & 31] in register r.
constexpr int kMaHeads = 64, kMaKeys = 32;
using ma_h4 = _Float16 __attribute__((ext_vector_type(4)));
using ma_f16 = float __attribute__((ext_vector_type(16)));
__device__ __forceinline__ ma_f16 ma_mfma(ma_h4 a, ma_h4 b, ma_f16 c) {
#if defined(__gfx90a__)
    return __builtin_amdgcn_mfma_f32_32x32x8f16(a, b, c, 0, 0, 0);
#else
    return c;
#endif
}

__global__ void __launch_bounds__(kThreads) sparse_attn_mfma_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                                                    const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                                    int sel_stride, AttnRows ar, const float* __restrict__ sink,
                                                                    int heads, float scale, float* __restrict__ out) {
    __shared__ __align__(16) uint16_t ks[kMaKeys * kFaLd];
    __shared__ float part[2][kMaHeads][kMaKeys];   // the scores of each half of the dims
    __shared__ __align__(16) uint16_t ps[kMaHeads][kMaKeys];
    __shared__ const uint8_t* rows[kMaKeys];
    __shared__ float m_run[kMaHeads], den[kMaHeads], ts[kMaHeads];
    const int tid = (int) threadIdx.x, wave = tid >> 6, half = (tid >> 5) & 1, l32 = tid & 31;
    const int hw = (wave & 1) * 32, dw = (wave >> 1) * 256;
    const int t = blockIdx.y, hb = blockIdx.x * kMaHeads;
    const long long ta = ar.t0 + t, pa = ar.p0 + ta;   // (a chunk's rows: ar.gen)
    const int w0 = (int) max((long long) ar.win - ar.p0, ta + 1);
    const int n_win = (int) (ar.win + ta - w0 + 1);
    const int n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    const uint16_t* wbase = win + (size_t) w0 * kFaD;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, kFaD);
    if (tid < kMaHeads) {
        m_run[tid] = -1e30f;
        den[tid] = 0.0f;
    }
    ma_h4 qr[32];
    {
        const float4* qp = (const float4*) (q + ((size_t) t * heads + hb + hw + l32) * kFaD + dw + half * 4);
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float4 v = qp[2 * k];
            qr[k] = ma_h4{(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
        }
    }
    auto head_of = [&](int r) { return hw + 8 * (r >> 2) + 4 * half + (r & 3); };   // register r's head
    ma_f16 o[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) o[f] = (ma_f16) 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kMaKeys) {
        const int nt = min(kMaKeys, total - t0);
        if (tid < nt) {
            const int j = t0 + tid;
            rows[tid] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * kFaD) : ckv + (size_t) sl[j - n_win] * crow;
        }
        __syncthreads();
        {   // the keys (they are the values too): 8 threads a row, 64 dims each
            const int sr = tid >> 3;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pt = (tid & 7) * 2 + p;
                uint4 tmp[4] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
                if (sr < nt) {
                    if (t0 + sr < n_win) {
                        const uint4* src = (const uint4*) (rows[sr] + pt * 64);
#pragma unroll
                        for (int i = 0; i < 4; ++i) tmp[i] = src[i];
                    } else {
                        unpack32(rows[sr], pt, tmp);
                    }
                }
                uint16_t* dst = ks + sr * kFaLd + pt * 32;   // (the rows past the last key: zeros)
                const uint16_t* b = (const uint16_t*) tmp;
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = __builtin_bit_cast(uint16_t, (_Float16) bf16f(b[i]));
            }
        }
        __syncthreads();
        {
            ma_f16 acc = (ma_f16) 0.0f;
            const ma_h4* kp = (const ma_h4*) (ks + l32 * kFaLd + dw + half * 4);
#pragma unroll
            for (int k = 0; k < 32; ++k) acc = ma_mfma(qr[k], kp[2 * k], acc);
#pragma unroll
            for (int r = 0; r < 16; ++r) part[wave >> 1][head_of(r)][l32] = acc[r];
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kMaHeads / 8; ++g) {   // the online softmax: 32 lanes a head, a key each
            const int h = (tid >> 5) * (kMaHeads / 8) + g;
            const float a = t0 + l32 < total ? (part[0][h][l32] + part[1][h][l32]) * scale : -INFINITY;
            const float mo = m_run[h], mn = fmaxf(mo, warp_max(a));
            const float p = expf(a - mn);
            ps[h][l32] = __builtin_bit_cast(uint16_t, (_Float16) p);
            const float s = warp_sum(p);
            __syncwarp();   // (every lane has read m_run)
            if (l32 == 0) {
                ts[h] = expf(mo - mn);
                den[h] = den[h] * ts[h] + s;
                m_run[h] = mn;
            }
        }
        __syncthreads();
        float cs[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) cs[r] = ts[head_of(r)];
        ma_h4 pr[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) pr[k] = *(const ma_h4*) &ps[hw + l32][k * 8 + half * 4];
#pragma unroll
        for (int f = 0; f < 8; ++f) {
#pragma unroll
            for (int r = 0; r < 16; ++r) o[f][r] *= cs[r];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t* v = ks + (k * 8 + half * 4) * kFaLd + dw + f * 32 + l32;
                const ma_h4 b = {__builtin_bit_cast(_Float16, v[0]), __builtin_bit_cast(_Float16, v[kFaLd]),
                                 __builtin_bit_cast(_Float16, v[2 * kFaLd]), __builtin_bit_cast(_Float16, v[3 * kFaLd])};
                o[f] = ma_mfma(pr[k], b, o[f]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int h = head_of(r);
        const float dv = den[h] + expf(sink[hb + h] - m_run[h]);
#pragma unroll
        for (int f = 0; f < 8; ++f) out[((size_t) t * heads + hb + h) * kFaD + dw + f * 32 + l32] = o[f][r] / dv;
    }
}

// Strata. The prompt sets of ds4_iq.cu on the CDNA2 (gfx90a: MI210 / MI250) matrix cores: v_mfma_f32_32x32x8_f16, F16 operands, F32
// accumulation, on 64-lane waves.  Included by ds4_iq_hip.inc inside namespace hipk; the same double-buffered F16 tiles as its
// set_kernel (each weight block decoded once a block-tile), with 4 waves of 64 lanes instead of 8 of 32.
//
// The operand layout of v_mfma_f32_32x32x8_f16: lane l holds 4 of the 8 k (4 (l >> 5) ..) of row / column l & 31; the result's 16
// registers of a lane are D[row = 8 g + 4 (l >> 5) + q][column = l & 31] at register 4 g + q.
using hv4 = _Float16 __attribute__((ext_vector_type(4)));
using fv16 = float __attribute__((ext_vector_type(16)));
__device__ __forceinline__ fv16 mfma32(hv4 a, hv4 b, fv16 c) {
#if defined(__gfx90a__)
    return __builtin_amdgcn_mfma_f32_32x32x8f16(a, b, c, 0, 0, 0);
#else
    return c;
#endif
}

// BM rows x BN weight rows a block, (4 / WN) x WN waves, S values of K a step
template <int T, bool GU, int BM, int BN, int WN, int S>
__global__ void __launch_bounds__(256) set_kernel_m(const SetArgs a) {
    constexpr int WM = 4 / WN, NM = GU ? 2 : 1, MT = BM / WM / 32, NT = BN / WN / 32, SB = S / 32, kL = S + 8;
    static_assert(MT >= 1 && NT >= 1 && MT * WM * 32 == BM && NT * WN * 32 == BN, "wave tiling");
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ int srow[BM];
    __shared__ __align__(16) _Float16 xs[2][BM][kL];
    __shared__ __align__(16) _Float16 ws[2][NM][BN][kL];
    int e = blockIdx.z, rt = blockIdx.x;
    if (a.tiles > 0)   // (the set's rt-th block of rows: the expert it is of, and which of that one's)
        for (;; ++e) {
            if (e >= a.n_exp) return;
            const int r = a.bounds[e + 1] - a.bounds[e];
            const int t = r <= a.skip_le || (a.skip_ge > 0 && r >= a.skip_ge) ? 0 : (r + BM - 1) / BM;
            if (rt < t) break;
            rt -= t;
        }
    const int lo = a.bounds[e] - a.row0, hi_r = a.bounds[e + 1] - a.row0;
    const int r0 = lo + rt * BM;
    if (r0 >= hi_r || hi_r - lo <= a.skip_le) return;   // (uniform)
    if (a.skip_ge > 0 && hi_r - lo >= a.skip_ge) return;
    load_tab<T>(tab);
    const int nr = min(BM, hi_r - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GU ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = (int) threadIdx.x, wave = tid >> 6, l32 = tid & 31, half = (tid >> 5) & 1;
    if (tid < BM) srow[tid] = GU ? a.idx[r0 + min(tid, nr - 1)] : r0 + min(tid, nr - 1);
    __syncthreads();
    const int nst = K / S;

    constexpr int NI = (NM * BN * SB + 255) / 256;                              // weight sub-blocks a thread
    constexpr int NX = GU ? (BM * (S / 4) + 255) / 256 : (BM * (S / 8) + 255) / 256;   // row chunks a thread
    struct Regs {
        int q[NI][8];
        _Float16 sc0[NI], sc1[NI];
        float4 xv[GU ? NX : 1];
        uint4 xu[GU ? 1 : NX];
    };
    auto fetch = [&](int s, Regs& R) {
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int it = tid + ii * 256;
            if (it < NM * BN * SB) {
                const int kbl = it % SB, col = (it / SB) % BN, mat = it / (SB * BN);
                Sub sb;
                decode<T>(blob + a.tr[GU ? mat : 2] + (size_t) (c0 + col) * rb, s * SB + kbl, tab, sb);
#pragma unroll
                for (int w = 0; w < 8; ++w) R.q[ii][w] = sb.q[w];
                R.sc0[ii] = (_Float16) (sb.d * (float) sb.s0);
                R.sc1[ii] = (_Float16) (sb.d * (float) sb.s1);
            }
        }
#pragma unroll
        for (int xi = 0; xi < NX; ++xi) {
            const int c = tid + xi * 256;
            if constexpr (GU) {
                if (c < BM * (S / 4))
                    R.xv[xi] = *(const float4*) (a.xf + (size_t) srow[c / (S / 4)] * a.ldx + (size_t) s * S + (c % (S / 4)) * 4);
            } else {
                if (c < BM * (S / 8))
                    R.xu[xi] = *(const uint4*) (a.xh + (size_t) srow[c / (S / 8)] * a.ldx + (size_t) s * S + (c % (S / 8)) * 8);
            }
        }
    };
    auto store = [&](const Regs& R, int b) {
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int it = tid + ii * 256;
            if (it < NM * BN * SB) {
                const int kbl = it % SB, col = (it / SB) % BN, mat = it / (SB * BN);
                const hv2 h0 = {R.sc0[ii], R.sc0[ii]}, h1 = {R.sc1[ii], R.sc1[ii]};
                uint2* dst = (uint2*) &ws[b][mat][col][kbl * 32];
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dst[w] = codes4(R.q[ii][w], h0);
                    dst[4 + w] = codes4(R.q[ii][4 + w], h1);
                }
            }
        }
#pragma unroll
        for (int xi = 0; xi < NX; ++xi) {
            const int c = tid + xi * 256;
            if constexpr (GU) {
                if (c < BM * (S / 4)) {
                    const float4 v = R.xv[xi];
                    const hv2 p = {(_Float16) v.x, (_Float16) v.y}, q = {(_Float16) v.z, (_Float16) v.w};
                    *(uint2*) &xs[b][c / (S / 4)][(c % (S / 4)) * 4] = make_uint2(as_u32(p), as_u32(q));
                }
            } else {
                if (c < BM * (S / 8)) *(uint4*) &xs[b][c / (S / 8)][(c % (S / 8)) * 8] = R.xu[xi];
            }
        }
    };

    const int wm = wave / WN, wn = wave % WN;
    fv16 acc[NM][MT][NT];
#pragma unroll
    for (int m = 0; m < NM; ++m)
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) acc[m][i][j] = (fv16) 0.0f;
    {
        Regs R0;
        fetch(0, R0);
        store(R0, 0);
    }
    __syncthreads();
    for (int s = 0; s < nst; ++s) {
        const int b = s & 1;
        Regs R;
        if (s + 1 < nst) fetch(s + 1, R);
#pragma unroll
        for (int kk = 0; kk < S / 8; ++kk) {
            hv4 af[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) af[i] = *(const hv4*) &xs[b][(wm * MT + i) * 32 + l32][kk * 8 + half * 4];
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const hv4 bf = *(const hv4*) &ws[b][m][(wn * NT + j) * 32 + l32][kk * 8 + half * 4];
#pragma unroll
                    for (int i = 0; i < MT; ++i)
                        if ((wm * MT + i) * 32 < nr) acc[m][i][j] = mfma32(af[i], bf, acc[m][i][j]);   // (a tile past the rows: skipped, uniform)
                }
        }
        if (s + 1 < nst) store(R, b ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int row = (wm * MT + i) * 32 + 8 * (q >> 2) + 4 * half + (q & 3);
            if (row >= nr) continue;
            const size_t lr = (size_t) (r0 + row);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = c0 + (wn * NT + j) * 32 + l32;
                if constexpr (GU) a.h[lr * a.ldo + col] = __half_as_ushort(__float2half_rn(swiglu(acc[0][i][j][q], acc[1][i][j][q], a.limit)));
                else a.y[lr * a.ldo + col] = acc[0][i][j][q];
            }
        }
}

template <int T, bool GU, int BM, int BN, int WN, int S>
inline bool runm(const SetArgs& a, cudaStream_t s) {
    static_assert(BM == 64, "SetArgs::tiles counts blocks of 64 rows");
    const unsigned ny = (unsigned) ((GU ? a.n_ff : a.n_embd) / BN);
    const dim3 grid = a.tiles > 0 ? dim3((unsigned) a.tiles, ny, 1u) : dim3((unsigned) ((a.max_rows + BM - 1) / BM), ny, (unsigned) a.n_exp);
    set_kernel_m<T, GU, BM, BN, WN, S><<<grid, 256, 0, s>>>(a);
    launches().fetch_add(1, std::memory_order_relaxed);
    return cudaPeekAtLastError() == cudaSuccess;
}
// The shapes that were the fastest on a MI210 with DeepSeek-V4.1-Flash-1214 IQ1_M (28 and 47 rows an expert): 64 rows x 128 gate and up
// columns, x 256 down columns (its K is short: a wider block reads the codebook and the rows fewer times).
template <int T, bool GU>
inline bool launch_m(const SetArgs& a, cudaStream_t s) {
    const int N = GU ? a.n_ff : a.n_embd;
    if constexpr (GU) {
        if (N % 128 == 0) return runm<T, GU, 64, 128, 4, 32>(a, s);
    } else {
        if (N % 256 == 0) return runm<T, GU, 64, 256, 4, 32>(a, s);
    }
    return runm<T, GU, 64, 64, 2, 32>(a, s);
}

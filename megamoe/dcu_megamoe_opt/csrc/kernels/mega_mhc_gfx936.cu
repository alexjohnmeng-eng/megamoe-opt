#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace megamoe_mhc {

// ============================================================================
// gfx936 Mega mHC (H=5120, hc_mult=4, 3-stage architecture)
//
// Packed weight: [48, 20480] BF16 (1.875 MiB), split into BF16 hi/lo pairs
// tiled for 16x16x16 BF16 MMAC (3 tiles of 16x16 per K16 slice).
//
// Boundary op (mega_mhc_gfx936):
//   Stage 1: mix_rmsnorm_5120_b8<640> (T > 40) or mix_rms_partials_5120 (T <= 40)
//   Stage 2: mhc_linear_tiled / mhc_linear_chains (Split-K MMAC over 4*H=20480)
//   Stage 3: gate_reduce_sinkhorn (Split-K reduce + DPP 4x4 Sinkhorn + norm epilogue)
//
// Stats-only op (mega_mhc_stats_gfx936):
//   Stage 1: mhc_linear_tiled<..., FuseSq=true> (fused MMAC + row sum-of-squares)
//   Stage 2: gate_reduce_sinkhorn<..., FuseSq=true>
// ============================================================================

namespace detail {

using B4 = uint16_t __attribute__((ext_vector_type(4)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));

__device__ inline float widen(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ inline uint16_t narrow(float x) {
    unsigned b = __float_as_uint(x);
    unsigned hi = b >> 16;
    unsigned finite = (b + 0x7fffu + (hi & 1u)) >> 16;
    unsigned nan = hi | unsigned((b & 0xffffu) != 0);
    return (b & 0x7fffffffu) > 0x7f800000u ? nan : finite;
}

__device__ inline uint16_t round_activation(float x) {
    unsigned bits = __float_as_uint(x);
    unsigned rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    return __builtin_isnan(x) ? 0x7fc0u : rounded;
}

__device__ inline F4 mmac(B4 a, B4 b, F4 c) {
#if defined(__gfx936__) || defined(__gfx928__) || defined(__gfx92a__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, c);
#else
    return c;
#endif
}

template <int Control>
__device__ inline float move_lane(float x) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), Control, 0xf, 0xf, false));
}

template <bool Row>
__device__ inline float sum4(float v) {
    if constexpr (Row) {
        v += move_lane<0xb1>(v);
        return v + move_lane<0x4e>(v);
    } else {
        v += move_lane<0x124>(v);
        return v + move_lane<0x128>(v);
    }
}

__device__ inline float divide(float x, float denom) {
    return x * __builtin_amdgcn_rcpf(denom);
}

struct Args {
    const uint16_t *x, *residual, *weight;
    const float *pre, *post, *comb, *scale, *bias;
    const void *fn;
    uint16_t *z, *y;
    float *pre_out, *post_out, *comb_out, *partial, *sq;
    int rows, hidden, splits, iters;
    float gate_eps, pre_eps, post_scale, sink_eps, norm_eps, norm_scale;
    int8_t *q_out, *q_local_out;
    float *scale_out, *scale_local_out;
};

__global__ void prepare_fn_kernel(const float* __restrict__ fn, B4* __restrict__ packed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kTotal = 1280 * 3 * 64;  // 245,760 B4 vectors = 48 * 20480 bf16
    if (idx >= kTotal) return;
    const int lane = idx & 63;
    const int rem = idx >> 6;
    const int n_tile = rem % 3;
    const int k16 = rem / 3;
    const int r16 = lane & 15;
    const int k4 = lane >> 4;
    const int planar_row = n_tile * 16 + r16;
    const bool is_lo = (planar_row >= 24);
    const int fn_row = is_lo ? (planar_row - 24) : planar_row;
    const int k_base = k16 * 16 + k4 * 4;
    const float* row_ptr = fn + static_cast<int64_t>(fn_row) * 20480 + k_base;
    B4 out;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float v = row_ptr[e];
        uint16_t hi = narrow(v);
        out[e] = is_lo ? narrow(v - widen(hi)) : hi;
    }
    packed[idx] = out;
}

// Stage 1 (T > 40): 640 threads x 8 bf16 = 5120 in 1 step, zero collapse LDS, B8 16B loads/stores.
template <int Threads, bool FuseQuant = false>
__global__ __launch_bounds__(Threads) void mix_rmsnorm_5120_b8(Args p) {
#pragma clang fp contract(off)
    constexpr int H = 5120;
    constexpr int Steps = H / (Threads * 8);
    int t = blockIdx.x, lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    int64_t token = int64_t(t) * H;
    F4 pre = *reinterpret_cast<const F4*>(p.pre + int64_t(t) * 4);
    F4 post = *reinterpret_cast<const F4*>(p.post + int64_t(t) * 4);
    F4 comb[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        comb[i] = *reinterpret_cast<const F4*>(p.comb + int64_t(t) * 16 + 4 * i);
    B8 u_reg[Steps];
    float sum_z = 0.f, sum_u = 0.f;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        int h = 8 * (threadIdx.x + Threads * s);
        B8 xv = *reinterpret_cast<const B8*>(p.x + token + h);
        float xf[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) xf[e] = widen(xv[e]);
        float old[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            B8 rv = *reinterpret_cast<const B8*>(p.residual + 4 * token + r * H + h);
            #pragma unroll
            for (int e = 0; e < 8; ++e) old[r][e] = widen(rv[e]);
        }
        float uf[8] = {};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            B8 zv;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = fmaf(post[r], xf[e], comb[0][r] * old[0][e]);
                v = fmaf(comb[1][r], old[1][e], v);
                v = fmaf(comb[2][r], old[2][e], v);
                v = fmaf(comb[3][r], old[3][e], v);
                zv[e] = round_activation(v);
                float f = widen(zv[e]);
                uf[e] = pre[r] * f + uf[e];
                sum_z = fmaf(f, f, sum_z);
            }
            *reinterpret_cast<B8*>(p.z + 4 * token + r * H + h) = zv;
        }
        B8 ru;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            ru[e] = round_activation(uf[e]);
            float f = widen(ru[e]);
            sum_u = fmaf(f, f, sum_u);
        }
        u_reg[s] = ru;
    }
    #pragma unroll
    for (int m = 32; m > 0; m >>= 1) {
        sum_z += __shfl_down(sum_z, m);
        sum_u += __shfl_down(sum_u, m);
    }
    __shared__ float norms[2][Threads / 64];
    if (!lane) {
        norms[0][wave] = sum_z;
        norms[1][wave] = sum_u;
    }
    __syncthreads();
    float z_tot = norms[0][0], u_tot = norms[1][0];
    #pragma unroll
    for (int w = 1; w < Threads / 64; ++w) {
        z_tot += norms[0][w];
        u_tot += norms[1][w];
    }
    if (!threadIdx.x)
        p.sq[t] = rsqrtf(z_tot / (4 * H) + p.gate_eps);
    float inv = rsqrtf(u_tot / H + p.norm_eps);
    B8 y_reg[FuseQuant ? Steps : 1];
    float row_max = 0.0f;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        int h = 8 * (threadIdx.x + Threads * s);
        B8 wv = *reinterpret_cast<const B8*>(p.weight + h);
        B8 uv = u_reg[s], yv;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            yv[e] = round_activation((widen(uv[e]) * inv) * (widen(wv[e]) * p.norm_scale));
            if constexpr (FuseQuant) {
                row_max = fmaxf(row_max, fabsf(widen(yv[e])));
            }
        }
        *reinterpret_cast<B8*>(p.y + token + h) = yv;
        if constexpr (FuseQuant) {
            y_reg[s] = yv;
        }
    }
    if constexpr (FuseQuant) {
        #pragma unroll
        for (int m = 32; m > 0; m >>= 1) {
            row_max = fmaxf(row_max, __shfl_xor(row_max, m, 64));
        }
        __shared__ float q_max[Threads / 64];
        if (!lane) {
            q_max[wave] = row_max;
        }
        __syncthreads();
        float amax = q_max[0];
        #pragma unroll
        for (int w = 1; w < Threads / 64; ++w) {
            amax = fmaxf(amax, q_max[w]);
        }
        const float row_absmax = fmaxf(amax, 1.0e-10f);
        if (!threadIdx.x) {
            const float sc = row_absmax / 127.0f;
            p.scale_out[t] = sc;
            if (p.scale_local_out) p.scale_local_out[t] = sc;
        }
        const float inv_scale = 127.0f / row_absmax;
        #pragma unroll
        for (int s = 0; s < Steps; ++s) {
            const int col = threadIdx.x + Threads * s;
            B8 yv = y_reg[s];
            union { uint2 v; int8_t b[8]; } qp;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float qf = fminf(fmaxf(rintf(widen(yv[e]) * inv_scale), -128.0f), 127.0f);
                qp.b[e] = static_cast<int8_t>(static_cast<int>(qf));
            }
            reinterpret_cast<uint2*>(p.q_out + token)[col] = qp.v;
            if (p.q_local_out) {
                reinterpret_cast<uint2*>(p.q_local_out + token)[col] = qp.v;
            }
        }
    }
}

// Stage 1 (T <= 40 segmented): 20 waves/row (256 cols/wave) for high CU occupancy on small replay batches.
__global__ void mix_rms_partials_5120(Args p) {
#pragma clang fp contract(off)
    constexpr int H = 5120;
    constexpr int parts = H / 256;
    int wave = blockIdx.x, lane = threadIdx.x & 63;
    int t = wave / parts, h = (wave % parts) * 256 + lane * 4;
    if (t >= p.rows) return;
    int64_t row = int64_t(t) * H;
    F4 pre = *reinterpret_cast<const F4*>(p.pre + int64_t(t) * 4);
    F4 post = *reinterpret_cast<const F4*>(p.post + int64_t(t) * 4);
    F4 comb[4], u = {};
    B4 x = *reinterpret_cast<const B4*>(p.x + row + h), old[4], y;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        comb[r] = *reinterpret_cast<const F4*>(p.comb + int64_t(t) * 16 + r * 4);
        old[r] = *reinterpret_cast<const B4*>(p.residual + row * 4 + r * H + h);
    }
    F4 squares_z = {}, squares_u = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        B4 z;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = fmaf(post[j], widen(x[e]), comb[0][j] * widen(old[0][e]));
            #pragma unroll
            for (int r = 1; r < 4; ++r)
                v = fmaf(comb[r][j], widen(old[r][e]), v);
            z[e] = round_activation(v);
            float f = widen(z[e]);
            u[e] = pre[j] * f + u[e];
            squares_z[e] = fmaf(f, f, squares_z[e]);
        }
        *reinterpret_cast<B4*>(p.z + 4 * row + j * H + h) = z;
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        y[e] = round_activation(u[e]);
        float f = widen(y[e]);
        squares_u[e] = fmaf(f, f, squares_u[e]);
    }
    *reinterpret_cast<B4*>(p.y + row + h) = y;
    float sz = (squares_z[0] + squares_z[1]) + (squares_z[2] + squares_z[3]);
    float sy = (squares_u[0] + squares_u[1]) + (squares_u[2] + squares_u[3]);
    #pragma unroll
    for (int m = 32; m; m /= 2) {
        sz += __shfl_down(sz, m);
        sy += __shfl_down(sy, m);
    }
    if (!lane) {
        p.sq[2LL * wave] = sz;
        p.sq[2LL * wave + 1] = sy;
    }
}

// Stage 2: PR #225 mhc_linear (with optional fused row-sq accumulation when FuseSq=true for stats-only).
template <int Width, int Waves, int Groups, bool Prefetch, bool FuseSq = false>
__global__ __launch_bounds__(Waves * 64) void mhc_linear_tiled(Args p) {
    constexpr int V = Width / 8;
    constexpr int Q = 16 * V / 64;
    constexpr int OutStride = FuseSq ? 25 : 24;
    __shared__ B8 tile[Waves][Groups][16][V + 1];
    int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
    int row = lane & 15, col = lane >> 4;
    int first = (blockIdx.x * Waves + wave) * 16 * Groups;
    int kdim = 4 * p.hidden, span = kdim / p.splits;
    int split = blockIdx.y, k0 = split * span;
    F4 acc[Groups][3] = {};
    float sq_acc[FuseSq ? Groups : 1][FuseSq ? Q : 1] = {};
    B8 next[Groups][Q];

    auto accum_sq_b8 = [](B8 v, float& s) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float f = widen(v[e]);
            s = fmaf(f, f, s);
        }
    };

    if constexpr (Prefetch) {
        #pragma unroll
        for (int g = 0; g < Groups; ++g)
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                int ix = lane + 64 * q;
                next[g][q] = *reinterpret_cast<const B8*>(
                    p.z + int64_t(min(first + 16 * g + ix / V, p.rows - 1)) * kdim + k0 + 8 * (ix % V));
            }
    }
    for (int offset = 0; offset < span; offset += Width) {
        #pragma unroll
        for (int g = 0; g < Groups; ++g)
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                int ix = lane + q * 64, m = ix / V, c = ix % V;
                B8 val;
                if constexpr (Prefetch) {
                    val = next[g][q];
                } else {
                    val = *reinterpret_cast<const B8*>(
                        p.z + int64_t(min(first + g * 16 + m, p.rows - 1)) * kdim + k0 + offset + c * 8);
                }
                tile[wave][g][m][c] = val;
                if constexpr (FuseSq) accum_sq_b8(val, sq_acc[g][q]);
            }
        __builtin_amdgcn_wave_barrier();
        if constexpr (Prefetch) {
            if (offset + Width < span) {
                #pragma unroll
                for (int g = 0; g < Groups; ++g)
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        int ix = lane + q * 64;
                        next[g][q] = *reinterpret_cast<const B8*>(
                            p.z + int64_t(min(first + g * 16 + ix / V, p.rows - 1)) * kdim + k0 + offset + Width + 8 * (ix % V));
                    }
            }
        }
        #pragma unroll
        for (int j = 0; j < Width / 16; ++j) {
            auto b = static_cast<const B4*>(p.fn) + int64_t((k0 + offset) / 16 + j) * 192 + lane;
            B4 w[3] = {b[0], b[64], b[128]};
            #pragma unroll
            for (int g = 0; g < Groups; ++g) {
                B4 a = reinterpret_cast<const B4*>(&tile[wave][g][row][0])[4 * j + col];
                #pragma unroll
                for (int n = 0; n < 3; ++n) acc[g][n] = mmac(a, w[n], acc[g][n]);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        int t = first + g * 16 + row;
        if (t < p.rows) {
            float* out = p.partial + (int64_t(t) * p.splits + split) * OutStride + col;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
                out[4 * e] = acc[g][0][e] + (e < 2 ? acc[g][1][e + 2] : acc[g][2][e - 2]);
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                out[16 + 4 * e] = acc[g][1][e] + acc[g][2][e + 2];
        }
        if constexpr (FuseSq) {
            // V=16 (Width=128) or V=32 (Width=256): reduce across V lanes per row.
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                float s = sq_acc[g][q];
                #pragma unroll
                for (int d = V / 2; d >= 1; d >>= 1) s += __shfl_xor(s, d, 64);
                int ix = lane + q * 64;
                int m = ix / V, c = ix % V;
                if (c == 0) {
                    int ts = first + g * 16 + m;
                    if (ts < p.rows)
                        p.partial[(int64_t(ts) * p.splits + split) * OutStride + 24] = s;
                }
            }
        }
    }
}

template <int Chains>
__global__ void mhc_linear_chains(Args p) {
    int lane = threadIdx.x, row = lane & 15, col = lane >> 4;
    int t = blockIdx.x * 16 + row;
    int kdim = 4 * p.hidden, span = kdim / p.splits, k0 = blockIdx.y * span;
    F4 acc[Chains][3] = {};
    const B4* b = static_cast<const B4*>(p.fn) + (k0 / 16) * 192 + lane;
    for (int off = 0; off < span; off += 16 * Chains) {
        #pragma unroll
        for (int j = 0; j < Chains; ++j) {
            int k = off + j * 16;
            B4 a = {};
            if (t < p.rows)
                a = *reinterpret_cast<const B4*>(p.z + int64_t(t) * kdim + k0 + k + col * 4);
            #pragma unroll
            for (int n = 0; n < 3; ++n)
                acc[j][n] = mmac(a, b[(off + j * 16) / 16 * 192 + 64 * n], acc[j][n]);
        }
    }
    if (t >= p.rows) return;
    #pragma unroll
    for (int j = 1; j < Chains; ++j)
        #pragma unroll
        for (int n = 0; n < 3; ++n) acc[0][n] += acc[j][n];
    float* out = p.partial + (int64_t(t) * p.splits + blockIdx.y) * 24 + col;
    #pragma unroll
    for (int e = 0; e < 4; ++e)
        out[4 * e] = acc[0][0][e] + (e < 2 ? acc[0][1][e + 2] : acc[0][2][e - 2]);
    #pragma unroll
    for (int e = 0; e < 2; ++e)
        out[16 + 4 * e] = acc[0][1][e] + acc[0][2][e + 2];
}

// Stage 3: PR #225 DPP Sinkhorn + gate reduction (supports Segmented, ParallelSplits, and FuseSq).
template <int Threads, bool ParallelSplits = false, bool Segmented = false, bool FuseSq = false>
__global__ __launch_bounds__(Threads) void gate_reduce_sinkhorn(Args p) {
    constexpr int OutStride = FuseSq ? 25 : 24;
    __shared__ float z_scale;
    if constexpr (Segmented) {
        int parts = p.hidden / 256;
        if (blockIdx.x >= p.rows) {
            int blocks = (p.hidden + Threads * 4 - 1) / (Threads * 4);
            int task = blockIdx.x - p.rows, t = task / blocks;
            int h = (task % blocks * Threads + threadIdx.x) * 4;
            float sy = 0;
            int lane = threadIdx.x & 63;
            if (lane < parts) sy = p.sq[2LL * (t * parts + lane) + 1];
            #pragma unroll
            for (int d = 16; d; d >>= 1) sy += __shfl_down(sy, d);
            float norm = rsqrtf(__shfl(sy, 0) / p.hidden + p.norm_eps);
            if (h < p.hidden) {
                B4* dst = reinterpret_cast<B4*>(p.y + int64_t(t) * p.hidden + h);
                B4 u = *dst, w = *reinterpret_cast<const B4*>(p.weight + h), o;
                #pragma unroll
                for (int e = 0; e < 4; ++e)
                    o[e] = round_activation((widen(u[e]) * norm) * (widen(w[e]) * p.norm_scale));
                *dst = o;
            }
            return;
        }
        if (threadIdx.x < 64) {
            float sz = threadIdx.x < parts ? p.sq[2LL * (blockIdx.x * parts + threadIdx.x)] : 0;
            #pragma unroll
            for (int d = 16; d; d >>= 1) sz += __shfl_down(sz, d);
            if (!threadIdx.x) z_scale = rsqrtf(sz / (4 * p.hidden) + p.gate_eps);
        }
    }
    int t = ParallelSplits ? blockIdx.x : blockIdx.x * (Threads / 16) + threadIdx.x / 16;
    int lane = threadIdx.x & 15;
    if (t >= p.rows) return;
    __shared__ float reduced[ParallelSplits ? Threads : 1];
    if constexpr (ParallelSplits) {
        int part = threadIdx.x / 32, n = threadIdx.x & 31;
        float sum = 0;
        if (n < OutStride)
            for (int i = part; i < p.splits; i += Threads / 32)
                sum += p.partial[(int64_t(t) * p.splits + i) * OutStride + n];
        reduced[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x < OutStride) {
            sum = reduced[n];
            #pragma unroll
            for (int i = 1; i < Threads / 32; ++i) sum += reduced[i * 32 + n];
            reduced[n] = sum;
        }
        __syncthreads();
        if (threadIdx.x >= 16) return;
    }
    auto proj = [&](int n) {
        float sum = 0.f;
        for (int s = 0; s < p.splits; ++s)
            sum += p.partial[(int64_t(t) * p.splits + s) * OutStride + n];
        return sum;
    };
    float inv;
    if constexpr (FuseSq) {
        float sz = ParallelSplits ? reduced[24] : proj(24);
        inv = rsqrtf(sz / (4 * p.hidden) + p.gate_eps);
    } else {
        inv = Segmented ? z_scale : p.sq[t];
    }
    if (lane < 8) {
        float val = ParallelSplits ? reduced[lane] : proj(lane);
        float logit = fmaf(val * inv, p.scale[lane >= 4], p.bias[lane]);
        float sig = 1.f / (1.f + expf(-logit));
        if (lane < 4) p.pre_out[int64_t(t) * 4 + lane] = sig + p.pre_eps;
        else p.post_out[int64_t(t) * 4 + lane - 4] = sig * p.post_scale;
    }
    float gv = ParallelSplits ? reduced[8 + lane] : proj(8 + lane);
    float g = fmaf(gv * inv, p.scale[2], p.bias[8 + lane]);
    float mx = fmaxf(g, move_lane<0xb1>(g));
    mx = fmaxf(mx, move_lane<0x4e>(mx));
    float v = expf(g - mx);
    v = divide(v, sum4<true>(v)) + p.sink_eps;
    v = divide(v, sum4<false>(v) + p.sink_eps);
    for (int i = 1; i < p.iters; ++i) {
        v = divide(v, sum4<true>(v) + p.sink_eps);
        v = divide(v, sum4<false>(v) + p.sink_eps);
    }
    p.comb_out[int64_t(t) * 16 + lane] = v;
}

std::mutex g_ws_ws_mutex;
std::unordered_map<int, torch::Tensor> g_ws_partial;
std::unordered_map<int, torch::Tensor> g_ws_sq;

float* get_ws_partial(const torch::Device& dev, int64_t needed) {
    const int idx = dev.index();
    std::lock_guard<std::mutex> lk(g_ws_ws_mutex);
    auto it = g_ws_partial.find(idx);
    if (it == g_ws_partial.end() || it->second.numel() < needed) {
        int64_t cap = std::max<int64_t>(needed, 4096LL * 10 * 25);
        g_ws_partial[idx] = torch::empty({cap}, torch::TensorOptions().dtype(at::kFloat).device(dev));
        it = g_ws_partial.find(idx);
    }
    return it->second.data_ptr<float>();
}

float* get_ws_sq(const torch::Device& dev, int64_t needed) {
    const int idx = dev.index();
    std::lock_guard<std::mutex> lk(g_ws_ws_mutex);
    auto it = g_ws_sq.find(idx);
    if (it == g_ws_sq.end() || it->second.numel() < needed) {
        int64_t cap = std::max<int64_t>(needed, 8192);
        g_ws_sq[idx] = torch::empty({cap}, torch::TensorOptions().dtype(at::kFloat).device(dev));
        it = g_ws_sq.find(idx);
    }
    return it->second.data_ptr<float>();
}

bool run_mega_mhc(
    const uint16_t* x_ptr, const uint16_t* res_ptr,
    const float* pre_ptr, const float* post_ptr, const float* comb_ptr,
    const void* fn_ptr, const float* scales_ptr, const float* bases_ptr,
    const uint16_t* w_ptr, uint16_t* nres_ptr, uint16_t* y_ptr,
    float* new_pre_ptr, float* new_post_ptr, float* new_comb_ptr,
    int64_t T, const torch::Device& dev, hipStream_t stream,
    float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
    float sinkhorn_eps, int num_sinkhorn_iters,
    float rmsnorm_eps, float rmsnorm_scale,
    int8_t* q_out_ptr = nullptr, float* scale_out_ptr = nullptr,
    int8_t* q_local_out_ptr = nullptr, float* scale_local_out_ptr = nullptr) {
    const bool segmented = (T <= 40);
    int s = segmented ? 80 : (T <= 128 ? 160 : (T <= 1024 ? 10 : 5));
    if (T <= 128 && !segmented) {
        s = (T > 64) ? 160 : 80;
    }
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    const bool is_capturing =
        (hipStreamIsCapturing(stream, &capture_status) == hipSuccess) &&
        (capture_status != hipStreamCaptureStatusNone);
    torch::Tensor ws_partial_tmp;
    torch::Tensor ws_sq_tmp;
    float* partial_ptr = nullptr;
    float* sq_ptr = nullptr;
    const int64_t partial_needed = T * s * 24;
    const int64_t sq_needed = segmented ? (T * 40) : T;
    if (is_capturing) {
        auto opts = torch::TensorOptions().dtype(at::kFloat).device(dev);
        ws_partial_tmp = torch::empty({partial_needed}, opts);
        ws_sq_tmp = torch::empty({sq_needed}, opts);
        partial_ptr = ws_partial_tmp.data_ptr<float>();
        sq_ptr = ws_sq_tmp.data_ptr<float>();
    } else {
        partial_ptr = get_ws_partial(dev, partial_needed);
        sq_ptr = get_ws_sq(dev, sq_needed);
    }
    const bool do_quant = (!segmented && q_out_ptr != nullptr && scale_out_ptr != nullptr);
    Args p{x_ptr, res_ptr, w_ptr, pre_ptr, post_ptr, comb_ptr, scales_ptr, bases_ptr,
           fn_ptr, nres_ptr, y_ptr, new_pre_ptr, new_post_ptr, new_comb_ptr,
           partial_ptr, sq_ptr, int(T), 5120, s, num_sinkhorn_iters,
           hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, rmsnorm_eps, rmsnorm_scale,
           q_out_ptr, q_local_out_ptr, scale_out_ptr, scale_local_out_ptr};

    if (segmented) {
        mix_rms_partials_5120<<<int(T * 20), 64, 0, stream>>>(p);
    } else if (do_quant) {
        mix_rmsnorm_5120_b8<640, true><<<int(T), 640, 0, stream>>>(p);
    } else {
        mix_rmsnorm_5120_b8<640, false><<<int(T), 640, 0, stream>>>(p);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "mega_mhc_gfx936 stage1 launch failed");

    if (T <= 16) {
        mhc_linear_tiled<256, 1, 1, false, false><<<dim3(1, s), 64, 0, stream>>>(p);
    } else if (T <= 32) {
        mhc_linear_tiled<256, 2, 1, false, false><<<dim3(1, s), 128, 0, stream>>>(p);
    } else if (T <= 40) {
        mhc_linear_tiled<256, 3, 1, false, false><<<dim3(1, s), 192, 0, stream>>>(p);
    } else if (T <= 64) {
        mhc_linear_tiled<128, 4, 1, false, false><<<dim3((int(T) + 63) / 64, s), 256, 0, stream>>>(p);
    } else if (T <= 128) {
        mhc_linear_chains<2><<<dim3((int(T) + 15) / 16, s), 64, 0, stream>>>(p);
    } else {
        mhc_linear_tiled<128, 4, 2, true, false><<<dim3((int(T) + 127) / 128, s), 256, 0, stream>>>(p);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "mega_mhc_gfx936 stage2 launch failed");

    if (segmented) {
        gate_reduce_sinkhorn<1024, true, true, false><<<int(T * 3), 1024, 0, stream>>>(p);
    } else if (T <= 128) {
        gate_reduce_sinkhorn<512, true, false, false><<<int(T), 512, 0, stream>>>(p);
    } else {
        gate_reduce_sinkhorn<128, false, false, false><<<(int(T) + 7) / 8, 128, 0, stream>>>(p);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "mega_mhc_gfx936 stage3 launch failed");
    return do_quant;
}

void run_mega_mhc_stats(
    const uint16_t* x_ptr, const void* fn_ptr,
    const float* scales_ptr, const float* bases_ptr,
    float* new_pre_ptr, float* new_post_ptr, float* new_comb_ptr,
    int64_t T, const torch::Device& dev, hipStream_t stream,
    float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
    float sinkhorn_eps, int num_sinkhorn_iters) {
    int s = (T <= 64) ? 80 : (T <= 128 ? 40 : (T <= 1024 ? 10 : 5));
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    const bool is_capturing =
        (hipStreamIsCapturing(stream, &capture_status) == hipSuccess) &&
        (capture_status != hipStreamCaptureStatusNone);
    torch::Tensor ws_partial_tmp;
    float* partial_ptr = nullptr;
    const int64_t partial_needed = T * s * 25;
    if (is_capturing) {
        ws_partial_tmp = torch::empty(
            {partial_needed}, torch::TensorOptions().dtype(at::kFloat).device(dev));
        partial_ptr = ws_partial_tmp.data_ptr<float>();
    } else {
        partial_ptr = get_ws_partial(dev, partial_needed);
    }
    Args p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scales_ptr, bases_ptr,
           fn_ptr, const_cast<uint16_t*>(x_ptr), nullptr,
           new_pre_ptr, new_post_ptr, new_comb_ptr,
           partial_ptr, nullptr, int(T), 5120, s, num_sinkhorn_iters,
           hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, 1e-6f, 1.0f,
           nullptr, nullptr, nullptr, nullptr};

    if (T <= 16) {
        mhc_linear_tiled<256, 1, 1, false, true><<<dim3(1, s), 64, 0, stream>>>(p);
    } else if (T <= 32) {
        mhc_linear_tiled<256, 2, 1, false, true><<<dim3(1, s), 128, 0, stream>>>(p);
    } else if (T <= 64) {
        mhc_linear_tiled<128, 4, 1, false, true><<<dim3(1, s), 256, 0, stream>>>(p);
    } else if (T <= 128) {
        mhc_linear_tiled<128, 4, 1, false, true><<<dim3((int(T) + 63) / 64, s), 256, 0, stream>>>(p);
    } else {
        mhc_linear_tiled<128, 4, 2, true, true><<<dim3((int(T) + 127) / 128, s), 256, 0, stream>>>(p);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "mega_mhc_gfx936 stats stage1 launch failed");

    if (T <= 128) {
        gate_reduce_sinkhorn<512, true, false, true><<<int(T), 512, 0, stream>>>(p);
    } else {
        gate_reduce_sinkhorn<128, false, false, true><<<(int(T) + 7) / 8, 128, 0, stream>>>(p);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "mega_mhc_gfx936 stats stage2 launch failed");
}

}  // namespace detail

torch::Tensor prepare_fn_gfx936(torch::Tensor fn) {
    TORCH_CHECK(fn.is_cuda() && fn.is_contiguous() && fn.scalar_type() == at::kFloat,
                "fn must be contiguous CUDA float32");
    TORCH_CHECK(fn.dim() == 2 && fn.size(0) == 24 && fn.size(1) == 20480,
                "fn must be [24, 20480]");
    const c10::cuda::CUDAGuard guard(fn.device());
    auto packed = torch::empty({48, 20480}, torch::TensorOptions().dtype(at::kBFloat16).device(fn.device()));
    constexpr int kTotal = 1280 * 3 * 64;
    detail::prepare_fn_kernel<<<(kTotal + 255) / 256, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        fn.data_ptr<float>(), reinterpret_cast<detail::B4*>(packed.data_ptr()));
    TORCH_CHECK(hipGetLastError() == hipSuccess, "prepare_fn_gfx936 launch failed");
    return packed;
}

bool mega_mhc_gfx936(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor pre_in,
    torch::Tensor post_in,
    torch::Tensor comb_in,
    torch::Tensor fn_packed,
    torch::Tensor mix_scales,
    torch::Tensor mix_bases,
    torch::Tensor rms_weight,
    torch::Tensor new_residual,
    torch::Tensor y_bf16,
    torch::Tensor new_pre,
    torch::Tensor new_post,
    torch::Tensor new_comb,
    double hc_norm_eps,
    double hc_pre_eps,
    double hc_post_scale,
    double sinkhorn_eps,
    int64_t num_sinkhorn_iters,
    double rmsnorm_eps,
    double rmsnorm_scale,
    std::optional<torch::Tensor> q_out = std::nullopt,
    std::optional<torch::Tensor> scale_out = std::nullopt,
    std::optional<torch::Tensor> q_local_out = std::nullopt,
    std::optional<torch::Tensor> scale_local_out = std::nullopt) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 2 && x.size(1) == 5120,
                "x must be contiguous CUDA bf16 [T, 5120]");
    const int64_t T = x.size(0);
    if (T == 0) return false;
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.scalar_type() == at::kBFloat16 &&
                residual.dim() == 3 && residual.size(0) == T && residual.size(1) == 4 && residual.size(2) == 5120,
                "residual must be contiguous CUDA bf16 [T, 4, 5120]");
    TORCH_CHECK(fn_packed.is_cuda() && fn_packed.is_contiguous() && fn_packed.scalar_type() == at::kBFloat16 &&
                fn_packed.numel() == 48 * 20480,
                "fn_packed must be contiguous CUDA bf16 [48, 20480]");
    int8_t* q_out_ptr = nullptr;
    float* scale_out_ptr = nullptr;
    int8_t* q_local_out_ptr = nullptr;
    float* scale_local_out_ptr = nullptr;
    if (q_out.has_value() && scale_out.has_value()) {
        const auto& qo = q_out.value();
        const auto& so = scale_out.value();
        TORCH_CHECK(qo.is_cuda() && qo.is_contiguous() && qo.dim() == 2 &&
                    qo.size(0) >= T && qo.size(1) == 5120 && qo.scalar_type() == at::kChar,
                    "q_out mismatch");
        TORCH_CHECK(so.is_cuda() && so.is_contiguous() && so.numel() >= T && so.scalar_type() == at::kFloat,
                    "scale_out mismatch");
        q_out_ptr = qo.data_ptr<int8_t>();
        scale_out_ptr = so.data_ptr<float>();
        if (q_local_out.has_value()) {
            const auto& ql = q_local_out.value();
            TORCH_CHECK(ql.is_cuda() && ql.is_contiguous() && ql.dim() == 2 &&
                        ql.size(0) >= T && ql.size(1) == 5120 && ql.scalar_type() == at::kChar,
                        "q_local_out mismatch");
            q_local_out_ptr = ql.data_ptr<int8_t>();
        }
        if (scale_local_out.has_value()) {
            const auto& sl = scale_local_out.value();
            TORCH_CHECK(sl.is_cuda() && sl.is_contiguous() && sl.numel() >= T && sl.scalar_type() == at::kFloat,
                        "scale_local_out mismatch");
            scale_local_out_ptr = sl.data_ptr<float>();
        }
    }
    const c10::cuda::CUDAGuard guard(x.device());
    hipStream_t stream = at::cuda::getCurrentHIPStream();
    return detail::run_mega_mhc(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        pre_in.data_ptr<float>(), post_in.data_ptr<float>(), comb_in.data_ptr<float>(),
        fn_packed.data_ptr(), mix_scales.data_ptr<float>(), mix_bases.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(rms_weight.data_ptr()),
        reinterpret_cast<uint16_t*>(new_residual.data_ptr()),
        reinterpret_cast<uint16_t*>(y_bf16.data_ptr()),
        new_pre.data_ptr<float>(), new_post.data_ptr<float>(), new_comb.data_ptr<float>(),
        T, x.device(), stream,
        static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps), static_cast<float>(hc_post_scale),
        static_cast<float>(sinkhorn_eps), static_cast<int>(num_sinkhorn_iters),
        static_cast<float>(rmsnorm_eps), static_cast<float>(rmsnorm_scale),
        q_out_ptr, scale_out_ptr, q_local_out_ptr, scale_local_out_ptr);
}

void mega_mhc_stats_gfx936(
    torch::Tensor x_flat,
    torch::Tensor fn_packed,
    torch::Tensor mix_scales,
    torch::Tensor mix_bases,
    torch::Tensor new_pre,
    torch::Tensor new_post,
    torch::Tensor new_comb,
    double hc_norm_eps,
    double hc_pre_eps,
    double hc_post_scale,
    double sinkhorn_eps,
    int64_t num_sinkhorn_iters) {
    TORCH_CHECK(x_flat.is_cuda() && x_flat.is_contiguous() && x_flat.scalar_type() == at::kBFloat16 &&
                x_flat.dim() == 2 && x_flat.size(1) == 20480,
                "x_flat must be contiguous CUDA bf16 [T, 20480]");
    const int64_t T = x_flat.size(0);
    if (T == 0) return;
    TORCH_CHECK(fn_packed.is_cuda() && fn_packed.is_contiguous() && fn_packed.scalar_type() == at::kBFloat16 &&
                fn_packed.numel() == 48 * 20480,
                "fn_packed must be contiguous CUDA bf16 [48, 20480]");
    const c10::cuda::CUDAGuard guard(x_flat.device());
    hipStream_t stream = at::cuda::getCurrentHIPStream();
    detail::run_mega_mhc_stats(
        reinterpret_cast<const uint16_t*>(x_flat.data_ptr()),
        fn_packed.data_ptr(), mix_scales.data_ptr<float>(), mix_bases.data_ptr<float>(),
        new_pre.data_ptr<float>(), new_post.data_ptr<float>(), new_comb.data_ptr<float>(),
        T, x_flat.device(), stream,
        static_cast<float>(hc_norm_eps), static_cast<float>(hc_pre_eps), static_cast<float>(hc_post_scale),
        static_cast<float>(sinkhorn_eps), static_cast<int>(num_sinkhorn_iters));
}

}  // namespace megamoe_mhc

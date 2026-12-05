#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace fp4_mqa_int8 {

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using uintx4    = unsigned __attribute__((ext_vector_type(4)));

constexpr int kSplitKV      = 256;
constexpr int kWaves        = 4;
constexpr int kTile         = 16;
constexpr int kTilesPerWave = kSplitKV / kWaves / kTile;
constexpr int kPageSlots    = 64;
constexpr int kPayloadBytes = 64;

__device__ __forceinline__ int32x4_t mmac_i8(long a, long b, int32x4_t c) {
#if defined(__gfx92a__)
    using i32x2 = int __attribute__((ext_vector_type(2)));
    return __builtin_hcu_mmac_i32_16x16x32_i8_clamp(
        __builtin_bit_cast(i32x2, a), __builtin_bit_cast(i32x2, b), c, 0);
#elif defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_i32_16x16x32i8(a, b, c);
#else
    return c;
#endif
}

__device__ __forceinline__ float ue8m0_to_pow2_m128(unsigned sk) {
    if (sk >= 2u && sk <= 254u) {
        return __uint_as_float((sk - 1u) << 23);
    }
    if (sk == 255u) return 0.0f;
    return ldexpf(1.0f, static_cast<int>(sk) - 128);
}

// 9-entry shift LUT in LDS: idx = clamp(sk - pk + 5, 0, 8), where pk = max(smin, smax - 3).
// d = idx - 5 in {-5..+3}:
//   d in {0,1,2,3}: exact lossless int8 shift (max 12<<3 = 96 <= 127)
//   d in {-4..-1}:  RNE right-shifted int8 for sub-dominant blocks (<= 1/16 of max block)
//   d <= -5 or NaN: 0
__device__ __forceinline__ void init_shift_lut(uint4* smem_lut) {
    const int tid = threadIdx.x;
    if (tid < 9) {
        static constexpr uint4 kTable[9] = {
            {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u}, // d <= -5
            {0x00000000u, 0x01000000u, 0x00000000u, 0xff000000u}, // d = -4
            {0x00000000u, 0x02010100u, 0x00000000u, 0xfeffff00u}, // d = -3
            {0x01000000u, 0x03020201u, 0xff000000u, 0xfdfefeffu}, // d = -2
            {0x02010000u, 0x06040302u, 0xfeff0000u, 0xfafcfdfeu}, // d = -1
            {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu}, // d =  0 (exact)
            {0x06040200u, 0x18100c08u, 0xfafcfe00u, 0xe8f0f4f8u}, // d = +1 (exact)
            {0x0c080400u, 0x30201810u, 0xf4f8fc00u, 0xd0e0e8f0u}, // d = +2 (exact)
            {0x18100800u, 0x60403020u, 0xe8f0f800u, 0xa0c0d0e0u}, // d = +3 (exact)
        };
        smem_lut[tid] = kTable[tid];
    }
}

__device__ __forceinline__ long decode_fp4x8_eo(unsigned x, uint4 lut) {
    const unsigned e_mag = x & 0x07070707u;
    const unsigned e_pos = __builtin_amdgcn_perm(lut.y, lut.x, e_mag);
    const unsigned e_neg = __builtin_amdgcn_perm(lut.w, lut.z, e_mag);
    const unsigned e_msk = __builtin_amdgcn_perm(0xffffffffu, 0u, (x >> 1) & 0x04040404u);
    const unsigned even  = (e_pos & ~e_msk) | (e_neg & e_msk);

    const unsigned xh    = x >> 4;
    const unsigned o_mag = xh & 0x07070707u;
    const unsigned o_pos = __builtin_amdgcn_perm(lut.y, lut.x, o_mag);
    const unsigned o_neg = __builtin_amdgcn_perm(lut.w, lut.z, o_mag);
    const unsigned o_msk = __builtin_amdgcn_perm(0xffffffffu, 0u, (xh >> 1) & 0x04040404u);
    const unsigned odd   = (o_pos & ~o_msk) | (o_neg & o_msk);

    return static_cast<long>(static_cast<uint64_t>(even) | (static_cast<uint64_t>(odd) << 32));
}

__global__ void __launch_bounds__(256) quantize_q_int8_eo_kernel(
    const uint4* __restrict__ q_u4,
    uint64_t* __restrict__ qi_u64,
    float* __restrict__ sc,
    int total_heads) {
    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int head_id = tid >> 4;
    const int lane16  = tid & 15;
    if (head_id >= total_heads) return;

    const uint4 raw = q_u4[head_id * 16 + lane16];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float((words[i] & 0xFFFFu) << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
        mx = fmaxf(mx, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 4, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 8, 64));

    const float scale = (mx > 1.0e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv   = (mx > 1.0e-12f) ? (127.0f / mx) : 0.0f;
    if (lane16 == 0) sc[head_id] = scale;

    uint32_t even = 0u, odd = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float fe = fminf(127.0f, fmaxf(-127.0f, rintf(v[2 * i] * inv)));
        float fo = fminf(127.0f, fmaxf(-127.0f, rintf(v[2 * i + 1] * inv)));
        even |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(fe))) << (i * 8));
        odd  |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(fo))) << (i * 8));
    }
    qi_u64[head_id * 16 + lane16] = static_cast<uint64_t>(even) | (static_cast<uint64_t>(odd) << 32);
}

template <typename PosT>
__global__ void __launch_bounds__(256) fused_q_rope_quant_int8_eo_weights_kernel(
    const uint4* __restrict__ q_u4,
    const float* __restrict__ freqs_real,
    int64_t freqs_stride,
    const PosT* __restrict__ positions,
    const uint16_t* __restrict__ raw_weights_bf16,
    float weight_scale,
    uint64_t* __restrict__ qi_u64,
    float* __restrict__ weights_scaled_out,
    int T, int H) {
    const int tid = blockIdx.x * 256 + threadIdx.x;
    const int head_id = tid >> 4;
    const int lane16  = tid & 15;
    if (head_id >= T * H) return;

    const uint4 raw = q_u4[head_id * 16 + lane16];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float((words[i] & 0xFFFFu) << 16);
        v[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
    }

    if (lane16 >= 8) {
        const int tok = head_id / H;
        const int64_t p = static_cast<int64_t>(positions[tok]);
        const float4* fr4 = reinterpret_cast<const float4*>(freqs_real + p * freqs_stride + (lane16 - 8) * 8);
        const float4 f0 = fr4[0];
        const float4 f1 = fr4[1];
        auto rot = [](float& a, float& b, float c, float s) {
            float na = a * c - b * s;
            float nb = a * s + b * c;
            a = na; b = nb;
        };
        rot(v[0], v[1], f0.x, f0.y);
        rot(v[2], v[3], f0.z, f0.w);
        rot(v[4], v[5], f1.x, f1.y);
        rot(v[6], v[7], f1.z, f1.w);
    }

    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor(mx, 1, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 2, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 4, 64));
    mx = fmaxf(mx, __shfl_xor(mx, 8, 64));

    const float scale = (mx > 1.0e-12f) ? (mx / 127.0f) : 1.0f;
    const float inv   = (mx > 1.0e-12f) ? (127.0f / mx) : 0.0f;
    if (lane16 == 0) {
        float rw = __uint_as_float(static_cast<uint32_t>(raw_weights_bf16[head_id]) << 16);
        weights_scaled_out[head_id] = (rw * weight_scale) * scale;
    }

    uint32_t even = 0u, odd = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float fe = fminf(127.0f, fmaxf(-127.0f, rintf(v[2 * i] * inv)));
        float fo = fminf(127.0f, fmaxf(-127.0f, rintf(v[2 * i + 1] * inv)));
        even |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(fe))) << (i * 8));
        odd  |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(fo))) << (i * 8));
    }
    qi_u64[head_id * 16 + lane16] = static_cast<uint64_t>(even) | (static_cast<uint64_t>(odd) << 32);
}

struct PagedInt8Args {
    const int8_t* q_i8;
    const float*  weights;
    const float*  q_sc;
    const uint8_t* kv;
    const int*    context_lens;
    const int*    block_table;
    float*        out;
    int64_t       kv_page_stride;
    int64_t       w_stride;
    int64_t       bt_stride;
    int64_t       out_stride;
    int           batch;
    int           rows_per_request;
    int           routes;
    int           table_blocks;
    int           max_context_len;
};

template <int TB>
__device__ __forceinline__ int visible_len(const PagedInt8Args& a, int row) {
    return min(min(a.context_lens[row], a.max_context_len), a.table_blocks * TB);
}

template <int MaxRows>
__device__ __forceinline__ int route_first_count(const PagedInt8Args& a, int r, int& count) {
    if constexpr (MaxRows == 1) {
        count = 1;
        return r;
    } else {
        const int rpr = a.rows_per_request;
        const int per = (rpr + MaxRows - 1) / MaxRows;
        const int sub = r % per;
        count = min(MaxRows, rpr - sub * MaxRows);
        return (r / per) * rpr + sub * MaxRows;
    }
}

template <int TB, int MaxRows>
__device__ __forceinline__ int route_split_count(const PagedInt8Args& a, int r) {
    int cnt;
    int first = route_first_count<MaxRows>(a, r, cnt);
    int reach = 0;
    #pragma unroll
    for (int i = 0; i < MaxRows; ++i) {
        if (i < cnt) reach = max(reach, visible_len<TB>(a, first + i));
    }
    return (reach + kSplitKV - 1) / kSplitKV;
}

template <int TB, int MaxRows>
__device__ __forceinline__ void plan_cta_range_inline(
    const PagedInt8Args& a,
    int* smem_prefix,
    int& start_r, int& start_sp, int& end_r, int& end_sp) {
    const int tid = threadIdx.x;
    const int routes = a.routes;
    if (tid < 64) {
        const int val = (tid < routes) ? route_split_count<TB, MaxRows>(a, tid) : 0;
        int inc = val;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            int prev = __shfl_up(inc, off, 64);
            if (tid >= off) inc += prev;
        }
        smem_prefix[tid] = inc - val;
        if (tid == 63) smem_prefix[64] = inc;
    }
    __syncthreads();
    const int total_splits = (routes < 64) ? smem_prefix[routes] : smem_prefix[64];
    const int nctas = gridDim.x;
    const int q = total_splits / nctas;
    const int rem = total_splits % nctas;
    auto find_pos = [&](int idx, int& out_r, int& out_sp) {
        const int target = idx * q + min(idx, rem);
        int lo = 0, hi = routes;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            int e = (mid + 1 < routes) ? smem_prefix[mid + 1] : total_splits;
            if (e <= target) lo = mid + 1;
            else hi = mid;
        }
        int prev = (lo == routes) ? total_splits : smem_prefix[lo];
        out_r = lo;
        out_sp = target - prev;
    };
    find_pos(blockIdx.x, start_r, start_sp);
    find_pos(blockIdx.x + 1, end_r, end_sp);
}

// ---- Core branchless 9-entry LDS-LUT tile scoring ----

template <int H, int TB, int MaxRows, bool UseLdsQ>
struct RouteQState {
    static constexpr int HT = H / 16;
    static constexpr int RegRows = UseLdsQ ? 1 : MaxRows;
    long  q_reg[RegRows][HT][4];
    float w_reg[RegRows][HT][4];

    __device__ __forceinline__ void load(
        const PagedInt8Args& a,
        int first, int cnt,
        long* smem_q, float* smem_w,
        int lane, int row, int group) {
        const uint64_t* qi_u64 = reinterpret_cast<const uint64_t*>(a.q_i8);
        if constexpr (UseLdsQ) {
            const int tid = threadIdx.x;
            const int total_q = cnt * HT * 4 * 64;
            for (int idx = tid; idx < total_q; idx += 256) {
                const int l  = idx & 63;
                const int r0 = l & 15;
                const int g0 = l >> 4;
                const int tmp = idx >> 6;
                const int k0 = tmp & 3;
                const int ih = tmp >> 2;
                const int h0 = ih % HT;
                const int i0 = ih / HT;
                const int head = h0 * 16 + r0;
                smem_q[idx] = static_cast<long>(
                    qi_u64[(static_cast<int64_t>(first + i0) * H + head) * 16 + g0 * 4 + k0]);
            }
            const int total_w = cnt * H;
            for (int idx = tid; idx < total_w; idx += 256) {
                const int i0 = idx / H;
                const int hd = idx % H;
                float wv = a.weights[static_cast<int64_t>(first + i0) * a.w_stride + hd];
                if (a.q_sc != nullptr) {
                    wv *= a.q_sc[static_cast<int64_t>(first + i0) * H + hd];
                }
                smem_w[idx] = wv;
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int i = 0; i < MaxRows; ++i) {
                if (i >= cnt) continue;
                const int rr = first + i;
                #pragma unroll
                for (int h = 0; h < HT; ++h) {
                    const int head = h * 16 + row;
                    const uint64_t* qp = qi_u64 + (static_cast<int64_t>(rr) * H + head) * 16 + group * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        q_reg[i][h][k] = static_cast<long>(qp[k]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int wh = h * 16 + j * 4 + group;
                        float wv = a.weights[static_cast<int64_t>(rr) * a.w_stride + wh];
                        if (a.q_sc != nullptr) {
                            wv *= a.q_sc[static_cast<int64_t>(rr) * H + wh];
                        }
                        w_reg[i][h][j] = wv;
                    }
                }
            }
        }
    }
};

__device__ __forceinline__ int compute_pivot_pk(unsigned sw_t) {
    const unsigned s0 = sw_t & 255u;
    const unsigned s1 = (sw_t >> 8) & 255u;
    const unsigned s2 = (sw_t >> 16) & 255u;
    const unsigned s3 = sw_t >> 24;
    const unsigned u0 = (s0 == 255u) ? 0u : s0;
    const unsigned u1 = (s1 == 255u) ? 0u : s1;
    const unsigned u2 = (s2 == 255u) ? 0u : s2;
    const unsigned u3 = (s3 == 255u) ? 0u : s3;
    const unsigned smax = max(max(u0, u1), max(u2, u3));
    return (sw_t == 0xffffffffu) ? 255 : (smax > 3u ? static_cast<int>(smax - 3u) : 0);
}

__device__ __forceinline__ int compute_lut_idx(unsigned sw_t, int pk, int group) {
    const unsigned my_s = (sw_t >> (group * 8)) & 255u;
    return (my_s == 255u || pk == 255) ? 0 : max(0, min(8, static_cast<int>(my_s) - pk + 5));
}

template <int H, int TB, int MaxRows, bool UseLdsQ>
__device__ __forceinline__ void score_split_int8(
    const PagedInt8Args& a,
    const RouteQState<H, TB, MaxRows, UseLdsQ>& qs,
    const long* __restrict__ smem_q,
    const float* __restrict__ smem_w,
    const uint4* __restrict__ smem_lut,
    int first, int cnt, int split,
    const int* visible,
    int wave, int lane, int row, int group) {
    constexpr int HT = H / 16;
    const int base = split * kSplitKV + wave * (kTile * kTilesPerWave);

    int reach = visible[0];
    int table_row = first;
    #pragma unroll
    for (int i = 1; i < MaxRows; ++i) {
        if (i < cnt && visible[i] > reach) {
            reach = visible[i];
            table_row = first + i;
        }
    }
    if (base >= reach) return;

    const int* bt = a.block_table + static_cast<int64_t>(table_row) * a.bt_stride;
    const uint8_t* dense_page_ptr = nullptr;
    if constexpr (TB == 64) {
        int dense_page = 0;
        if (lane == 0) dense_page = bt[base >> 6];
        dense_page = __builtin_amdgcn_readfirstlane(__shfl(dense_page, 0, 64));
        dense_page_ptr = a.kv + static_cast<int64_t>(dense_page) * a.kv_page_stride;
    }

    auto load_tile = [&](int tile, uintx4& kb_out, unsigned& sw_out) {
        const int t = base + tile * kTile + row;
        if (t < reach) {
            if constexpr (TB == 64) {
                const int off = tile * kTile + row;
                sw_out = *reinterpret_cast<const unsigned*>(dense_page_ptr + kPageSlots * kPayloadBytes + off * 4);
                kb_out = *reinterpret_cast<const uintx4*>(dense_page_ptr + off * kPayloadBytes + group * 16);
            } else {
                const int64_t slot = static_cast<int64_t>(bt[t >> 3]) * 8 + (t & 7);
                const uint8_t* page = a.kv + (slot >> 6) * a.kv_page_stride;
                const int off = static_cast<int>(slot & 63);
                sw_out = *reinterpret_cast<const unsigned*>(page + kPageSlots * kPayloadBytes + off * 4);
                kb_out = *reinterpret_cast<const uintx4*>(page + off * kPayloadBytes + group * 16);
            }
        } else {
            sw_out = 0xffffffffu;
            kb_out = uintx4{0u, 0u, 0u, 0u};
        }
    };

    if constexpr (MaxRows == 1) {
        // Process 2 tiles per step (4 independent accumulators, 2x Q reuse, low VGPRs)
        #pragma unroll
        for (int tp = 0; tp < kTilesPerWave; tp += 2) {
            const int start0 = base + tp * kTile;
            if (start0 >= reach) break;
            const int start1 = start0 + kTile;
            const int t0 = start0 + row;
            const int t1 = start1 + row;
            const bool has1 = (start1 < reach);

            uintx4 kb0, kb1;
            unsigned sw0, sw1;
            load_tile(tp, kb0, sw0);
            load_tile(tp + 1, kb1, sw1);

            const int pk0 = compute_pivot_pk(sw0);
            const int pk1 = has1 ? compute_pivot_pk(sw1) : 255;
            const uint4 lut0 = smem_lut[compute_lut_idx(sw0, pk0, group)];
            const uint4 lut1 = has1 ? smem_lut[compute_lut_idx(sw1, pk1, group)] : uint4{0, 0, 0, 0};

            int32x4_t acc0[HT], acc1[HT];
            #pragma unroll
            for (int h = 0; h < HT; ++h) {
                acc0[h] = int32x4_t{0, 0, 0, 0};
                acc1[h] = int32x4_t{0, 0, 0, 0};
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long kd0 = decode_fp4x8_eo(kb0[k], lut0);
                const long kd1 = decode_fp4x8_eo(kb1[k], lut1);
                #pragma unroll
                for (int h = 0; h < HT; ++h) {
                    const long qv = UseLdsQ ? smem_q[(h * 4 + k) * 64 + lane] : qs.q_reg[0][h][k];
                    acc0[h] = mmac_i8(kd0, qv, acc0[h]);
                    acc1[h] = mmac_i8(kd1, qv, acc1[h]);
                }
            }

            auto reduce_write = [&](int32x4_t (&acc)[HT], int pk, int t) {
                float sum0 = 0.0f, sum1 = 0.0f;
                if constexpr (UseLdsQ) {
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        const float* wp = smem_w + h * 16 + group;
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[h][0]), 0.0f), wp[0],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[h][1]), 0.0f), wp[4],  sum1);
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[h][2]), 0.0f), wp[8],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[h][3]), 0.0f), wp[12], sum1);
                    }
                } else {
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[h][0]), 0.0f), qs.w_reg[0][h][0], sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[h][1]), 0.0f), qs.w_reg[0][h][1], sum1);
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[h][2]), 0.0f), qs.w_reg[0][h][2], sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[h][3]), 0.0f), qs.w_reg[0][h][3], sum1);
                    }
                }
                float s = sum0 + sum1;
                s += __shfl_xor(s, 16, 64);
                s += __shfl_xor(s, 32, 64);
                if (group == 0 && t < visible[0]) {
                    a.out[static_cast<int64_t>(first) * a.out_stride + t] = s * ue8m0_to_pow2_m128(static_cast<unsigned>(pk));
                }
            };
            reduce_write(acc0, pk0, t0);
            if (has1) reduce_write(acc1, pk1, t1);
        }
    } else if constexpr (MaxRows == 6 && UseLdsQ) {
        // Double-buffered 1-tile prefetch, 6 rows in two 3-row bursts (6 accumulators/burst, 0 spills)
        uintx4 kb_cur, kb_nxt;
        unsigned sw_cur, sw_nxt;
        load_tile(0, kb_cur, sw_cur);
        #pragma unroll
        for (int tile = 0; tile < kTilesPerWave; ++tile) {
            const int start = base + tile * kTile;
            if (start >= reach) break;
            if (tile + 1 < kTilesPerWave && start + kTile < reach) {
                load_tile(tile + 1, kb_nxt, sw_nxt);
            }
            const int t = start + row;
            const int pk = compute_pivot_pk(sw_cur);
            const uint4 lut = smem_lut[compute_lut_idx(sw_cur, pk, group)];
            const float k_pow2 = (group == 0) ? ue8m0_to_pow2_m128(static_cast<unsigned>(pk)) : 0.0f;

            long kd[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) kd[k] = decode_fp4x8_eo(kb_cur[k], lut);

            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                const int rbase = grp * 3;
                if (rbase >= cnt) break;
                int32x4_t acc[3][HT];
                #pragma unroll
                for (int i = 0; i < 3; ++i)
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) acc[i][h] = int32x4_t{0, 0, 0, 0};

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const int ri = rbase + i;
                        #pragma unroll
                        for (int h = 0; h < HT; ++h) {
                            const long qv = smem_q[((ri * HT + h) * 4 + k) * 64 + lane];
                            acc[i][h] = mmac_i8(kd[k], qv, acc[i][h]);
                        }
                    }
                }
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int ri = rbase + i;
                    if (ri >= cnt || start >= visible[ri]) continue;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        const float* wp = smem_w + ri * H + h * 16 + group;
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][0]), 0.0f), wp[0],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][1]), 0.0f), wp[4],  sum1);
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][2]), 0.0f), wp[8],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][3]), 0.0f), wp[12], sum1);
                    }
                    float s = sum0 + sum1;
                    s += __shfl_xor(s, 16, 64);
                    s += __shfl_xor(s, 32, 64);
                    if (group == 0 && t < visible[ri]) {
                        a.out[static_cast<int64_t>(first + ri) * a.out_stride + t] = s * k_pow2;
                    }
                }
            }
            kb_cur = kb_nxt;
            sw_cur = sw_nxt;
        }
    } else {
        // MaxRows == 2 or 3: load 1 tile per step (low VGPRs, 0 spills), MaxRows x HT independent accumulators
        #pragma unroll
        for (int tile = 0; tile < kTilesPerWave; ++tile) {
            const int start = base + tile * kTile;
            if (start >= reach) break;
            uintx4 kb_t;
            unsigned sw_t;
            load_tile(tile, kb_t, sw_t);
            const int t = start + row;
            const int pk = compute_pivot_pk(sw_t);
            const uint4 lut = smem_lut[compute_lut_idx(sw_t, pk, group)];
            const float k_pow2 = (group == 0) ? ue8m0_to_pow2_m128(static_cast<unsigned>(pk)) : 0.0f;

            int32x4_t acc[MaxRows][HT];
            #pragma unroll
            for (int i = 0; i < MaxRows; ++i)
                #pragma unroll
                for (int h = 0; h < HT; ++h) acc[i][h] = int32x4_t{0, 0, 0, 0};

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const long kd = decode_fp4x8_eo(kb_t[k], lut);
                #pragma unroll
                for (int i = 0; i < MaxRows; ++i) {
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        const long qv = UseLdsQ
                            ? smem_q[((i * HT + h) * 4 + k) * 64 + lane]
                            : qs.q_reg[i][h][k];
                        acc[i][h] = mmac_i8(kd, qv, acc[i][h]);
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < MaxRows; ++i) {
                if (i >= cnt || start >= visible[i]) continue;
                float sum0 = 0.0f, sum1 = 0.0f;
                if constexpr (UseLdsQ) {
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        const float* wp = smem_w + i * H + h * 16 + group;
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][0]), 0.0f), wp[0],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][1]), 0.0f), wp[4],  sum1);
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][2]), 0.0f), wp[8],  sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][3]), 0.0f), wp[12], sum1);
                    }
                } else {
                    #pragma unroll
                    for (int h = 0; h < HT; ++h) {
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][0]), 0.0f), qs.w_reg[i][h][0], sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][1]), 0.0f), qs.w_reg[i][h][1], sum1);
                        sum0 = fmaf(fmaxf(static_cast<float>(acc[i][h][2]), 0.0f), qs.w_reg[i][h][2], sum0);
                        sum1 = fmaf(fmaxf(static_cast<float>(acc[i][h][3]), 0.0f), qs.w_reg[i][h][3], sum1);
                    }
                }
                float s = sum0 + sum1;
                s += __shfl_xor(s, 16, 64);
                s += __shfl_xor(s, 32, 64);
                if (group == 0 && t < visible[i]) {
                    a.out[static_cast<int64_t>(first + i) * a.out_stride + t] = s * k_pow2;
                }
            }
        }
    }
}

template <int H, int TB, int MaxRows, bool UseLdsQ, int MinBlocksPerCU>
__global__ void __launch_bounds__(256, MinBlocksPerCU)
fp4_mqa_int8_persistent_kernel(PagedInt8Args a) {
    constexpr int HT = H / 16;
    __shared__ uint4 smem_lut[9];
    __shared__ int   smem_prefix[65];
    __shared__ long  smem_q[UseLdsQ ? (MaxRows * HT * 4 * 64) : 1];
    __shared__ float smem_w[UseLdsQ ? (MaxRows * H) : 1];

    init_shift_lut(smem_lut);

    int start_r, start_sp, end_r, end_sp;
    plan_cta_range_inline<TB, MaxRows>(a, smem_prefix, start_r, start_sp, end_r, end_sp);
    if (start_r > end_r || (start_r == end_r && start_sp >= end_sp)) return;

    const int wave  = threadIdx.x >> 6;
    const int lane  = threadIdx.x & 63;
    const int row   = lane & 15;
    const int group = lane >> 4;

    RouteQState<H, TB, MaxRows, UseLdsQ> qs;

    for (int r = start_r; r <= end_r && r < a.routes; ++r) {
        const int sp_lo = (r == start_r) ? start_sp : 0;
        const int sp_hi = (r == end_r) ? end_sp : route_split_count<TB, MaxRows>(a, r);
        if (sp_lo >= sp_hi) continue;

        int cnt;
        const int first = route_first_count<MaxRows>(a, r, cnt);
        int visible[MaxRows];
        #pragma unroll
        for (int i = 0; i < MaxRows; ++i) {
            visible[i] = (i < cnt) ? visible_len<TB>(a, first + i) : 0;
        }

        if constexpr (UseLdsQ) {
            if (r != start_r) __syncthreads();
        }
        qs.load(a, first, cnt, smem_q, smem_w, lane, row, group);

        for (int sp = sp_lo; sp < sp_hi; ++sp) {
            score_split_int8<H, TB, MaxRows, UseLdsQ>(
                a, qs, smem_q, smem_w, smem_lut,
                first, cnt, sp, visible,
                wave, lane, row, group);
        }
    }
}

template <int H, int TB, int MaxRows, bool UseLdsQ, int MinBlocksPerCU>
__global__ void __launch_bounds__(256, MinBlocksPerCU)
fp4_mqa_int8_grid_kernel(PagedInt8Args a) {
    constexpr int HT = H / 16;
    __shared__ uint4 smem_lut[9];
    __shared__ long  smem_q[UseLdsQ ? (MaxRows * HT * 4 * 64) : 1];
    __shared__ float smem_w[UseLdsQ ? (MaxRows * H) : 1];

    init_shift_lut(smem_lut);
    __syncthreads();

    const int r  = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.x);
    if (r >= a.routes) return;

    int cnt;
    const int first = route_first_count<MaxRows>(a, r, cnt);
    int visible[MaxRows];
    int reach = 0;
    #pragma unroll
    for (int i = 0; i < MaxRows; ++i) {
        visible[i] = (i < cnt) ? visible_len<TB>(a, first + i) : 0;
        reach = max(reach, visible[i]);
    }
    if (sp * kSplitKV >= reach) return;

    const int wave  = threadIdx.x >> 6;
    const int lane  = threadIdx.x & 63;
    const int row   = lane & 15;
    const int group = lane >> 4;

    RouteQState<H, TB, MaxRows, UseLdsQ> qs;
    qs.load(a, first, cnt, smem_q, smem_w, lane, row, group);
    score_split_int8<H, TB, MaxRows, UseLdsQ>(
        a, qs, smem_q, smem_w, smem_lut,
        first, cnt, sp, visible,
        wave, lane, row, group);
}

// ---- Host wrappers ----

std::pair<torch::Tensor, torch::Tensor> quantize_q_int8_eo(const torch::Tensor& q) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous(),
                "quantize_q_int8_eo: q must be contiguous CUDA/HIP BF16");
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 128,
                "quantize_q_int8_eo: q must be [T, H, 128]");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    const int64_t T = q.size(0);
    const int64_t H = q.size(1);
    auto qi = torch::empty({T, 1, H, 128}, q.options().dtype(at::kChar));
    auto sc = torch::empty({T, H}, q.options().dtype(at::kFloat));
    const int total_heads = static_cast<int>(T * H);
    if (total_heads > 0) {
        const int blocks = (total_heads * 16 + 255) / 256;
        auto stream = at::hip::getCurrentHIPStream();
        quantize_q_int8_eo_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(q.data_ptr()),
            reinterpret_cast<uint64_t*>(qi.data_ptr()),
            sc.data_ptr<float>(),
            total_heads);
        TORCH_CHECK(hipGetLastError() == hipSuccess, "quantize_q_int8_eo_kernel failed");
    }
    return {qi, sc};
}

std::pair<torch::Tensor, torch::Tensor> fused_q_rope_quant_int8_eo_weights(
    const torch::Tensor& q,
    const torch::Tensor& freqs_real,
    const torch::Tensor& positions,
    const torch::Tensor& raw_weights,
    double weight_scale) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.is_contiguous(),
                "fused_q_rope_quant_int8_eo_weights: q must be contiguous BF16 [T, H, 128]");
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 128,
                "fused_q_rope_quant_int8_eo_weights: q must be [T, H, 128]");
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.scalar_type() == at::kFloat &&
                freqs_real.dim() == 2 && freqs_real.size(1) == 64 && freqs_real.stride(1) == 1,
                "fused_q_rope_quant_int8_eo_weights: freqs_real must be fp32 [max_pos, 64]");
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 &&
                positions.size(0) == q.size(0) &&
                (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
                "fused_q_rope_quant_int8_eo_weights: positions must be int32/int64 [T]");
    TORCH_CHECK(raw_weights.is_cuda() && raw_weights.scalar_type() == at::kBFloat16 &&
                raw_weights.is_contiguous() && raw_weights.dim() == 2 &&
                raw_weights.size(0) == q.size(0) && raw_weights.size(1) == q.size(1),
                "fused_q_rope_quant_int8_eo_weights: raw_weights must be contiguous BF16 [T, H]");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    const int T = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(1));
    auto qi = torch::empty({T, 1, H, 128}, q.options().dtype(at::kChar));
    auto w_scaled = torch::empty({T, H}, q.options().dtype(at::kFloat));
    const int total_heads = T * H;
    if (total_heads > 0) {
        const int blocks = (total_heads * 16 + 255) / 256;
        auto stream = at::hip::getCurrentHIPStream();
        if (positions.scalar_type() == at::kInt) {
            fused_q_rope_quant_int8_eo_weights_kernel<int32_t><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(q.data_ptr()),
                freqs_real.data_ptr<float>(),
                freqs_real.stride(0),
                positions.data_ptr<int32_t>(),
                reinterpret_cast<const uint16_t*>(raw_weights.data_ptr()),
                static_cast<float>(weight_scale),
                reinterpret_cast<uint64_t*>(qi.data_ptr()),
                w_scaled.data_ptr<float>(),
                T, H);
        } else {
            fused_q_rope_quant_int8_eo_weights_kernel<int64_t><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(q.data_ptr()),
                freqs_real.data_ptr<float>(),
                freqs_real.stride(0),
                positions.data_ptr<int64_t>(),
                reinterpret_cast<const uint16_t*>(raw_weights.data_ptr()),
                static_cast<float>(weight_scale),
                reinterpret_cast<uint64_t*>(qi.data_ptr()),
                w_scaled.data_ptr<float>(),
                T, H);
        }
        TORCH_CHECK(hipGetLastError() == hipSuccess, "fused_q_rope_quant_int8_eo_weights_kernel failed");
    }
    return {qi, w_scaled};
}

template <int H, int TB, int MaxRows, bool UseLdsQ, int MinBlocksPerCU>
static void dispatch_int8_kernel(const PagedInt8Args& a, int max_context_len, int nctas, hipStream_t stream) {
    if (a.routes <= 64) {
        fp4_mqa_int8_persistent_kernel<H, TB, MaxRows, UseLdsQ, MinBlocksPerCU>
            <<<dim3(static_cast<unsigned>(nctas)), 256, 0, stream>>>(a);
    } else {
        dim3 grid(static_cast<unsigned>((max_context_len + kSplitKV - 1) / kSplitKV),
                  static_cast<unsigned>(a.routes));
        fp4_mqa_int8_grid_kernel<H, TB, MaxRows, UseLdsQ, MinBlocksPerCU>
            <<<grid, 256, 0, stream>>>(a);
    }
}

torch::Tensor paged_mqa_logits_fp4_int8(
    const torch::Tensor& q_i8,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_context_len,
    int64_t table_block_size,
    int64_t rows_per_request,
    std::optional<torch::Tensor> q_sc,
    std::optional<torch::Tensor> output,
    int64_t mode,
    int64_t num_ctas) {
    TORCH_CHECK(q_i8.is_cuda() && q_i8.scalar_type() == at::kChar && q_i8.is_contiguous(),
                "paged_mqa_logits_fp4_int8: q_i8 must be contiguous int8");
    int64_t batch = 0, heads = 0;
    if (q_i8.dim() == 4) {
        TORCH_CHECK(q_i8.size(1) == 1 && q_i8.size(3) == 128,
                    "paged_mqa_logits_fp4_int8: q_i8 must be [B, 1, H, 128]");
        batch = q_i8.size(0);
        heads = q_i8.size(2);
    } else {
        TORCH_CHECK(q_i8.dim() == 3 && q_i8.size(2) == 128,
                    "paged_mqa_logits_fp4_int8: q_i8 must be [B, H, 128] or [B, 1, H, 128]");
        batch = q_i8.size(0);
        heads = q_i8.size(1);
    }
    TORCH_CHECK(heads == 32 || heads == 16 || heads == 64,
                "paged_mqa_logits_fp4_int8: heads must be 16, 32, or 64, got ", heads);
    if (kv_cache.dim() == 4) {
        TORCH_CHECK(kv_cache.size(1) == kPageSlots && kv_cache.size(2) == 1 && kv_cache.size(3) == 68 &&
                    kv_cache.stride(1) == 68 && kv_cache.stride(3) == 1,
                    "paged_mqa_logits_fp4_int8: kv_cache must be [pages, 64, 1, 68]");
    } else {
        TORCH_CHECK(kv_cache.dim() == 2 && kv_cache.size(1) == kPageSlots * 68 && kv_cache.stride(1) == 1,
                    "paged_mqa_logits_fp4_int8: kv_cache must be [pages, 4352]");
    }
    TORCH_CHECK(weights.is_cuda() && weights.scalar_type() == at::kFloat && weights.dim() == 2 &&
                weights.size(0) == batch && weights.size(1) == heads && weights.stride(1) == 1,
                "paged_mqa_logits_fp4_int8: weights must be fp32 [B, H]");
    TORCH_CHECK(context_lens.is_cuda() && context_lens.scalar_type() == at::kInt &&
                context_lens.is_contiguous() && context_lens.numel() == batch,
                "paged_mqa_logits_fp4_int8: context_lens must be contiguous int32 [B]");
    TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == at::kInt &&
                block_table.dim() == 2 && block_table.size(0) == batch && block_table.stride(1) == 1,
                "paged_mqa_logits_fp4_int8: block_table must be int32 [B, blocks]");
    TORCH_CHECK(table_block_size == 8 || table_block_size == 64,
                "paged_mqa_logits_fp4_int8: table_block_size must be 8 or 64");
    TORCH_CHECK(rows_per_request >= 1 && batch % rows_per_request == 0,
                "paged_mqa_logits_fp4_int8: rows_per_request must divide batch");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q_i8.device());

    torch::Tensor out;
    if (output.has_value()) {
        out = *output;
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kFloat && out.dim() == 2 &&
                    out.size(0) == batch && out.size(1) >= max_context_len && out.stride(1) == 1,
                    "paged_mqa_logits_fp4_int8: invalid output tensor");
    } else {
        const int64_t aligned = (max_context_len + kSplitKV - 1) / kSplitKV * kSplitKV;
        out = torch::empty({batch, aligned}, q_i8.options().dtype(at::kFloat)).slice(1, 0, max_context_len);
    }
    if (batch == 0 || max_context_len == 0) return out;

    // Auto mode selection (mode == 0), tuned on gfx936 (80 CUs):
    //   mode=11: MaxRows=1 VGPR Q 2-tile pair, 0 spills, Occ 3 (TB=8 or rpr=1, H<=32)
    //   mode=1:  MaxRows=1 LDS Q (TB=8 or rpr=1, H==64)
    //   mode=2:  MaxRows=2 LDS Q (TB=64, rpr==2 or H==64)
    //   mode=3:  MaxRows=3 LDS Q 0 spills, Occ 2 (TB=64, rpr>=3, H<=32)
    //   mode=6:  MaxRows=6 LDS Q (explicit override only)
    int sel_mode = static_cast<int>(mode);
    if (sel_mode <= 0) {
        if (table_block_size == 8 || rows_per_request == 1) {
            sel_mode = (heads <= 32) ? 11 : 1;
        } else if (heads <= 32 && rows_per_request >= 3) {
            sel_mode = 3;
        } else {
            sel_mode = 2;
        }
    }
    if (table_block_size == 8 || rows_per_request == 1) {
        sel_mode = (sel_mode == 11 && heads <= 32) ? 11 : 1;
    }
    if (heads == 64 && sel_mode > 2) sel_mode = (sel_mode == 11) ? 1 : 2;

    const int max_rows = (sel_mode == 6) ? 6 : (sel_mode == 3) ? 3 : (sel_mode == 2) ? 2 : 1;
    const int reqs = static_cast<int>(batch / rows_per_request);
    const int per_req = (static_cast<int>(rows_per_request) + max_rows - 1) / max_rows;
    const int routes = (max_rows == 1) ? static_cast<int>(batch) : (reqs * per_req);

    int nctas = static_cast<int>(num_ctas);
    if (nctas <= 0) {
        if (sel_mode == 11) nctas = 640;
        else if (sel_mode == 3) nctas = (max_context_len > 32768) ? 640 : 320;
        else if (sel_mode == 6) nctas = 160;
        else nctas = 320;
    }

    PagedInt8Args a;
    a.q_i8 = q_i8.data_ptr<int8_t>();
    a.weights = weights.data_ptr<float>();
    a.q_sc = (q_sc.has_value()) ? q_sc->data_ptr<float>() : nullptr;
    a.kv = kv_cache.data_ptr<uint8_t>();
    a.context_lens = context_lens.data_ptr<int>();
    a.block_table = block_table.data_ptr<int>();
    a.out = out.data_ptr<float>();
    a.kv_page_stride = kv_cache.stride(0);
    a.w_stride = weights.stride(0);
    a.bt_stride = block_table.stride(0);
    a.out_stride = out.stride(0);
    a.batch = static_cast<int>(batch);
    a.rows_per_request = static_cast<int>(rows_per_request);
    a.routes = routes;
    a.table_blocks = static_cast<int>(block_table.size(1));
    a.max_context_len = static_cast<int>(max_context_len);

    auto stream = at::hip::getCurrentHIPStream().stream();

    auto run_h = [&](auto h_tag) {
        constexpr int HV = decltype(h_tag)::value;
        if (table_block_size == 8) {
            if constexpr (HV <= 32) {
                if (sel_mode == 11) {
                    dispatch_int8_kernel<HV, 8, 1, false, 3>(a, static_cast<int>(max_context_len), nctas, stream);
                } else {
                    dispatch_int8_kernel<HV, 8, 1, true, 3>(a, static_cast<int>(max_context_len), nctas, stream);
                }
            } else {
                dispatch_int8_kernel<HV, 8, 1, true, 2>(a, static_cast<int>(max_context_len), nctas, stream);
            }
        } else {
            if constexpr (HV <= 32) {
                if (sel_mode == 6) {
                    dispatch_int8_kernel<HV, 64, 6, true, 2>(a, static_cast<int>(max_context_len), nctas, stream);
                } else if (sel_mode == 3) {
                    dispatch_int8_kernel<HV, 64, 3, true, 2>(a, static_cast<int>(max_context_len), nctas, stream);
                } else if (sel_mode == 2) {
                    dispatch_int8_kernel<HV, 64, 2, true, 3>(a, static_cast<int>(max_context_len), nctas, stream);
                } else if (sel_mode == 11) {
                    dispatch_int8_kernel<HV, 64, 1, false, 3>(a, static_cast<int>(max_context_len), nctas, stream);
                } else {
                    dispatch_int8_kernel<HV, 64, 1, true, 3>(a, static_cast<int>(max_context_len), nctas, stream);
                }
            } else {
                if (sel_mode == 2) {
                    dispatch_int8_kernel<HV, 64, 2, true, 2>(a, static_cast<int>(max_context_len), nctas, stream);
                } else {
                    dispatch_int8_kernel<HV, 64, 1, true, 2>(a, static_cast<int>(max_context_len), nctas, stream);
                }
            }
        }
    };

    if (heads == 32) run_h(std::integral_constant<int, 32>{});
    else if (heads == 16) run_h(std::integral_constant<int, 16>{});
    else run_h(std::integral_constant<int, 64>{});

    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged_mqa_logits_fp4_int8 launch failed");
    return out;
}

}  // namespace fp4_mqa_int8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_q_int8_eo", &fp4_mqa_int8::quantize_q_int8_eo,
          "Per-head symmetric INT8 quantization of BF16 Q [T, H, 128] in even/odd nibble order");
    m.def("fused_q_rope_quant_int8_eo_weights", &fp4_mqa_int8::fused_q_rope_quant_int8_eo_weights,
          "Fused RoPE(tail 64) + per-head INT8 EO quant + scaled head weights");
    m.def("paged_mqa_logits_fp4_int8", &fp4_mqa_int8::paged_mqa_logits_fp4_int8,
          "gfx936 INT8xINT8 MMAC FP4 paged MQA logits with branchless 9-entry LDS shift-LUT",
          py::arg("q_i8"),
          py::arg("kv_cache"),
          py::arg("weights"),
          py::arg("context_lens"),
          py::arg("block_table"),
          py::arg("max_context_len"),
          py::arg("table_block_size") = 64,
          py::arg("rows_per_request") = 1,
          py::arg("q_sc") = std::nullopt,
          py::arg("output") = std::nullopt,
          py::arg("mode") = 0,
          py::arg("num_ctas") = 0);
}

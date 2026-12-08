#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <mega_moe_dcu/layout.cuh>
#include <mega_moe_dcu/common.cuh>
#include "fp8_fp4_mqa_logits.h"

namespace megamoe_w4a8 {
torch::Tensor m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int);
}

namespace {
using namespace deep_gemm::mega;

struct RouteLayout {
    int ranks, experts, capacity, topk, hidden, rank, active_cap;
    __device__ int64_t input_offset() const { return dcu_input_token_offset(ranks); }
    __device__ int64_t scale_offset() const { return input_offset() + int64_t(capacity) * hidden; }
    __device__ int64_t ids_offset() const { return scale_offset() + int64_t(capacity) * 4; }
    __device__ int64_t weights_offset() const { return ids_offset() + int64_t(capacity) * topk * 8; }
    __device__ int64_t combine_offset() const { return weights_offset() + int64_t(capacity) * topk * 4; }
};

template<bool Fill, bool WriteRoutes = true>
__global__ void routes_kernel(uint8_t* sym, RouteLayout p, int* counts,
                              const int* offsets, int* routes, int* indices,
                              int* inverse, float* route_weights) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    const int tasks_per_rank = p.active_cap * p.topk;
    if (task >= p.ranks * tasks_per_rank) return;
    const int source = task / tasks_per_rank;
    const int slot = task % tasks_per_rank;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    if (slot / p.topk >= *dcu_runtime_num_tokens_ptr(peer, p.ranks)) {
        if constexpr (Fill) {
            if (inverse) inverse[task] = -1;
        }
        return;
    }
    const int64_t expert = reinterpret_cast<const int64_t*>(peer + p.ids_offset())[slot];
    const int local_experts = p.experts / p.ranks;
    if (expert < p.rank * local_experts || expert >= (p.rank + 1) * local_experts) {
        if constexpr (Fill) {
            if (inverse) inverse[task] = -1;
        }
        return;
    }
    const int local = int(expert) - p.rank * local_experts;
    const int pos = atomicAdd(counts + local, 1);
    if constexpr (Fill) {
        const int row = offsets[local] + pos;
        if constexpr (WriteRoutes) {
            routes[row] = task;
        }
        indices[row] = local;
        if (inverse) {
            inverse[task] = row;
            route_weights[task] = reinterpret_cast<const float*>(peer + p.weights_offset())[slot];
        }
    }
}

__global__ void offsets_kernel(int* counts, int* offsets, int experts, int alignment) {
    const int lane = threadIdx.x & 63;
    if (experts <= 64) {
        const int c = (lane < experts) ? counts[lane] : 0;
        if (lane < experts) counts[lane] = 0;
        const int aligned = (lane < experts) ? (((c + alignment - 1) / alignment) * alignment) : 0;
        int inc = aligned;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int prev = __shfl_up(inc, off, 64);
            if (lane >= off) inc += prev;
        }
        if (lane < experts) offsets[lane] = inc - aligned;
        if (lane == experts - 1) offsets[experts] = inc;
        return;
    }
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = counts[e];
            counts[e] = 0;
            offsets[e] = sum;
            sum += ((c + alignment - 1) / alignment) * alignment;
        }
        offsets[experts] = sum;
    }
}

__global__ void gather_kernel(uint8_t* sym, RouteLayout p, const int* routes,
                              int8_t* x, float* scales, int rows,
                              const int* active_rows) {
    const int end = active_rows ? *active_rows : rows;
    for (int row = blockIdx.x; row < end; row += gridDim.x) {
    const int task = routes[row];
    if (task < 0) {
        if (active_rows) continue;
        for (int c = threadIdx.x; c < p.hidden / 16; c += blockDim.x)
            reinterpret_cast<int4*>(x + int64_t(row) * p.hidden)[c] = make_int4(0, 0, 0, 0);
        if (threadIdx.x == 0) scales[row] = 1.f;
        continue;
    }
    const int source = task / (p.active_cap * p.topk);
    const int token = (task % (p.active_cap * p.topk)) / p.topk;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset() + int64_t(token) * p.hidden);
    auto* output = reinterpret_cast<int4*>(x + int64_t(row) * p.hidden);
    for (int c = threadIdx.x; c < p.hidden / 16; c += blockDim.x) output[c] = input[c];
    if (threadIdx.x == 0) scales[row] = reinterpret_cast<const float*>(peer + p.scale_offset())[token];
    }
}

typedef uint32_t route_u32x4_nt __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ uint4 route_load_nt_u4(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    route_u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const route_u32x4_nt*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

static __device__ __forceinline__ int4 route_load_nt_i4(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    route_u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const route_u32x4_nt*>(ptr));
    return make_int4(static_cast<int>(v[0]), static_cast<int>(v[1]), static_cast<int>(v[2]), static_cast<int>(v[3]));
#else
    return *reinterpret_cast<const int4*>(ptr);
#endif
}

static __device__ __forceinline__ void route_store_nt_u4(void* ptr, const uint4& val) {
#if defined(__HIP_DEVICE_COMPILE__)
    route_u32x4_nt v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<route_u32x4_nt*>(ptr));
#else
    *reinterpret_cast<uint4*>(ptr) = val;
#endif
}

// Fast 1-wave-per-token gather for hidden=5120 (320 int4 = 5 * 64), topk<=8.
template <bool NT_LOAD>
__global__ void gather_tokens_w64_d5120_kernel(uint8_t* sym, RouteLayout p, const int* __restrict__ inverse,
                                               int4* __restrict__ x, float* __restrict__ scales,
                                               int* __restrict__ reset_counts, int local_experts) {
    if (blockIdx.x == 0 && threadIdx.x < local_experts) {
        reset_counts[threadIdx.x] = 0;
    }
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int idx = blockIdx.x * 4 + wave_id;
    if (idx >= p.ranks * p.active_cap) return;
    const int source = (idx + p.rank) & 7;
    const int token = idx >> 3;
    const int task_base = (source * p.active_cap + token) * p.topk;
    const int inv_row = (lane < p.topk) ? inverse[task_base + lane] : -1;
    uint64_t mask = __ballot(inv_row >= 0);
    if (!mask) return;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset()) + int64_t(token) * 320;
    const int4 v0 = NT_LOAD ? route_load_nt_i4(input + lane)       : input[lane];
    const int4 v1 = NT_LOAD ? route_load_nt_i4(input + lane + 64)  : input[lane + 64];
    const int4 v2 = NT_LOAD ? route_load_nt_i4(input + lane + 128) : input[lane + 128];
    const int4 v3 = NT_LOAD ? route_load_nt_i4(input + lane + 192) : input[lane + 192];
    const int4 v4 = NT_LOAD ? route_load_nt_i4(input + lane + 256) : input[lane + 256];
    float scale = 0.0f;
    if (lane == 0) {
        scale = reinterpret_cast<const float*>(peer + p.scale_offset())[token];
    }
    do {
        const int slot = __builtin_ctzll(mask);
        mask &= mask - 1;
        const int dst_row = __builtin_amdgcn_readlane(inv_row, slot);
        int4* dst = x + int64_t(dst_row) * 320;
        dst[lane] = v0;
        dst[lane + 64] = v1;
        dst[lane + 128] = v2;
        dst[lane + 192] = v3;
        dst[lane + 256] = v4;
        if (lane == 0) scales[dst_row] = scale;
    } while (mask);
}

// Read each peer token once and fan it out to this rank's expert rows.
__global__ void gather_tokens_kernel(uint8_t* sym, RouteLayout p, const int* inverse,
                                     int4* x, float* scales) {
    const int source = (blockIdx.x + p.rank) & 7;
    const int token = blockIdx.x >> 3;
    const int task_base = (source * p.active_cap + token) * p.topk;
    unsigned slots = 0;
    for (int slot = 0; slot < p.topk; ++slot) {
        if (inverse[task_base + slot] >= 0) slots |= 1u << slot;
    }
    if (!slots) return;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const int vectors_per_row = p.hidden / 16;
    const auto* input = reinterpret_cast<const int4*>(peer + p.input_offset()) +
        int64_t(token) * vectors_per_row;
    int rows_buf[32];
    int n_active = 0;
    {
        unsigned rem = slots;
        do {
            const int slot = __builtin_ctz(rem);
            rem &= rem - 1;
            rows_buf[n_active++] = inverse[task_base + slot];
        } while (rem);
    }
    for (int column = threadIdx.x; column < vectors_per_row; column += blockDim.x) {
        const int4 value = input[column];
        for (int i = 0; i < n_active; ++i) {
            x[int64_t(rows_buf[i]) * vectors_per_row + column] = value;
        }
    }
    if (threadIdx.x == 0) {
        const float scale = reinterpret_cast<const float*>(peer + p.scale_offset())[token];
        for (int i = 0; i < n_active; ++i) {
            scales[rows_buf[i]] = scale;
        }
    }
}

template<bool Vectorized>
__global__ void scatter_kernel(uint8_t* sym, RouteLayout p, const int* routes,
                               const hip_bfloat16* y, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int task = routes[row];
    if (task < 0) return;
    const int source = task / (p.active_cap * p.topk);
    const int slot = task % (p.active_cap * p.topk);
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const int64_t combine_row = int64_t(slot % p.topk) * p.capacity + slot / p.topk;
    auto* out = reinterpret_cast<hip_bfloat16*>(peer + p.combine_offset()) + combine_row * p.hidden;
    if constexpr (Vectorized) {
        union Pack { uint4 vector; uint16_t bits[8]; };
        const auto* input = reinterpret_cast<const uint4*>(y + int64_t(row) * p.hidden);
        auto* output = reinterpret_cast<uint4*>(out);
        for (int c = threadIdx.x; c < p.hidden / 8; c += blockDim.x) {
            output[c] = input[c];
        }
    } else {
        for (int c = threadIdx.x; c < p.hidden; c += blockDim.x)
            out[c] = y[int64_t(row) * p.hidden + c];
    }
}

__global__ void combine_kernel(uint8_t* sym, RouteLayout p, const int* group_map,
                               hip_bfloat16* y, int tokens) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int vector = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors_per_row = p.hidden / 8;
    if (vector >= tokens * vectors_per_row) return;
    const int token = vector / vectors_per_row;
    const int column = vector % vectors_per_row;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + token * p.topk;
    const auto* weights = reinterpret_cast<const float*>(sym + p.weights_offset()) + token * p.topk;
    const auto* input = reinterpret_cast<const uint4*>(sym + p.combine_offset());
    float total[8] = {};
    // Match LightOp EP gather's FP32 FMA, BF16 rank partial, then DeepEP's
    // FP32 rank reduction. A canonical map preserves this rounding under EPLB.
    for (int owner = 0; owner < 8; ++owner) {
        float partial[8] = {};
        bool present = false;
        for (int slot = 0; slot < p.topk; ++slot) {
            const int64_t expert = ids[slot];
            if (expert < 0 || expert >= p.experts) continue;
            const int group = group_map ? group_map[expert] : int(expert) / (p.experts / p.ranks);
            if (group != owner) continue;
            present = true;
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(slot) * p.capacity + token) * vectors_per_row + column];
            const float weight = weights[slot];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        }
        if (present) {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                total[i] += bf16_bits_to_float(float_to_bf16_bits(partial[i]));
        }
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) output.bits[i] = float_to_bf16_bits(total[i]);
    reinterpret_cast<uint4*>(y)[vector] = output.vector;
}

__global__ void zero_int32_kernel(int* __restrict__ ptr, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = 0;
}

template<bool RankPartials = false>
__global__ __launch_bounds__(320) void combine_topk6_kernel(uint8_t* sym, RouteLayout p, const int* group_map,
                                     hip_bfloat16* y, float routed_scaling_factor,
                                     const uint4* __restrict__ shared_out,
                                     int* __restrict__ reset_masked_m = nullptr,
                                     int reset_len = 0) {
    if (reset_masked_m && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < reset_len) {
        reset_masked_m[threadIdx.x] = 0;
    }
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors_per_row = p.hidden / 8;
    if (column >= vectors_per_row) return;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + token * p.topk;
    const auto* weights = reinterpret_cast<const float*>(sym + p.weights_offset()) + token * p.topk;
    const auto* input = reinterpret_cast<const uint4*>(sym + p.combine_offset());
    uint64_t owner_slots = 0;
    #pragma unroll 8
    for (int slot = 0; slot < p.topk; ++slot) {
        const int64_t expert = ids[slot];
        if (expert < 0 || expert >= p.experts) continue;
        const int owner = group_map ? group_map[expert] : int(expert) / (p.experts / 8);
        if (owner >= 0 && owner < 8) owner_slots |= uint64_t(1) << (owner * 8 + slot);
    }
    float total[8] = {};
    for (int owner = 0; owner < 8; ++owner) {
        unsigned slots = unsigned(owner_slots >> (owner * 8)) & 0xffu;
        if (!slots) continue;
        if constexpr (RankPartials) {
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(owner) * p.capacity + token) * vectors_per_row + column];
            #pragma unroll
            for (int i = 0; i < 8; ++i) total[i] += bf16_bits_to_float(value.bits[i]);
            continue;
        }
        float partial[8] = {};
        do {
            const int slot = __builtin_ctz(slots);
            slots &= slots - 1;
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = input[(int64_t(slot) * p.capacity + token) * vectors_per_row + column];
            const float weight = weights[slot];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        } while (slots);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] += bf16_bits_to_float(float_to_bf16_bits(partial[i]));
    }
    if (routed_scaling_factor != 1.0f) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] = bf16_bits_to_float(float_to_bf16_bits(total[i])) * routed_scaling_factor;
    }
    if (shared_out != nullptr) {
        union Pack { uint4 vector; uint16_t bits[8]; } sh;
        sh.vector = shared_out[int64_t(token) * vectors_per_row + column];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] = bf16_bits_to_float(float_to_bf16_bits(total[i])) + bf16_bits_to_float(sh.bits[i]);
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) output.bits[i] = float_to_bf16_bits(total[i]);
    reinterpret_cast<uint4*>(y)[int64_t(token) * vectors_per_row + column] = output.vector;
}

__global__ __launch_bounds__(320) void scatter_rank_partials_kernel(uint8_t* sym, RouteLayout p,
                                             const int* inverse, const float* route_weights,
                                             const uint4* down) {
    // Spread peer writes across destinations instead of source-major bursts.
    const int source = (blockIdx.x + p.rank) & 7;
    const int token = blockIdx.x >> 3;
    const int task_base = (source * p.active_cap + token) * p.topk;
    int rows_buf[8];
    float wts_buf[8];
    int n_active = 0;
    #pragma unroll 8
    for (int slot = 0; slot < p.topk; ++slot) {
        const int r = inverse[task_base + slot];
        if (r >= 0) {
            rows_buf[n_active] = r;
            wts_buf[n_active] = route_weights[task_base + slot];
            ++n_active;
        }
    }
    if (n_active == 0) return;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    const int vectors_per_row = p.hidden / 8;
    auto* output = reinterpret_cast<uint4*>(peer + p.combine_offset()) +
        (int64_t(p.rank) * p.capacity + token) * vectors_per_row;
    for (int column = threadIdx.x; column < vectors_per_row; column += blockDim.x) {
        float partial[8] = {};
        for (int s = 0; s < n_active; ++s) {
            union Pack { uint4 vector; uint16_t bits[8]; } value;
            value.vector = down[int64_t(rows_buf[s]) * vectors_per_row + column];
            const float weight = wts_buf[s];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
        }
        union Pack { uint4 vector; uint16_t bits[8]; } result;
        #pragma unroll
        for (int i = 0; i < 8; ++i) result.bits[i] = float_to_bf16_bits(partial[i]);
        output[column] = result.vector;
    }
}

template <bool NT_STORE>
__global__ void scatter_rank_partials_w64_d5120_kernel(
    uint8_t* sym, RouteLayout p,
    const int* __restrict__ inverse, const float* __restrict__ route_weights,
    const uint4* __restrict__ down) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int idx = blockIdx.x * 4 + wave_id;
    if (idx >= p.ranks * p.active_cap) return;
    const int source = (idx + p.rank) & 7;
    const int token = idx >> 3;
    const int task_base = (source * p.active_cap + token) * p.topk;
    const int inv_row = (lane < p.topk) ? inverse[task_base + lane] : -1;
    uint64_t mask = __ballot(inv_row >= 0);
    if (!mask) return;
    const float wt_lane = (lane < p.topk && inv_row >= 0) ? route_weights[task_base + lane] : 0.0f;
    const uint32_t wt_bits_lane = __float_as_uint(wt_lane);

    int rows_buf[8];
    float wts_buf[8];
    int n_active = 0;
    do {
        const int slot = __builtin_ctzll(mask);
        mask &= mask - 1;
        rows_buf[n_active] = __builtin_amdgcn_readlane(inv_row, slot);
        wts_buf[n_active] = __uint_as_float(__builtin_amdgcn_readlane(wt_bits_lane, slot));
        ++n_active;
    } while (mask);

    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    uint4* output = reinterpret_cast<uint4*>(peer + p.combine_offset()) +
        (int64_t(p.rank) * p.capacity + token) * 640;

    if (n_active == 1) {
        const uint4* src = down + int64_t(rows_buf[0]) * 640;
        const float w0 = wts_buf[0];
        #pragma unroll
        for (int blk = 0; blk < 10; blk += 2) {
            const int c0 = blk * 64 + lane;
            const int c1 = (blk + 1) * 64 + lane;
            union Pack { uint4 vector; uint16_t bits[8]; } v0, v1, o0, o1;
            v0.vector = route_load_nt_u4(src + c0);
            v1.vector = route_load_nt_u4(src + c1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o0.bits[i] = float_to_bf16_bits(bf16_bits_to_float(v0.bits[i]) * w0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o1.bits[i] = float_to_bf16_bits(bf16_bits_to_float(v1.bits[i]) * w0);
            if constexpr (NT_STORE) {
                route_store_nt_u4(output + c0, o0.vector);
                route_store_nt_u4(output + c1, o1.vector);
            } else {
                output[c0] = o0.vector;
                output[c1] = o1.vector;
            }
        }
    } else {
        #pragma unroll
        for (int blk = 0; blk < 10; ++blk) {
            const int col = blk * 64 + lane;
            float partial[8] = {};
            for (int s = 0; s < n_active; ++s) {
                union Pack { uint4 vector; uint16_t bits[8]; } value;
                value.vector = route_load_nt_u4(down + int64_t(rows_buf[s]) * 640 + col);
                const float weight = wts_buf[s];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
            }
            union Pack { uint4 vector; uint16_t bits[8]; } result;
            #pragma unroll
            for (int i = 0; i < 8; ++i) result.bits[i] = float_to_bf16_bits(partial[i]);
            if constexpr (NT_STORE) {
                route_store_nt_u4(output + col, result.vector);
            } else {
                output[col] = result.vector;
            }
        }
    }
}




// Wave D6: 2-waves-per-token scatter for hidden=5120 (5 uint4 chunks/wave = 320 uint4/wave).
// Doubles CU/XGMI concurrency at small decode batches (e.g. s_q=48 -> 384 tokens -> 768 waves).
template <bool NT_STORE>
__global__ __launch_bounds__(256) void scatter_rank_partials_w64_d5120_2w_kernel(
    uint8_t* sym, RouteLayout p,
    const int* __restrict__ inverse, const float* __restrict__ route_weights,
    const uint4* __restrict__ down) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int widx = blockIdx.x * 4 + wave_id;
    const int idx = widx >> 1;
    const int half = widx & 1; // 0: blk 0..4, 1: blk 5..9
    if (idx >= p.ranks * p.active_cap) return;
    const int source = (idx + p.rank) & 7;
    const int token = idx >> 3;
    const int task_base = (source * p.active_cap + token) * p.topk;
    const int inv_row = (lane < p.topk) ? inverse[task_base + lane] : -1;
    uint64_t mask = __ballot(inv_row >= 0);
    if (!mask) return;
    const float wt_lane = (lane < p.topk && inv_row >= 0) ? route_weights[task_base + lane] : 0.0f;
    const uint32_t wt_bits_lane = __float_as_uint(wt_lane);

    int rows_buf[8];
    float wts_buf[8];
    int n_active = 0;
    do {
        const int slot = __builtin_ctzll(mask);
        mask &= mask - 1;
        rows_buf[n_active] = __builtin_amdgcn_readlane(inv_row, slot);
        wts_buf[n_active] = __uint_as_float(__builtin_amdgcn_readlane(wt_bits_lane, slot));
        ++n_active;
    } while (mask);

    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    uint4* output = reinterpret_cast<uint4*>(peer + p.combine_offset()) +
        (int64_t(p.rank) * p.capacity + token) * 640;
    const int blk_start = half * 5;

    if (n_active == 1) {
        const uint4* src = down + int64_t(rows_buf[0]) * 640;
        const float w0 = wts_buf[0];
        #pragma unroll
        for (int b = 0; b < 5; ++b) {
            const int col = (blk_start + b) * 64 + lane;
            union Pack { uint4 vector; uint16_t bits[8]; } v, o;
            v.vector = route_load_nt_u4(src + col);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o.bits[i] = float_to_bf16_bits(bf16_bits_to_float(v.bits[i]) * w0);
            if constexpr (NT_STORE) {
                route_store_nt_u4(output + col, o.vector);
            } else {
                output[col] = o.vector;
            }
        }
    } else {
        #pragma unroll
        for (int b = 0; b < 5; ++b) {
            const int col = (blk_start + b) * 64 + lane;
            float partial[8] = {};
            for (int s = 0; s < n_active; ++s) {
                union Pack { uint4 vector; uint16_t bits[8]; } value;
                value.vector = route_load_nt_u4(down + int64_t(rows_buf[s]) * 640 + col);
                const float weight = wts_buf[s];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[i] = fmaf(bf16_bits_to_float(value.bits[i]), weight, partial[i]);
            }
            union Pack { uint4 vector; uint16_t bits[8]; } result;
            #pragma unroll
            for (int i = 0; i < 8; ++i) result.bits[i] = float_to_bf16_bits(partial[i]);
            if constexpr (NT_STORE) {
                route_store_nt_u4(output + col, result.vector);
            } else {
                output[col] = result.vector;
            }
        }
    }
}

static inline int get_scatter_quant_mode() {
    static const int mode = []() {
        const char* e = std::getenv("MEGAMOE_W4A8_SCATTER_QUANT");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}

template <int GroupCols>
__global__ void combine_topk6_qint8_d5120_kernel(
    uint8_t* sym, RouteLayout p,
    hip_bfloat16* y, float routed_scaling_factor,
    const uint4* __restrict__ shared_out) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const int token = blockIdx.y;
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= 640) return;
    const auto* ids = reinterpret_cast<const int64_t*>(sym + p.ids_offset()) + token * 6;
    uint64_t owner_mask = 0;
    const int local_experts = p.experts / 8;
    #pragma unroll
    for (int slot = 0; slot < 6; ++slot) {
        const int64_t expert = ids[slot];
        if (expert < 0 || expert >= p.experts) continue;
        const int owner = int(expert) / local_experts;
        if (owner >= 0 && owner < 8) owner_mask |= (uint64_t(1) << owner);
    }
    const int group_idx = column / GroupCols;
    float total[8] = {};
    while (owner_mask) {
        const int owner = __builtin_ctzll(owner_mask);
        owner_mask &= owner_mask - 1;
        const uint8_t* slot_base = sym + p.combine_offset()
                                 + (int64_t(owner) * p.capacity + token) * 10240;
        union QPack { uint2 v; int8_t b[8]; } qp;
        qp.v = reinterpret_cast<const uint2*>(slot_base)[column];
        const float scale = reinterpret_cast<const float*>(slot_base + 5120)[group_idx];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            total[i] = fmaf(static_cast<float>(qp.b[i]), scale, total[i]);
        }
    }
    if (routed_scaling_factor != 1.0f) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] = bf16_bits_to_float(float_to_bf16_bits(total[i])) * routed_scaling_factor;
    }
    if (shared_out != nullptr) {
        union Pack { uint4 vector; uint16_t bits[8]; } sh;
        sh.vector = shared_out[int64_t(token) * 640 + column];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            total[i] = bf16_bits_to_float(float_to_bf16_bits(total[i])) + bf16_bits_to_float(sh.bits[i]);
    }
    union Pack { uint4 vector; uint16_t bits[8]; } output;
    #pragma unroll
    for (int i = 0; i < 8; ++i) output.bits[i] = float_to_bf16_bits(total[i]);
    reinterpret_cast<uint4*>(y)[int64_t(token) * 640 + column] = output.vector;
}

template <int GroupCols>
__global__ __launch_bounds__(320) void scatter_rank_partials_qint8_d5120_kernel(
    uint8_t* sym, RouteLayout p,
    const int* __restrict__ inverse, const float* __restrict__ route_weights,
    const uint4* __restrict__ down) {
    const int source = (blockIdx.x + p.rank) & 7;
    const int token = blockIdx.x >> 3;
    const int task_base = (source * p.active_cap + token) * 6;
    const int lane = threadIdx.x & 63;
    const int inv_row = (lane < 6) ? inverse[task_base + lane] : -1;
    uint64_t mask = __ballot(inv_row >= 0);
    if (!mask) return;
    const float wt_lane = (lane < 6 && inv_row >= 0) ? route_weights[task_base + lane] : 0.0f;
    const uint32_t wt_bits_lane = __float_as_uint(wt_lane);

    int rows_buf[6];
    float wts_buf[6];
    int n_active = 0;
    do {
        const int slot = __builtin_ctzll(mask);
        mask &= mask - 1;
        rows_buf[n_active] = __builtin_amdgcn_readlane(inv_row, slot);
        wts_buf[n_active] = __uint_as_float(__builtin_amdgcn_readlane(wt_bits_lane, slot));
        ++n_active;
    } while (mask);

    uint8_t* slot_base = dcu_peer_sym_buffer_ptrs(sym)[source] + p.combine_offset()
                       + (int64_t(p.rank) * p.capacity + token) * 10240;
    uint4* out_q = reinterpret_cast<uint4*>(slot_base);
    float* out_s = reinterpret_cast<float*>(slot_base + 5120);

    const int col2 = threadIdx.x * 2;
    float p0[8] = {};
    float p1[8] = {};
    for (int s = 0; s < n_active; ++s) {
        const int64_t rbase = int64_t(rows_buf[s]) * 640 + col2;
        union Pack { uint4 vector; uint16_t bits[8]; } v0, v1;
        v0.vector = down[rbase];
        v1.vector = down[rbase + 1];
        const float weight = wts_buf[s];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0[i] = fmaf(bf16_bits_to_float(v0.bits[i]), weight, p0[i]);
            p1[i] = fmaf(bf16_bits_to_float(v1.bits[i]), weight, p1[i]);
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(p0[i]));
        amax = fmaxf(amax, fabsf(p1[i]));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    if constexpr (GroupCols == 16) {
        amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
    }
    const float scale = amax * (1.0f / 127.0f);
    const float inv_scale = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    union QPack4 { uint4 v; int8_t b[16]; } qp;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q0 = __float2int_rn(p0[i] * inv_scale);
        q0 = (q0 > 127) ? 127 : ((q0 < -127) ? -127 : q0);
        qp.b[i] = static_cast<int8_t>(q0);
        int q1 = __float2int_rn(p1[i] * inv_scale);
        q1 = (q1 > 127) ? 127 : ((q1 < -127) ? -127 : q1);
        qp.b[8 + i] = static_cast<int8_t>(q1);
    }
    route_store_nt_u4(out_q + threadIdx.x, qp.v);
    constexpr int kThreadsPerGroup = GroupCols / 2;
    if ((threadIdx.x & (kThreadsPerGroup - 1)) == 0) {
        out_s[threadIdx.x / kThreadsPerGroup] = scale;
    }
}

RouteLayout layout(const torch::Tensor& sym, int ranks, int experts, int capacity,
                   int topk, int hidden, int rank, int active_cap = -1) {
    TORCH_CHECK(sym.is_cuda() && sym.is_contiguous() && sym.element_size() == 1,
                "sym must be a contiguous device byte buffer");
    const int eff_active_cap = (active_cap <= 0) ? capacity : active_cap;
    TORCH_CHECK(ranks == 8 && experts > 0 && experts % ranks == 0 &&
                experts / ranks <= 64 && capacity > 0 && capacity % 4 == 0 &&
                eff_active_cap > 0 && eff_active_cap <= capacity && eff_active_cap % 4 == 0 &&
                topk > 0 && topk <= experts &&
                hidden > 0 && hidden % 512 == 0 && rank >= 0 && rank < ranks,
                "W4A8 requires EP8, <=64 local experts, hidden multiple of 512, capacity/active_cap multiple of 4, valid topk/rank");
    const int64_t bytes = combine_token_offset(ranks, experts, capacity, topk, hidden)
        + int64_t(capacity) * topk * hidden * 2;
    TORCH_CHECK(sym.numel() >= bytes, "symmetric buffer is too small");
    TORCH_CHECK(int64_t(ranks) * capacity * topk < INT32_MAX, "route index overflow");
    return {ranks, experts, capacity, topk, hidden, rank, eff_active_cap};
}

void check_tensor(const torch::Tensor& t, const torch::Tensor& sym,
                  at::ScalarType dtype, const char* name) {
    TORCH_CHECK(t.device() == sym.device() && t.scalar_type() == dtype && t.is_contiguous(),
                name, " has invalid device, dtype or layout");
}

std::mutex g_route_counts_mutex;
std::unordered_map<int, torch::Tensor> g_route_counts_a;
std::unordered_map<int, torch::Tensor> g_route_counts_b;

int* get_route_counts_buf(std::unordered_map<int, torch::Tensor>& cache, const torch::Device& dev) {
    const int idx = dev.index();
    std::lock_guard<std::mutex> lk(g_route_counts_mutex);
    auto it = cache.find(idx);
    if (it == cache.end()) {
        cache[idx] = torch::zeros({64}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        it = cache.find(idx);
    }
    return it->second.data_ptr<int>();
}

torch::Tensor count_routes(torch::Tensor sym, int ranks, int experts, int capacity,
                            int topk, int hidden, int rank, int alignment, int active_cap = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank, active_cap);
    TORCH_CHECK(alignment == 64 || alignment == 128 || alignment == 256, "invalid route alignment");
    const int local_experts = experts / ranks;
    int* counts_ptr = get_route_counts_buf(g_route_counts_a, sym.device());
    auto offsets = torch::empty({local_experts + 1}, sym.options().dtype(torch::kInt32));
    const auto stream = at::cuda::getCurrentHIPStream();
    routes_kernel<false, false><<<(ranks * p.active_cap * topk + 255) / 256, 256, 0, stream>>>(
        (uint8_t*)sym.data_ptr(), p, counts_ptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    offsets_kernel<<<1, 64, 0, stream>>>(counts_ptr, offsets.data_ptr<int>(), local_experts, alignment);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route count launch failed");
    return offsets;
}

void gather_routes(torch::Tensor sym, torch::Tensor offsets, const std::optional<torch::Tensor>& routes,
                   torch::Tensor indices, torch::Tensor x, torch::Tensor scales,
                   int ranks, int experts, int capacity, int topk, int hidden, int rank,
                   bool device_rows, const std::optional<torch::Tensor>& inverse,
                   const std::optional<torch::Tensor>& route_weights, int active_cap = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank, active_cap);
    for (auto t : {offsets, indices}) check_tensor(t, sym, at::kInt, "route metadata");
    check_tensor(x, sym, at::kChar, "x");
    check_tensor(scales, sym, at::kFloat, "scales");
    const int rows = indices.numel();
    int* routes_ptr = nullptr;
    if (routes.has_value()) {
        check_tensor(*routes, sym, at::kInt, "routes");
        TORCH_CHECK(routes->numel() == rows, "routes shape mismatch");
        routes_ptr = routes->data_ptr<int>();
    }
    int* inverse_ptr = nullptr;
    float* route_weights_ptr = nullptr;
    TORCH_CHECK(inverse.has_value() == route_weights.has_value(), "inverse and route_weights must be supplied together");
    if (inverse.has_value()) {
        check_tensor(*inverse, sym, at::kInt, "inverse");
        check_tensor(*route_weights, sym, at::kFloat, "route_weights");
        TORCH_CHECK(inverse->numel() == int64_t(ranks) * p.active_cap * topk, "inverse shape mismatch");
        TORCH_CHECK(route_weights->numel() == inverse->numel(), "route_weights shape mismatch");
        inverse_ptr = inverse->data_ptr<int>();
        route_weights_ptr = route_weights->data_ptr<float>();
    }
    const int local_experts = experts / ranks;
    TORCH_CHECK(offsets.numel() == local_experts + 1 &&
                x.dim() == 2 && x.size(0) == rows && x.size(1) == hidden && scales.numel() == rows,
                "route gather shape mismatch");
    int* counts_ptr = get_route_counts_buf(g_route_counts_b, sym.device());
    const auto stream = at::cuda::getCurrentHIPStream();
    if (routes_ptr != nullptr && rows > 0) {
        TORCH_CHECK(hipMemsetAsync(routes_ptr, 0xFF, int64_t(rows) * sizeof(int), stream) == hipSuccess, "routes memset failed");
    }
    if (rows > 0) {
        TORCH_CHECK(hipMemsetAsync(indices.data_ptr<int>(), 0xFF, int64_t(rows) * sizeof(int), stream) == hipSuccess, "indices memset failed");
    }
    if (routes_ptr != nullptr) {
        routes_kernel<true, true><<<(ranks * p.active_cap * topk + 255) / 256, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, counts_ptr, offsets.data_ptr<int>(),
            routes_ptr, indices.data_ptr<int>(), inverse_ptr, route_weights_ptr);
    } else {
        routes_kernel<true, false><<<(ranks * p.active_cap * topk + 255) / 256, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, counts_ptr, offsets.data_ptr<int>(),
            nullptr, indices.data_ptr<int>(), inverse_ptr, route_weights_ptr);
    }
    if (rows && device_rows && inverse_ptr && topk <= 8 && hidden == 5120) {
        static const int gather_nt = []() {
            const char* e = std::getenv("MEGAMOE_W4A8_GATHER_NT");
            return e ? std::atoi(e) : 1;
        }();
        if (gather_nt) {
            gather_tokens_w64_d5120_kernel<true><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
                (uint8_t*)sym.data_ptr(), p, inverse_ptr,
                reinterpret_cast<int4*>(x.data_ptr<int8_t>()), scales.data_ptr<float>(),
                counts_ptr, local_experts);
        } else {
            gather_tokens_w64_d5120_kernel<false><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
                (uint8_t*)sym.data_ptr(), p, inverse_ptr,
                reinterpret_cast<int4*>(x.data_ptr<int8_t>()), scales.data_ptr<float>(),
                counts_ptr, local_experts);
        }
    } else if (rows && device_rows && inverse_ptr && topk <= 32) {
        const int g_threads = (hidden / 16 == 320) ? 320 : 256;
        gather_tokens_kernel<<<ranks * p.active_cap, g_threads, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse_ptr,
            reinterpret_cast<int4*>(x.data_ptr<int8_t>()), scales.data_ptr<float>());
        TORCH_CHECK(hipMemsetAsync(counts_ptr, 0, local_experts * sizeof(int), stream) == hipSuccess, "counts reset failed");
    } else if (rows) {
        TORCH_CHECK(routes_ptr != nullptr, "gather_kernel requires routes tensor");
        gather_kernel<<<std::min(rows, 4096), 256, 0, stream>>>((uint8_t*)sym.data_ptr(), p,
            routes_ptr, x.data_ptr<int8_t>(), scales.data_ptr<float>(), rows,
            device_rows ? offsets.data_ptr<int>() + local_experts : nullptr);
        TORCH_CHECK(hipMemsetAsync(counts_ptr, 0, local_experts * sizeof(int), stream) == hipSuccess, "counts reset failed");
    } else {
        TORCH_CHECK(hipMemsetAsync(counts_ptr, 0, local_experts * sizeof(int), stream) == hipSuccess, "counts reset failed");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route gather launch failed");
}

void scatter_routes(torch::Tensor sym, torch::Tensor routes, torch::Tensor y,
                    int ranks, int experts, int capacity, int topk, int hidden, int rank,
                    bool vectorized, int active_cap = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank, active_cap);
    check_tensor(routes, sym, at::kInt, "routes");
    check_tensor(y, sym, at::kBFloat16, "y");
    TORCH_CHECK(y.dim() == 2 && y.size(0) == routes.numel() && y.size(1) == hidden,
                "route scatter shape mismatch");
    if (routes.numel()) {
        if (vectorized) {
            scatter_kernel<true><<<routes.numel(), 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, routes.data_ptr<int>(), (hip_bfloat16*)y.data_ptr(), routes.numel());
        } else {
            scatter_kernel<false><<<routes.numel(), 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, routes.data_ptr<int>(), (hip_bfloat16*)y.data_ptr(), routes.numel());
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 route scatter launch failed");
}

void combine_routes(torch::Tensor sym, const std::optional<torch::Tensor>& group_map,
                    torch::Tensor y, int ranks, int experts, int capacity,
                    int topk, int hidden, int rank, bool compact, bool rank_partials,
                    float routed_scaling_factor = 1.0f,
                    const std::optional<torch::Tensor>& shared_out = std::nullopt,
                    const std::optional<torch::Tensor>& reset_masked_m = std::nullopt) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank);
    check_tensor(y, sym, at::kBFloat16, "y");
    TORCH_CHECK(y.dim() == 2 && y.size(0) <= capacity && y.size(1) == hidden, "combine output shape mismatch");
    const int* groups = nullptr;
    if (group_map.has_value()) {
        check_tensor(*group_map, sym, at::kInt, "group_map");
        TORCH_CHECK(group_map->dim() == 1 && group_map->numel() == experts, "group_map must have one entry per physical expert");
        groups = group_map->data_ptr<int>();
    }
    const uint4* shared_ptr = nullptr;
    if (shared_out.has_value()) {
        check_tensor(*shared_out, sym, at::kBFloat16, "shared_out");
        TORCH_CHECK(shared_out->dim() == 2 && shared_out->size(0) == y.size(0) &&
                    shared_out->size(1) == hidden, "shared_out shape mismatch");
        shared_ptr = reinterpret_cast<const uint4*>(shared_out->data_ptr());
    }
    int* reset_ptr = nullptr;
    int reset_len = 0;
    if (reset_masked_m.has_value()) {
        check_tensor(*reset_masked_m, sym, at::kInt, "reset_masked_m");
        reset_ptr = reset_masked_m->data_ptr<int>();
        reset_len = static_cast<int>(reset_masked_m->numel());
    }
    const int vectors = y.size(0) * hidden / 8;
    if (rank_partials) {
        TORCH_CHECK(topk >= 1 && topk <= 8 && !group_map.has_value(), "rank partials require 1<=topk<=8 and canonical physical groups");
        TORCH_CHECK(sym.numel() >= combine_token_offset(ranks, experts, capacity, topk, hidden) +
                    int64_t(ranks) * capacity * hidden * 2, "rank partial buffer is too small");
    }
    bool did_reset = false;
    if (vectors) {
        const int c_threads = ((hidden / 8) % 320 == 0) ? 320 : 256;
        if (rank_partials) {
            const dim3 grid((hidden / 8 + c_threads - 1) / c_threads, y.size(0));
            const int qmode = (hidden == 5120) ? get_scatter_quant_mode() : 0;
            if (qmode == 1) {
                combine_topk6_qint8_d5120_kernel<16><<<grid, c_threads, 0, at::cuda::getCurrentHIPStream()>>>(
                    (uint8_t*)sym.data_ptr(), p, (hip_bfloat16*)y.data_ptr(),
                    routed_scaling_factor, shared_ptr);
            } else if (qmode == 2) {
                combine_topk6_qint8_d5120_kernel<8><<<grid, c_threads, 0, at::cuda::getCurrentHIPStream()>>>(
                    (uint8_t*)sym.data_ptr(), p, (hip_bfloat16*)y.data_ptr(),
                    routed_scaling_factor, shared_ptr);
            } else {
                combine_topk6_kernel<true><<<grid, c_threads, 0, at::cuda::getCurrentHIPStream()>>>(
                    (uint8_t*)sym.data_ptr(), p, nullptr, (hip_bfloat16*)y.data_ptr(),
                    routed_scaling_factor, shared_ptr, reset_ptr, reset_len);
                did_reset = (reset_ptr != nullptr);
            }
        } else if (compact && topk >= 1 && topk <= 8) {
            const dim3 grid((hidden / 8 + c_threads - 1) / c_threads, y.size(0));
            combine_topk6_kernel<false><<<grid, c_threads, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, groups, (hip_bfloat16*)y.data_ptr(),
                routed_scaling_factor, shared_ptr, reset_ptr, reset_len);
            did_reset = (reset_ptr != nullptr);
        } else {
            TORCH_CHECK(routed_scaling_factor == 1.0f && shared_ptr == nullptr,
                        "fused scale/shared_out requires topk6 compact or rank_partials combine");
            combine_kernel<<<(vectors + 255) / 256, 256, 0, at::cuda::getCurrentHIPStream()>>>(
                (uint8_t*)sym.data_ptr(), p, groups, (hip_bfloat16*)y.data_ptr(), y.size(0));
        }
    }
    if (reset_ptr != nullptr && !did_reset && reset_len > 0) {
        zero_int32_kernel<<<(reset_len + 63) / 64, 64, 0, at::cuda::getCurrentHIPStream()>>>(reset_ptr, reset_len);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 combine launch failed");
}

void scatter_rank_partials(torch::Tensor sym, torch::Tensor inverse,
                           torch::Tensor route_weights, torch::Tensor down,
                           int ranks, int experts, int capacity, int topk, int hidden, int rank,
                           int active_cap = -1) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank, active_cap);
    check_tensor(inverse, sym, at::kInt, "inverse");
    check_tensor(route_weights, sym, at::kFloat, "route_weights");
    check_tensor(down, sym, at::kBFloat16, "down");
    TORCH_CHECK(topk >= 1 && topk <= 8 && inverse.numel() == int64_t(ranks) * p.active_cap * topk &&
                route_weights.numel() == inverse.numel() &&
                down.dim() == 2 && down.size(1) == hidden, "invalid rank-partial shape");
    TORCH_CHECK(sym.numel() >= combine_token_offset(ranks, experts, capacity, topk, hidden) +
                int64_t(ranks) * capacity * hidden * 2, "rank partial buffer is too small");
    static const int scatter_mode_env = []() {
        const char* e = std::getenv("MEGAMOE_W4A8_SCATTER_MODE");
        return (e && e[0] != '\0') ? std::atoi(e) : -1;
    }();
    // Adaptive default when MEGAMOE_W4A8_SCATTER_MODE is unset:
    // small decode batches (ranks * active_cap <= 1024, e.g. s_q<=128) use 2-waves/token NT scatter (3)
    // to double CU/XGMI concurrency; larger prefill batches use default 320-thread scatter (0).
    const int scatter_mode = (scatter_mode_env >= 0)
        ? scatter_mode_env
        : ((hidden == 5120 && ranks * p.active_cap <= 1024) ? 3 : 0);
    const int qmode = (hidden == 5120) ? get_scatter_quant_mode() : 0;
    const auto stream = at::cuda::getCurrentHIPStream();
    if (qmode == 1) {
        scatter_rank_partials_qint8_d5120_kernel<16><<<ranks * p.active_cap, 320, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else if (qmode == 2) {
        scatter_rank_partials_qint8_d5120_kernel<8><<<ranks * p.active_cap, 320, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else if (hidden == 5120 && scatter_mode == 3) {
        scatter_rank_partials_w64_d5120_2w_kernel<true><<<(ranks * p.active_cap * 2 + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else if (hidden == 5120 && scatter_mode == 4) {
        scatter_rank_partials_w64_d5120_2w_kernel<false><<<(ranks * p.active_cap * 2 + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else if (hidden == 5120 && scatter_mode == 2) {
        scatter_rank_partials_w64_d5120_kernel<true><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else if (hidden == 5120 && scatter_mode == 1) {
        scatter_rank_partials_w64_d5120_kernel<false><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    } else {
        const int s_threads = ((hidden / 8) % 320 == 0) ? 320 : 512;
        scatter_rank_partials_kernel<<<ranks * p.active_cap, s_threads, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(), route_weights.data_ptr<float>(),
            (const uint4*)down.data_ptr());
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "W4A8 rank-partial scatter launch failed");
}

__device__ __forceinline__ uint16_t swiglu_clamp_bf16_bits(
    uint16_t g_bits, uint16_t u_bits, float limit_bf16) {
    float gf = fminf(bf16_bits_to_float(g_bits), limit_bf16);
    float uf = fminf(fmaxf(bf16_bits_to_float(u_bits), -limit_bf16), limit_bf16);
    constexpr float log2e = 1.44269504088896340736f;
    const float exp_v = __builtin_amdgcn_exp2f(-gf * log2e);
    const float act_f = bf16_bits_to_float(float_to_bf16_bits(gf / (1.0f + exp_v)));
    return float_to_bf16_bits(act_f * uf);
}

__device__ __forceinline__ uint32_t quant4_bf16_pairs_rn(
    uint32_t p0, uint32_t p1, float inv_scale) {
    float f0 = fminf(fmaxf(rintf(bf16_bits_to_float(static_cast<uint16_t>(p0)) * inv_scale), -128.0f), 127.0f);
    float f1 = fminf(fmaxf(rintf(bf16_bits_to_float(static_cast<uint16_t>(p0 >> 16)) * inv_scale), -128.0f), 127.0f);
    float f2 = fminf(fmaxf(rintf(bf16_bits_to_float(static_cast<uint16_t>(p1)) * inv_scale), -128.0f), 127.0f);
    float f3 = fminf(fmaxf(rintf(bf16_bits_to_float(static_cast<uint16_t>(p1 >> 16)) * inv_scale), -128.0f), 127.0f);
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f0)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f1)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f2)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t quant4_bf16_pairs_round(
    uint32_t p0, uint32_t p1, float inv_scale) {
    float f0 = fminf(fmaxf(roundf(bf16_bits_to_float(static_cast<uint16_t>(p0)) * inv_scale), -128.0f), 127.0f);
    float f1 = fminf(fmaxf(roundf(bf16_bits_to_float(static_cast<uint16_t>(p0 >> 16)) * inv_scale), -128.0f), 127.0f);
    float f2 = fminf(fmaxf(roundf(bf16_bits_to_float(static_cast<uint16_t>(p1)) * inv_scale), -128.0f), 127.0f);
    float f3 = fminf(fmaxf(roundf(bf16_bits_to_float(static_cast<uint16_t>(p1 >> 16)) * inv_scale), -128.0f), 127.0f);
    const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f0)));
    const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f1)));
    const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f2)));
    const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2_nt __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint4 load_nt_u4(const void* ptr) {
    u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint2 load_nt_u2(const void* ptr) {
    u32x2_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_nt*>(ptr));
    return make_uint2(v[0], v[1]);
}

__global__ void silu_mul_clamp_quant_d2304_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    float limit,
    const int32_t* __restrict__ valid_rows_ptr,
    const int32_t* __restrict__ indices_ptr,
    int max_rows,
    int8_t* __restrict__ act_out,
    float* __restrict__ scales_out) {
    int valid_rows = valid_rows_ptr[0];
    if (valid_rows <= 0) return;
    if (valid_rows > max_rows) valid_rows = max_rows;
    const float limit_bf16 = bf16_bits_to_float(float_to_bf16_bits(limit));
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int total_waves = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + wave_id; row < valid_rows; row += total_waves) {
        if (indices_ptr != nullptr && indices_ptr[row] < 0) continue;
        const uint16_t* gate_row = reinterpret_cast<const uint16_t*>(gate_up) + int64_t(row) * 4608;
        const uint16_t* up_row = gate_row + 2304;
        int8_t* out_row = act_out + int64_t(row) * 2304;
        uint32_t act_pk[18];
        float row_max = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = c * 512 + lane * 8;
            const uint4 g4 = load_nt_u4(gate_row + base);
            const uint4 u4 = load_nt_u4(up_row + base);
            const uint32_t gw[4] = {g4.x, g4.y, g4.z, g4.w};
            const uint32_t uw[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[c * 4 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        {
            const int base = 2048 + lane * 4;
            const uint2 g2 = load_nt_u2(gate_row + base);
            const uint2 u2 = load_nt_u2(up_row + base);
            const uint32_t gw[2] = {g2.x, g2.y};
            const uint32_t uw[2] = {u2.x, u2.y};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[16 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
        const float row_absmax = fmaxf(row_max, 1.0e-10f);
        if (lane == 0) scales_out[row] = row_absmax / 127.0f;
        const float inv_scale = 127.0f / row_absmax;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint2 q2;
            q2.x = quant4_bf16_pairs_rn(act_pk[c * 4 + 0], act_pk[c * 4 + 1], inv_scale);
            q2.y = quant4_bf16_pairs_rn(act_pk[c * 4 + 2], act_pk[c * 4 + 3], inv_scale);
            *reinterpret_cast<uint2*>(out_row + c * 512 + lane * 8) = q2;
        }
        *reinterpret_cast<uint32_t*>(out_row + 2048 + lane * 4) = quant4_bf16_pairs_rn(act_pk[16], act_pk[17], inv_scale);
    }
}

void silu_mul_clamp_quant_d2304(
    torch::Tensor gate_up,
    float limit,
    torch::Tensor valid_rows_tensor,
    torch::Tensor act,
    torch::Tensor scale,
    const std::optional<torch::Tensor>& indices = std::nullopt) {
    const c10::cuda::CUDAGuard guard(gate_up.device());
    TORCH_CHECK(gate_up.is_cuda() && gate_up.is_contiguous() &&
                gate_up.dim() == 2 && gate_up.size(1) == 4608 &&
                gate_up.scalar_type() == at::kBFloat16,
                "gate_up must be contiguous BF16 [rows, 4608]");
    TORCH_CHECK(act.is_cuda() && act.is_contiguous() &&
                act.dim() == 2 && act.size(0) == gate_up.size(0) && act.size(1) == 2304 &&
                act.scalar_type() == at::kChar,
                "act must be contiguous int8 [rows, 2304]");
    TORCH_CHECK(scale.is_cuda() && scale.is_contiguous() &&
                scale.numel() == gate_up.size(0) && scale.scalar_type() == at::kFloat,
                "scale must be contiguous float32 [rows]");
    TORCH_CHECK(valid_rows_tensor.is_cuda() && valid_rows_tensor.is_contiguous() &&
                valid_rows_tensor.numel() >= 1 && valid_rows_tensor.scalar_type() == at::kInt,
                "valid_rows_tensor must be contiguous int32 [>=1]");
    const int max_rows = static_cast<int>(gate_up.size(0));
    if (max_rows == 0) return;
    const int blocks = std::min((max_rows + 3) / 4, 4096);
    const int32_t* indices_ptr = nullptr;
    if (indices.has_value()) {
        TORCH_CHECK(indices->is_cuda() && indices->is_contiguous() &&
                    indices->numel() >= max_rows && indices->scalar_type() == at::kInt,
                    "indices must be contiguous int32 [>=rows]");
        indices_ptr = indices->data_ptr<int32_t>();
    }
    silu_mul_clamp_quant_d2304_kernel<<<blocks, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        gate_up.data_ptr<c10::BFloat16>(),
        limit,
        valid_rows_tensor.data_ptr<int32_t>(),
        indices_ptr,
        max_rows,
        act.data_ptr<int8_t>(),
        scale.data_ptr<float>());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "silu_mul_clamp_quant_d2304 launch failed");
}

template <typename TId, typename TMap, typename TNv>
__global__ void map_logical_to_physical_dynamic_kernel(
    const TId* __restrict__ in_ids,
    TId* __restrict__ out_ids,
    const TMap* __restrict__ phy_map,
    const TNv* __restrict__ num_valid,
    int64_t numel,
    int64_t slots_per_token,
    int64_t num_logical,
    int64_t map_stride,
    int source_rank,
    bool rank_invariant) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const int64_t logical = static_cast<int64_t>(in_ids[idx]);
    if (logical < 0 || logical >= num_logical) {
        out_ids[idx] = static_cast<TId>(logical);
        return;
    }
    const int nv = static_cast<int>(num_valid[logical]);
    int chosen = 0;
    if (nv > 1) {
        const uint64_t row = static_cast<uint64_t>(idx / slots_per_token);
        const uint64_t base = rank_invariant ? row : (row + static_cast<uint64_t>(source_rank & 0x7fffffff));
        chosen = static_cast<int>(base % static_cast<uint64_t>(nv));
    }
    out_ids[idx] = static_cast<TId>(phy_map[logical * map_stride + chosen]);
}

torch::Tensor map_logical_to_physical_dynamic(
    torch::Tensor topk_ids,
    torch::Tensor logical_to_all_physical_map,
    torch::Tensor num_valid,
    int source_rank,
    bool rank_invariant) {
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    auto ids_c = topk_ids.contiguous();
    auto map_c = logical_to_all_physical_map.contiguous();
    auto nv_c = num_valid.contiguous();
    auto out = torch::empty_like(ids_c);
    const int64_t numel = ids_c.numel();
    if (numel == 0) return out;
    TORCH_CHECK(map_c.dim() == 2 && nv_c.dim() == 1 && map_c.size(0) == nv_c.size(0),
                "invalid logical_to_all_physical_map / num_valid shape");
    const int64_t slots_per_token = ids_c.dim() > 1 ? ids_c.size(-1) : 1;
    const int64_t num_logical = map_c.size(0);
    const int64_t map_stride = map_c.size(1);
    const int threads = 256;
    const int blocks = static_cast<int>((numel + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentHIPStream();

    auto launch_with_id = [&](auto* in_p, auto* out_p) {
        using TId = std::remove_const_t<std::remove_pointer_t<decltype(in_p)>>;
        if (map_c.scalar_type() == at::kInt && nv_c.scalar_type() == at::kInt) {
            map_logical_to_physical_dynamic_kernel<TId, int32_t, int32_t><<<blocks, threads, 0, stream>>>(
                in_p, out_p, map_c.data_ptr<int32_t>(), nv_c.data_ptr<int32_t>(),
                numel, slots_per_token, num_logical, map_stride, source_rank, rank_invariant);
        } else if (map_c.scalar_type() == at::kLong && nv_c.scalar_type() == at::kLong) {
            map_logical_to_physical_dynamic_kernel<TId, int64_t, int64_t><<<blocks, threads, 0, stream>>>(
                in_p, out_p, map_c.data_ptr<int64_t>(), nv_c.data_ptr<int64_t>(),
                numel, slots_per_token, num_logical, map_stride, source_rank, rank_invariant);
        } else if (map_c.scalar_type() == at::kInt && nv_c.scalar_type() == at::kLong) {
            map_logical_to_physical_dynamic_kernel<TId, int32_t, int64_t><<<blocks, threads, 0, stream>>>(
                in_p, out_p, map_c.data_ptr<int32_t>(), nv_c.data_ptr<int64_t>(),
                numel, slots_per_token, num_logical, map_stride, source_rank, rank_invariant);
        } else if (map_c.scalar_type() == at::kLong && nv_c.scalar_type() == at::kInt) {
            map_logical_to_physical_dynamic_kernel<TId, int64_t, int32_t><<<blocks, threads, 0, stream>>>(
                in_p, out_p, map_c.data_ptr<int64_t>(), nv_c.data_ptr<int32_t>(),
                numel, slots_per_token, num_logical, map_stride, source_rank, rank_invariant);
        } else {
            TORCH_CHECK(false, "unsupported map/num_valid dtype");
        }
    };

    if (ids_c.scalar_type() == at::kInt) {
        launch_with_id(ids_c.data_ptr<int32_t>(), out.data_ptr<int32_t>());
    } else if (ids_c.scalar_type() == at::kLong) {
        launch_with_id(ids_c.data_ptr<int64_t>(), out.data_ptr<int64_t>());
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "map_logical_to_physical_dynamic launch failed");
    return out;
}

template <typename TId>
__global__ void select_vl_bias_384_kernel(
    const TId* __restrict__ input_ids,
    int64_t image_token_id,
    const float4* __restrict__ bias_text,
    const float4* __restrict__ bias_vl,
    float4* __restrict__ out,
    int n) {
    const int local_tok = (threadIdx.x >= 96) ? 1 : 0;
    const int col = local_tok ? (threadIdx.x - 96) : threadIdx.x;
    const int tok = blockIdx.x * 2 + local_tok;
    if (tok >= n) return;
    const float4* src = (static_cast<int64_t>(input_ids[tok]) == image_token_id) ? bias_vl : bias_text;
    out[int64_t(tok) * 96 + col] = src[col];
}

torch::Tensor select_vl_bias_384(
    torch::Tensor input_ids,
    int64_t image_token_id,
    torch::Tensor bias_text,
    torch::Tensor bias_vl,
    torch::Tensor out_buf) {
    const c10::cuda::CUDAGuard guard(out_buf.device());
    TORCH_CHECK(input_ids.is_cuda() && input_ids.is_contiguous() && input_ids.dim() == 1,
                "input_ids must be contiguous 1D GPU tensor");
    TORCH_CHECK(bias_text.is_cuda() && bias_text.is_contiguous() &&
                bias_text.dim() == 1 && bias_text.size(0) == 384 && bias_text.scalar_type() == at::kFloat,
                "bias_text must be contiguous float32 [384]");
    TORCH_CHECK(bias_vl.is_cuda() && bias_vl.is_contiguous() &&
                bias_vl.dim() == 1 && bias_vl.size(0) == 384 && bias_vl.scalar_type() == at::kFloat,
                "bias_vl must be contiguous float32 [384]");
    const int n = static_cast<int>(input_ids.size(0));
    TORCH_CHECK(out_buf.is_cuda() && out_buf.is_contiguous() &&
                out_buf.dim() == 2 && out_buf.size(0) >= n && out_buf.size(1) == 384 &&
                out_buf.scalar_type() == at::kFloat,
                "out_buf must be contiguous float32 [>=n, 384]");
    auto view = out_buf.slice(0, 0, n);
    if (n == 0) return view;
    const int blocks = (n + 1) / 2;
    const auto stream = at::cuda::getCurrentHIPStream();
    const float4* bt = reinterpret_cast<const float4*>(bias_text.data_ptr<float>());
    const float4* bv = reinterpret_cast<const float4*>(bias_vl.data_ptr<float>());
    float4* ov = reinterpret_cast<float4*>(out_buf.data_ptr<float>());
    if (input_ids.scalar_type() == at::kInt) {
        select_vl_bias_384_kernel<int32_t><<<blocks, 192, 0, stream>>>(
            input_ids.data_ptr<int32_t>(), image_token_id, bt, bv, ov, n);
    } else if (input_ids.scalar_type() == at::kLong) {
        select_vl_bias_384_kernel<int64_t><<<blocks, 192, 0, stream>>>(
            input_ids.data_ptr<int64_t>(), image_token_id, bt, bv, ov, n);
    } else {
        TORCH_CHECK(false, "input_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "select_vl_bias_384 launch failed");
    return view;
}

__global__ void quant_int8_d5120_kernel(
    const uint4* __restrict__ x_in,
    uint2* __restrict__ q_out,
    float* __restrict__ scale_out,
    uint2* __restrict__ q_local_out,
    float* __restrict__ scale_local_out,
    int tokens) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= tokens) return;
    const uint4* row_in = x_in + int64_t(row) * 640;
    uint2* row_out = q_out + int64_t(row) * 640;
    uint2* row_local_out = q_local_out ? (q_local_out + int64_t(row) * 640) : nullptr;
    uint4 vals[10];
    float row_max = 0.0f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        const uint4 v = row_in[c * 64 + lane];
        vals[c] = v;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            row_max = fmaxf(row_max, fmaxf(
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k]))),
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k] >> 16)))));
        }
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) {
        const float sc = row_absmax / 127.0f;
        scale_out[row] = sc;
        if (scale_local_out) scale_local_out[row] = sc;
    }
    const float inv_scale = 127.0f / row_absmax;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        const uint4 v = vals[c];
        uint2 q2;
        q2.x = quant4_bf16_pairs_rn(v.x, v.y, inv_scale);
        q2.y = quant4_bf16_pairs_rn(v.z, v.w, inv_scale);
        row_out[c * 64 + lane] = q2;
        if (row_local_out) row_local_out[c * 64 + lane] = q2;
    }
}

void quant_int8_d5120(
    torch::Tensor x,
    torch::Tensor out_q,
    torch::Tensor out_scale,
    std::optional<torch::Tensor> out_q_local = std::nullopt,
    std::optional<torch::Tensor> out_scale_local = std::nullopt) {
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.size(1) == 5120 && x.scalar_type() == at::kBFloat16, "x must be BF16 [tokens, 5120]");
    const int tokens = static_cast<int>(x.size(0));
    TORCH_CHECK(out_q.is_cuda() && out_q.is_contiguous() && out_q.dim() == 2 && out_q.size(0) >= tokens && out_q.size(1) == 5120 && out_q.scalar_type() == at::kChar, "out_q mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.is_contiguous() && out_scale.numel() >= tokens && out_scale.scalar_type() == at::kFloat, "out_scale mismatch");
    uint2* q_local_ptr = nullptr;
    float* scale_local_ptr = nullptr;
    if (out_q_local.has_value()) {
        const auto& ql = out_q_local.value();
        TORCH_CHECK(ql.is_cuda() && ql.is_contiguous() && ql.dim() == 2 && ql.size(0) >= tokens && ql.size(1) == 5120 && ql.scalar_type() == at::kChar, "out_q_local mismatch");
        q_local_ptr = reinterpret_cast<uint2*>(ql.data_ptr());
    }
    if (out_scale_local.has_value()) {
        const auto& sl = out_scale_local.value();
        TORCH_CHECK(sl.is_cuda() && sl.is_contiguous() && sl.numel() >= tokens && sl.scalar_type() == at::kFloat, "out_scale_local mismatch");
        scale_local_ptr = sl.data_ptr<float>();
    }
    if (tokens == 0) return;
    quant_int8_d5120_kernel<<<(tokens + 3) / 4, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint2*>(out_q.data_ptr()),
        out_scale.data_ptr<float>(), q_local_ptr, scale_local_ptr, tokens);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "quant_int8_d5120 launch failed");
}

template <typename TId>
__global__ void stage_topk6_routes_kernel(const TId* __restrict__ in_ids, const float* __restrict__ in_weights,
                                          int64_t* __restrict__ out_ids, float* __restrict__ out_weights, int numel) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    out_ids[idx] = static_cast<int64_t>(in_ids[idx]);
    out_weights[idx] = in_weights[idx];
}

void stage_topk6_routes(torch::Tensor topk_ids, torch::Tensor topk_weights,
                        torch::Tensor out_ids, torch::Tensor out_weights) {
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    auto ids_c = topk_ids.contiguous();
    auto wts_c = topk_weights.contiguous();
    const int numel = static_cast<int>(ids_c.numel());
    TORCH_CHECK(ids_c.is_cuda() && wts_c.is_cuda() && wts_c.scalar_type() == at::kFloat && wts_c.numel() == numel &&
                out_ids.is_cuda() && out_ids.is_contiguous() && out_ids.scalar_type() == at::kLong && out_ids.numel() >= numel &&
                out_weights.is_cuda() && out_weights.is_contiguous() && out_weights.scalar_type() == at::kFloat && out_weights.numel() >= numel,
                "stage_topk6_routes mismatch");
    if (numel == 0) return;
    const int blocks = (numel + 255) / 256;
    const auto stream = at::cuda::getCurrentHIPStream();
    if (ids_c.scalar_type() == at::kLong) {
        stage_topk6_routes_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            ids_c.data_ptr<int64_t>(), wts_c.data_ptr<float>(), out_ids.data_ptr<int64_t>(), out_weights.data_ptr<float>(), numel);
    } else if (ids_c.scalar_type() == at::kInt) {
        stage_topk6_routes_kernel<int32_t><<<blocks, 256, 0, stream>>>(
            ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(), out_ids.data_ptr<int64_t>(), out_weights.data_ptr<float>(), numel);
    } else { TORCH_CHECK(false, "topk_ids must be int32/int64"); }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "stage_topk6_routes launch failed");
}

template <typename TPos>
__global__ __launch_bounds__(256, 2) void woa_rope_quant_int8_d4096_kernel(
    const uint4* __restrict__ o_in, const float4* __restrict__ freqs_real,
    const TPos* __restrict__ positions, int8_t* __restrict__ q_out,
    float* __restrict__ xs_out, int total_rows, int pitch) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= total_rows) return;
    const int tok = row >> 3;
    // Issue all 8 vector loads upfront to maximize HBM MLP before RoPE/absmax ALU.
    const uint4* row_in = o_in + int64_t(row) * 512;
    uint4 vals[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        vals[s] = row_in[s * 64 + lane];
    }
    const bool is_rope = (lane >= 56);
    float4 fr0, fr1;
    if (is_rope) {
        const int64_t pos = static_cast<int64_t>(positions[tok]);
        const float4* fptr = freqs_real + pos * 16 + (lane - 56) * 2;
        fr0 = fptr[0];
        fr1 = fptr[1];
    }
    float row_max = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint4 v = vals[s];
        if (is_rope) {
            auto rot_pair = [](uint32_t pk, float c, float sn) -> uint32_t {
                const float x0 = bf16_bits_to_float(static_cast<uint16_t>(pk));
                const float x1 = bf16_bits_to_float(static_cast<uint16_t>(pk >> 16));
                return static_cast<uint32_t>(float_to_bf16_bits(x0 * c + x1 * sn)) |
                       (static_cast<uint32_t>(float_to_bf16_bits(x1 * c - x0 * sn)) << 16);
            };
            v.x = rot_pair(v.x, fr0.x, fr0.y);
            v.y = rot_pair(v.y, fr0.z, fr0.w);
            v.z = rot_pair(v.z, fr1.x, fr1.y);
            v.w = rot_pair(v.w, fr1.z, fr1.w);
            vals[s] = v;
        }
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            row_max = fmaxf(row_max, fmaxf(
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k]))),
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k] >> 16)))));
        }
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) xs_out[row] = row_absmax / 127.0f;
    const float inv_scale = 127.0f / row_absmax;
    uint2* row_out = reinterpret_cast<uint2*>(q_out + int64_t(row) * pitch);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4 v = vals[s];
        uint2 q2;
        q2.x = quant4_bf16_pairs_round(v.x, v.y, inv_scale);
        q2.y = quant4_bf16_pairs_round(v.z, v.w, inv_scale);
        row_out[s * 64 + lane] = q2;
    }
}

void woa_rope_quant_int8_d4096(torch::Tensor o_in, torch::Tensor freqs_real,
                               torch::Tensor positions, torch::Tensor q_out, torch::Tensor xs_out) {
    const c10::cuda::CUDAGuard guard(o_in.device());
    TORCH_CHECK(o_in.is_cuda() && o_in.is_contiguous() && o_in.scalar_type() == at::kBFloat16 &&
                o_in.dim() == 3 && o_in.size(1) == 8 && o_in.size(2) == 4096, "o_in mismatch");
    const int m = static_cast<int>(o_in.size(0));
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.is_contiguous() && freqs_real.scalar_type() == at::kFloat &&
                freqs_real.dim() == 2 && freqs_real.size(1) == 64, "freqs_real mismatch");
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 && positions.size(0) == m, "positions mismatch");
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kChar &&
                q_out.dim() == 3 && q_out.size(0) == m && q_out.size(1) == 8 && q_out.size(2) >= 4096 && (q_out.size(2) % 8 == 0), "q_out mismatch");
    TORCH_CHECK(xs_out.is_cuda() && xs_out.is_contiguous() && xs_out.scalar_type() == at::kFloat && xs_out.numel() == m * 8, "xs_out mismatch");
    if (m == 0) return;
    const int total_rows = m * 8;
    const int blocks = (total_rows + 3) / 4;
    const int pitch = static_cast<int>(q_out.size(2));
    const auto stream = at::cuda::getCurrentHIPStream();
    if (positions.scalar_type() == at::kLong) {
        woa_rope_quant_int8_d4096_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
            positions.data_ptr<int64_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), total_rows, pitch);
    } else if (positions.scalar_type() == at::kInt) {
        woa_rope_quant_int8_d4096_kernel<int32_t><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
            positions.data_ptr<int32_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), total_rows, pitch);
    } else { TORCH_CHECK(false, "positions must be int32/int64"); }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "woa_rope_quant_int8_d4096 launch failed");
}

template <typename TPos, bool USE_RN>
__global__ __launch_bounds__(256, 2) void woa_rope_quant_int8_d4096_gm_kernel(
    const uint4* __restrict__ o_in, const float4* __restrict__ freqs_real,
    const TPos* __restrict__ positions, int8_t* __restrict__ q_out,
    float* __restrict__ xs_out, int m, int m_pad) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    const int total_rows = m_pad * 8;
    if (row >= total_rows) return;
    const int tok = row >> 3;
    const int grp = row & 7;
    const int64_t out_row_idx = int64_t(grp) * m_pad + tok;
    uint2* row_out = reinterpret_cast<uint2*>(q_out + out_row_idx * 4096);
    if (tok >= m) {
        const uint2 z = make_uint2(0u, 0u);
        #pragma unroll
        for (int s = 0; s < 8; ++s) row_out[s * 64 + lane] = z;
        if (lane == 0) xs_out[out_row_idx] = 0.0f;
        return;
    }
    const uint4* row_in = o_in + int64_t(row) * 512;
    uint4 vals[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) vals[s] = route_load_nt_u4(row_in + s * 64 + lane);
    const bool is_rope = (lane >= 56);
    float4 fr0, fr1;
    if (is_rope) {
        const int64_t pos = static_cast<int64_t>(positions[tok]);
        const float4* fptr = freqs_real + pos * 16 + (lane - 56) * 2;
        fr0 = fptr[0];
        fr1 = fptr[1];
    }
    float row_max = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint4 v = vals[s];
        if (is_rope) {
            auto rot_pair = [](uint32_t pk, float c, float sn) -> uint32_t {
                const float x0 = bf16_bits_to_float(static_cast<uint16_t>(pk));
                const float x1 = bf16_bits_to_float(static_cast<uint16_t>(pk >> 16));
                return static_cast<uint32_t>(float_to_bf16_bits(x0 * c + x1 * sn)) |
                       (static_cast<uint32_t>(float_to_bf16_bits(x1 * c - x0 * sn)) << 16);
            };
            v.x = rot_pair(v.x, fr0.x, fr0.y);
            v.y = rot_pair(v.y, fr0.z, fr0.w);
            v.z = rot_pair(v.z, fr1.x, fr1.y);
            v.w = rot_pair(v.w, fr1.z, fr1.w);
            vals[s] = v;
        }
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            row_max = fmaxf(row_max, fmaxf(
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k]))),
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k] >> 16)))));
        }
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) xs_out[out_row_idx] = row_absmax / 127.0f;
    const float inv_scale = 127.0f / row_absmax;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4 v = vals[s];
        uint2 q2;
        if constexpr (USE_RN) {
            q2.x = quant4_bf16_pairs_rn(v.x, v.y, inv_scale);
            q2.y = quant4_bf16_pairs_rn(v.z, v.w, inv_scale);
        } else {
            q2.x = quant4_bf16_pairs_round(v.x, v.y, inv_scale);
            q2.y = quant4_bf16_pairs_round(v.z, v.w, inv_scale);
        }
        row_out[s * 64 + lane] = q2;
    }
}

void woa_rope_quant_int8_d4096_gm(torch::Tensor o_in, torch::Tensor freqs_real,
                                  torch::Tensor positions, torch::Tensor q_out, torch::Tensor xs_out) {
    const c10::cuda::CUDAGuard guard(o_in.device());
    TORCH_CHECK(o_in.is_cuda() && o_in.is_contiguous() && o_in.scalar_type() == at::kBFloat16 &&
                o_in.dim() == 3 && o_in.size(1) == 8 && o_in.size(2) == 4096, "o_in mismatch");
    const int m = static_cast<int>(o_in.size(0));
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kChar &&
                q_out.dim() == 3 && q_out.size(0) == 8 && q_out.size(2) == 4096, "q_out mismatch");
    const int m_pad = static_cast<int>(q_out.size(1));
    TORCH_CHECK(m_pad >= m, "m_pad < m");
    TORCH_CHECK(xs_out.is_cuda() && xs_out.is_contiguous() && xs_out.scalar_type() == at::kFloat &&
                xs_out.numel() == int64_t(8) * m_pad, "xs_out mismatch");
    if (m_pad == 0) return;
    static const bool use_rn = []() {
        const char* v = std::getenv("MEGAMOE_WOA_RQ_RN");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    const int blocks = (m_pad * 8 + 3) / 4;
    const auto stream = at::cuda::getCurrentHIPStream();
    if (positions.scalar_type() == at::kLong) {
        if (use_rn) {
            woa_rope_quant_int8_d4096_gm_kernel<int64_t, true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
                positions.data_ptr<int64_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), m, m_pad);
        } else {
            woa_rope_quant_int8_d4096_gm_kernel<int64_t, false><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
                positions.data_ptr<int64_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), m, m_pad);
        }
    } else if (positions.scalar_type() == at::kInt) {
        if (use_rn) {
            woa_rope_quant_int8_d4096_gm_kernel<int32_t, true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
                positions.data_ptr<int32_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), m, m_pad);
        } else {
            woa_rope_quant_int8_d4096_gm_kernel<int32_t, false><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(o_in.data_ptr()), reinterpret_cast<const float4*>(freqs_real.data_ptr()),
                positions.data_ptr<int32_t>(), q_out.data_ptr<int8_t>(), xs_out.data_ptr<float>(), m, m_pad);
        }
    } else { TORCH_CHECK(false, "positions must be int32/int64"); }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "woa_rope_quant_int8_d4096_gm launch failed");
}

__global__ __launch_bounds__(256, 4) void transpose_gm_to_mg_d1024_kernel(
    const uint4* __restrict__ in_gm, uint4* __restrict__ out_mg, int m, int m_pad) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= m * 8) return;
    const int tok = row >> 3;
    const int grp = row & 7;
    const uint4* src = in_gm + (int64_t(grp) * m_pad + tok) * 128;
    uint4* dst = out_mg + int64_t(row) * 128;
    const uint4 v0 = route_load_nt_u4(src + lane);
    const uint4 v1 = route_load_nt_u4(src + lane + 64);
    dst[lane] = v0;
    dst[lane + 64] = v1;
}

void transpose_gm_to_mg_d1024(torch::Tensor in_gm, torch::Tensor out_mg) {
    const c10::cuda::CUDAGuard guard(in_gm.device());
    TORCH_CHECK(in_gm.is_cuda() && in_gm.is_contiguous() && in_gm.scalar_type() == at::kBFloat16 &&
                in_gm.dim() == 3 && in_gm.size(0) == 8 && in_gm.size(2) == 1024, "in_gm mismatch");
    TORCH_CHECK(out_mg.is_cuda() && out_mg.is_contiguous() && out_mg.scalar_type() == at::kBFloat16 &&
                out_mg.dim() == 3 && out_mg.size(1) == 8 && out_mg.size(2) == 1024, "out_mg mismatch");
    const int m = static_cast<int>(out_mg.size(0));
    const int m_pad = static_cast<int>(in_gm.size(1));
    TORCH_CHECK(m_pad >= m, "m_pad < m");
    if (m == 0) return;
    const int blocks = (m * 8 + 3) / 4;
    transpose_gm_to_mg_d1024_kernel<<<blocks, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint4*>(in_gm.data_ptr()),
        reinterpret_cast<uint4*>(out_mg.data_ptr()), m, m_pad);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "transpose_gm_to_mg_d1024 launch failed");
}

__global__ __launch_bounds__(256, 4) void transpose_gm_to_mg_quant_int8_d8192_kernel(
    const uint4* __restrict__ in_gm, int8_t* __restrict__ q_out,
    float* __restrict__ scale_out, int m, int m_pad) {
    const int tok = blockIdx.x;
    if (tok >= m) return;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int g0 = wave * 2;
    const int g1 = g0 + 1;
    const uint4* s0 = in_gm + (int64_t(g0) * m_pad + tok) * 128;
    const uint4* s1 = in_gm + (int64_t(g1) * m_pad + tok) * 128;
    const uint4 v0 = route_load_nt_u4(s0 + lane);
    const uint4 v1 = route_load_nt_u4(s0 + lane + 64);
    const uint4 v2 = route_load_nt_u4(s1 + lane);
    const uint4 v3 = route_load_nt_u4(s1 + lane + 64);
    float amax = 0.0f;
    auto upd = [&](const uint4& v) {
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            amax = fmaxf(amax, fmaxf(
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k]))),
                fabsf(bf16_bits_to_float(static_cast<uint16_t>(w[k] >> 16)))));
        }
    };
    upd(v0); upd(v1); upd(v2); upd(v3);
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[wave] = amax;
    __syncthreads();
    const float row_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (threadIdx.x == 0) scale_out[tok] = row_absmax / 127.0f;
    const float inv_scale = 127.0f / row_absmax;
    int8_t* dst_base = q_out + int64_t(tok) * 8192;
    uint2 q0, q1, q2, q3;
    q0.x = quant4_bf16_pairs_round(v0.x, v0.y, inv_scale); q0.y = quant4_bf16_pairs_round(v0.z, v0.w, inv_scale);
    q1.x = quant4_bf16_pairs_round(v1.x, v1.y, inv_scale); q1.y = quant4_bf16_pairs_round(v1.z, v1.w, inv_scale);
    q2.x = quant4_bf16_pairs_round(v2.x, v2.y, inv_scale); q2.y = quant4_bf16_pairs_round(v2.z, v2.w, inv_scale);
    q3.x = quant4_bf16_pairs_round(v3.x, v3.y, inv_scale); q3.y = quant4_bf16_pairs_round(v3.z, v3.w, inv_scale);
    uint2* d0 = reinterpret_cast<uint2*>(dst_base + g0 * 1024);
    uint2* d1 = reinterpret_cast<uint2*>(dst_base + g1 * 1024);
    d0[lane] = q0;
    d0[lane + 64] = q1;
    d1[lane] = q2;
    d1[lane + 64] = q3;
}

void transpose_gm_to_mg_quant_int8_d8192(torch::Tensor in_gm, torch::Tensor q_out, torch::Tensor scale_out) {
    const c10::cuda::CUDAGuard guard(in_gm.device());
    TORCH_CHECK(in_gm.is_cuda() && in_gm.is_contiguous() && in_gm.scalar_type() == at::kBFloat16 &&
                in_gm.dim() == 3 && in_gm.size(0) == 8 && in_gm.size(2) == 1024, "in_gm mismatch");
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kChar &&
                q_out.dim() == 2 && q_out.size(1) == 8192, "q_out mismatch");
    const int m = static_cast<int>(q_out.size(0));
    const int m_pad = static_cast<int>(in_gm.size(1));
    TORCH_CHECK(m_pad >= m, "m_pad < m");
    TORCH_CHECK(scale_out.is_cuda() && scale_out.is_contiguous() && scale_out.scalar_type() == at::kFloat &&
                scale_out.numel() == m, "scale_out mismatch");
    if (m == 0) return;
    transpose_gm_to_mg_quant_int8_d8192_kernel<<<m, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint4*>(in_gm.data_ptr()),
        q_out.data_ptr<int8_t>(),
        scale_out.data_ptr<float>(),
        m, m_pad);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "transpose_gm_to_mg_quant_int8_d8192 launch failed");
}


// ---- Wave 3B: Direct HIP-IPC P2P CP AllGather + Interleave (ping-pong 2-slot) ----
__global__ void zero_u32_ptr_kernel(uint64_t ptr_addr, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        reinterpret_cast<int32_t*>(ptr_addr)[idx] = 0;
    }
}

template <typename VecT>
__global__ void ipc_cp_copy_in_kernel(const VecT* __restrict__ src,
                                      const int64_t* __restrict__ peer_ptrs,
                                      int rank,
                                      int64_t slot_offset,
                                      int64_t num_vecs) {
    VecT* __restrict__ dst = reinterpret_cast<VecT*>(peer_ptrs[rank] + slot_offset);
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < num_vecs; i += stride) {
        dst[i] = src[i];
    }
}

template <typename VecT>
__global__ __launch_bounds__(256) void ipc_cp_copy_in_strided_kernel(
    const uint8_t* __restrict__ src_bytes,
    int64_t src_row_stride_bytes,
    const int64_t* __restrict__ peer_ptrs,
    int rank,
    int64_t slot_offset,
    int rows_per_rank,
    int vecs_per_row) {
    VecT* __restrict__ dst_base = reinterpret_cast<VecT*>(peer_ptrs[rank] + slot_offset);
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int total_waves = gridDim.x * 4;
    for (int r = blockIdx.x * 4 + wave; r < rows_per_rank; r += total_waves) {
        const VecT* __restrict__ srow = reinterpret_cast<const VecT*>(src_bytes + int64_t(r) * src_row_stride_bytes);
        VecT* __restrict__ drow = dst_base + int64_t(r) * vecs_per_row;
        for (int c = lane; c < vecs_per_row; c += 64) {
            drow[c] = srow[c];
        }
    }
}

__global__ void ipc_cp_barrier_kernel(const int64_t* __restrict__ sig_ptrs,
                                      int rank, int num_ranks, int32_t seq_id) {
    const int lane = threadIdx.x;
    __threadfence_system();
    if (lane < num_ranks) {
        int32_t* peer_sig = reinterpret_cast<int32_t*>(sig_ptrs[lane]);
        __hip_atomic_store(peer_sig + rank, seq_id, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    int32_t* my_sig = reinterpret_cast<int32_t*>(sig_ptrs[rank]);
    const auto start_time = clock64();
    while (true) {
        int ready = 1;
        if (lane < num_ranks) {
            int32_t v = __hip_atomic_load(my_sig + lane, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            ready = (static_cast<int32_t>(v - seq_id) >= 0) ? 1 : 0;
        }
        if (wave_all_sync(kFullWaveMask, ready)) break;
        if (clock64() - start_time > kBarrierTimeoutCycles && lane < num_ranks) {
            printf("IPC CP barrier timeout: rank=%d lane=%d seq=%d\n", rank, lane, seq_id);
            abort();
        }
    }
}

template <typename VecT, bool Interleave, bool NT_LOAD = false>
__global__ void ipc_cp_pull_kernel(const int64_t* __restrict__ peer_ptrs,
                                   int64_t slot_offset,
                                   uint8_t* __restrict__ out_bytes,
                                   int rows_per_rank,
                                   int vecs_per_row,
                                   int rank,
                                   int num_ranks) {
    if constexpr (!NT_LOAD) {
        asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    }
    // 1D peer-striped schedule: every 8 consecutive blocks hit all 8 distinct peers in parallel.
    const int src = (blockIdx.x + rank) % num_ranks;
    const int row_start = blockIdx.x / num_ranks;
    const int row_stride = gridDim.x / num_ranks;
    const VecT* __restrict__ src_base = reinterpret_cast<const VecT*>(peer_ptrs[src] + slot_offset);
    VecT* __restrict__ dst_base = reinterpret_cast<VecT*>(out_bytes);
    const int bdim = blockDim.x;
    auto ld = [&](const VecT* p) -> VecT {
        if constexpr (NT_LOAD && sizeof(VecT) == 16) {
            return route_load_nt_u4(p);
        } else {
            return *p;
        }
    };
    for (int row = row_start; row < rows_per_rank; row += row_stride) {
        const VecT* src_row = src_base + int64_t(row) * vecs_per_row;
        const int64_t out_row = Interleave ? (int64_t(row) * num_ranks + src)
                                           : (int64_t(src) * rows_per_rank + row);
        VecT* dst_row = dst_base + out_row * vecs_per_row;
        int c = threadIdx.x;
        for (; c + bdim < vecs_per_row; c += bdim * 2) {
            const VecT v0 = ld(src_row + c);
            const VecT v1 = ld(src_row + c + bdim);
            dst_row[c] = v0;
            dst_row[c + bdim] = v1;
        }
        if (c < vecs_per_row) {
            dst_row[c] = ld(src_row + c);
        }
    }
}

template <typename VecT>
__device__ __forceinline__ VecT nt_load_peer(const VecT* ptr) {
    return *ptr;
}

template <>
__device__ __forceinline__ uint4 nt_load_peer<uint4>(const uint4* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    uint4 out;
    out.x = __builtin_nontemporal_load(p + 0);
    out.y = __builtin_nontemporal_load(p + 1);
    out.z = __builtin_nontemporal_load(p + 2);
    out.w = __builtin_nontemporal_load(p + 3);
    return out;
#else
    return *ptr;
#endif
}

template <>
__device__ __forceinline__ uint32_t nt_load_peer<uint32_t>(const uint32_t* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

template <typename VecT>
__global__ void ipc_bcast_pull_kernel(const int64_t* __restrict__ peer_ptrs,
                                      int owner_rank,
                                      int my_rank,
                                      int64_t byte_offset,
                                      int64_t num_vecs) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const VecT* __restrict__ src = reinterpret_cast<const VecT*>(peer_ptrs[owner_rank] + byte_offset);
    VecT* __restrict__ dst = reinterpret_cast<VecT*>(peer_ptrs[my_rank] + byte_offset);
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i + stride < num_vecs; i += stride * 2) {
        const VecT v0 = nt_load_peer(src + i);
        const VecT v1 = nt_load_peer(src + i + stride);
        dst[i] = v0;
        dst[i + stride] = v1;
    }
    if (i < num_vecs) {
        dst[i] = nt_load_peer(src + i);
    }
}

__global__ void ipc_zero_peer_u4_kernel(const int64_t* __restrict__ peer_ptrs, int rank, int64_t num_vecs) {
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(peer_ptrs[rank]);
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < num_vecs; i += stride) {
        dst[i] = z;
    }
}

__global__ void ipc_copy_from_peer_u4_kernel(const int64_t* __restrict__ peer_ptrs, int rank, uint4* __restrict__ dst, int64_t num_vecs) {
    asm volatile("buffer_wbinvl1_vol\n" ::: "memory");
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(peer_ptrs[rank]);
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i + stride < num_vecs; i += stride * 2) {
        const uint4 v0 = src[i];
        const uint4 v1 = src[i + stride];
        dst[i] = v0;
        dst[i + stride] = v1;
    }
    if (i < num_vecs) {
        dst[i] = src[i];
    }
}

template <typename TId>
__global__ void ipc_vocab_embed_scatter_bf16_kernel(
    const TId* __restrict__ input_ids,
    const uint4* __restrict__ weight_u4,
    const int64_t* __restrict__ peer_ptrs,
    int64_t num_tokens,
    int hidden_u4,
    int64_t org_start,
    int64_t org_end,
    int64_t added_start,
    int64_t added_end,
    int64_t added_base,
    int num_ranks) {
    for (int64_t t = blockIdx.x; t < num_tokens; t += gridDim.x) {
        const int64_t id = static_cast<int64_t>(input_ids[t]);
        int64_t local_row = -1;
        if (id >= org_start && id < org_end) {
            local_row = id - org_start;
        } else if (id >= added_start && id < added_end) {
            local_row = (id - added_start) + added_base;
        }
        if (local_row < 0) continue;
        const int dst_rank = static_cast<int>(t % num_ranks);
        const int64_t dst_row = t / num_ranks;
        const uint4* __restrict__ src_row = weight_u4 + local_row * hidden_u4;
        uint4* __restrict__ dst_row_ptr = reinterpret_cast<uint4*>(peer_ptrs[dst_rank]) + dst_row * hidden_u4;
        for (int c = threadIdx.x; c < hidden_u4; c += blockDim.x) {
            dst_row_ptr[c] = src_row[c];
        }
    }
}

void ipc_zero_ptr(int64_t ptr_addr, int64_t num_bytes) {
    TORCH_CHECK(num_bytes >= 0 && (num_bytes % 4 == 0), "num_bytes must be multiple of 4");
    const int count = static_cast<int>(num_bytes / 4);
    if (count == 0) return;
    zero_u32_ptr_kernel<<<(count + 63) / 64, 64, 0, at::cuda::getCurrentHIPStream()>>>(
        static_cast<uint64_t>(ptr_addr), count);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "ipc_zero_ptr launch failed");
}

void ipc_cp_all_gather(torch::Tensor input,
                       torch::Tensor output,
                       torch::Tensor peer_ptrs,
                       torch::Tensor sig_ptrs,
                       int64_t slot_bytes,
                       int rank,
                       int num_ranks,
                       int32_t seq_id,
                       bool interleave) {
    const c10::cuda::CUDAGuard guard(input.device());
    const bool in_contig = input.is_contiguous();
    const bool in_2d_row_strided = (!in_contig && input.dim() == 2 && input.stride(1) == 1 && input.stride(0) >= input.size(1));
    TORCH_CHECK(input.is_cuda() && (in_contig || in_2d_row_strided),
                "ipc_cp_all_gather: input must be contiguous or 2D row-strided CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.device() == input.device(),
                "ipc_cp_all_gather: output must be contiguous CUDA tensor on same device");
    TORCH_CHECK(peer_ptrs.is_cuda() && peer_ptrs.scalar_type() == at::kLong && peer_ptrs.numel() == num_ranks,
                "ipc_cp_all_gather: peer_ptrs mismatch");
    TORCH_CHECK(sig_ptrs.is_cuda() && sig_ptrs.scalar_type() == at::kLong && sig_ptrs.numel() == num_ranks,
                "ipc_cp_all_gather: sig_ptrs mismatch");
    const int rows_per_rank = static_cast<int>(input.size(0));
    if (rows_per_rank == 0) return;
    const int64_t in_bytes = static_cast<int64_t>(input.numel()) * static_cast<int64_t>(input.element_size());
    TORCH_CHECK(in_bytes <= slot_bytes, "ipc_cp_all_gather: input exceeds slot_bytes");
    TORCH_CHECK(output.nbytes() == in_bytes * num_ranks, "ipc_cp_all_gather: output nbytes mismatch");
    const int row_bytes = static_cast<int>(in_bytes / rows_per_rank);
    TORCH_CHECK(row_bytes > 0 && (row_bytes % 4 == 0), "ipc_cp_all_gather: row_bytes must be multiple of 4");
    TORCH_CHECK(
        (reinterpret_cast<uintptr_t>(input.data_ptr()) & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(output.data_ptr()) & 3) == 0,
        "ipc_cp_all_gather: input and output must be 4-byte aligned");
    const int64_t src_row_stride_bytes = in_contig ? static_cast<int64_t>(row_bytes)
                                                   : static_cast<int64_t>(input.stride(0)) * static_cast<int64_t>(input.element_size());
    const int64_t slot_offset = (seq_id & 1) ? slot_bytes : 0;
    const auto stream = at::cuda::getCurrentHIPStream();

    const bool use_u4 = (row_bytes % 16 == 0) &&
                        ((reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0) &&
                        ((slot_offset & 15) == 0);
    const bool use_u4_in = (row_bytes % 16 == 0) &&
                           ((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15) == 0) &&
                           ((src_row_stride_bytes & 15) == 0) &&
                           ((slot_offset & 15) == 0);
    if (in_contig) {
        if (use_u4_in) {
            const int64_t num_vecs = in_bytes / 16;
            const int copy_blocks = static_cast<int>(std::min<int64_t>((num_vecs + 255) / 256, 320));
            ipc_cp_copy_in_kernel<uint4><<<copy_blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(input.data_ptr()),
                peer_ptrs.data_ptr<int64_t>(), rank, slot_offset, num_vecs);
        } else {
            const int64_t num_words = in_bytes / 4;
            const int copy_blocks = static_cast<int>(std::min<int64_t>((num_words + 255) / 256, 320));
            ipc_cp_copy_in_kernel<uint32_t><<<copy_blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(input.data_ptr()),
                peer_ptrs.data_ptr<int64_t>(), rank, slot_offset, num_words);
        }
    } else {
        const int copy_blocks = std::min((rows_per_rank + 3) / 4, 320);
        if (use_u4_in) {
            ipc_cp_copy_in_strided_kernel<uint4><<<copy_blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(input.data_ptr()), src_row_stride_bytes,
                peer_ptrs.data_ptr<int64_t>(), rank, slot_offset, rows_per_rank, row_bytes / 16);
        } else {
            TORCH_CHECK((reinterpret_cast<uintptr_t>(input.data_ptr()) & 3) == 0 && (src_row_stride_bytes & 3) == 0,
                        "ipc_cp_all_gather: strided input must be 4-byte aligned");
            ipc_cp_copy_in_strided_kernel<uint32_t><<<copy_blocks, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(input.data_ptr()), src_row_stride_bytes,
                peer_ptrs.data_ptr<int64_t>(), rank, slot_offset, rows_per_rank, row_bytes / 4);
        }
    }

    // Step 2: Ping-pong device barrier (1 block, 64 threads)
    ipc_cp_barrier_kernel<<<1, 64, 0, stream>>>(
        sig_ptrs.data_ptr<int64_t>(), rank, num_ranks, seq_id);

    // Step 3: Pull all peers directly in interleaved or rank-major order (peer-striped 1D grid)
    if (use_u4) {
        const int vecs_per_row = row_bytes / 16;
        const int threads = (vecs_per_row <= 64) ? 64 : ((vecs_per_row <= 128) ? 128 : 256);
        const int gx = std::min(rows_per_rank, (threads == 64) ? 256 : 128);
        const dim3 grid(gx * num_ranks);
        static const int pull_nt = []() {
            const char* e = std::getenv("MEGAMOE_IPC_PULL_NT");
            return e ? std::atoi(e) : 1;
        }();
        if (interleave) {
            if (pull_nt) {
                ipc_cp_pull_kernel<uint4, true, true><<<grid, threads, 0, stream>>>(
                    peer_ptrs.data_ptr<int64_t>(), slot_offset,
                    reinterpret_cast<uint8_t*>(output.data_ptr()),
                    rows_per_rank, vecs_per_row, rank, num_ranks);
            } else {
                ipc_cp_pull_kernel<uint4, true, false><<<grid, threads, 0, stream>>>(
                    peer_ptrs.data_ptr<int64_t>(), slot_offset,
                    reinterpret_cast<uint8_t*>(output.data_ptr()),
                    rows_per_rank, vecs_per_row, rank, num_ranks);
            }
        } else {
            if (pull_nt) {
                ipc_cp_pull_kernel<uint4, false, true><<<grid, threads, 0, stream>>>(
                    peer_ptrs.data_ptr<int64_t>(), slot_offset,
                    reinterpret_cast<uint8_t*>(output.data_ptr()),
                    rows_per_rank, vecs_per_row, rank, num_ranks);
            } else {
                ipc_cp_pull_kernel<uint4, false, false><<<grid, threads, 0, stream>>>(
                    peer_ptrs.data_ptr<int64_t>(), slot_offset,
                    reinterpret_cast<uint8_t*>(output.data_ptr()),
                    rows_per_rank, vecs_per_row, rank, num_ranks);
            }
        }
    } else {
        const int words_per_row = row_bytes / 4;
        const int threads = (words_per_row <= 64) ? 64 : ((words_per_row <= 128) ? 128 : 256);
        const int gx = std::min(rows_per_rank, (threads == 64) ? 256 : 128);
        const dim3 grid(gx * num_ranks);
        if (interleave) {
            ipc_cp_pull_kernel<uint32_t, true><<<grid, threads, 0, stream>>>(
                peer_ptrs.data_ptr<int64_t>(), slot_offset,
                reinterpret_cast<uint8_t*>(output.data_ptr()),
                rows_per_rank, words_per_row, rank, num_ranks);
        } else {
            ipc_cp_pull_kernel<uint32_t, false><<<grid, threads, 0, stream>>>(
                peer_ptrs.data_ptr<int64_t>(), slot_offset,
                reinterpret_cast<uint8_t*>(output.data_ptr()),
                rows_per_rank, words_per_row, rank, num_ranks);
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "ipc_cp_all_gather launch failed");
}

void ipc_cp_broadcast(torch::Tensor peer_ptrs,
                      torch::Tensor sig_ptrs,
                      int64_t byte_offset,
                      int64_t num_bytes,
                      int rank,
                      int owner_rank,
                      int num_ranks,
                      int32_t seq_id) {
    const c10::cuda::CUDAGuard guard(peer_ptrs.device());
    TORCH_CHECK(peer_ptrs.is_cuda() && peer_ptrs.scalar_type() == at::kLong && peer_ptrs.numel() == num_ranks,
                "ipc_cp_broadcast: peer_ptrs mismatch");
    TORCH_CHECK(sig_ptrs.is_cuda() && sig_ptrs.scalar_type() == at::kLong && sig_ptrs.numel() == num_ranks,
                "ipc_cp_broadcast: sig_ptrs mismatch");
    if (num_bytes <= 0) return;
    const auto stream = at::cuda::getCurrentHIPStream();
    // Phase 1 barrier: wait until owner_rank has finished packing staging[:broadcast_pages]
    ipc_cp_barrier_kernel<<<1, 64, 0, stream>>>(
        sig_ptrs.data_ptr<int64_t>(), rank, num_ranks, seq_id * 2 - 1);
    if (rank != owner_rank) {
        if ((byte_offset & 15) == 0 && (num_bytes & 15) == 0) {
            const int64_t num_vecs = num_bytes / 16;
            const int blocks = static_cast<int>(std::min<int64_t>((num_vecs + 255) / 256, 320));
            ipc_bcast_pull_kernel<uint4><<<blocks, 256, 0, stream>>>(
                peer_ptrs.data_ptr<int64_t>(), owner_rank, rank, byte_offset, num_vecs);
        } else if ((byte_offset & 3) == 0 && (num_bytes & 3) == 0) {
            const int64_t num_words = num_bytes / 4;
            const int blocks = static_cast<int>(std::min<int64_t>((num_words + 255) / 256, 320));
            ipc_bcast_pull_kernel<uint32_t><<<blocks, 256, 0, stream>>>(
                peer_ptrs.data_ptr<int64_t>(), owner_rank, rank, byte_offset, num_words);
        } else {
            const int blocks = static_cast<int>(std::min<int64_t>((num_bytes + 255) / 256, 320));
            ipc_bcast_pull_kernel<uint8_t><<<blocks, 256, 0, stream>>>(
                peer_ptrs.data_ptr<int64_t>(), owner_rank, rank, byte_offset, num_bytes);
        }
    }
    // Phase 2 barrier: wait until all peers finish reading owner_rank's staging before reuse
    ipc_cp_barrier_kernel<<<1, 64, 0, stream>>>(
        sig_ptrs.data_ptr<int64_t>(), rank, num_ranks, seq_id * 2);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "ipc_cp_broadcast launch failed");
}

py::tuple allocate_hip_ipc_coarse_buffer(int64_t num_bytes) {
    TORCH_CHECK(num_bytes > 0, "HIP IPC coarse buffer size must be positive");
    void* ptr = nullptr;
    TORCH_CHECK(hipMalloc(&ptr, static_cast<size_t>(num_bytes)) == hipSuccess, "hipMalloc failed");
    TORCH_CHECK(hipMemset(ptr, 0, static_cast<size_t>(num_bytes)) == hipSuccess, "hipMemset failed");
    hipIpcMemHandle_t handle{};
    TORCH_CHECK(hipIpcGetMemHandle(&handle, ptr) == hipSuccess, "hipIpcGetMemHandle failed");
    auto tensor = torch::from_blob(
        ptr,
        {num_bytes},
        [](void* p) { if (p) (void)hipFree(p); },
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    return py::make_tuple(
        tensor,
        reinterpret_cast<int64_t>(ptr),
        py::bytes(handle.reserved, HIP_IPC_HANDLE_SIZE));
}

void ipc_vocab_embed_scatter_bf16(
    torch::Tensor input_ids,
    torch::Tensor weight,
    torch::Tensor output,
    torch::Tensor peer_ptrs,
    torch::Tensor sig_ptrs,
    int64_t buf_bytes,
    int64_t org_start,
    int64_t org_end,
    int64_t num_org_pad,
    int64_t added_start,
    int64_t added_end,
    int rank,
    int num_ranks,
    int32_t seq_id) {
    const c10::cuda::CUDAGuard guard(weight.device());
    TORCH_CHECK(input_ids.is_cuda() && input_ids.is_contiguous() && input_ids.dim() == 1, "input_ids mismatch");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2 && weight.scalar_type() == at::kBFloat16, "weight mismatch");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.dim() == 2 && output.scalar_type() == at::kBFloat16, "output mismatch");
    const int64_t T = input_ids.size(0);
    if (T == 0) return;
    TORCH_CHECK(T % num_ranks == 0, "T must be divisible by num_ranks");
    const int64_t N = T / num_ranks;
    const int64_t H = weight.size(1);
    TORCH_CHECK(output.size(0) == N && output.size(1) == H && (H % 8 == 0), "output/hidden mismatch");
    const int64_t out_bytes = N * H * 2;
    TORCH_CHECK(out_bytes <= buf_bytes, "ipc_vocab_embed_scatter_bf16 exceeds buf_bytes");
    const int hidden_u4 = static_cast<int>(H / 8);
    const int64_t num_vecs = out_bytes / 16;
    const auto stream = at::cuda::getCurrentHIPStream();
    const int64_t added_base = (org_end - org_start) + num_org_pad;

    const int z_blocks = static_cast<int>(std::min<int64_t>((num_vecs + 255) / 256, 320));
    ipc_zero_peer_u4_kernel<<<z_blocks, 256, 0, stream>>>(peer_ptrs.data_ptr<int64_t>(), rank, num_vecs);
    ipc_cp_barrier_kernel<<<1, 64, 0, stream>>>(sig_ptrs.data_ptr<int64_t>(), rank, num_ranks, seq_id * 2 - 1);

    const int s_blocks = static_cast<int>(std::min<int64_t>(T, 640));
    if (input_ids.scalar_type() == at::kLong) {
        ipc_vocab_embed_scatter_bf16_kernel<int64_t><<<s_blocks, 256, 0, stream>>>(
            input_ids.data_ptr<int64_t>(), reinterpret_cast<const uint4*>(weight.data_ptr()),
            peer_ptrs.data_ptr<int64_t>(), T, hidden_u4, org_start, org_end, added_start, added_end, added_base, num_ranks);
    } else if (input_ids.scalar_type() == at::kInt) {
        ipc_vocab_embed_scatter_bf16_kernel<int32_t><<<s_blocks, 256, 0, stream>>>(
            input_ids.data_ptr<int32_t>(), reinterpret_cast<const uint4*>(weight.data_ptr()),
            peer_ptrs.data_ptr<int64_t>(), T, hidden_u4, org_start, org_end, added_start, added_end, added_base, num_ranks);
    } else {
        TORCH_CHECK(false, "ipc_vocab_embed_scatter_bf16: unsupported input_ids dtype");
    }

    ipc_cp_barrier_kernel<<<1, 64, 0, stream>>>(sig_ptrs.data_ptr<int64_t>(), rank, num_ranks, seq_id * 2);
    ipc_copy_from_peer_u4_kernel<<<z_blocks, 256, 0, stream>>>(
        peer_ptrs.data_ptr<int64_t>(), rank, reinterpret_cast<uint4*>(output.data_ptr()), num_vecs);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "ipc_vocab_embed_scatter_bf16 launch failed");
}


// ---- Stack28: HIP load_aware EPLB solver + dispatcher ----
template <int W>
__device__ __forceinline__ float bitonic_sort_lanes(float v, int tid) {
    auto cmp_swap = [&](int stride, bool asc) {
        const float o = __shfl_xor(v, stride, 64);
        const bool take_max = ((tid & stride) != 0) ? asc : !asc;
        v = take_max ? fmaxf(v, o) : fminf(v, o);
    };
    cmp_swap(1, (tid & 2) == 0);
    cmp_swap(2, (tid & 4) == 0);
    cmp_swap(1, (tid & 4) == 0);
    if constexpr (W == 8) {
        cmp_swap(4, true);
        cmp_swap(2, true);
        cmp_swap(1, true);
    } else {
        cmp_swap(4, (tid & 8) == 0);
        cmp_swap(2, (tid & 8) == 0);
        cmp_swap(1, (tid & 8) == 0);
        cmp_swap(8, true);
        cmp_swap(4, true);
        cmp_swap(2, true);
        cmp_swap(1, true);
    }
    return v;
}

template <typename TId, bool FromCounts, int W = 8>
__global__ __launch_bounds__(512) void load_aware_count_and_solve_kernel(
    const TId* __restrict__ topk_ids,
    int64_t num_rows,
    int topk,
    const int32_t* __restrict__ num_token_non_padded,
    const float* __restrict__ expert_counts_in,
    const int32_t* __restrict__ num_valid_copies,
    const int32_t* __restrict__ copy_ranks,
    const int32_t* __restrict__ replicated_logical_ids,
    const int32_t* __restrict__ replicated_candidate_ranks,
    const int32_t* __restrict__ replicated_candidate_multiplicity,
    float* __restrict__ probabilities,
    int num_logical,
    int num_ranks,
    int max_copies,
    int num_replicated,
    int cand_rank_stride) {
    const int tid = threadIdx.x;
    __shared__ int s_counts_i[512];
    __shared__ float s_counts_f[512];
    __shared__ float s_rank_loads[16];
    __shared__ int s_rep_id[256];
    __shared__ float s_rep_cnt[256];
    __shared__ uint8_t s_rep_rank_mult[256 * 16];
    __shared__ float s_rep_rank_prob[256 * 16];

    if constexpr (!FromCounts) {
        if (tid < num_logical) s_counts_i[tid] = 0;
        __syncthreads();
        int64_t valid_rows = num_rows;
        if (num_token_non_padded != nullptr) {
            int32_t nr = num_token_non_padded[0];
            if (nr < 0) nr = 0;
            if (int64_t(nr) < valid_rows) valid_rows = int64_t(nr);
        }
        const int64_t valid_elems = valid_rows * int64_t(topk);
        for (int64_t i = tid; i < valid_elems; i += 512) {
            const int id = static_cast<int>(topk_ids[i]);
            if (id >= 0 && id < num_logical) {
                atomicAdd(&s_counts_i[id], 1);
            }
        }
        __syncthreads();
        if (tid < num_logical) s_counts_f[tid] = static_cast<float>(s_counts_i[tid]);
    } else {
        if (tid < num_logical) {
            if (expert_counts_in != nullptr) {
                s_counts_f[tid] = expert_counts_in[tid];
            } else {
                int32_t* cnt_p = const_cast<int32_t*>(reinterpret_cast<const int32_t*>(topk_ids));
                s_counts_f[tid] = static_cast<float>(cnt_p[tid]);
                if (num_rows != 0) cnt_p[tid] = 0;
            }
        }
    }
    if (tid < num_ranks) s_rank_loads[tid] = 0.0f;
    const int mult_slots = num_replicated * 16;
    for (int idx = tid; idx < mult_slots; idx += 512) {
        s_rep_rank_mult[idx] = 0;
        s_rep_rank_prob[idx] = 0.0f;
    }
    __syncthreads();

    const int total_probs = num_logical * max_copies;
    for (int idx = tid; idx < total_probs; idx += 512) {
        const int log_id = idx / max_copies;
        const int c = idx % max_copies;
        probabilities[idx] = (num_valid_copies[log_id] == 1 && c == 0) ? 1.0f : 0.0f;
    }
    if (tid < num_logical && num_valid_copies[tid] == 1) {
        const int r = copy_ranks[tid * max_copies];
        if (r >= 0 && r < num_ranks) {
            atomicAdd(&s_rank_loads[r], s_counts_f[tid]);
        }
    }
    if (tid < num_replicated) {
        const int lid = replicated_logical_ids[tid];
        s_rep_id[tid] = lid;
        s_rep_cnt[tid] = (lid >= 0 && lid < num_logical) ? s_counts_f[lid] : 0.0f;
    }
    const int cand_total = num_replicated * num_ranks;
    for (int idx = tid; idx < cand_total; idx += 512) {
        const int r = idx / num_ranks;
        const int k = idx % num_ranks;
        const int rk = replicated_candidate_ranks[r * cand_rank_stride + k];
        if (rk >= 0 && rk < num_ranks) {
            s_rep_rank_mult[r * 16 + rk] =
                static_cast<uint8_t>(replicated_candidate_multiplicity[r * cand_rank_stride + k]);
        }
    }
    __syncthreads();

    if (tid < 64) {
        float my_load = (tid < num_ranks) ? s_rank_loads[tid] : 0.0f;
        float reg_cnt0 = (tid < num_replicated) ? s_rep_cnt[tid] : -1.0f;
        float reg_cnt1 = (tid + 64 < num_replicated) ? s_rep_cnt[tid + 64] : -1.0f;
        float reg_cnt2 = (tid + 128 < num_replicated) ? s_rep_cnt[tid + 128] : -1.0f;
        float reg_cnt3 = (tid + 192 < num_replicated) ? s_rep_cnt[tid + 192] : -1.0f;
        const bool small_rep = (num_replicated <= 64);
        for (int step = 0; step < num_replicated; ++step) {
            float best_v = reg_cnt0;
            int best_r = (reg_cnt0 >= 0.0f) ? tid : -1;
            if (!small_rep) {
                if (reg_cnt1 >= 0.0f && (best_r < 0 || reg_cnt1 > best_v)) {
                    best_v = reg_cnt1;
                    best_r = tid + 64;
                }
                if (reg_cnt2 >= 0.0f && (best_r < 0 || reg_cnt2 > best_v)) {
                    best_v = reg_cnt2;
                    best_r = tid + 128;
                }
                if (reg_cnt3 >= 0.0f && (best_r < 0 || reg_cnt3 > best_v)) {
                    best_v = reg_cnt3;
                    best_r = tid + 192;
                }
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 64);
                const int or_ = __shfl_xor(best_r, off, 64);
                if (or_ >= 0 && (best_r < 0 || ov > best_v || (ov == best_v && or_ < best_r))) {
                    best_v = ov;
                    best_r = or_;
                }
            }
            if (best_r < 0) break;
            if ((best_r & 63) == tid) {
                const int blk = best_r >> 6;
                if (blk == 0) reg_cnt0 = -1.0f;
                else if (blk == 1) reg_cnt1 = -1.0f;
                else if (blk == 2) reg_cnt2 = -1.0f;
                else reg_cnt3 = -1.0f;
            }
            const float logical_count = best_v;
            const uint8_t mult_u8 = (tid < num_ranks) ? s_rep_rank_mult[best_r * 16 + tid] : 0;
            const bool active = (mult_u8 > 0);
            const int nc = __popcll(__ballot(active));
            if (nc > 0) {
                if (logical_count > 0.0f) {
                    const float v_sorted = bitonic_sort_lanes<W>(active ? my_load : 3.4e38f, tid);
                    float psum = (tid < nc) ? v_sorted : 0.0f;
                    #pragma unroll
                    for (int off = 1; off < W; off <<= 1) {
                        const float prev = __shfl_up(psum, off, 64);
                        if (tid >= off) psum += prev;
                    }
                    const float psum_prev1 = __shfl_up(psum, 1, 64);
                    const float psum_excl = (tid > 0) ? psum_prev1 : 0.0f;
                    const bool is_filled =
                        (tid < nc) && (tid == 0 || (v_sorted * static_cast<float>(tid) - psum_excl < logical_count));
                    const int filled = __popcll(__ballot(is_filled));
                    const float total_filled = __shfl(psum, filled - 1, 64);
                    const float water = __fdividef(total_filled + logical_count, static_cast<float>(filled));
                    float alloc = active ? fmaxf(water - my_load, 0.0f) : 0.0f;
                    float asum = alloc;
                    #pragma unroll
                    for (int off = W >> 1; off > 0; off >>= 1) {
                        asum += __shfl_xor(asum, off, 64);
                    }
                    const float scale = __fdividef(logical_count, fmaxf(asum, 1.0e-8f));
                    alloc *= scale;
                    if (active) {
                        my_load += alloc;
                    }
                    if (tid < num_ranks) {
                        s_rep_rank_prob[best_r * 16 + tid] = active
                            ? __fdividef(alloc, static_cast<float>(mult_u8) * logical_count)
                            : 0.0f;
                    }
                } else {
                    if (tid < num_ranks) {
                        s_rep_rank_prob[best_r * 16 + tid] = active
                            ? __fdividef(1.0f, static_cast<float>(nc) * static_cast<float>(mult_u8))
                            : 0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();

    const int rep_total = num_replicated * max_copies;
    for (int idx = tid; idx < rep_total; idx += 512) {
        const int r = idx / max_copies;
        const int c = idx % max_copies;
        const int lid = s_rep_id[r];
        const int rk = copy_ranks[lid * max_copies + c];
        probabilities[lid * max_copies + c] =
            (rk >= 0 && rk < num_ranks) ? s_rep_rank_prob[r * 16 + rk] : 0.0f;
    }
}

torch::Tensor load_aware_solve_probs_hip(
    torch::Tensor topk_ids,
    torch::Tensor num_valid_copies,
    torch::Tensor copy_ranks,
    torch::Tensor replicated_logical_ids,
    torch::Tensor replicated_candidate_ranks,
    torch::Tensor replicated_candidate_multiplicity,
    torch::Tensor probabilities,
    int num_replicated,
    const std::optional<torch::Tensor>& num_token_non_padded = std::nullopt) {
    const c10::cuda::CUDAGuard guard(probabilities.device());
    auto ids_c = topk_ids.contiguous();
    const int num_logical = static_cast<int>(probabilities.size(0));
    const int max_copies = static_cast<int>(probabilities.size(1));
    const int cand_rank_stride = static_cast<int>(replicated_candidate_ranks.size(1));
    const int num_ranks = cand_rank_stride;
    TORCH_CHECK(num_logical <= 512 && num_ranks <= 16 && max_copies <= 16 && num_replicated <= 256,
                "load_aware_solve_probs_hip limits exceeded");
    TORCH_CHECK(ids_c.dim() == 2 && probabilities.is_contiguous() && probabilities.scalar_type() == at::kFloat,
                "load_aware_solve_probs_hip invalid tensor layout");
    const int32_t* ntnp_ptr = nullptr;
    if (num_token_non_padded.has_value()) {
        TORCH_CHECK(num_token_non_padded->is_cuda() && num_token_non_padded->scalar_type() == at::kInt,
                    "num_token_non_padded must be int32 CUDA");
        ntnp_ptr = num_token_non_padded->data_ptr<int32_t>();
    }
    const int64_t num_rows = ids_c.size(0);
    const int topk = static_cast<int>(ids_c.size(1));
    const auto stream = at::cuda::getCurrentHIPStream();
    if (ids_c.scalar_type() == at::kInt) {
        if (num_ranks <= 8) {
            load_aware_count_and_solve_kernel<int32_t, false, 8><<<1, 512, 0, stream>>>(
                ids_c.data_ptr<int32_t>(), num_rows, topk, ntnp_ptr, nullptr,
                num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
                replicated_logical_ids.data_ptr<int32_t>(),
                replicated_candidate_ranks.data_ptr<int32_t>(),
                replicated_candidate_multiplicity.data_ptr<int32_t>(),
                probabilities.data_ptr<float>(),
                num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
        } else {
            load_aware_count_and_solve_kernel<int32_t, false, 16><<<1, 512, 0, stream>>>(
                ids_c.data_ptr<int32_t>(), num_rows, topk, ntnp_ptr, nullptr,
                num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
                replicated_logical_ids.data_ptr<int32_t>(),
                replicated_candidate_ranks.data_ptr<int32_t>(),
                replicated_candidate_multiplicity.data_ptr<int32_t>(),
                probabilities.data_ptr<float>(),
                num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
        }
    } else if (ids_c.scalar_type() == at::kLong) {
        if (num_ranks <= 8) {
            load_aware_count_and_solve_kernel<int64_t, false, 8><<<1, 512, 0, stream>>>(
                ids_c.data_ptr<int64_t>(), num_rows, topk, ntnp_ptr, nullptr,
                num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
                replicated_logical_ids.data_ptr<int32_t>(),
                replicated_candidate_ranks.data_ptr<int32_t>(),
                replicated_candidate_multiplicity.data_ptr<int32_t>(),
                probabilities.data_ptr<float>(),
                num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
        } else {
            load_aware_count_and_solve_kernel<int64_t, false, 16><<<1, 512, 0, stream>>>(
                ids_c.data_ptr<int64_t>(), num_rows, topk, ntnp_ptr, nullptr,
                num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
                replicated_logical_ids.data_ptr<int32_t>(),
                replicated_candidate_ranks.data_ptr<int32_t>(),
                replicated_candidate_multiplicity.data_ptr<int32_t>(),
                probabilities.data_ptr<float>(),
                num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
        }
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "load_aware_solve_probs_hip launch failed");
    return probabilities;
}

torch::Tensor load_aware_build_probs_from_counts_hip(
    torch::Tensor expert_counts,
    torch::Tensor num_valid_copies,
    torch::Tensor copy_ranks,
    torch::Tensor replicated_logical_ids,
    torch::Tensor replicated_candidate_ranks,
    torch::Tensor replicated_candidate_multiplicity,
    torch::Tensor probabilities,
    int num_replicated,
    bool zero_after_read = false) {
    const c10::cuda::CUDAGuard guard(probabilities.device());
    auto cnt_c = expert_counts.contiguous();
    const int num_logical = static_cast<int>(probabilities.size(0));
    const int max_copies = static_cast<int>(probabilities.size(1));
    const int cand_rank_stride = static_cast<int>(replicated_candidate_ranks.size(1));
    const int num_ranks = cand_rank_stride;
    TORCH_CHECK(num_logical <= 512 && num_ranks <= 16 && max_copies <= 16 && num_replicated <= 256,
                "load_aware_build_probs_from_counts_hip limits exceeded");
    const auto stream = at::cuda::getCurrentHIPStream();
    const bool is_i32 = (cnt_c.scalar_type() == at::kInt);
    const int32_t* cnt_i32 = is_i32 ? cnt_c.data_ptr<int32_t>() : nullptr;
    const float* cnt_f32 = is_i32 ? nullptr : cnt_c.data_ptr<float>();
    if (num_ranks <= 8) {
        load_aware_count_and_solve_kernel<int32_t, true, 8><<<1, 512, 0, stream>>>(
            cnt_i32, (zero_after_read ? 1 : 0), 0, nullptr, cnt_f32,
            num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
            replicated_logical_ids.data_ptr<int32_t>(),
            replicated_candidate_ranks.data_ptr<int32_t>(),
            replicated_candidate_multiplicity.data_ptr<int32_t>(),
            probabilities.data_ptr<float>(),
            num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
    } else {
        load_aware_count_and_solve_kernel<int32_t, true, 16><<<1, 512, 0, stream>>>(
            cnt_i32, (zero_after_read ? 1 : 0), 0, nullptr, cnt_f32,
            num_valid_copies.data_ptr<int32_t>(), copy_ranks.data_ptr<int32_t>(),
            replicated_logical_ids.data_ptr<int32_t>(),
            replicated_candidate_ranks.data_ptr<int32_t>(),
            replicated_candidate_multiplicity.data_ptr<int32_t>(),
            probabilities.data_ptr<float>(),
            num_logical, num_ranks, max_copies, num_replicated, cand_rank_stride);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "load_aware_build_probs_from_counts_hip launch failed");
    return probabilities;
}

template <typename TId, typename TMap>
__global__ void dispatch_load_aware_hip_kernel(
    const TId* __restrict__ topk_ids,
    const float* __restrict__ probabilities,
    const TMap* __restrict__ logical_to_physical,
    TId* __restrict__ output,
    int64_t num_elements,
    int num_logical,
    int max_copies,
    int64_t map_stride,
    uint32_t seed) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const int64_t logical = static_cast<int64_t>(topk_ids[idx]);
    if (logical < 0 || logical >= num_logical) {
        output[idx] = static_cast<TId>(logical);
        return;
    }
    const float* prow = probabilities + logical * max_copies;
    const TMap* mrow = logical_to_physical + logical * map_stride;
    const float p0 = prow[0];
    if (p0 >= 0.999999f) {
        output[idx] = static_cast<TId>(mrow[0]);
        return;
    }
    uint32_t h = static_cast<uint32_t>(idx) + static_cast<uint32_t>(logical) * 0x45D9F3Bu;
    h ^= seed * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
    float row_sum = p0;
    for (int c = 1; c < max_copies; ++c) row_sum += prow[c];
    const float threshold = u * row_sum;
    float cumsum = 0.0f;
    int chosen = 0;
    int last_pos = 0;
    bool found = false;
    for (int c = 0; c < max_copies; ++c) {
        const float pc = prow[c];
        if (pc > 0.0f) {
            last_pos = c;
            cumsum += pc;
            if (!found && cumsum > threshold) {
                chosen = c;
                found = true;
            }
        }
    }
    if (!found) chosen = last_pos;
    output[idx] = static_cast<TId>(mrow[chosen]);
}

torch::Tensor dispatch_load_aware_hip(
    torch::Tensor topk_ids,
    torch::Tensor probabilities,
    torch::Tensor logical_to_physical_map,
    int64_t seed) {
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    auto ids_c = topk_ids.contiguous();
    auto prob_c = probabilities.contiguous();
    auto out = torch::empty_like(ids_c);
    const int64_t num_elements = ids_c.numel();
    if (num_elements == 0) return out;
    const int num_logical = static_cast<int>(prob_c.size(0));
    const int max_copies = static_cast<int>(prob_c.size(1));
    const int64_t map_stride = logical_to_physical_map.stride(0);
    TORCH_CHECK(logical_to_physical_map.stride(1) == 1, "logical_to_physical_map inner stride must be 1");
    const int threads = 256;
    const int blocks = static_cast<int>((num_elements + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentHIPStream();
    const uint32_t useed = static_cast<uint32_t>(seed & 0x7FFFFFFF);
    auto launch = [&](auto* in_p, auto* out_p) {
        using TId = std::remove_const_t<std::remove_pointer_t<decltype(in_p)>>;
        if (logical_to_physical_map.scalar_type() == at::kInt) {
            dispatch_load_aware_hip_kernel<TId, int32_t><<<blocks, threads, 0, stream>>>(
                in_p, prob_c.data_ptr<float>(), logical_to_physical_map.data_ptr<int32_t>(),
                out_p, num_elements, num_logical, max_copies, map_stride, useed);
        } else if (logical_to_physical_map.scalar_type() == at::kLong) {
            dispatch_load_aware_hip_kernel<TId, int64_t><<<blocks, threads, 0, stream>>>(
                in_p, prob_c.data_ptr<float>(), logical_to_physical_map.data_ptr<int64_t>(),
                out_p, num_elements, num_logical, max_copies, map_stride, useed);
        } else {
            TORCH_CHECK(false, "unsupported logical_to_physical_map dtype");
        }
    };
    if (ids_c.scalar_type() == at::kInt) {
        launch(ids_c.data_ptr<int32_t>(), out.data_ptr<int32_t>());
    } else if (ids_c.scalar_type() == at::kLong) {
        launch(ids_c.data_ptr<int64_t>(), out.data_ptr<int64_t>());
    } else {
        TORCH_CHECK(false, "unsupported topk_ids dtype");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "dispatch_load_aware_hip launch failed");
    return out;
}

// ============================================================================
// Stack 30: Staging page-map cache, fused BF16/FP32 VL sqrtsoftplus gate,
// fused load-aware dispatch + stage topk6, strided RMSNorm+INT8 d1280,
// strided KV RMSNorm+RoPE d512.
// ============================================================================

__device__ __forceinline__ int64_t s30_load_page(const void* ptr, bool wide, int64_t offset) {
    return wide ? static_cast<const int64_t*>(ptr)[offset]
                : static_cast<const int32_t*>(ptr)[offset];
}

__global__ void invert_selected_pages_s30_kernel(
    const void* __restrict__ pages,
    int64_t stride,
    bool wide,
    int64_t count,
    int64_t max_pages,
    bool static_pages,
    int32_t* __restrict__ map) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    int64_t page = s30_load_page(pages, wide, i * stride);
    if (page < 0) {
        if (static_pages) return;
        page += max_pages;
    }
    if (page >= 0 && page < max_pages) {
        map[page] = static_cast<int32_t>(i);
    }
}

torch::Tensor build_staging_page_map(
    torch::Tensor selected_pages,
    int64_t max_pages,
    bool static_pages) {
    const c10::cuda::CUDAGuard guard(selected_pages.device());
    TORCH_CHECK(selected_pages.is_cuda() && selected_pages.dim() == 1 &&
                (selected_pages.scalar_type() == at::kInt || selected_pages.scalar_type() == at::kLong),
                "build_staging_page_map: selected_pages must be 1D CUDA int32/int64");
    TORCH_CHECK(max_pages >= 0 && selected_pages.numel() <= INT32_MAX,
                "build_staging_page_map: invalid max_pages");
    auto map = torch::empty({max_pages}, selected_pages.options().dtype(torch::kInt32));
    if (max_pages == 0) return map;
    const auto stream = at::cuda::getCurrentHIPStream();
    TORCH_CHECK(hipMemsetAsync(map.data_ptr<int32_t>(), 0xFF, max_pages * sizeof(int32_t), stream) == hipSuccess,
                "build_staging_page_map: memset failed");
    const int64_t count = selected_pages.numel();
    if (count > 0) {
        invert_selected_pages_s30_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
            selected_pages.data_ptr(), selected_pages.stride(0),
            selected_pages.scalar_type() == at::kLong, count, max_pages, static_pages,
            map.data_ptr<int32_t>());
        TORCH_CHECK(hipGetLastError() == hipSuccess, "build_staging_page_map: kernel failed");
    }
    return map;
}

template <typename T>
__global__ void remap_indices_contig_pow2_kernel(
    const T* __restrict__ indices,
    const int32_t* __restrict__ map,
    T* __restrict__ output,
    int64_t count,
    int64_t max_pages,
    int log2_ps,
    int64_t ps_mask) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    const T token = indices[i];
    if (token < 0) {
        output[i] = token;
        return;
    }
    const int64_t tok64 = static_cast<int64_t>(token);
    const int64_t page = tok64 >> log2_ps;
    const int64_t offset = tok64 & ps_mask;
    const int32_t mp = (page < max_pages) ? map[page] : -1;
    output[i] = static_cast<T>(static_cast<int64_t>(mp) * (ps_mask + 1) + offset);
}

template <typename T>
__global__ void remap_indices_strided_kernel(
    const T* __restrict__ indices,
    const int32_t* __restrict__ map,
    T* __restrict__ output,
    int64_t count,
    int64_t width,
    int64_t row_stride,
    int64_t col_stride,
    int64_t page_size,
    int64_t max_pages) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= count) return;
    const T token = indices[(i / width) * row_stride + (i % width) * col_stride];
    if (token < 0) {
        output[i] = token;
        return;
    }
    const int64_t tok64 = static_cast<int64_t>(token);
    const int64_t page = tok64 / page_size;
    const int64_t offset = tok64 - page * page_size;
    const int32_t mp = (page < max_pages) ? map[page] : -1;
    output[i] = static_cast<T>(static_cast<int64_t>(mp) * page_size + offset);
}

torch::Tensor remap_indices_with_page_map(
    torch::Tensor indices,
    torch::Tensor page_map,
    int64_t page_size) {
    const c10::cuda::CUDAGuard guard(indices.device());
    TORCH_CHECK(indices.is_cuda() &&
                (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
                "remap_indices_with_page_map: indices must be CUDA int32/int64");
    TORCH_CHECK(page_map.is_cuda() && page_map.is_contiguous() && page_map.dim() == 1 &&
                page_map.scalar_type() == at::kInt && page_map.device() == indices.device(),
                "remap_indices_with_page_map: page_map must be 1D contiguous CUDA int32");
    TORCH_CHECK(page_size > 0, "remap_indices_with_page_map: page_size must be > 0");
    auto output = torch::empty(indices.sizes(), indices.options());
    const int64_t count = indices.numel();
    if (count == 0) return output;
    const int64_t max_pages = page_map.numel();
    const auto stream = at::cuda::getCurrentHIPStream();
    const int64_t blocks = (count + 255) / 256;
    const bool is_pow2 = (page_size & (page_size - 1)) == 0;
    if (indices.is_contiguous() && is_pow2) {
        const int log2_ps = __builtin_ctzll(static_cast<unsigned long long>(page_size));
        const int64_t ps_mask = page_size - 1;
        if (indices.scalar_type() == at::kInt) {
            remap_indices_contig_pow2_kernel<int32_t><<<blocks, 256, 0, stream>>>(
                indices.data_ptr<int32_t>(), page_map.data_ptr<int32_t>(),
                output.data_ptr<int32_t>(), count, max_pages, log2_ps, ps_mask);
        } else {
            remap_indices_contig_pow2_kernel<int64_t><<<blocks, 256, 0, stream>>>(
                indices.data_ptr<int64_t>(), page_map.data_ptr<int32_t>(),
                output.data_ptr<int64_t>(), count, max_pages, log2_ps, ps_mask);
        }
    } else {
        auto input = (indices.dim() <= 2 || indices.is_contiguous()) ? indices : indices.contiguous();
        int64_t width = count, row_stride = 0, col_stride = 1;
        if (input.dim() == 1) col_stride = input.stride(0);
        if (input.dim() == 2) {
            width = input.size(1);
            row_stride = input.stride(0);
            col_stride = input.stride(1);
        }
        if (input.scalar_type() == at::kInt) {
            remap_indices_strided_kernel<int32_t><<<blocks, 256, 0, stream>>>(
                input.data_ptr<int32_t>(), page_map.data_ptr<int32_t>(),
                output.data_ptr<int32_t>(), count, width, row_stride, col_stride, page_size, max_pages);
        } else {
            remap_indices_strided_kernel<int64_t><<<blocks, 256, 0, stream>>>(
                input.data_ptr<int64_t>(), page_map.data_ptr<int32_t>(),
                output.data_ptr<int64_t>(), count, width, row_stride, col_stride, page_size, max_pages);
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "remap_indices_with_page_map: kernel failed");
    return output;
}

template <typename T> struct s31_type_tag { using type = T; };

static __device__ __forceinline__ float s31_sqrtsoftplus_v41_fast(float x) {
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else if (x < -10.0f) {
        sp = __expf(x);
    } else {
        sp = __logf(1.0f + __expf(x));
    }
    return sqrtf(sp);
}

template <bool IsBF16, typename TId, bool HasVL, bool EmitHist, bool DirectStage, int WAVES_PER_BLK = 4>
__global__ __launch_bounds__(WAVES_PER_BLK * 64) void moe_fused_gate_sqrtsoftplus_vl_384_topk6_kernel(
    const void* __restrict__ logits,
    const float2* __restrict__ bias_text,
    const float2* __restrict__ bias_vl,
    const TId* __restrict__ input_ids,
    int64_t image_token_id,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int32_t* __restrict__ out_hist,
    const int32_t* __restrict__ num_token_non_padded,
    int64_t* __restrict__ staged_ids,
    float* __restrict__ staged_weights,
    const void* __restrict__ phy_map,
    const void* __restrict__ phy_num_valid,
    int map_stride,
    bool phy_is_i64,
    bool phy_nv_is_i64,
    int source_rank,
    bool rank_invariant,
    int num_rows,
    bool renormalize,
    float routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output) {
    __shared__ int32_t s_hist[384];
    if constexpr (EmitHist) {
        for (int i = threadIdx.x; i < 384; i += WAVES_PER_BLK * 64) s_hist[i] = 0;
        __syncthreads();
    }
    const int wave_id = (WAVES_PER_BLK == 1) ? 0 : (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * WAVES_PER_BLK + wave_id;

    if (row < num_rows) {
        const bool is_padded = (num_token_non_padded != nullptr) && (row >= num_token_non_padded[0]);
        if (is_padded) {
            if (lane < 6) {
                const int64_t out_idx = int64_t(row) * 6 + lane;
                out_weights[out_idx] = 0.0f;
                out_indices[out_idx] = -1;
                if constexpr (DirectStage) {
                    staged_weights[out_idx] = 0.0f;
                    staged_ids[out_idx] = -1;
                }
            }
        } else {
        float bt[6], bv[6];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float2 t2 = bias_text[j * 64 + lane];
            bt[j * 2] = t2.x; bt[j * 2 + 1] = t2.y;
            if constexpr (HasVL) {
                const float2 v2 = bias_vl[j * 64 + lane];
                bv[j * 2] = v2.x; bv[j * 2 + 1] = v2.y;
            }
        }
        bool is_vl = false;
        if constexpr (HasVL) {
            is_vl = (static_cast<int64_t>(input_ids[row]) == image_token_id);
        }
        float x_vals[6];
        if constexpr (IsBF16) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(logits) + int64_t(row) * 192;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const uint32_t p = row_u32[j * 64 + lane];
                x_vals[j * 2] = bf16_bits_to_float(static_cast<uint16_t>(p));
                x_vals[j * 2 + 1] = bf16_bits_to_float(static_cast<uint16_t>(p >> 16));
            }
        } else {
            const float2* row_f2 = reinterpret_cast<const float2*>(logits) + int64_t(row) * 192;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float2 p = row_f2[j * 64 + lane];
                x_vals[j * 2] = p.x; x_vals[j * 2 + 1] = p.y;
            }
        }
        float rs[6], cs[6];
        #pragma unroll
        for (int s = 0; s < 6; ++s) {
            const float sc = s31_sqrtsoftplus_v41_fast(x_vals[s]);
            rs[s] = sc;
            float b = bt[s];
            if constexpr (HasVL) { if (is_vl) b = bv[s]; }
            float c = sc + b;
            if (c != c) c = __int_as_float(0x7f800000);
            cs[s] = c;
        }
        float stored_weight = 0.0f;
        int stored_expert = 0;
        float routed_sum = 0.0f;
        const int base_e0 = (lane << 1);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float lmax = cs[0]; int lexp = base_e0;
            if (cs[1] > lmax) { lmax = cs[1]; lexp = base_e0 + 1; }
            if (cs[2] > lmax) { lmax = cs[2]; lexp = 128 + base_e0; }
            if (cs[3] > lmax) { lmax = cs[3]; lexp = 128 + base_e0 + 1; }
            if (cs[4] > lmax) { lmax = cs[4]; lexp = 256 + base_e0; }
            if (cs[5] > lmax) { lmax = cs[5]; lexp = 256 + base_e0 + 1; }
            float best_val = lmax; int best_expert = lexp;
            #pragma unroll
            for (int mask = 32; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor(best_val, mask, 64);
                const int oe = __shfl_xor(best_expert, mask, 64);
                if (ov > best_val || (ov == best_val && oe < best_expert)) {
                    best_val = ov; best_expert = oe;
                }
            }
            const int winner_lane = (best_expert & 127) >> 1;
            const int winner_slot = ((best_expert >> 7) << 1) | (best_expert & 1);
            float winner_route_score = 0.0f;
            if (lane == winner_lane) {
                #pragma unroll
                for (int s = 0; s < 6; ++s) {
                    if (s == winner_slot) {
                        cs[s] = -INFINITY;
                        winner_route_score = rs[s];
                    }
                }
            }
            const float selected_weight = __shfl(winner_route_score, winner_lane, 64);
            routed_sum += selected_weight;
            if (lane == k) { stored_weight = selected_weight; stored_expert = best_expert; }
        }
        if (lane < 6) {
            const float norm = (renormalize && routed_sum > 0.0f) ? routed_sum : 1.0f;
            const float scale = apply_routed_scaling_factor_on_output ? routed_scaling_factor : 1.0f;
            const float final_w = stored_weight / norm * scale;
            int out_expert = stored_expert;
            if (phy_map != nullptr) {
                const int nv = phy_nv_is_i64
                    ? static_cast<int>(reinterpret_cast<const int64_t*>(phy_num_valid)[stored_expert])
                    : reinterpret_cast<const int32_t*>(phy_num_valid)[stored_expert];
                int chosen = 0;
                if (nv > 1) {
                    const uint64_t base = rank_invariant
                        ? static_cast<uint64_t>(row)
                        : (static_cast<uint64_t>(row) + static_cast<uint64_t>(source_rank & 0x7fffffff));
                    chosen = static_cast<int>(base % static_cast<uint64_t>(nv));
                }
                const int64_t flat = int64_t(stored_expert) * map_stride + chosen;
                out_expert = phy_is_i64
                    ? static_cast<int>(reinterpret_cast<const int64_t*>(phy_map)[flat])
                    : reinterpret_cast<const int32_t*>(phy_map)[flat];
            }
            const int64_t out_idx = int64_t(row) * 6 + lane;
            out_weights[out_idx] = final_w;
            out_indices[out_idx] = out_expert;
            if constexpr (DirectStage) {
                staged_weights[out_idx] = final_w;
                staged_ids[out_idx] = static_cast<int64_t>(out_expert);
            }
            if constexpr (EmitHist) { atomicAdd(&s_hist[stored_expert], 1); }
        }
        }
    }
    if constexpr (EmitHist) {
        __syncthreads();
        for (int i = threadIdx.x; i < 384; i += WAVES_PER_BLK * 64) {
            const int v = s_hist[i];
            if (v) atomicAdd(&out_hist[i], v);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> moe_fused_gate_sqrtsoftplus_vl_384_topk6(
    torch::Tensor logits,
    torch::Tensor bias_text,
    const std::optional<torch::Tensor>& bias_vl,
    const std::optional<torch::Tensor>& input_ids,
    int64_t image_token_id,
    bool renormalize,
    double routed_scaling_factor,
    bool apply_routed_scaling_factor_on_output,
    const std::optional<torch::Tensor>& out_hist = std::nullopt,
    bool zero_hist = true,
    const std::optional<torch::Tensor>& num_token_non_padded = std::nullopt,
    const std::optional<torch::Tensor>& staged_ids_out = std::nullopt,
    const std::optional<torch::Tensor>& staged_weights_out = std::nullopt,
    const std::optional<torch::Tensor>& phy_map = std::nullopt,
    const std::optional<torch::Tensor>& phy_num_valid = std::nullopt,
    int source_rank = 0,
    bool rank_invariant = false) {
    const c10::cuda::CUDAGuard guard(logits.device());
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() && logits.dim() == 2 && logits.size(1) == 384 &&
                (logits.scalar_type() == at::kBFloat16 || logits.scalar_type() == at::kFloat),
                "logits must be contiguous CUDA BF16/FP32 [T, 384]");
    TORCH_CHECK(bias_text.is_cuda() && bias_text.is_contiguous() && bias_text.dim() == 1 &&
                bias_text.size(0) == 384 && bias_text.scalar_type() == at::kFloat,
                "bias_text must be contiguous CUDA FP32 [384]");
    const int num_rows = static_cast<int>(logits.size(0));
    auto out_weights = torch::empty({num_rows, 6}, logits.options().dtype(torch::kFloat32));
    auto out_indices = torch::empty({num_rows, 6}, logits.options().dtype(torch::kInt32));
    const auto stream = at::cuda::getCurrentHIPStream();
    int32_t* hist_ptr = nullptr;
    if (out_hist.has_value()) {
        TORCH_CHECK(out_hist->is_cuda() && out_hist->is_contiguous() && out_hist->scalar_type() == at::kInt &&
                    out_hist->numel() >= 384, "out_hist must be contiguous int32[>=384]");
        hist_ptr = out_hist->data_ptr<int32_t>();
        if (zero_hist) {
            hipMemsetAsync(hist_ptr, 0, 384 * sizeof(int32_t), stream);
        }
    }
    const int32_t* nvalid_ptr = nullptr;
    if (num_token_non_padded.has_value()) {
        TORCH_CHECK(num_token_non_padded->is_cuda() && num_token_non_padded->scalar_type() == at::kInt &&
                    num_token_non_padded->numel() >= 1,
                    "num_token_non_padded must be CUDA int32 scalar/1D");
        nvalid_ptr = num_token_non_padded->data_ptr<int32_t>();
    }
    int64_t* staged_ids_ptr = nullptr;
    float* staged_wts_ptr = nullptr;
    const bool direct_stage = staged_ids_out.has_value() && staged_weights_out.has_value();
    if (direct_stage) {
        TORCH_CHECK(staged_ids_out->is_cuda() && staged_ids_out->is_contiguous() &&
                    staged_ids_out->scalar_type() == at::kLong &&
                    staged_ids_out->numel() >= int64_t(num_rows) * 6,
                    "staged_ids_out must be contiguous CUDA int64 [>=T*6]");
        TORCH_CHECK(staged_weights_out->is_cuda() && staged_weights_out->is_contiguous() &&
                    staged_weights_out->scalar_type() == at::kFloat &&
                    staged_weights_out->numel() >= int64_t(num_rows) * 6,
                    "staged_weights_out must be contiguous CUDA fp32 [>=T*6]");
        staged_ids_ptr = staged_ids_out->data_ptr<int64_t>();
        staged_wts_ptr = staged_weights_out->data_ptr<float>();
    }
    if (num_rows == 0) return {out_weights, out_indices};
    const bool has_vl = input_ids.has_value() && bias_vl.has_value();
    const float2* bt_ptr = reinterpret_cast<const float2*>(bias_text.data_ptr<float>());
    const float2* bv_ptr = nullptr;
    if (has_vl) {
        TORCH_CHECK(bias_vl->is_cuda() && bias_vl->is_contiguous() && bias_vl->dim() == 1 &&
                    bias_vl->size(0) == 384 && bias_vl->scalar_type() == at::kFloat,
                    "bias_vl must be contiguous CUDA FP32 [384]");
        TORCH_CHECK(input_ids->is_cuda() && input_ids->is_contiguous() && input_ids->dim() == 1 &&
                    input_ids->size(0) == num_rows, "input_ids must be contiguous CUDA 1D [T]");
        bv_ptr = reinterpret_cast<const float2*>(bias_vl->data_ptr<float>());
    }
    const void* phy_map_ptr = nullptr;
    const void* phy_nv_ptr = nullptr;
    int map_stride = 0;
    bool phy_is_i64 = false;
    bool phy_nv_is_i64 = false;
    if (phy_map.has_value() && phy_num_valid.has_value()) {
        TORCH_CHECK(phy_map->is_cuda() && phy_map->is_contiguous() && phy_map->dim() == 2 &&
                    phy_map->size(0) == 384 &&
                    (phy_map->scalar_type() == at::kInt || phy_map->scalar_type() == at::kLong),
                    "phy_map must be contiguous CUDA int32/int64 [384, S]");
        TORCH_CHECK(phy_num_valid->is_cuda() && phy_num_valid->is_contiguous() &&
                    phy_num_valid->dim() == 1 && phy_num_valid->size(0) == 384 &&
                    (phy_num_valid->scalar_type() == at::kInt || phy_num_valid->scalar_type() == at::kLong),
                    "phy_num_valid must be contiguous CUDA int32/int64 [384]");
        phy_map_ptr = phy_map->data_ptr();
        phy_nv_ptr = phy_num_valid->data_ptr();
        map_stride = static_cast<int>(phy_map->size(1));
        phy_is_i64 = (phy_map->scalar_type() == at::kLong);
        phy_nv_is_i64 = (phy_num_valid->scalar_type() == at::kLong);
    }
    const int blocks = (num_rows + 3) / 4;
    const float rsf = static_cast<float>(routed_scaling_factor);
    const bool is_bf16 = (logits.scalar_type() == at::kBFloat16);
    const bool emit_hist = (hist_ptr != nullptr);
    auto launch = [&](auto bf16_tag, auto id_tag, auto vl_tag, auto hist_tag, auto ds_tag) {
        constexpr bool B = decltype(bf16_tag)::value;
        using TId = typename decltype(id_tag)::type;
        constexpr bool V = decltype(vl_tag)::value;
        constexpr bool H = decltype(hist_tag)::value;
        constexpr bool DS = decltype(ds_tag)::value;
        const TId* id_ptr = V ? input_ids->data_ptr<TId>() : nullptr;
        if constexpr (!H) {
            if (num_rows <= 128) {
                moe_fused_gate_sqrtsoftplus_vl_384_topk6_kernel<B, TId, V, false, DS, 1><<<num_rows, 64, 0, stream>>>(
                    logits.data_ptr(), bt_ptr, bv_ptr, id_ptr, image_token_id,
                    out_weights.data_ptr<float>(), out_indices.data_ptr<int32_t>(), hist_ptr,
                    nvalid_ptr, staged_ids_ptr, staged_wts_ptr,
                    phy_map_ptr, phy_nv_ptr, map_stride, phy_is_i64, phy_nv_is_i64, source_rank, rank_invariant,
                    num_rows, renormalize, rsf, apply_routed_scaling_factor_on_output);
                return;
            }
        }
        moe_fused_gate_sqrtsoftplus_vl_384_topk6_kernel<B, TId, V, H, DS, 4><<<blocks, 256, 0, stream>>>(
            logits.data_ptr(), bt_ptr, bv_ptr, id_ptr, image_token_id,
            out_weights.data_ptr<float>(), out_indices.data_ptr<int32_t>(), hist_ptr,
            nvalid_ptr, staged_ids_ptr, staged_wts_ptr,
            phy_map_ptr, phy_nv_ptr, map_stride, phy_is_i64, phy_nv_is_i64, source_rank, rank_invariant,
            num_rows, renormalize, rsf, apply_routed_scaling_factor_on_output);
    };
    auto dispatch_ds = [&](auto bf16_tag, auto id_tag, auto vl_tag, auto hist_tag) {
        if (direct_stage) { launch(bf16_tag, id_tag, vl_tag, hist_tag, std::true_type{}); }
        else { launch(bf16_tag, id_tag, vl_tag, hist_tag, std::false_type{}); }
    };
    auto dispatch_h = [&](auto bf16_tag, auto id_tag, auto vl_tag) {
        if (emit_hist) { dispatch_ds(bf16_tag, id_tag, vl_tag, std::true_type{}); }
        else { dispatch_ds(bf16_tag, id_tag, vl_tag, std::false_type{}); }
    };
    auto dispatch_b = [&](auto id_tag, auto vl_tag) {
        if (is_bf16) { dispatch_h(std::true_type{}, id_tag, vl_tag); }
        else { dispatch_h(std::false_type{}, id_tag, vl_tag); }
    };
    if (!has_vl) {
        dispatch_b(s31_type_tag<int32_t>{}, std::false_type{});
    } else if (input_ids->scalar_type() == at::kInt) {
        dispatch_b(s31_type_tag<int32_t>{}, std::true_type{});
    } else if (input_ids->scalar_type() == at::kLong) {
        dispatch_b(s31_type_tag<int64_t>{}, std::true_type{});
    } else {
        TORCH_CHECK(false, "input_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "moe_fused_gate_sqrtsoftplus_vl_384_topk6 launch failed");
    return {out_weights, out_indices};
}

template <typename TId, typename TMap>
__global__ void dispatch_load_aware_and_stage_topk6_hip_kernel(
    const TId* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ probabilities,
    const TMap* __restrict__ logical_to_physical,
    int64_t* __restrict__ out_staged_ids,
    float* __restrict__ out_staged_weights,
    int64_t num_elements,
    int num_logical,
    int max_copies,
    int64_t map_stride,
    uint32_t seed) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    out_staged_weights[idx] = topk_weights[idx];
    const int64_t logical = static_cast<int64_t>(topk_ids[idx]);
    if (logical < 0 || logical >= num_logical) {
        out_staged_ids[idx] = logical;
        return;
    }
    const float* prow = probabilities + logical * max_copies;
    const TMap* mrow = logical_to_physical + logical * map_stride;
    const float p0 = prow[0];
    if (p0 >= 0.999999f) {
        out_staged_ids[idx] = static_cast<int64_t>(mrow[0]);
        return;
    }
    uint32_t h = static_cast<uint32_t>(idx) + static_cast<uint32_t>(logical) * 0x45D9F3Bu;
    h ^= seed * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
    float row_sum = p0;
    for (int c = 1; c < max_copies; ++c) row_sum += prow[c];
    const float threshold = u * row_sum;
    float cumsum = 0.0f;
    int chosen = 0;
    int last_pos = 0;
    bool found = false;
    for (int c = 0; c < max_copies; ++c) {
        const float pc = prow[c];
        if (pc > 0.0f) {
            last_pos = c;
            cumsum += pc;
            if (!found && cumsum > threshold) {
                chosen = c;
                found = true;
            }
        }
    }
    if (!found) chosen = last_pos;
    out_staged_ids[idx] = static_cast<int64_t>(mrow[chosen]);
}

void dispatch_load_aware_and_stage_topk6_hip(
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor probabilities,
    torch::Tensor logical_to_physical_map,
    torch::Tensor out_staged_ids,
    torch::Tensor out_staged_weights,
    int64_t seed) {
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    auto ids_c = topk_ids.contiguous();
    auto wts_c = topk_weights.contiguous();
    auto prob_c = probabilities.contiguous();
    const int64_t num_elements = ids_c.numel();
    TORCH_CHECK(wts_c.scalar_type() == at::kFloat && wts_c.numel() == num_elements &&
                out_staged_ids.is_cuda() && out_staged_ids.is_contiguous() &&
                out_staged_ids.scalar_type() == at::kLong && out_staged_ids.numel() >= num_elements &&
                out_staged_weights.is_cuda() && out_staged_weights.is_contiguous() &&
                out_staged_weights.scalar_type() == at::kFloat && out_staged_weights.numel() >= num_elements,
                "dispatch_load_aware_and_stage_topk6_hip: buffer mismatch");
    if (num_elements == 0) return;
    const int num_logical = static_cast<int>(prob_c.size(0));
    const int max_copies = static_cast<int>(prob_c.size(1));
    const int64_t map_stride = logical_to_physical_map.stride(0);
    TORCH_CHECK(logical_to_physical_map.stride(1) == 1, "logical_to_physical_map inner stride must be 1");
    const int threads = 256;
    const int blocks = static_cast<int>((num_elements + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentHIPStream();
    const uint32_t useed = static_cast<uint32_t>(seed & 0x7FFFFFFF);
    auto launch = [&](auto* in_p) {
        using TId = std::remove_const_t<std::remove_pointer_t<decltype(in_p)>>;
        if (logical_to_physical_map.scalar_type() == at::kInt) {
            dispatch_load_aware_and_stage_topk6_hip_kernel<TId, int32_t><<<blocks, threads, 0, stream>>>(
                in_p, wts_c.data_ptr<float>(), prob_c.data_ptr<float>(),
                logical_to_physical_map.data_ptr<int32_t>(),
                out_staged_ids.data_ptr<int64_t>(), out_staged_weights.data_ptr<float>(),
                num_elements, num_logical, max_copies, map_stride, useed);
        } else if (logical_to_physical_map.scalar_type() == at::kLong) {
            dispatch_load_aware_and_stage_topk6_hip_kernel<TId, int64_t><<<blocks, threads, 0, stream>>>(
                in_p, wts_c.data_ptr<float>(), prob_c.data_ptr<float>(),
                logical_to_physical_map.data_ptr<int64_t>(),
                out_staged_ids.data_ptr<int64_t>(), out_staged_weights.data_ptr<float>(),
                num_elements, num_logical, max_copies, map_stride, useed);
        } else {
            TORCH_CHECK(false, "unsupported logical_to_physical_map dtype");
        }
    };
    if (ids_c.scalar_type() == at::kInt) {
        launch(ids_c.data_ptr<int32_t>());
    } else if (ids_c.scalar_type() == at::kLong) {
        launch(ids_c.data_ptr<int64_t>());
    } else {
        TORCH_CHECK(false, "unsupported topk_ids dtype");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "dispatch_load_aware_and_stage_topk6_hip launch failed");
}

__global__ __launch_bounds__(256) void rmsnorm_quant_int8_d1280_strided_kernel(
    const uint2* __restrict__ x_in,
    int64_t x_stride_u2,
    const uint2* __restrict__ weight,
    float eps,
    uint2* __restrict__ y_bf16_out,
    uint32_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int tokens) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= tokens) return;

    const uint2* row_in = x_in + int64_t(row) * x_stride_u2;
    uint2* row_y = y_bf16_out + int64_t(row) * 320;
    uint32_t* row_q = q_out + int64_t(row) * 320;

    uint2 x_vec[5];
    uint2 w_vec[5];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int col = c * 64 + lane;
        const uint2 xv = row_in[col];
        const uint2 wv = weight[col];
        x_vec[c] = xv;
        w_vec[c] = wv;
        const float f0 = bf16_bits_to_float(static_cast<uint16_t>(xv.x));
        const float f1 = bf16_bits_to_float(static_cast<uint16_t>(xv.x >> 16));
        const float f2 = bf16_bits_to_float(static_cast<uint16_t>(xv.y));
        const float f3 = bf16_bits_to_float(static_cast<uint16_t>(xv.y >> 16));
        sum_sq = fmaf(f0, f0, sum_sq);
        sum_sq = fmaf(f1, f1, sum_sq);
        sum_sq = fmaf(f2, f2, sum_sq);
        sum_sq = fmaf(f3, f3, sum_sq);
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 64);
    }
    const float rstd = rsqrtf(sum_sq * (1.0f / 1280.0f) + eps);

    uint2 y_vec[5];
    float row_max = 0.0f;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const uint2 xv = x_vec[c];
        const uint2 wv = w_vec[c];
        const uint16_t b0 = float_to_bf16_bits(bf16_bits_to_float(static_cast<uint16_t>(xv.x)) * rstd * bf16_bits_to_float(static_cast<uint16_t>(wv.x)));
        const uint16_t b1 = float_to_bf16_bits(bf16_bits_to_float(static_cast<uint16_t>(xv.x >> 16)) * rstd * bf16_bits_to_float(static_cast<uint16_t>(wv.x >> 16)));
        const uint16_t b2 = float_to_bf16_bits(bf16_bits_to_float(static_cast<uint16_t>(xv.y)) * rstd * bf16_bits_to_float(static_cast<uint16_t>(wv.y)));
        const uint16_t b3 = float_to_bf16_bits(bf16_bits_to_float(static_cast<uint16_t>(xv.y >> 16)) * rstd * bf16_bits_to_float(static_cast<uint16_t>(wv.y >> 16)));
        uint2 yv;
        yv.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        yv.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
        y_vec[c] = yv;
        row_y[c * 64 + lane] = yv;
        row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(b0)), fabsf(bf16_bits_to_float(b1))));
        row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(b2)), fabsf(bf16_bits_to_float(b3))));
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
    }
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    if (lane == 0) {
        scale_out[row] = row_absmax / 127.0f;
    }
    const float inv_scale = 127.0f / row_absmax;
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const uint2 yv = y_vec[c];
        row_q[c * 64 + lane] = quant4_bf16_pairs_rn(yv.x, yv.y, inv_scale);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rmsnorm_quant_int8_d1280_strided(
    torch::Tensor q_in,
    torch::Tensor weight,
    double eps) {
    const c10::cuda::CUDAGuard guard(q_in.device());
    TORCH_CHECK(q_in.is_cuda() && q_in.dim() == 2 && q_in.size(1) == 1280 &&
                q_in.scalar_type() == at::kBFloat16 && q_in.stride(1) == 1 &&
                (q_in.stride(0) % 4 == 0) &&
                (reinterpret_cast<uintptr_t>(q_in.data_ptr()) % 8 == 0),
                "rmsnorm_quant_int8_d1280_strided: invalid q_in");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.numel() == 1280 &&
                weight.scalar_type() == at::kBFloat16,
                "rmsnorm_quant_int8_d1280_strided: invalid weight");
    const int tokens = static_cast<int>(q_in.size(0));
    auto y_bf16 = torch::empty({tokens, 1280}, q_in.options());
    auto q_i8 = torch::empty({tokens, 1280}, q_in.options().dtype(torch::kChar));
    auto scale_f32 = torch::empty({tokens, 1}, q_in.options().dtype(torch::kFloat32));
    if (tokens == 0) return {y_bf16, q_i8, scale_f32};
    rmsnorm_quant_int8_d1280_strided_kernel<<<(tokens + 3) / 4, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        reinterpret_cast<const uint2*>(q_in.data_ptr()),
        q_in.stride(0) / 4,
        reinterpret_cast<const uint2*>(weight.data_ptr()),
        static_cast<float>(eps),
        reinterpret_cast<uint2*>(y_bf16.data_ptr()),
        reinterpret_cast<uint32_t*>(q_i8.data_ptr()),
        scale_f32.data_ptr<float>(),
        tokens);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "rmsnorm_quant_int8_d1280_strided launch failed");
    return {y_bf16, q_i8, scale_f32};
}

template <typename TPos>
__global__ __launch_bounds__(256) void kv_norm_rope_d512_strided_kernel(
    const uint4* __restrict__ kv_in,
    int64_t kv_stride_u4,
    const uint4* __restrict__ weight,
    float eps,
    const float4* __restrict__ freqs_real,
    const TPos* __restrict__ positions,
    uint4* __restrict__ out_bf16,
    int tokens) {
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= tokens) return;

    const uint4 xv = kv_in[int64_t(row) * kv_stride_u4 + lane];
    const uint4 wv = weight[lane];
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};

    float xf[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = bf16_bits_to_float(static_cast<uint16_t>(xw[k]));
        const float b = bf16_bits_to_float(static_cast<uint16_t>(xw[k] >> 16));
        xf[2 * k] = a;
        xf[2 * k + 1] = b;
        sum_sq = fmaf(a, a, sum_sq);
        sum_sq = fmaf(b, b, sum_sq);
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor(sum_sq, offset, 64);
    }
    const float rstd = rsqrtf(sum_sq * (1.0f / 512.0f) + eps);

    uint16_t nb[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float wa = bf16_bits_to_float(static_cast<uint16_t>(ww[k]));
        const float wb = bf16_bits_to_float(static_cast<uint16_t>(ww[k] >> 16));
        nb[2 * k] = float_to_bf16_bits(xf[2 * k] * rstd * wa);
        nb[2 * k + 1] = float_to_bf16_bits(xf[2 * k + 1] * rstd * wb);
    }

    if (lane >= 56) {
        const int64_t pos = static_cast<int64_t>(positions[row]);
        const int rope_lane = lane - 56;
        const float4 f0 = freqs_real[pos * 16 + rope_lane * 2];
        const float4 f1 = freqs_real[pos * 16 + rope_lane * 2 + 1];
        const float fr[4] = {f0.x, f0.z, f1.x, f1.z};
        const float fi[4] = {f0.y, f0.w, f1.y, f1.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float xr = bf16_bits_to_float(nb[2 * k]);
            const float xi = bf16_bits_to_float(nb[2 * k + 1]);
            nb[2 * k] = float_to_bf16_bits(xr * fr[k] - xi * fi[k]);
            nb[2 * k + 1] = float_to_bf16_bits(xr * fi[k] + xi * fr[k]);
        }
    }

    uint4 ov;
    ov.x = static_cast<uint32_t>(nb[0]) | (static_cast<uint32_t>(nb[1]) << 16);
    ov.y = static_cast<uint32_t>(nb[2]) | (static_cast<uint32_t>(nb[3]) << 16);
    ov.z = static_cast<uint32_t>(nb[4]) | (static_cast<uint32_t>(nb[5]) << 16);
    ov.w = static_cast<uint32_t>(nb[6]) | (static_cast<uint32_t>(nb[7]) << 16);
    out_bf16[int64_t(row) * 64 + lane] = ov;
}

torch::Tensor kv_norm_rope_d512_strided(
    torch::Tensor kv_in,
    torch::Tensor weight,
    double eps,
    torch::Tensor freqs_real,
    torch::Tensor positions) {
    const c10::cuda::CUDAGuard guard(kv_in.device());
    TORCH_CHECK(kv_in.is_cuda() && kv_in.dim() == 2 && kv_in.size(1) == 512 &&
                kv_in.scalar_type() == at::kBFloat16 && kv_in.stride(1) == 1 &&
                (kv_in.stride(0) % 8 == 0) &&
                (reinterpret_cast<uintptr_t>(kv_in.data_ptr()) % 16 == 0),
                "kv_norm_rope_d512_strided: invalid kv_in");
    TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.numel() == 512 &&
                weight.scalar_type() == at::kBFloat16,
                "kv_norm_rope_d512_strided: invalid weight");
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.is_contiguous() &&
                freqs_real.scalar_type() == at::kFloat && freqs_real.size(-1) == 64,
                "kv_norm_rope_d512_strided: freqs_real must be contiguous CUDA FP32 [..., 64]");
    const int tokens = static_cast<int>(kv_in.size(0));
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.numel() >= tokens,
                "kv_norm_rope_d512_strided: invalid positions");
    auto out_bf16 = torch::empty({tokens, 512}, kv_in.options());
    if (tokens == 0) return out_bf16;
    const auto stream = at::cuda::getCurrentHIPStream();
    const int blocks = (tokens + 3) / 4;
    if (positions.scalar_type() == at::kLong) {
        kv_norm_rope_d512_strided_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(kv_in.data_ptr()),
            kv_in.stride(0) / 8,
            reinterpret_cast<const uint4*>(weight.data_ptr()),
            static_cast<float>(eps),
            reinterpret_cast<const float4*>(freqs_real.data_ptr<float>()),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<uint4*>(out_bf16.data_ptr()),
            tokens);
    } else if (positions.scalar_type() == at::kInt) {
        kv_norm_rope_d512_strided_kernel<int32_t><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(kv_in.data_ptr()),
            kv_in.stride(0) / 8,
            reinterpret_cast<const uint4*>(weight.data_ptr()),
            static_cast<float>(eps),
            reinterpret_cast<const float4*>(freqs_real.data_ptr<float>()),
            positions.data_ptr<int32_t>(),
            reinterpret_cast<uint4*>(out_bf16.data_ptr()),
            tokens);
    } else {
        TORCH_CHECK(false, "positions must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "kv_norm_rope_d512_strided launch failed");
    return out_bf16;
}

}

namespace megamoe_w4a8_peer {
torch::Tensor production_peer_table(torch::Tensor sym);
void prepare_row_bases(torch::Tensor indices, torch::Tensor routes,
                       torch::Tensor sym, torch::Tensor peers, torch::Tensor status,
                       torch::Tensor row_bases, int capacity, int rank, int local_experts);
void peer_predecoded_64n4(torch::Tensor a, torch::Tensor w, torch::Tensor as,
                          torch::Tensor ws, torch::Tensor indices,
                          torch::Tensor sym, torch::Tensor row_bases,
                          torch::Tensor status, int capacity, int rank,
                          c10::optional<torch::Tensor> shadow);
}

namespace megamoe_mhc {
torch::Tensor prepare_fn_gfx936(torch::Tensor fn);
bool mega_mhc_gfx936(
    torch::Tensor x, torch::Tensor residual,
    torch::Tensor pre_in, torch::Tensor post_in, torch::Tensor comb_in,
    torch::Tensor fn_packed, torch::Tensor mix_scales, torch::Tensor mix_bases,
    torch::Tensor rms_weight, torch::Tensor new_residual, torch::Tensor y_bf16,
    torch::Tensor new_pre, torch::Tensor new_post, torch::Tensor new_comb,
    double hc_norm_eps, double hc_pre_eps, double hc_post_scale,
    double sinkhorn_eps, int64_t num_sinkhorn_iters,
    double rmsnorm_eps, double rmsnorm_scale,
    std::optional<torch::Tensor> q_out,
    std::optional<torch::Tensor> scale_out,
    std::optional<torch::Tensor> q_local_out,
    std::optional<torch::Tensor> scale_local_out);
void mega_mhc_stats_gfx936(
    torch::Tensor x_flat, torch::Tensor fn_packed,
    torch::Tensor mix_scales, torch::Tensor mix_bases,
    torch::Tensor new_pre, torch::Tensor new_post, torch::Tensor new_comb,
    double hc_norm_eps, double hc_pre_eps, double hc_post_scale,
    double sinkhorn_eps, int64_t num_sinkhorn_iters);
}


// ---- stack31: Vectorized HIP RoPE flat (d=64, BF16) ----
template <typename PosT, bool IsInverse, bool UsePos>
__global__ __launch_bounds__(256) void rope_flat_d64_hip_kernel(
    uint16_t* __restrict__ x_base,
    const float2* __restrict__ freqs_f2,
    const PosT* __restrict__ positions,
    int num_tokens,
    int num_heads,
    int64_t sx_tok,
    int64_t sx_head,
    int64_t sfr_pos_f2) {
    const int head_in_blk = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    const int blocks_per_tok = (num_heads + 31) >> 5;
    const int tok = blockIdx.x / blocks_per_tok;
    if (tok >= num_tokens) return;
    const int head = (blockIdx.x % blocks_per_tok) * 32 + head_in_blk;
    if (head >= num_heads) return;

    const int64_t pos = UsePos ? static_cast<int64_t>(positions[tok]) : static_cast<int64_t>(tok);
    const float2* fr_row = freqs_f2 + pos * sfr_pos_f2 + sub * 4;
    const float2 f0 = fr_row[0], f1 = fr_row[1], f2 = fr_row[2], f3 = fr_row[3];

    uint16_t* ptr = x_base + int64_t(tok) * sx_tok + int64_t(head) * sx_head + sub * 8;
    union U4 { uint4 v; uint16_t b[8]; } u;
    u.v = *reinterpret_cast<const uint4*>(ptr);

    auto rot = [](uint16_t br, uint16_t bi, float2 f, uint16_t& or_, uint16_t& oi_) {
        const float xr = bf16_bits_to_float(br);
        const float xi = bf16_bits_to_float(bi);
        float yr, yi;
        if constexpr (IsInverse) {
            yr = xr * f.x + xi * f.y;
            yi = xi * f.x - xr * f.y;
        } else {
            yr = xr * f.x - xi * f.y;
            yi = xr * f.y + xi * f.x;
        }
        or_ = float_to_bf16_bits(yr);
        oi_ = float_to_bf16_bits(yi);
    };
    rot(u.b[0], u.b[1], f0, u.b[0], u.b[1]);
    rot(u.b[2], u.b[3], f1, u.b[2], u.b[3]);
    rot(u.b[4], u.b[5], f2, u.b[4], u.b[5]);
    rot(u.b[6], u.b[7], f3, u.b[6], u.b[7]);
    *reinterpret_cast<uint4*>(ptr) = u.v;
}

void rope_flat_d64_hip(
    torch::Tensor x,
    torch::Tensor freqs_real,
    const std::optional<torch::Tensor>& positions,
    bool inverse) {
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(2) == 64 && x.stride(2) == 1 &&
                x.scalar_type() == at::kBFloat16 &&
                (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                (x.stride(1) & 7) == 0 && (x.stride(0) & 7) == 0,
                "rope_flat_d64_hip requires 16B-aligned BF16 [M, H, 64]");
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.dim() == 2 && freqs_real.size(1) == 64 &&
                freqs_real.stride(1) == 1 && freqs_real.scalar_type() == at::kFloat,
                "freqs_real must be FP32 [max_pos, 64]");
    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    if (M == 0 || H == 0) return;
    const int blocks = M * ((H + 31) / 32);
    const auto stream = at::cuda::getCurrentHIPStream();
    auto* x_ptr = reinterpret_cast<uint16_t*>(x.data_ptr());
    const auto* fr_ptr = reinterpret_cast<const float2*>(freqs_real.data_ptr());
    const int64_t sx0 = x.stride(0), sx1 = x.stride(1), sfr0 = freqs_real.stride(0) / 2;
    if (!positions.has_value()) {
        if (inverse) {
            rope_flat_d64_hip_kernel<int32_t, true, false><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, nullptr, M, H, sx0, sx1, sfr0);
        } else {
            rope_flat_d64_hip_kernel<int32_t, false, false><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, nullptr, M, H, sx0, sx1, sfr0);
        }
    } else if (positions->scalar_type() == at::kLong) {
        if (inverse) {
            rope_flat_d64_hip_kernel<int64_t, true, true><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, positions->data_ptr<int64_t>(), M, H, sx0, sx1, sfr0);
        } else {
            rope_flat_d64_hip_kernel<int64_t, false, true><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, positions->data_ptr<int64_t>(), M, H, sx0, sx1, sfr0);
        }
    } else {
        TORCH_CHECK(positions->scalar_type() == at::kInt, "positions must be int32 or int64");
        if (inverse) {
            rope_flat_d64_hip_kernel<int32_t, true, true><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, positions->data_ptr<int32_t>(), M, H, sx0, sx1, sfr0);
        } else {
            rope_flat_d64_hip_kernel<int32_t, false, true><<<blocks, 256, 0, stream>>>(
                x_ptr, fr_ptr, positions->data_ptr<int32_t>(), M, H, sx0, sx1, sfr0);
        }
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "rope_flat_d64_hip launch failed");
}

// ---- stack31: Wave64 bit-twiddling V4 paged & sparse-topk dequant with optional page_map ----
template <bool Fnuz>
static __device__ __forceinline__ uint16_t s31_decode_scaled_bf16_gen(uint32_t bits, uint32_t scale) {
    const uint32_t magnitude = bits & 0x7f;
    const uint16_t sign = (bits & 0x80) << 8;
    if (Fnuz ? bits == 0x80 : magnitude == 0x7f) return 0x7fc0;
    if (scale == 255) return magnitude == 0 ? 0x7fc0 : sign | 0x7f80;
    if (magnitude == 0 || scale == 0) return sign;
    int exponent;
    uint32_t significand;
    if (magnitude >= 8) {
        exponent = static_cast<int>(magnitude >> 3) + static_cast<int>(scale) - (Fnuz ? 8 : 7);
        significand = 0x80 | ((magnitude & 7) << 4);
    } else {
        const int leading = 31 - __clz(magnitude);
        exponent = static_cast<int>(scale) + leading - (Fnuz ? 10 : 9);
        significand = magnitude << (7 - leading);
    }
    if (exponent >= 255) return sign | 0x7f80;
    if (exponent > 0) return sign | (exponent << 7) | (significand & 0x7f);
    const int shift = 1 - exponent;
    if (shift >= 9) return sign;
    const uint32_t truncated = significand >> shift;
    const uint32_t remainder = significand & ((1u << shift) - 1);
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rounded = truncated + (remainder > half || (remainder == half && (truncated & 1)));
    return sign | rounded;
}

template <bool Fnuz>
static __device__ __forceinline__ uint32_t s31_decode_scaled_bf16_pair(uint32_t packed, int scale) {
    const uint32_t magnitudes = (packed & 127u) | ((packed & 0x7f00u) << 8);
    const uint32_t table = __builtin_amdgcn_perm(0x16141210u, 0x0c080000u, packed & 0x0707u) & 65535u;
    const uint32_t subnormal = (table & 255u) | ((table & 0xff00u) << 8);
    const uint32_t normal = magnitudes + 0x00100010u;
    const uint32_t normal_bits = (magnitudes + 0x7ff87ff8u) & 0x80008000u;
    const uint32_t normal_mask = (normal_bits << 1) - (normal_bits >> 15);
    uint32_t value = ((normal & normal_mask) | (subnormal & ~normal_mask)) << 4;
    const uint32_t exponent = static_cast<uint32_t>(scale - (Fnuz ? 10 : 9)) << 7;
    value += exponent | (exponent << 16);
    const uint32_t nonzero_bits = (magnitudes + 0x7fff7fffu) & 0x80008000u;
    const uint32_t nonzero = (nonzero_bits << 1) - (nonzero_bits >> 15);
    value &= nonzero;
    const uint32_t sign_bits = ((packed & 128u) << 8) | ((packed & 0x8000u) << 16);
    value |= sign_bits;
    const uint32_t nan_bits = Fnuz ? sign_bits & ~nonzero_bits : (magnitudes + 0x7f817f81u) & 0x80008000u;
    const uint32_t nan_mask = (nan_bits << 1) - (nan_bits >> 15);
    return (value & ~nan_mask) | (0x7fc07fc0u & nan_mask);
}

template <bool Fnuz>
static __device__ __forceinline__ void s31_dequant_v4_row_lane(
    const uint8_t* __restrict__ cache,
    int32_t page,
    int32_t offset,
    int32_t page_size,
    int64_t bytes_per_page,
    int column,
    uint16_t* __restrict__ dst) {
    const uint8_t* page_ptr = cache + static_cast<int64_t>(page) * bytes_per_page;
    const uint8_t* data = page_ptr + offset * 576;
    uint32_t result[4];
    if (column < 448) {
        const uint2 p2 = *reinterpret_cast<const uint2*>(data + column);
        const uint32_t scale = page_ptr[page_size * 576 + offset * 8 + (column >> 6)];
        if (scale >= 11 && scale <= 246) {
            result[0] = s31_decode_scaled_bf16_pair<Fnuz>(p2.x, scale);
            result[1] = s31_decode_scaled_bf16_pair<Fnuz>(p2.x >> 16, scale);
            result[2] = s31_decode_scaled_bf16_pair<Fnuz>(p2.y, scale);
            result[3] = s31_decode_scaled_bf16_pair<Fnuz>(p2.y >> 16, scale);
        } else {
            uint32_t packed[2] = {p2.x, p2.y};
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const uint32_t bytes = packed[pair >> 1] >> ((pair & 1) * 16);
                result[pair] = static_cast<uint32_t>(s31_decode_scaled_bf16_gen<Fnuz>(bytes & 255u, scale)) |
                               (static_cast<uint32_t>(s31_decode_scaled_bf16_gen<Fnuz>((bytes >> 8) & 255u, scale)) << 16);
            }
        }
    } else {
        const uint4 r4 = *reinterpret_cast<const uint4*>(data + 448 + (column - 448) * 2);
        result[0] = r4.x; result[1] = r4.y; result[2] = r4.z; result[3] = r4.w;
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(result[0], result[1], result[2], result[3]);
}

template <typename Index, bool HasPageMap, bool Fnuz>
__global__ __launch_bounds__(256) void dequant_v4_paged_wave_kernel(
    const uint8_t* __restrict__ cache,
    const Index* __restrict__ token_ids,
    const int32_t* __restrict__ page_map,
    uint16_t* __restrict__ output,
    int32_t num_tokens,
    int32_t page_size,
    int32_t page_shift,
    int32_t max_pages,
    int64_t bytes_per_page,
    int64_t output_stride) {
    const int lane = threadIdx.x & 63;
    const int column = lane * 8;
    const int32_t row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= num_tokens) return;
    const int32_t raw_loc = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(token_ids[row]));
    if (raw_loc < 0) return;
    int32_t page = page_shift >= 0 ? (raw_loc >> page_shift) : (raw_loc / page_size);
    const int32_t offset = page_shift >= 0 ? (raw_loc & (page_size - 1)) : (raw_loc % page_size);
    if constexpr (HasPageMap) {
        if (page < 0 || page >= max_pages) return;
        page = __builtin_amdgcn_readfirstlane(page_map[page]);
        if (page < 0) return;
    }
    s31_dequant_v4_row_lane<Fnuz>(
        cache, page, offset, page_size, bytes_per_page, column,
        output + static_cast<int64_t>(row) * output_stride + column);
}

void dequant_v4_paged_wave_out(
    torch::Tensor cache,
    torch::Tensor token_ids,
    const std::optional<torch::Tensor>& page_map,
    torch::Tensor out,
    int64_t page_size,
    bool fp8_fnuz = false) {
    const c10::cuda::CUDAGuard guard(cache.device());
    const int64_t n = token_ids.numel();
    if (n == 0) return;
    TORCH_CHECK(cache.is_cuda() && cache.is_contiguous() && cache.scalar_type() == at::kByte &&
                token_ids.is_cuda() && token_ids.is_contiguous() && token_ids.dim() == 1 &&
                out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.dim() == 3 &&
                out.size(0) == n && out.size(1) == 1 && out.size(2) == 512 && out.stride(2) == 1 &&
                (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15) == 0 && (out.stride(0) & 7) == 0,
                "dequant_v4_paged_wave_out invalid layout");
    const int32_t ps_shift = ((page_size & (page_size - 1)) == 0) ? __builtin_ctzll(page_size) : -1;
    const bool has_pm = page_map.has_value();
    const int32_t* pm_ptr = has_pm ? page_map->data_ptr<int32_t>() : nullptr;
    const int32_t max_pages = has_pm ? static_cast<int32_t>(page_map->numel()) : 0;
    const int blocks = static_cast<int>((n + 3) / 4);
    const auto stream = at::cuda::getCurrentHIPStream();
    auto launch = [&](auto id_tag, auto pm_tag, auto fnuz_tag) {
        using Index = typename decltype(id_tag)::type;
        constexpr bool PM = decltype(pm_tag)::value;
        constexpr bool FN = decltype(fnuz_tag)::value;
        dequant_v4_paged_wave_kernel<Index, PM, FN><<<blocks, 256, 0, stream>>>(
            cache.data_ptr<uint8_t>(), token_ids.data_ptr<Index>(), pm_ptr,
            reinterpret_cast<uint16_t*>(out.data_ptr()), static_cast<int32_t>(n),
            static_cast<int32_t>(page_size), ps_shift, max_pages,
            cache.size(-1), out.stride(0));
    };
    auto dispatch_fn = [&](auto id_tag, auto pm_tag) {
        if (fp8_fnuz) { launch(id_tag, pm_tag, std::true_type{}); }
        else { launch(id_tag, pm_tag, std::false_type{}); }
    };
    auto dispatch_pm = [&](auto id_tag) {
        if (has_pm) { dispatch_fn(id_tag, std::true_type{}); }
        else { dispatch_fn(id_tag, std::false_type{}); }
    };
    if (token_ids.scalar_type() == at::kInt) {
        dispatch_pm(s31_type_tag<int32_t>{});
    } else if (token_ids.scalar_type() == at::kLong) {
        dispatch_pm(s31_type_tag<int64_t>{});
    } else {
        TORCH_CHECK(false, "token_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "dequant_v4_paged_wave_out launch failed");
}

__global__ void s31_clear_bitmap_kernel(uint32_t* bitmap, int64_t words, int32_t* count) {
    const int64_t first = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (first + 3 < words) {
        reinterpret_cast<uint4*>(bitmap)[first / 4] = make_uint4(0, 0, 0, 0);
    } else {
        for (int j = 0; j < 4 && first + j < words; ++j) bitmap[first + j] = 0;
    }
    if (count != nullptr && first == 0) *count = 0;
}

template <int Queries>
__global__ void s31_mark_bitmap_lds_kernel(
    uint32_t* bitmap, const int32_t* indices, const int32_t* lengths,
    int64_t stride, int64_t width, int32_t n, int64_t queries,
    int32_t* selected_rows, int32_t* valid_count) {
    extern __shared__ uint32_t local_bits[];
    __shared__ int complete;
    const int words = (n + 31) / 32;
    const int lane = threadIdx.x & 63;
    if (threadIdx.x == 0) {
        complete = __hip_atomic_load(valid_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == n;
    }
    for (int word = threadIdx.x; word < words; word += blockDim.x) local_bits[word] = 0;
    __syncthreads();
    if (complete) return;
    const int64_t first_query = static_cast<int64_t>(blockIdx.x) * Queries;
    for (int64_t query = first_query; query < first_query + Queries && query < queries; ++query) {
        const int32_t length = lengths[query];
        for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
            const uint32_t row = col < length ? static_cast<uint32_t>(indices[query * stride + col]) : 0xffffffffu;
            if (row < static_cast<uint32_t>(n)) atomicOr(local_bits + (row >> 5), 1u << (row & 31));
        }
    }
    __syncthreads();
    for (int first = 0; first < words; first += blockDim.x) {
        const int word = first + threadIdx.x;
        const uint32_t mask = word < words ? local_bits[word] : 0;
        uint32_t bits = 0;
        if (mask) {
            const uint32_t old = __hip_atomic_load(bitmap + word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if ((old & mask) != mask) bits = mask & ~atomicOr(bitmap + word, mask);
        }
        const int population = __popc(bits);
        int scan = population;
        #pragma unroll
        for (int shift = 1; shift < 64; shift <<= 1) {
            const int prev = __shfl_up(scan, shift, 64);
            if (lane >= shift) scan += prev;
        }
        const int total = __shfl(scan, 63, 64);
        int start = 0;
        if (lane == 0 && total) start = atomicAdd(valid_count, total);
        start = __shfl(start, 0, 64) + scan - population;
        while (bits) {
            const int bit = __ffs(bits) - 1;
            selected_rows[start++] = word * 32 + bit;
            bits &= bits - 1;
        }
    }
}

__global__ void s31_mark_bitmap_direct_kernel(
    uint32_t* bitmap, const int32_t* indices, const int32_t* lengths,
    int64_t stride, int64_t width, int32_t n,
    int32_t* selected_rows, int32_t* valid_count) {
    const int64_t query = blockIdx.x;
    const int64_t length = lengths[query];
    const int lane = threadIdx.x & 63;
    int complete = lane == 0 ? (__hip_atomic_load(valid_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == n) : 0;
    if (__shfl(complete, 0, 64)) return;
    for (int64_t base = 0; base < width; base += blockDim.x) {
        const int64_t col = base + threadIdx.x;
        const uint32_t row = (col < width && col < length) ? static_cast<uint32_t>(indices[query * stride + col]) : 0xffffffffu;
        const bool valid = row < static_cast<uint32_t>(n);
        const uint32_t word = valid ? (row >> 5) : 0xffffffffu;
        const uint32_t mask = valid ? (1u << (row & 31)) : 0;
        uint32_t new_bits = 0;
        if (mask) {
            const uint32_t old = __hip_atomic_load(bitmap + word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if ((old & mask) != mask) new_bits = mask & ~atomicOr(bitmap + word, mask);
        }
        const bool won = valid && (new_bits != 0);
        const uint64_t winners = __ballot(won);
        const int32_t pop = __popcll(winners);
        int32_t first = 0;
        if (lane == 0 && pop) first = atomicAdd(valid_count, pop);
        first = __shfl(first, 0, 64);
        if (won) {
            const int32_t prec = __popcll(winners & ((1ull << lane) - 1));
            selected_rows[first + prec] = static_cast<int32_t>(row);
        }
    }
}

template <typename Index, bool HasPageMap, bool Fnuz>
__global__ __launch_bounds__(256) void s31_dequant_selected_wave_kernel(
    const uint8_t* __restrict__ cache,
    const Index* __restrict__ token_ids,
    const int32_t* __restrict__ page_map,
    uint16_t* __restrict__ output,
    int32_t num_tokens,
    int32_t page_size,
    int32_t page_shift,
    int32_t max_pages,
    int64_t bytes_per_page,
    int64_t output_stride,
    const int32_t* __restrict__ valid_count,
    const int32_t* __restrict__ selected_rows) {
    const int32_t count = *valid_count;
    const int32_t active = count < num_tokens ? count : num_tokens;
    const int lane = threadIdx.x & 63;
    const int column = lane * 8;
    for (int64_t slot64 = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 6);
         slot64 < active; slot64 += static_cast<int64_t>(gridDim.x) * 4) {
        const int32_t slot = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(slot64));
        const int32_t logical_row = (active == num_tokens) ? slot : __builtin_amdgcn_readfirstlane(selected_rows[slot]);
        if (logical_row < 0 || logical_row >= num_tokens) continue;
        const int32_t raw_loc = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(token_ids[logical_row]));
        if (raw_loc < 0) continue;
        int32_t page = page_shift >= 0 ? (raw_loc >> page_shift) : (raw_loc / page_size);
        const int32_t offset = page_shift >= 0 ? (raw_loc & (page_size - 1)) : (raw_loc % page_size);
        if constexpr (HasPageMap) {
            if (page < 0 || page >= max_pages) continue;
            page = __builtin_amdgcn_readfirstlane(page_map[page]);
            if (page < 0) continue;
        }
        s31_dequant_v4_row_lane<Fnuz>(
            cache, page, offset, page_size, bytes_per_page, column,
            output + static_cast<int64_t>(logical_row) * output_stride + column);
    }
}

struct S31SparseWs {
    torch::Tensor bitmap;
    torch::Tensor selected;
};
std::mutex g_s31_sparse_ws_mutex;
std::unordered_map<int, S31SparseWs> g_s31_sparse_ws;

torch::Tensor dequant_v4_sparse_topk_wave_out(
    torch::Tensor cache,
    torch::Tensor full_ids,
    torch::Tensor indices,
    torch::Tensor lengths,
    torch::Tensor output,
    int64_t topk,
    int64_t page_size,
    const std::optional<torch::Tensor>& page_map = std::nullopt,
    bool fp8_fnuz = false) {
    const c10::cuda::CUDAGuard guard(full_ids.device());
    const int64_t n = full_ids.numel();
    const int64_t q = indices.size(0);
    const int64_t width = indices.size(1);
    TORCH_CHECK(cache.is_cuda() && cache.is_contiguous() && cache.scalar_type() == at::kByte &&
                full_ids.is_cuda() && full_ids.is_contiguous() && full_ids.dim() == 1 &&
                indices.is_cuda() && indices.dim() == 2 && indices.scalar_type() == at::kInt && indices.stride(1) == 1 &&
                lengths.is_cuda() && lengths.is_contiguous() && lengths.scalar_type() == at::kInt && lengths.numel() == q &&
                output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.dim() == 3 &&
                output.size(0) == n && output.size(1) == 1 && output.size(2) == 512 && output.stride(2) == 1 &&
                (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0 && (output.stride(0) & 7) == 0 &&
                n > 0 && q > 0 && topk > 0 && topk <= width && n <= q * topk,
                "dequant_v4_sparse_topk_wave_out invalid inputs");
    const auto options = full_ids.options().dtype(at::kInt);
    const int64_t words = (n + 31) / 32;
    torch::Tensor bitmap, selected;
    {
        const int dev_idx = full_ids.device().index();
        std::lock_guard<std::mutex> lk(g_s31_sparse_ws_mutex);
        auto& ws = g_s31_sparse_ws[dev_idx];
        if (!ws.bitmap.defined() || ws.bitmap.numel() < words) {
            ws.bitmap = at::empty({std::max<int64_t>(words, 4096)}, options);
        }
        if (!ws.selected.defined() || ws.selected.numel() < n) {
            ws.selected = at::empty({std::max<int64_t>(n, 131072)}, options);
        }
        bitmap = ws.bitmap;
        selected = ws.selected;
    }
    auto count = at::empty({1}, options);
    const auto stream = at::cuda::getCurrentHIPStream();
    auto* bits = reinterpret_cast<uint32_t*>(bitmap.data_ptr<int32_t>());
    s31_clear_bitmap_kernel<<<(words + 1023) / 1024, 256, 0, stream>>>(bits, words, count.data_ptr<int32_t>());
    if (q >= 1024 && n <= 65536) {
        s31_mark_bitmap_lds_kernel<4><<<(q + 3) / 4, 256, words * sizeof(uint32_t), stream>>>(
            bits, indices.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), indices.stride(0), width,
            static_cast<int32_t>(n), q, selected.data_ptr<int32_t>(), count.data_ptr<int32_t>());
    } else if (q >= 1024 && n <= 114688) {
        s31_mark_bitmap_lds_kernel<16><<<(q + 15) / 16, 256, words * sizeof(uint32_t), stream>>>(
            bits, indices.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), indices.stride(0), width,
            static_cast<int32_t>(n), q, selected.data_ptr<int32_t>(), count.data_ptr<int32_t>());
    } else {
        s31_mark_bitmap_direct_kernel<<<q, 256, 0, stream>>>(
            bits, indices.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), indices.stride(0), width,
            static_cast<int32_t>(n), selected.data_ptr<int32_t>(), count.data_ptr<int32_t>());
    }
    const int32_t ps_shift = ((page_size & (page_size - 1)) == 0) ? __builtin_ctzll(page_size) : -1;
    const bool has_pm = page_map.has_value();
    const int32_t* pm_ptr = has_pm ? page_map->data_ptr<int32_t>() : nullptr;
    const int32_t max_pages = has_pm ? static_cast<int32_t>(page_map->numel()) : 0;
    const int64_t full_blocks = (n + 3) / 4;
    const int64_t max_blocks = static_cast<int64_t>(at::cuda::getCurrentDeviceProperties()->multiProcessorCount) * 16;
    const int blocks = static_cast<int>(std::min(full_blocks, max_blocks));
    auto launch = [&](auto id_tag, auto pm_tag, auto fnuz_tag) {
        using Index = typename decltype(id_tag)::type;
        constexpr bool PM = decltype(pm_tag)::value;
        constexpr bool FN = decltype(fnuz_tag)::value;
        s31_dequant_selected_wave_kernel<Index, PM, FN><<<blocks, 256, 0, stream>>>(
            cache.data_ptr<uint8_t>(), full_ids.data_ptr<Index>(), pm_ptr,
            reinterpret_cast<uint16_t*>(output.data_ptr()), static_cast<int32_t>(n),
            static_cast<int32_t>(page_size), ps_shift, max_pages,
            cache.size(-1), output.stride(0),
            count.data_ptr<int32_t>(), selected.data_ptr<int32_t>());
    };
    auto dispatch_fn = [&](auto id_tag, auto pm_tag) {
        if (fp8_fnuz) { launch(id_tag, pm_tag, std::true_type{}); }
        else { launch(id_tag, pm_tag, std::false_type{}); }
    };
    auto dispatch_pm = [&](auto id_tag) {
        if (has_pm) { dispatch_fn(id_tag, std::true_type{}); }
        else { dispatch_fn(id_tag, std::false_type{}); }
    };
    if (full_ids.scalar_type() == at::kInt) {
        dispatch_pm(s31_type_tag<int32_t>{});
    } else if (full_ids.scalar_type() == at::kLong) {
        dispatch_pm(s31_type_tag<int64_t>{});
    } else {
        TORCH_CHECK(false, "full_ids must be int32 or int64");
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "dequant_v4_sparse_topk_wave_out launch failed");
    return count;
}


// ---- Stack 33: HIP active_pages_mask + nonzero_static_int32 + fused engram_gate ----
template <typename T, bool POW2>
__global__ __launch_bounds__(256) void mark_active_pages_kernel(
    const T* __restrict__ indices,
    int64_t count,
    int64_t max_tokens,
    int64_t page_size,
    int log2_ps,
    int32_t* __restrict__ mask) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (; i < count; i += stride) {
        const int64_t idx = static_cast<int64_t>(indices[i]);
        if (idx >= 0 && idx < max_tokens) {
            const int64_t page = POW2 ? (idx >> log2_ps) : (idx / page_size);
            if (mask[page] == 0) mask[page] = 1;
        }
    }
}

torch::Tensor build_active_pages_mask_hip(
    torch::Tensor indices,
    int64_t page_size,
    int64_t max_pages) {
    const c10::cuda::CUDAGuard guard(indices.device());
    TORCH_CHECK(indices.is_cuda() && (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
                "build_active_pages_mask_hip: indices must be CUDA int32/int64");
    TORCH_CHECK(page_size > 0 && max_pages > 0, "build_active_pages_mask_hip: invalid page_size/max_pages");
    auto idx_c = indices.is_contiguous() ? indices : indices.contiguous();
    auto mask = torch::empty({max_pages}, indices.options().dtype(at::kInt));
    const auto stream = at::cuda::getCurrentHIPStream();
    TORCH_CHECK(hipMemsetAsync(mask.data_ptr<int32_t>(), 0, static_cast<size_t>(max_pages) * sizeof(int32_t), stream) == hipSuccess,
                "build_active_pages_mask_hip: memset failed");
    const int64_t count = idx_c.numel();
    if (count > 0) {
        const int64_t max_tokens = max_pages * page_size;
        const bool pow2 = (page_size & (page_size - 1)) == 0;
        const int log2_ps = pow2 ? static_cast<int>(__builtin_ctzll(static_cast<unsigned long long>(page_size))) : 0;
        const int blocks = static_cast<int>(std::min<int64_t>((count + 255) / 256, 1024));
        if (idx_c.scalar_type() == at::kInt) {
            if (pow2) {
                mark_active_pages_kernel<int32_t, true><<<blocks, 256, 0, stream>>>(
                    idx_c.data_ptr<int32_t>(), count, max_tokens, page_size, log2_ps, mask.data_ptr<int32_t>());
            } else {
                mark_active_pages_kernel<int32_t, false><<<blocks, 256, 0, stream>>>(
                    idx_c.data_ptr<int32_t>(), count, max_tokens, page_size, log2_ps, mask.data_ptr<int32_t>());
            }
        } else {
            if (pow2) {
                mark_active_pages_kernel<int64_t, true><<<blocks, 256, 0, stream>>>(
                    idx_c.data_ptr<int64_t>(), count, max_tokens, page_size, log2_ps, mask.data_ptr<int32_t>());
            } else {
                mark_active_pages_kernel<int64_t, false><<<blocks, 256, 0, stream>>>(
                    idx_c.data_ptr<int64_t>(), count, max_tokens, page_size, log2_ps, mask.data_ptr<int32_t>());
            }
        }
        TORCH_CHECK(hipGetLastError() == hipSuccess, "build_active_pages_mask_hip: kernel failed");
    }
    return mask;
}

__global__ __launch_bounds__(1024, 1) void nonzero_static_int32_kernel(
    const int32_t* __restrict__ mask,
    int max_pages,
    int64_t* __restrict__ out,
    int static_size) {
    __shared__ int wcnt[16];
    __shared__ int wbase[16];
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const uint64_t lower_mask = (1ULL << lane) - 1ULL;
    int written = 0;

    for (int base = 0; base < max_pages; base += 1024) {
        const int p = base + tid;
        const bool nz = (p < max_pages) && (mask[p] != 0);
        const uint64_t bm = __ballot(nz);
        const int lane_rank = __popcll(bm & lower_mask);
        if (lane == 0) wcnt[wave] = __popcll(bm);
        __syncthreads();
        if (tid < 16) {
            int sum = 0;
            #pragma unroll
            for (int k = 0; k < tid; ++k) sum += wcnt[k];
            wbase[tid] = sum;
        }
        __syncthreads();
        if (nz) {
            const int dst = written + wbase[wave] + lane_rank;
            if (dst < static_size) out[dst] = static_cast<int64_t>(p);
        }
        written += wbase[15] + wcnt[15];
        __syncthreads();
        if (written >= static_size) break;
    }
    for (int i = written + tid; i < static_size; i += 1024) {
        out[i] = -1;
    }
}

torch::Tensor nonzero_static_int32_hip(torch::Tensor mask, int64_t static_size) {
    const c10::cuda::CUDAGuard guard(mask.device());
    TORCH_CHECK(mask.is_cuda() && mask.is_contiguous() && mask.dim() == 1 && mask.scalar_type() == at::kInt,
                "nonzero_static_int32_hip: mask must be 1D contiguous CUDA int32");
    TORCH_CHECK(static_size >= 0, "nonzero_static_int32_hip: static_size must be >= 0");
    auto out = torch::empty({static_size}, mask.options().dtype(at::kLong));
    if (static_size == 0) return out;
    const auto stream = at::cuda::getCurrentHIPStream();
    nonzero_static_int32_kernel<<<1, 1024, 0, stream>>>(
        mask.data_ptr<int32_t>(), static_cast<int>(mask.numel()),
        out.data_ptr<int64_t>(), static_cast<int>(static_size));
    TORCH_CHECK(hipGetLastError() == hipSuccess, "nonzero_static_int32_hip: kernel failed");
    return out;
}

template <bool WeightIsFP32>
__global__ __launch_bounds__(320, 2) void engram_gate_bf16_d5120_hc4_kernel(
    const uint4* __restrict__ X,
    const uint4* __restrict__ KV,
    const void* __restrict__ QW,
    const void* __restrict__ KW,
    uint4* __restrict__ O,
    float eps,
    float clamp_value) {
    // 320 threads = 5 waves of 64. Each thread handles 2 uint4s = 16 bf16 elements (320 * 16 = 5120).
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int c0 = tid;
    const int c1 = tid + 320;

    // Load shared value ONCE per token (5th slice of KV: offset (tok * 5 + 4) * 640 uint4s).
    const uint4* __restrict__ v_row = KV + (int64_t(tok) * 5 + 4) * 640;
    const uint4 vv0 = v_row[c0];
    const uint4 vv1 = v_row[c1];
    float vf[16];
    auto unpack8 = [](const uint4& u, float* dst) {
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[2 * i]     = bf16_bits_to_float(static_cast<uint16_t>(w[i]));
            dst[2 * i + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[i] >> 16));
        }
    };
    unpack8(vv0, vf);
    unpack8(vv1, vf + 8);

    __shared__ float s_xx[5];
    __shared__ float s_kk[5];
    __shared__ float s_xwk[5];
    constexpr float kInvD = 1.0f / 5120.0f;
    constexpr float kInvSqrtD = 0.013975424859373685f; // 1 / sqrt(5120)

    #pragma unroll
    for (int hc = 0; hc < 4; ++hc) {
        const uint4* __restrict__ x_row = X + (int64_t(tok) * 4 + hc) * 640;
        const uint4* __restrict__ k_row = KV + (int64_t(tok) * 5 + hc) * 640;
        const uint4 xv0 = x_row[c0];
        const uint4 xv1 = x_row[c1];
        const uint4 kv0 = k_row[c0];
        const uint4 kv1 = k_row[c1];
        float xf[16], kf[16], wf[16];
        unpack8(xv0, xf);
        unpack8(xv1, xf + 8);
        unpack8(kv0, kf);
        unpack8(kv1, kf + 8);
        if constexpr (WeightIsFP32) {
            const float4* __restrict__ qw_row = reinterpret_cast<const float4*>(QW) + int64_t(hc) * 1280;
            const float4* __restrict__ kw_row = reinterpret_cast<const float4*>(KW) + int64_t(hc) * 1280;
            const float4 q0 = qw_row[c0 * 2],     q1 = qw_row[c0 * 2 + 1];
            const float4 q2 = qw_row[c1 * 2],     q3 = qw_row[c1 * 2 + 1];
            const float4 k0 = kw_row[c0 * 2],     k1 = kw_row[c0 * 2 + 1];
            const float4 k2 = kw_row[c1 * 2],     k3 = kw_row[c1 * 2 + 1];
            wf[0]  = q0.x * k0.x; wf[1]  = q0.y * k0.y; wf[2]  = q0.z * k0.z; wf[3]  = q0.w * k0.w;
            wf[4]  = q1.x * k1.x; wf[5]  = q1.y * k1.y; wf[6]  = q1.z * k1.z; wf[7]  = q1.w * k1.w;
            wf[8]  = q2.x * k2.x; wf[9]  = q2.y * k2.y; wf[10] = q2.z * k2.z; wf[11] = q2.w * k2.w;
            wf[12] = q3.x * k3.x; wf[13] = q3.y * k3.y; wf[14] = q3.z * k3.z; wf[15] = q3.w * k3.w;
        } else {
            const uint4* __restrict__ qw_row = reinterpret_cast<const uint4*>(QW) + int64_t(hc) * 640;
            const uint4* __restrict__ kw_row = reinterpret_cast<const uint4*>(KW) + int64_t(hc) * 640;
            float qf[16], kwf[16];
            unpack8(qw_row[c0], qf);      unpack8(qw_row[c1], qf + 8);
            unpack8(kw_row[c0], kwf);     unpack8(kw_row[c1], kwf + 8);
            #pragma unroll
            for (int i = 0; i < 16; ++i) wf[i] = qf[i] * kwf[i];
        }

        float xx = 0.0f, kk = 0.0f, xwk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            xx  += xf[i] * xf[i];
            kk  += kf[i] * kf[i];
            xwk += (xf[i] * wf[i]) * kf[i];
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            xx  += __shfl_xor(xx, off, 64);
            kk  += __shfl_xor(kk, off, 64);
            xwk += __shfl_xor(xwk, off, 64);
        }
        if (lane == 0) {
            s_xx[wave]  = xx;
            s_kk[wave]  = kk;
            s_xwk[wave] = xwk;
        }
        __syncthreads();
        const float tot_xx  = s_xx[0]  + s_xx[1]  + s_xx[2]  + s_xx[3]  + s_xx[4];
        const float tot_kk  = s_kk[0]  + s_kk[1]  + s_kk[2]  + s_kk[3]  + s_kk[4];
        const float tot_xwk = s_xwk[0] + s_xwk[1] + s_xwk[2] + s_xwk[3] + s_xwk[4];
        const float rstd = rsqrtf(tot_xx * kInvD + eps) * rsqrtf(tot_kk * kInvD + eps);
        const float dot = tot_xwk * rstd * kInvSqrtD;
        const float sdot = copysignf(sqrtf(fmaxf(fabsf(dot), clamp_value)), dot);
        const float gate = 1.0f / (1.0f + expf(-sdot));

        auto pack8 = [&](const float* xptr, const float* vptr) -> uint4 {
            uint32_t w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t lo = float_to_bf16_bits(xptr[2 * i]     + gate * vptr[2 * i]);
                const uint16_t hi = float_to_bf16_bits(xptr[2 * i + 1] + gate * vptr[2 * i + 1]);
                w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            return make_uint4(w[0], w[1], w[2], w[3]);
        };
        uint4* __restrict__ o_row = O + (int64_t(tok) * 4 + hc) * 640;
        o_row[c0] = pack8(xf, vf);
        o_row[c1] = pack8(xf + 8, vf + 8);
        if (hc < 3) __syncthreads();
    }
}

torch::Tensor engram_gate_bf16_d5120_hc4(
    torch::Tensor x,
    torch::Tensor kv,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    double eps,
    double clamp_value) {
    const c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 3 && x.size(1) == 4 && x.size(2) == 5120,
                "engram_gate_bf16_d5120_hc4: x mismatch");
    const int64_t t = x.size(0);
    TORCH_CHECK(kv.is_cuda() && kv.is_contiguous() && kv.scalar_type() == at::kBFloat16 &&
                kv.dim() == 2 && kv.size(0) == t && kv.size(1) == 25600,
                "engram_gate_bf16_d5120_hc4: kv mismatch");
    TORCH_CHECK(q_weight.is_cuda() && q_weight.is_contiguous() && q_weight.dim() == 2 &&
                q_weight.size(0) == 4 && q_weight.size(1) == 5120 &&
                k_weight.is_cuda() && k_weight.is_contiguous() && k_weight.dim() == 2 &&
                k_weight.size(0) == 4 && k_weight.size(1) == 5120 &&
                q_weight.scalar_type() == k_weight.scalar_type() &&
                (q_weight.scalar_type() == at::kFloat || q_weight.scalar_type() == at::kBFloat16),
                "engram_gate_bf16_d5120_hc4: weight mismatch");
    auto out = torch::empty_like(x);
    if (t == 0) return out;
    const auto stream = at::cuda::getCurrentHIPStream();
    if (q_weight.scalar_type() == at::kFloat) {
        engram_gate_bf16_d5120_hc4_kernel<true><<<static_cast<int>(t), 320, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()),
            reinterpret_cast<const uint4*>(kv.data_ptr()),
            q_weight.data_ptr(), k_weight.data_ptr(),
            reinterpret_cast<uint4*>(out.data_ptr()),
            static_cast<float>(eps), static_cast<float>(clamp_value));
    } else {
        engram_gate_bf16_d5120_hc4_kernel<false><<<static_cast<int>(t), 320, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()),
            reinterpret_cast<const uint4*>(kv.data_ptr()),
            q_weight.data_ptr(), k_weight.data_ptr(),
            reinterpret_cast<uint4*>(out.data_ptr()),
            static_cast<float>(eps), static_cast<float>(clamp_value));
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "engram_gate_bf16_d5120_hc4: kernel failed");
    return out;
}


// ---- Wave D3: Graph-capturable Masked W4A8 HIP-IPC route / gather / flattened SwiGLU ----
// Single-pass route counting & inverse table into [local_E, M_cap] masked layout.
__global__ void routes_masked_kernel(
    uint8_t* sym,
    RouteLayout p,
    int m_cap,
    int* __restrict__ masked_m,
    int* __restrict__ inverse,
    float* __restrict__ route_weights,
    int64_t* __restrict__ peer_row_ptrs = nullptr) {
    const int task = blockIdx.x * blockDim.x + threadIdx.x;
    const int tasks_per_rank = p.active_cap * p.topk;
    if (task >= p.ranks * tasks_per_rank) return;
    const int source = task / tasks_per_rank;
    const int slot = task % tasks_per_rank;
    auto* peer = dcu_peer_sym_buffer_ptrs(sym)[source];
    if (slot / p.topk >= *dcu_runtime_num_tokens_ptr(peer, p.ranks)) {
        inverse[task] = -1;
        return;
    }
    const int64_t expert = reinterpret_cast<const int64_t*>(peer + p.ids_offset())[slot];
    const int local_experts = p.experts / p.ranks;
    if (expert < p.rank * local_experts || expert >= (p.rank + 1) * local_experts) {
        inverse[task] = -1;
        return;
    }
    const int local = int(expert) - p.rank * local_experts;
    const int pos = atomicAdd(masked_m + local, 1);
    if (pos < m_cap) {
        const int row = local * m_cap + pos;
        inverse[task] = row;
        route_weights[task] = reinterpret_cast<const float*>(peer + p.weights_offset())[slot];
        if (peer_row_ptrs) {
            const int token = slot / p.topk;
            const int topk_slot = slot - token * p.topk;
            peer_row_ptrs[row] = reinterpret_cast<int64_t>(
                peer + p.combine_offset() + (int64_t(topk_slot) * p.capacity + token) * p.hidden * 2);
        }
    } else {
        // Clamp safety: never out-of-bounds write into [local_E, m_cap]
        inverse[task] = -1;
    }
}

// Build prefix-sum worklist of valid rows across local_E experts (<=64) in 1 wave.
// Also clamps masked_m[e] <= m_cap and emits total_valid = work_offsets[local_E].
__global__ void build_masked_worklist_kernel(
    int* __restrict__ masked_m,
    int* __restrict__ work_offsets,
    int local_experts,
    int m_cap) {
    const int lane = threadIdx.x & 63;
    if (local_experts <= 64) {
        int c = (lane < local_experts) ? masked_m[lane] : 0;
        if (lane < local_experts && c > m_cap) {
            c = m_cap;
            masked_m[lane] = m_cap;
        }
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int prev = __shfl_up(inc, off, 64);
            if (lane >= off) inc += prev;
        }
        if (lane < local_experts) work_offsets[lane] = inc - c;
        if (lane == local_experts - 1) work_offsets[local_experts] = inc;
        return;
    }
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int e = 0; e < local_experts; ++e) {
            int c = masked_m[e];
            if (c > m_cap) {
                c = m_cap;
                masked_m[e] = m_cap;
            }
            work_offsets[e] = sum;
            sum += c;
        }
        work_offsets[local_experts] = sum;
    }
}

// Flattened 1-wave-per-valid-row SwiGLU + clamp + INT8 quant over 3D masked [local_E, m_cap, 4608].
// Maps global valid row idx -> (expert e, local slot s) via work_offsets binary search in LDS,
// then processes the exact same math as silu_mul_clamp_quant_d2304_kernel.
__global__ __launch_bounds__(256) void silu_mul_clamp_quant_masked_d2304_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    float limit,
    const int32_t* __restrict__ work_offsets,
    int local_experts,
    int m_cap,
    int8_t* __restrict__ act_out,
    float* __restrict__ scales_out) {
    __shared__ int s_off[65];
    if (threadIdx.x <= local_experts) {
        s_off[threadIdx.x] = work_offsets[threadIdx.x];
    }
    __syncthreads();
    const int total_valid = s_off[local_experts];
    if (total_valid <= 0) return;

    const float limit_bf16 = bf16_bits_to_float(float_to_bf16_bits(limit));
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int total_waves = gridDim.x * 4;

    for (int widx = blockIdx.x * 4 + wave_id; widx < total_valid; widx += total_waves) {
        // Binary search expert e such that s_off[e] <= widx < s_off[e + 1]
        int lo = 0, hi = local_experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_off[mid] <= widx) lo = mid;
            else hi = mid;
        }
        const int e = lo;
        const int slot = widx - s_off[e];
        const int row = e * m_cap + slot;

        const uint16_t* gate_row = reinterpret_cast<const uint16_t*>(gate_up) + int64_t(row) * 4608;
        const uint16_t* up_row = gate_row + 2304;
        int8_t* out_row = act_out + int64_t(row) * 2304;
        uint32_t act_pk[18];
        float row_max = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = c * 512 + lane * 8;
            const uint4 g4 = load_nt_u4(gate_row + base);
            const uint4 u4 = load_nt_u4(up_row + base);
            const uint32_t gw[4] = {g4.x, g4.y, g4.z, g4.w};
            const uint32_t uw[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[c * 4 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        {
            const int base = 2048 + lane * 4;
            const uint2 g2 = load_nt_u2(gate_row + base);
            const uint2 u2 = load_nt_u2(up_row + base);
            const uint32_t gw[2] = {g2.x, g2.y};
            const uint32_t uw[2] = {u2.x, u2.y};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[16 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
        const float row_absmax = fmaxf(row_max, 1.0e-10f);
        if (lane == 0) scales_out[row] = row_absmax / 127.0f;
        const float inv_scale = 127.0f / row_absmax;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint2 q2;
            q2.x = quant4_bf16_pairs_rn(act_pk[c * 4 + 0], act_pk[c * 4 + 1], inv_scale);
            q2.y = quant4_bf16_pairs_rn(act_pk[c * 4 + 2], act_pk[c * 4 + 3], inv_scale);
            *reinterpret_cast<uint2*>(out_row + c * 512 + lane * 8) = q2;
        }
        *reinterpret_cast<uint32_t*>(out_row + 2048 + lane * 4) = quant4_bf16_pairs_rn(act_pk[16], act_pk[17], inv_scale);
    }
}


// Wave D6: Single-CTA fused memset + routes_masked + build_masked_worklist in LDS.
// Eliminates hipMemsetAsync + 2 separate launches (~15.8 us -> ~5.5 us).
__global__ __launch_bounds__(512) void routes_masked_and_worklist_kernel(
    uint8_t* sym,
    RouteLayout p,
    int local_experts,
    int m_cap,
    int* __restrict__ masked_m,
    int* __restrict__ work_offsets,
    int* __restrict__ inverse,
    float* __restrict__ route_weights,
    int64_t* __restrict__ peer_row_ptrs = nullptr) {
    __shared__ int s_counts[64];
    __shared__ uint8_t* s_peers[8];
    __shared__ int s_peer_ntok[8];
    if (threadIdx.x < 64) s_counts[threadIdx.x] = 0;
    if (threadIdx.x < p.ranks) {
        uint8_t* peer = dcu_peer_sym_buffer_ptrs(sym)[threadIdx.x];
        s_peers[threadIdx.x] = peer;
        s_peer_ntok[threadIdx.x] = *dcu_runtime_num_tokens_ptr(peer, p.ranks);
    }
    __syncthreads();

    const int tasks_per_rank = p.active_cap * p.topk;
    const int total_tasks = p.ranks * tasks_per_rank;
    const int rank_lo = p.rank * local_experts;
    const int rank_hi = rank_lo + local_experts;

    for (int task = threadIdx.x; task < total_tasks; task += 512) {
        const int source = task / tasks_per_rank;
        const int slot = task - source * tasks_per_rank;
        if (slot / p.topk >= s_peer_ntok[source]) {
            inverse[task] = -1;
            continue;
        }
        uint8_t* peer = s_peers[source];
        const int64_t expert = reinterpret_cast<const int64_t*>(peer + p.ids_offset())[slot];
        if (expert < rank_lo || expert >= rank_hi) {
            inverse[task] = -1;
            continue;
        }
        const int local = int(expert) - rank_lo;
        const int pos = atomicAdd(&s_counts[local], 1);
        if (pos < m_cap) {
            const int row = local * m_cap + pos;
            inverse[task] = row;
            route_weights[task] = reinterpret_cast<const float*>(peer + p.weights_offset())[slot];
            if (peer_row_ptrs) {
                const int token = slot / p.topk;
                const int topk_slot = slot - token * p.topk;
                peer_row_ptrs[row] = reinterpret_cast<int64_t>(
                    peer + p.combine_offset() + (int64_t(topk_slot) * p.capacity + token) * p.hidden * 2);
            }
        } else {
            inverse[task] = -1;
        }
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        const int lane = threadIdx.x;
        int c = (lane < local_experts) ? s_counts[lane] : 0;
        if (c > m_cap) c = m_cap;
        if (lane < local_experts) masked_m[lane] = c;
        int inc = c;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int prev = __shfl_up(inc, off, 64);
            if (lane >= off) inc += prev;
        }
        if (lane < local_experts) work_offsets[lane] = inc - c;
        if (lane == local_experts - 1) work_offsets[local_experts] = inc;
    }
}

// Wave D6: 1-wave-per-block flattened SwiGLU + clamp + INT8 quant (zero __syncthreads(),
// direct scalar/wavefront binary search over work_offsets).
__global__ __launch_bounds__(64) void silu_mul_clamp_quant_masked_d2304_w1_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    float limit,
    const int32_t* __restrict__ work_offsets,
    int local_experts,
    int m_cap,
    int8_t* __restrict__ act_out,
    float* __restrict__ scales_out) {
    const int lane = threadIdx.x;
    const int total_valid = work_offsets[local_experts];
    if (blockIdx.x >= total_valid) return;
    // Load work_offsets[0..local_experts] across the 64 lanes in 1 coalesced vector load!
    const int off_lane = (lane < local_experts) ? work_offsets[lane] : total_valid;
    const float limit_bf16 = bf16_bits_to_float(float_to_bf16_bits(limit));

    for (int widx = blockIdx.x; widx < total_valid; widx += gridDim.x) {
        // Find expert e: largest lane < local_experts with off_lane <= widx.
        // ballot gives bitmask of lanes with off_lane <= widx (for lane < local_experts).
        const uint64_t le_mask = __ballot(lane < local_experts && off_lane <= widx);
        const int e = 63 - __builtin_clzll(le_mask);
        const int e_off = __builtin_amdgcn_readlane(off_lane, e);
        const int slot = widx - e_off;
        const int row = e * m_cap + slot;

        const uint16_t* gate_row = reinterpret_cast<const uint16_t*>(gate_up) + int64_t(row) * 4608;
        const uint16_t* up_row = gate_row + 2304;
        int8_t* out_row = act_out + int64_t(row) * 2304;
        uint32_t act_pk[18];
        float row_max = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int base = c * 512 + lane * 8;
            const uint4 g4 = load_nt_u4(gate_row + base);
            const uint4 u4 = load_nt_u4(up_row + base);
            const uint32_t gw[4] = {g4.x, g4.y, g4.z, g4.w};
            const uint32_t uw[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[c * 4 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        {
            const int base = 2048 + lane * 4;
            const uint2 g2 = load_nt_u2(gate_row + base);
            const uint2 u2 = load_nt_u2(up_row + base);
            const uint32_t gw[2] = {g2.x, g2.y};
            const uint32_t uw[2] = {u2.x, u2.y};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint16_t v0 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k]), static_cast<uint16_t>(uw[k]), limit_bf16);
                const uint16_t v1 = swiglu_clamp_bf16_bits(static_cast<uint16_t>(gw[k] >> 16), static_cast<uint16_t>(uw[k] >> 16), limit_bf16);
                act_pk[16 + k] = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
                row_max = fmaxf(row_max, fmaxf(fabsf(bf16_bits_to_float(v0)), fabsf(bf16_bits_to_float(v1))));
            }
        }
        #pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) row_max = fmaxf(row_max, __shfl_xor(row_max, offset, 64));
        const float row_absmax = fmaxf(row_max, 1.0e-10f);
        if (lane == 0) scales_out[row] = row_absmax / 127.0f;
        const float inv_scale = 127.0f / row_absmax;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint2 q2;
            q2.x = quant4_bf16_pairs_rn(act_pk[c * 4 + 0], act_pk[c * 4 + 1], inv_scale);
            q2.y = quant4_bf16_pairs_rn(act_pk[c * 4 + 2], act_pk[c * 4 + 3], inv_scale);
            *reinterpret_cast<uint2*>(out_row + c * 512 + lane * 8) = q2;
        }
        *reinterpret_cast<uint32_t*>(out_row + 2048 + lane * 4) = quant4_bf16_pairs_rn(act_pk[16], act_pk[17], inv_scale);
    }
}

// Wave D6: Fused wo_a INT32 dequant + per-token INT8 quant for wo_b ([M, 8, 1024] -> q[M, 8192] int8 + s[M, 1] fp32).
// Eliminates _scale_int32 (5.0 us) + _per_token_quant_int8 (5.1 us) + 786 KB BF16 round-trip.
// Matches exact BF16 rounding before quant: bf16(float(raw) * xs[m,g] * ws[g,c]).
__global__ __launch_bounds__(256) void scale_int32_quant_int8_d8192_kernel(
    const int32_t* __restrict__ raw,     // [M, 8, 1024]
    const float* __restrict__ xs,        // [M, 8]
    const float* __restrict__ ws,        // [8192]
    int8_t* __restrict__ q_out,          // [M, 8192]
    float* __restrict__ scale_out,       // [M]
    int m_rows) {
    const int row = blockIdx.x;
    if (row >= m_rows) return;
    const int tid = threadIdx.x; // 0..255, each handles 32 cols = 8 int4s across 8192!
    // Map tid -> (group g in 0..7, sub in 0..31): each group has 1024 cols = 32 threads * 32 cols
    const int g = tid >> 5;       // 0..7
    const int sub = tid & 31;     // 0..31
    const float x_scale = xs[row * 8 + g];
    const int base_col = g * 1024 + sub * 32;
    const int32_t* raw_ptr = raw + int64_t(row) * 8192 + base_col;
    const float* ws_ptr = ws + base_col;

    float vals[32];
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int4 r4 = *reinterpret_cast<const int4*>(raw_ptr + k * 4);
        const float4 w4 = *reinterpret_cast<const float4*>(ws_ptr + k * 4);
        // Match Triton _scale_int32 order: (acc.float32 * xs) * ws -> bf16 -> float32
        const float v0 = bf16_bits_to_float(float_to_bf16_bits((float(r4.x) * x_scale) * w4.x));
        const float v1 = bf16_bits_to_float(float_to_bf16_bits((float(r4.y) * x_scale) * w4.y));
        const float v2 = bf16_bits_to_float(float_to_bf16_bits((float(r4.z) * x_scale) * w4.z));
        const float v3 = bf16_bits_to_float(float_to_bf16_bits((float(r4.w) * x_scale) * w4.w));
        vals[k * 4 + 0] = v0; vals[k * 4 + 1] = v1; vals[k * 4 + 2] = v2; vals[k * 4 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    // Wave reduce (64 lanes)
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 64));
    __shared__ float s_wmax[4];
    const int wid = tid >> 6;
    if ((tid & 63) == 0) s_wmax[wid] = local_max;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    const float scale = row_absmax / 127.0f;
    if (tid == 0) scale_out[row] = scale;
    const float inv_scale = 127.0f / row_absmax;

    uint32_t packed[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float f0 = fminf(fmaxf(rintf(vals[k * 4 + 0] * inv_scale), -128.0f), 127.0f);
        const float f1 = fminf(fmaxf(rintf(vals[k * 4 + 1] * inv_scale), -128.0f), 127.0f);
        const float f2 = fminf(fmaxf(rintf(vals[k * 4 + 2] * inv_scale), -128.0f), 127.0f);
        const float f3 = fminf(fmaxf(rintf(vals[k * 4 + 3] * inv_scale), -128.0f), 127.0f);
        packed[k] = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f0))))
                  | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f1)))) << 8)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f2)))) << 16)
                  | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(f3)))) << 24);
    }
    uint4* dst = reinterpret_cast<uint4*>(q_out + int64_t(row) * 8192 + base_col);
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

void scale_int32_quant_int8_d8192(
    torch::Tensor raw,
    torch::Tensor xs,
    torch::Tensor ws,
    torch::Tensor q_out,
    torch::Tensor scale_out) {
    const c10::cuda::CUDAGuard guard(raw.device());
    TORCH_CHECK(raw.is_cuda() && raw.is_contiguous() && raw.scalar_type() == at::kInt &&
                raw.numel() % 8192 == 0, "raw must be contiguous CUDA int32 [M, 8, 1024]");
    const int m_rows = static_cast<int>(raw.numel() / 8192);
    if (m_rows == 0) return;
    TORCH_CHECK(xs.is_cuda() && xs.is_contiguous() && xs.scalar_type() == at::kFloat && xs.numel() == m_rows * 8,
                "xs must be contiguous CUDA fp32 [M, 8, (1)]");
    TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.scalar_type() == at::kFloat && ws.numel() == 8192,
                "ws must be contiguous CUDA fp32 [8192, (1)]");
    TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kChar &&
                q_out.numel() == int64_t(m_rows) * 8192, "q_out must be contiguous CUDA int8 [M, 8192]");
    TORCH_CHECK(scale_out.is_cuda() && scale_out.is_contiguous() && scale_out.scalar_type() == at::kFloat &&
                scale_out.numel() == m_rows, "scale_out must be contiguous CUDA fp32 [M, (1)]");
    scale_int32_quant_int8_d8192_kernel<<<m_rows, 256, 0, at::cuda::getCurrentHIPStream()>>>(
        raw.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
        q_out.data_ptr<int8_t>(), scale_out.data_ptr<float>(), m_rows);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "scale_int32_quant_int8_d8192 launch failed");
}

void gather_routes_masked(
    torch::Tensor sym,
    torch::Tensor masked_m,
    torch::Tensor work_offsets,
    torch::Tensor inverse,
    torch::Tensor route_weights,
    torch::Tensor x_masked,
    torch::Tensor scales_masked,
    int ranks, int experts, int capacity, int topk, int hidden, int rank,
    int active_cap = -1,
    const std::optional<torch::Tensor>& peer_row_ptrs = std::nullopt,
    bool skip_memset = false) {
    const c10::cuda::CUDAGuard guard(sym.device());
    const auto p = layout(sym, ranks, experts, capacity, topk, hidden, rank, active_cap);
    const int local_experts = experts / ranks;
    TORCH_CHECK(topk <= 8 && hidden == 5120 && local_experts <= 64,
                "gather_routes_masked requires topk<=8, hidden=5120, local_experts<=64");
    check_tensor(masked_m, sym, at::kInt, "masked_m");
    check_tensor(work_offsets, sym, at::kInt, "work_offsets");
    check_tensor(inverse, sym, at::kInt, "inverse");
    check_tensor(route_weights, sym, at::kFloat, "route_weights");
    check_tensor(x_masked, sym, at::kChar, "x_masked");
    check_tensor(scales_masked, sym, at::kFloat, "scales_masked");
    TORCH_CHECK(masked_m.numel() == local_experts && work_offsets.numel() == local_experts + 1,
                "masked_m/work_offsets shape mismatch");
    TORCH_CHECK(x_masked.dim() == 3 && x_masked.size(0) == local_experts && x_masked.size(2) == hidden,
                "x_masked must be [local_E, M_cap, hidden]");
    const int m_cap = static_cast<int>(x_masked.size(1));
    TORCH_CHECK(scales_masked.numel() == int64_t(local_experts) * m_cap,
                "scales_masked numel mismatch");
    TORCH_CHECK(inverse.numel() == int64_t(ranks) * p.active_cap * topk &&
                route_weights.numel() == inverse.numel(),
                "inverse/route_weights shape mismatch");

    const auto stream = at::cuda::getCurrentHIPStream();
    const int total_tasks = ranks * p.active_cap * topk;
    static const int fused_rw = []() {
        const char* e = std::getenv("MEGAMOE_W4A8_FUSED_ROUTE_WORKLIST");
        return e ? std::atoi(e) : 0;
    }();
    int64_t* peer_ptrs = nullptr;
    if (peer_row_ptrs.has_value()) {
        check_tensor(*peer_row_ptrs, sym, at::kLong, "peer_row_ptrs");
        TORCH_CHECK(peer_row_ptrs->numel() == int64_t(local_experts) * m_cap,
                    "peer_row_ptrs numel mismatch");
        peer_ptrs = peer_row_ptrs->data_ptr<int64_t>();
    }
    if (fused_rw && total_tasks <= 8192 && local_experts <= 64 && ranks <= 8) {
        routes_masked_and_worklist_kernel<<<1, 512, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, local_experts, m_cap,
            masked_m.data_ptr<int>(), work_offsets.data_ptr<int>(),
            inverse.data_ptr<int>(), route_weights.data_ptr<float>(), peer_ptrs);
    } else {
        if (!skip_memset) {
            TORCH_CHECK(hipMemsetAsync(masked_m.data_ptr<int>(), 0, int64_t(local_experts) * sizeof(int), stream) == hipSuccess,
                        "masked_m memset failed");
        }
        routes_masked_kernel<<<(total_tasks + 255) / 256, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, m_cap,
            masked_m.data_ptr<int>(), inverse.data_ptr<int>(), route_weights.data_ptr<float>(), peer_ptrs);
        build_masked_worklist_kernel<<<1, 64, 0, stream>>>(
            masked_m.data_ptr<int>(), work_offsets.data_ptr<int>(), local_experts, m_cap);
    }
    static const int gather_nt = []() {
        const char* e = std::getenv("MEGAMOE_W4A8_GATHER_NT");
        return e ? std::atoi(e) : 1;
    }();
    // Pass local_experts=0 so gather_tokens_w64_d5120_kernel does NOT zero masked_m!
    if (gather_nt) {
        gather_tokens_w64_d5120_kernel<true><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(),
            reinterpret_cast<int4*>(x_masked.data_ptr<int8_t>()),
            scales_masked.data_ptr<float>(),
            nullptr, 0);
    } else {
        gather_tokens_w64_d5120_kernel<false><<<(ranks * p.active_cap + 3) / 4, 256, 0, stream>>>(
            (uint8_t*)sym.data_ptr(), p, inverse.data_ptr<int>(),
            reinterpret_cast<int4*>(x_masked.data_ptr<int8_t>()),
            scales_masked.data_ptr<float>(),
            nullptr, 0);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "gather_routes_masked launch failed");
}

void silu_mul_clamp_quant_masked_d2304(
    torch::Tensor gate_up,
    float limit,
    torch::Tensor work_offsets,
    torch::Tensor act_out,
    torch::Tensor scales_out) {
    const c10::cuda::CUDAGuard guard(gate_up.device());
    TORCH_CHECK(gate_up.is_cuda() && gate_up.is_contiguous() &&
                gate_up.dim() == 3 && gate_up.size(2) == 4608 &&
                gate_up.scalar_type() == at::kBFloat16,
                "gate_up must be contiguous BF16 [local_E, M_cap, 4608]");
    const int local_experts = static_cast<int>(gate_up.size(0));
    const int m_cap = static_cast<int>(gate_up.size(1));
    TORCH_CHECK(local_experts > 0 && local_experts <= 64, "local_experts must be 1..64");
    TORCH_CHECK(act_out.is_cuda() && act_out.is_contiguous() &&
                act_out.dim() == 3 && act_out.size(0) == local_experts &&
                act_out.size(1) == m_cap && act_out.size(2) == 2304 &&
                act_out.scalar_type() == at::kChar,
                "act_out must be contiguous int8 [local_E, M_cap, 2304]");
    TORCH_CHECK(scales_out.is_cuda() && scales_out.is_contiguous() &&
                scales_out.numel() == int64_t(local_experts) * m_cap &&
                scales_out.scalar_type() == at::kFloat,
                "scales_out must be contiguous float32 [local_E, M_cap, (1)]");
    TORCH_CHECK(work_offsets.is_cuda() && work_offsets.is_contiguous() &&
                work_offsets.numel() == local_experts + 1 &&
                work_offsets.scalar_type() == at::kInt,
                "work_offsets must be contiguous int32 [local_E + 1]");
    const int max_total_rows = local_experts * m_cap;
    static const int silu_w1 = []() {
        const char* e = std::getenv("MEGAMOE_W4A8_MASKED_SILU_W1");
        return e ? std::atoi(e) : 0;
    }();
    if (silu_w1) {
        const int blocks = std::min(max_total_rows, 320);
        silu_mul_clamp_quant_masked_d2304_w1_kernel<<<blocks, 64, 0, at::cuda::getCurrentHIPStream()>>>(
            gate_up.data_ptr<c10::BFloat16>(), limit,
            work_offsets.data_ptr<int32_t>(), local_experts, m_cap,
            act_out.data_ptr<int8_t>(), scales_out.data_ptr<float>());
    } else {
        const int blocks = std::min((max_total_rows + 3) / 4, 320);
        silu_mul_clamp_quant_masked_d2304_kernel<<<blocks, 256, 0, at::cuda::getCurrentHIPStream()>>>(
            gate_up.data_ptr<c10::BFloat16>(), limit,
            work_offsets.data_ptr<int32_t>(), local_experts, m_cap,
            act_out.data_ptr<int8_t>(), scales_out.data_ptr<float>());
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "silu_mul_clamp_quant_masked_d2304 launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &megamoe_w4a8::m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc);
    m.def("count_routes", &count_routes,
          py::arg("sym"), py::arg("ranks"), py::arg("experts"), py::arg("capacity"),
          py::arg("topk"), py::arg("hidden"), py::arg("rank"), py::arg("alignment"),
          py::arg("active_cap") = -1);
    m.def("gather_routes", &gather_routes,
          py::arg("sym"), py::arg("offsets"), py::arg("routes"), py::arg("indices"),
          py::arg("x"), py::arg("scales"), py::arg("ranks"), py::arg("experts"),
          py::arg("capacity"), py::arg("topk"), py::arg("hidden"), py::arg("rank"),
          py::arg("device_rows"), py::arg("inverse"), py::arg("route_weights"),
          py::arg("active_cap") = -1);
    m.def("scatter_routes", &scatter_routes,
          py::arg("sym"), py::arg("routes"), py::arg("y"), py::arg("ranks"),
          py::arg("experts"), py::arg("capacity"), py::arg("topk"), py::arg("hidden"),
          py::arg("rank"), py::arg("vectorized"), py::arg("active_cap") = -1);
    m.def("scatter_rank_partials", &scatter_rank_partials,
          py::arg("sym"), py::arg("inverse"), py::arg("route_weights"), py::arg("down"),
          py::arg("ranks"), py::arg("experts"), py::arg("capacity"), py::arg("topk"),
          py::arg("hidden"), py::arg("rank"), py::arg("active_cap") = -1);
    m.def("combine_routes", &combine_routes,
          py::arg("sym"), py::arg("group_map"), py::arg("y"),
          py::arg("ranks"), py::arg("experts"), py::arg("capacity"),
          py::arg("topk"), py::arg("hidden"), py::arg("rank"),
          py::arg("compact"), py::arg("rank_partials"),
          py::arg("routed_scaling_factor") = 1.0f,
          py::arg("shared_out") = std::nullopt,
          py::arg("reset_masked_m") = std::nullopt);
    m.def("silu_mul_clamp_quant_d2304", &silu_mul_clamp_quant_d2304,
          py::arg("gate_up"), py::arg("limit"), py::arg("valid_rows_tensor"),
          py::arg("act"), py::arg("scale"), py::arg("indices") = std::nullopt);
    m.def("map_logical_to_physical_dynamic", &map_logical_to_physical_dynamic);
    m.def("select_vl_bias_384", &select_vl_bias_384);
    m.def("quant_int8_d5120", &quant_int8_d5120,
          py::arg("x"), py::arg("out_q"), py::arg("out_scale"),
          py::arg("out_q_local") = std::nullopt,
          py::arg("out_scale_local") = std::nullopt);
    m.def("stage_topk6_routes", &stage_topk6_routes);
    m.def("woa_rope_quant_int8_d4096", &woa_rope_quant_int8_d4096);
    m.def("woa_rope_quant_int8_d4096_gm", &woa_rope_quant_int8_d4096_gm);
    m.def("transpose_gm_to_mg_d1024", &transpose_gm_to_mg_d1024);
    m.def("transpose_gm_to_mg_quant_int8_d8192", &transpose_gm_to_mg_quant_int8_d8192);
    m.def("w2_production_peer_table", &megamoe_w4a8_peer::production_peer_table);
    m.def("w2_prepare_row_bases", &megamoe_w4a8_peer::prepare_row_bases);
    m.def("w2_peer_predecoded_64n4", &megamoe_w4a8_peer::peer_predecoded_64n4,
          py::arg("a"), py::arg("w"), py::arg("as"), py::arg("ws"),
          py::arg("indices"), py::arg("sym"), py::arg("row_bases"),
          py::arg("status"), py::arg("capacity"), py::arg("rank"),
          py::arg("shadow") = c10::nullopt);
    m.def("mhc_prepare_fn_gfx936", &megamoe_mhc::prepare_fn_gfx936);
    m.def("mega_mhc_gfx936", &megamoe_mhc::mega_mhc_gfx936,
          py::arg("x"), py::arg("residual"),
          py::arg("pre_in"), py::arg("post_in"), py::arg("comb_in"),
          py::arg("fn_packed"), py::arg("mix_scales"), py::arg("mix_bases"),
          py::arg("rms_weight"), py::arg("new_residual"), py::arg("y_bf16"),
          py::arg("new_pre"), py::arg("new_post"), py::arg("new_comb"),
          py::arg("hc_norm_eps"), py::arg("hc_pre_eps"), py::arg("hc_post_scale"),
          py::arg("sinkhorn_eps"), py::arg("num_sinkhorn_iters"),
          py::arg("rmsnorm_eps"), py::arg("rmsnorm_scale"),
          py::arg("q_out") = std::nullopt,
          py::arg("scale_out") = std::nullopt,
          py::arg("q_local_out") = std::nullopt,
          py::arg("scale_local_out") = std::nullopt);
    m.def("mega_mhc_stats_gfx936", &megamoe_mhc::mega_mhc_stats_gfx936);
    m.def("load_aware_solve_probs_hip", &load_aware_solve_probs_hip,
          py::arg("topk_ids"), py::arg("num_valid_copies"), py::arg("copy_ranks"),
          py::arg("replicated_logical_ids"), py::arg("replicated_candidate_ranks"),
          py::arg("replicated_candidate_multiplicity"), py::arg("probabilities"),
          py::arg("num_replicated"), py::arg("num_token_non_padded") = std::nullopt);
    m.def("load_aware_build_probs_from_counts_hip", &load_aware_build_probs_from_counts_hip,
          py::arg("expert_counts"), py::arg("num_valid_copies"), py::arg("copy_ranks"),
          py::arg("replicated_logical_ids"), py::arg("replicated_candidate_ranks"),
          py::arg("replicated_candidate_multiplicity"), py::arg("probabilities"),
          py::arg("num_replicated"), py::arg("zero_after_read") = false);
    m.def("dispatch_load_aware_hip", &dispatch_load_aware_hip);
    m.def("ipc_zero_ptr", &ipc_zero_ptr);
    m.def("ipc_cp_all_gather", &ipc_cp_all_gather);
    m.def("ipc_cp_broadcast", &ipc_cp_broadcast);
    m.def("allocate_hip_ipc_coarse_buffer", &allocate_hip_ipc_coarse_buffer);
    m.def("ipc_vocab_embed_scatter_bf16", &ipc_vocab_embed_scatter_bf16);
    m.def("build_staging_page_map", &build_staging_page_map);
    m.def("remap_indices_with_page_map", &remap_indices_with_page_map);
    m.def("moe_fused_gate_sqrtsoftplus_vl_384_topk6", &moe_fused_gate_sqrtsoftplus_vl_384_topk6,
          py::arg("logits"), py::arg("bias_text"), py::arg("bias_vl") = std::nullopt,
          py::arg("input_ids") = std::nullopt, py::arg("image_token_id") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("apply_routed_scaling_factor_on_output") = false,
          py::arg("out_hist") = std::nullopt, py::arg("zero_hist") = true,
          py::arg("num_token_non_padded") = std::nullopt,
          py::arg("staged_ids_out") = std::nullopt,
          py::arg("staged_weights_out") = std::nullopt,
          py::arg("phy_map") = std::nullopt,
          py::arg("phy_num_valid") = std::nullopt,
          py::arg("source_rank") = 0,
          py::arg("rank_invariant") = false);
    m.def("dispatch_load_aware_and_stage_topk6_hip", &dispatch_load_aware_and_stage_topk6_hip);
    m.def("rmsnorm_quant_int8_d1280_strided", &rmsnorm_quant_int8_d1280_strided);
    m.def("kv_norm_rope_d512_strided", &kv_norm_rope_d512_strided);
    m.def("rope_flat_d64_hip", &rope_flat_d64_hip,
          py::arg("x"), py::arg("freqs_real"), py::arg("positions") = std::nullopt,
          py::arg("inverse") = false);
    m.def("dequant_v4_paged_wave_out", &dequant_v4_paged_wave_out,
          py::arg("cache"), py::arg("token_ids"), py::arg("page_map") = std::nullopt,
          py::arg("out"), py::arg("page_size"), py::arg("fp8_fnuz") = false);
    m.def("dequant_v4_sparse_topk_wave_out", &dequant_v4_sparse_topk_wave_out,
          py::arg("cache"), py::arg("full_ids"), py::arg("indices"), py::arg("lengths"),
          py::arg("output"), py::arg("topk"), py::arg("page_size"),
          py::arg("page_map") = std::nullopt, py::arg("fp8_fnuz") = false);
    m.def("fp8_fp4_mqa_logits", &lightop::fp4_mqa::fp8_fp4_mqa_logits,
          py::arg("q"), py::arg("kv"), py::arg("weights"),
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"),
          py::arg("clean_logits"), py::arg("max_seqlen_k"),
          py::arg("candidate_blocks") = std::nullopt,
          py::arg("candidate_query_lens") = std::nullopt);
    m.def("build_active_pages_mask", &build_active_pages_mask_hip);
    m.def("nonzero_static_int32", &nonzero_static_int32_hip);
    m.def("engram_gate_bf16_d5120_hc4", &engram_gate_bf16_d5120_hc4);
    m.def("gather_routes_masked", &gather_routes_masked,
          py::arg("sym"), py::arg("masked_m"), py::arg("work_offsets"),
          py::arg("inverse"), py::arg("route_weights"),
          py::arg("x_masked"), py::arg("scales_masked"),
          py::arg("ranks"), py::arg("experts"), py::arg("capacity"),
          py::arg("topk"), py::arg("hidden"), py::arg("rank"),
          py::arg("active_cap") = -1,
          py::arg("peer_row_ptrs") = std::nullopt,
          py::arg("skip_memset") = false);
    m.def("silu_mul_clamp_quant_masked_d2304", &silu_mul_clamp_quant_masked_d2304,
          py::arg("gate_up"), py::arg("limit"), py::arg("work_offsets"),
          py::arg("act_out"), py::arg("scales_out"));
    m.def("scale_int32_quant_int8_d8192", &scale_int32_quant_int8_d8192,
          py::arg("raw"), py::arg("xs"), py::arg("ws"),
          py::arg("q_out"), py::arg("scale_out"));
}

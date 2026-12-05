#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace sparse_mla_s32 {

using bf16_t   = __bf16;
using bf16x4_t = __bf16 __attribute__((ext_vector_type(4)));
using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using f32x4_t  = float  __attribute__((ext_vector_type(4)));
using u32x2_t  = uint32_t __attribute__((ext_vector_type(2)));
using u32x4_t  = uint32_t __attribute__((ext_vector_type(4)));

union Bf16x8 { bf16x8_t v8; bf16x4_t v4[2]; uint32_t u32[4]; uint16_t u16[8]; };
union Bf16x4 { bf16x4_t v4; uint32_t u32[2]; uint16_t u16[4]; };

static constexpr float LOG2E_F = 1.4426950408889634074f;
static constexpr float LAZY_RESCALE_THRESH = 24.0f;

__device__ __forceinline__ uint16_t float2bf16_bits(float s) {
    uint32_t x32 = __float_as_uint(s);
    x32 += 0x8000u;
    return static_cast<uint16_t>(x32 >> 16);
}

__device__ __forceinline__ uint16_t float2bf16_rn(float s) {
    uint32_t u = __float_as_uint(s);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t quant_f32_to_u8(float x, float inv_scale) {
    float q = fminf(fmaxf(rintf(x * inv_scale), -128.0f), 127.0f);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q))));
}

__device__ __forceinline__ bool is_pos_inf(float f) {
    return __float_as_uint(f) == 0x7f800000u;
}

__device__ __forceinline__ void apply_fwd_rope_bf16x8(Bf16x8& q, float4 f0, float4 f1) {
    auto rot = [](uint16_t& b0, uint16_t& b1, float c, float s) {
        float xr = bf16_bits_to_float(b0), xi = bf16_bits_to_float(b1);
        b0 = float2bf16_rn(xr * c - xi * s);
        b1 = float2bf16_rn(xr * s + xi * c);
    };
    rot(q.u16[0], q.u16[1], f0.x, f0.y);
    rot(q.u16[2], q.u16[3], f0.z, f0.w);
    rot(q.u16[4], q.u16[5], f1.x, f1.y);
    rot(q.u16[6], q.u16[7], f1.z, f1.w);
}

__device__ __forceinline__ bf16x4_t transpose_4x4_bf16_c_to_a(
    uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3, int g) {
    uint32_t a0 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
    uint32_t a1 = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
    uint32_t s0 = __shfl_xor(a0, 16, 64);
    uint32_t s1 = __shfl_xor(a1, 16, 64);
    uint32_t u0, u1;
    if ((g & 1) == 0) {
        u0 = (a0 & 0xFFFFu) | ((s0 & 0xFFFFu) << 16);
        u1 = (a1 & 0xFFFFu) | ((s1 & 0xFFFFu) << 16);
    } else {
        u0 = (s0 >> 16) | (a0 & 0xFFFF0000u);
        u1 = (s1 >> 16) | (a1 & 0xFFFF0000u);
    }
    uint32_t v0 = __shfl_xor(u0, 32, 64);
    uint32_t v1 = __shfl_xor(u1, 32, 64);
    Bf16x4 res;
    if ((g & 2) == 0) { res.u32[0] = u0; res.u32[1] = v0; }
    else              { res.u32[0] = v1; res.u32[1] = u1; }
    return res.v4;
}

__device__ __forceinline__ void lazy_update_and_rescale(
    float local_max_log2, float& m_shift, float& true_max_log2, float& row_sum, f32x4_t acco[32])
{
    true_max_log2 = fmaxf(true_max_log2, local_max_log2);
    const bool has_new = (local_max_log2 != -INFINITY);
    const bool first_valid = has_new && (m_shift == -INFINITY);
    const bool exceed = has_new && !first_valid && ((local_max_log2 - m_shift) > LAZY_RESCALE_THRESH);
    if (first_valid) m_shift = local_max_log2;
    if (__ballot(exceed) != 0ULL) {
        const bool do_up = has_new && (local_max_log2 > m_shift);
        const float new_shift = do_up ? local_max_log2 : m_shift;
        const float scale = do_up ? __builtin_amdgcn_exp2f(m_shift - new_shift) : 1.0f;
        m_shift = new_shift;
        row_sum *= scale;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acco[i].x *= scale; acco[i].y *= scale; acco[i].z *= scale; acco[i].w *= scale;
        }
    }
}

__device__ __forceinline__ f32x4_t qk_dot_16_4acc(const Bf16x8 q_reg[16], const bf16_t* k_lds_read_base) {
    f32x4_t acc0 = {0,0,0,0}, acc1 = {0,0,0,0}, acc2 = {0,0,0,0}, acc3 = {0,0,0,0};
    #pragma unroll
    for (int d = 0; d < 16; d += 2) {
        Bf16x8 k0, k1;
        k0.v8 = *reinterpret_cast<const bf16x8_t*>(k_lds_read_base + d * 512);
        k1.v8 = *reinterpret_cast<const bf16x8_t*>(k_lds_read_base + (d + 1) * 512);
        acc0 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[d].v4[0],     k0.v4[0], acc0);
        acc1 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[d].v4[1],     k0.v4[1], acc1);
        acc2 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[d + 1].v4[0], k1.v4[0], acc2);
        acc3 = __builtin_amdgcn_mmac_f32_16x16x16bf16(q_reg[d + 1].v4[1], k1.v4[1], acc3);
    }
    return (acc0 + acc1) + (acc2 + acc3);
}

template <typename PosT>
__global__ void __launch_bounds__(256, 3)
sparse_mla_fused_qrope_woa_kernel(
    const bf16_t* __restrict__ q_ptr,
    const bf16_t* __restrict__ kv_ptr,
    const int32_t* __restrict__ indices_ptr,
    const float* __restrict__ attn_sink_ptr,
    const int32_t* __restrict__ topk_length_ptr,
    const float* __restrict__ freqs_real_ptr,
    const PosT* __restrict__ positions_ptr,
    int8_t* __restrict__ q_out_ptr,
    float* __restrict__ xs_out_ptr,
    int s_q, int m_pad, int s_kv, int topk,
    int stride_q_s, int stride_q_h, int stride_kv_s, int stride_idx_s,
    int64_t stride_fr, float sm_scale_log2)
{
    __shared__ bf16_t kv_lds[16 * 512];
    const int tidx = threadIdx.x;
    const int s_q_idx = blockIdx.y;

    if (s_q_idx >= s_q) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        const int grp_z = tidx >> 5;
        const int sub_z = tidx & 31;
        const int64_t row_z = static_cast<int64_t>(grp_z) * m_pad + s_q_idx;
        uint4* dst_z = reinterpret_cast<uint4*>(q_out_ptr + row_z * 4096);
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst_z[k * 32 + sub_z] = z4;
        if (sub_z == 0) xs_out_ptr[row_z] = 0.0f;
        return;
    }

    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int lane_idx = tidx & 63;
    const int g = lane_idx >> 4;
    const int row_m = lane_idx & 15;
    const int topk_length = topk_length_ptr ? __ldg(topk_length_ptr + s_q_idx) : topk;
    const int num_blocks = (topk_length + 15) >> 4;

    const bf16_t* gQ = q_ptr + static_cast<int64_t>(s_q_idx) * stride_q_s;
    const int32_t* gIndices = indices_ptr + static_cast<int64_t>(s_q_idx) * stride_idx_s;

    struct PtrWrapper { uint32_t lo; uint32_t hi; };
    PtrWrapper pq;
    *reinterpret_cast<uint64_t*>(&pq) = reinterpret_cast<uint64_t>(gQ);
    pq.hi |= (static_cast<uint32_t>(stride_q_h * 2) << 16);
    pq.hi |= 0x40000000u;
    u32x4_t desc_q = {pq.lo, pq.hi, 64u, 0x00020000u};

    PtrWrapper pk;
    *reinterpret_cast<uint64_t*>(&pk) = reinterpret_cast<uint64_t>(kv_ptr);
    pk.hi |= (static_cast<uint32_t>(stride_kv_s * 2) << 16);
    pk.hi |= 0x40000000u;
    u32x4_t desc_kv = {pk.lo, pk.hi, static_cast<uint32_t>(s_kv), 0x00020000u};

    Bf16x8 q_reg[16];
    const int q_row = warp_idx * 16 + row_m;
    const int q_col_base = g * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i].v8 = reinterpret_cast<bf16x8_t>(
            __builtin_amdgcn_buffer_load_dwordx4(desc_q, q_row, q_col_base + i * 64, false, false));
    }

    const int64_t pos = static_cast<int64_t>(__ldg(positions_ptr + s_q_idx));
    {
        const float4* fr = reinterpret_cast<const float4*>(freqs_real_ptr + pos * stride_fr);
        apply_fwd_rope_bf16x8(q_reg[14], __ldg(fr + g * 2), __ldg(fr + g * 2 + 1));
        apply_fwd_rope_bf16x8(q_reg[15], __ldg(fr + 8 + g * 2), __ldg(fr + 8 + g * 2 + 1));
    }

    f32x4_t acco[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acco[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_shift = -INFINITY, true_max_log2 = -INFINITY, row_sum = 0.0f;

    const int load_r = lane_idx >> 2;
    const int load_c_phys = lane_idx & 3;
    const int load_c_log = load_c_phys ^ ((load_r >> 1) & 3);
    const int load_col_bytes = (warp_idx * 32 + load_c_log * 8) * 2;
    const int k_read_c_phys = g ^ ((row_m >> 1) & 3);
    const bf16_t* k_lds_read_base = kv_lds + row_m * 32 + k_read_c_phys * 8;
    const int v_read_r = lane_idx >> 2;
    const int v_read_c_phys = (lane_idx & 3) ^ ((v_read_r >> 1) & 3);
    __attribute__((address_space(3))) __fp16* v_lds_read_ptr =
        (__attribute__((address_space(3))) __fp16*)(
            static_cast<uintptr_t>(reinterpret_cast<size_t>(kv_lds + v_read_r * 32 + v_read_c_phys * 8)));
    const int lds_base_wave = __builtin_amdgcn_readfirstlane(
        static_cast<int>(reinterpret_cast<size_t>(kv_lds)) + warp_idx * 1024);

    int next_raw = -1;
    if (num_blocks > 0 && lane_idx < 16) {
        if (lane_idx < topk_length) next_raw = __ldg(gIndices + lane_idx);
    }

    for (int b = 0; b < num_blocks; ++b) {
        const int raw = next_raw;
        const bool ok = (raw >= 0 && raw < s_kv);
        const uint32_t cur_valid_mask = static_cast<uint32_t>(__ballot(ok)) & 0xFFFFu;
        const int row_idx = __shfl(ok ? raw : s_kv, load_r, 64);

        u32x2_t v_idx = {static_cast<uint32_t>(row_idx), static_cast<uint32_t>(load_col_bytes)};
        #pragma unroll
        for (int n_group = 0; n_group < 4; ++n_group) {
            const int lds_addr = lds_base_wave + n_group * 4096;
            const int s_off = n_group * 256;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_mov_b32 m0, %1 \n\t s_nop 0 \n\t buffer_load_dwordx4 %0, %2, %3 , idxen offen offset:0, lds \n"
                :: "v"(v_idx), "s"(lds_addr), "s"(desc_kv), "s"(s_off));
            __builtin_amdgcn_sched_barrier(0);
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        next_raw = -1;
        if (b + 1 < num_blocks && lane_idx < 16) {
            const int offs = (b + 1) * 16 + lane_idx;
            if (offs < topk_length) next_raw = __ldg(gIndices + offs);
        }

        f32x4_t acc0 = qk_dot_16_4acc(q_reg, k_lds_read_base);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] = ((cur_valid_mask >> (g + 4 * e)) & 1u) ? (acc0[e] * sm_scale_log2) : -INFINITY;
        }
        float local_max_log2 = fmaxf(fmaxf(acc0[0], acc0[1]), fmaxf(acc0[2], acc0[3]));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 32, 64));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 16, 64));
        lazy_update_and_rescale(local_max_log2, m_shift, true_max_log2, row_sum, acco);

        const float shift_safe = (m_shift == -INFINITY) ? 0.0f : m_shift;
        float s0[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) s0[e] = __builtin_amdgcn_exp2f(acc0[e] - shift_safe);
        row_sum += (s0[0] + s0[1]) + (s0[2] + s0[3]);
        bf16x4_t p0 = transpose_4x4_bf16_c_to_a(
            float2bf16_bits(s0[0]), float2bf16_bits(s0[1]),
            float2bf16_bits(s0[2]), float2bf16_bits(s0[3]), g);

        #define PV16_STEP(D_IDX) { \
            Bf16x8 v0; \
            v0.v8 = __builtin_amdgcn_ds_read_m32x16f16_alt(v_lds_read_ptr, (D_IDX) * 1024); \
            acco[(D_IDX) * 2]     = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[0], acco[(D_IDX) * 2]); \
            acco[(D_IDX) * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[1], acco[(D_IDX) * 2 + 1]); \
        }
        PV16_STEP(0);  PV16_STEP(1);  PV16_STEP(2);  PV16_STEP(3);
        PV16_STEP(4);  PV16_STEP(5);  PV16_STEP(6);  PV16_STEP(7);
        PV16_STEP(8);  PV16_STEP(9);  PV16_STEP(10); PV16_STEP(11);
        PV16_STEP(12); PV16_STEP(13); PV16_STEP(14); PV16_STEP(15);
        #undef PV16_STEP

        if (b + 1 < num_blocks) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier \n\t");
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    row_sum += __shfl_xor(row_sum, 32, 64);
    row_sum += __shfl_xor(row_sum, 16, 64);
    const bool bad_sum = (row_sum == 0.0f || row_sum != row_sum || m_shift == -INFINITY);
    const float inv_sum = bad_sum ? 1.0f : (1.0f / row_sum);
    const float inv_log2e = 1.0f / LOG2E_F;
    const float lse_val = bad_sum ? INFINITY : (m_shift * inv_log2e + __logf(row_sum));
    float total_scale = inv_sum;
    const int head_idx = warp_idx * 16 + row_m;
    if (attn_sink_ptr) {
        float sink_val = __ldg(attn_sink_ptr + head_idx);
        if (is_pos_inf(sink_val)) total_scale = 0.0f;
        else if (!is_pos_inf(lse_val)) {
            float sink_delta = (lse_val - sink_val) * LOG2E_F;
            float e = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            total_scale *= (sink_delta >= 0.0f ? 1.0f : e) / (1.0f + e);
        }
    }

    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acco[i].x *= total_scale; acco[i].y *= total_scale;
        acco[i].z *= total_scale; acco[i].w *= total_scale;
    }

    const float2* fr_f2 = reinterpret_cast<const float2*>(freqs_real_ptr + pos * stride_fr);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f14 = __ldg(fr_f2 + k * 4 + g);
        float x0 = acco[28][k], x1 = acco[29][k];
        acco[28][k] = x0 * f14.x + x1 * f14.y;
        acco[29][k] = x1 * f14.x - x0 * f14.y;
        float2 f15 = __ldg(fr_f2 + 16 + k * 4 + g);
        float y0 = acco[30][k], y1 = acco[31][k];
        acco[30][k] = y0 * f15.x + y1 * f15.y;
        acco[31][k] = y1 * f15.x - y0 * f15.y;
    }

    float row_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        row_max = fmaxf(row_max, fmaxf(fabsf(acco[i].x), fabsf(acco[i].y)));
        row_max = fmaxf(row_max, fmaxf(fabsf(acco[i].z), fabsf(acco[i].w)));
    }
    row_max = fmaxf(row_max, __shfl_xor(row_max, 1, 64));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 2, 64));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 4, 64));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 16, 64));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 32, 64));

    const float row_absmax = fmaxf(row_max, 1.0e-10f);
    const int grp = warp_idx * 2 + (row_m >> 3);
    const int local_h = row_m & 7;
    const int64_t out_row_idx = static_cast<int64_t>(grp) * m_pad + s_q_idx;
    if (local_h == 0 && g == 0) xs_out_ptr[out_row_idx] = row_absmax / 127.0f;
    const float inv_scale = 127.0f / row_absmax;

    int8_t* dst_head = q_out_ptr + out_row_idx * 4096 + local_h * 512;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        uint32_t p0 = quant_f32_to_u8(acco[ni * 2][0], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][0], inv_scale) << 8);
        uint32_t p1 = quant_f32_to_u8(acco[ni * 2][1], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][1], inv_scale) << 8);
        uint32_t p2 = quant_f32_to_u8(acco[ni * 2][2], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][2], inv_scale) << 8);
        uint32_t p3 = quant_f32_to_u8(acco[ni * 2][3], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][3], inv_scale) << 8);
        uint32_t send16 = ((g & 1) ? p0 : p1) | (((g & 1) ? p2 : p3) << 16);
        uint32_t recv16 = __shfl_xor(send16, 16, 64);
        uint32_t r0 = recv16 & 0xFFFFu, r1 = recv16 >> 16;
        uint32_t w01 = (g & 1) ? (r0 | (p1 << 16)) : (p0 | (r0 << 16));
        uint32_t w23 = (g & 1) ? (r1 | (p3 << 16)) : (p2 | (r1 << 16));
        uint32_t recv32 = __shfl_xor((g & 2) ? w01 : w23, 32, 64);
        u32x2_t out8 = ((g & 2) == 0) ? u32x2_t{w01, recv32} : u32x2_t{recv32, w23};
        *reinterpret_cast<u32x2_t*>(dst_head + ni * 32 + g * 8) = out8;
    }
}

__global__ void __launch_bounds__(256, 3)
sparse_mla_bf16_nolse_kernel(
    const bf16_t* __restrict__ q_ptr,
    const bf16_t* __restrict__ kv_ptr,
    const int32_t* __restrict__ indices_ptr,
    const float* __restrict__ attn_sink_ptr,
    const int32_t* __restrict__ topk_length_ptr,
    bf16_t* __restrict__ out_ptr,
    int s_q, int s_kv, int h_q, int topk,
    int stride_q_s, int stride_q_h, int stride_kv_s, int stride_idx_s,
    float sm_scale_log2)
{
    __shared__ bf16_t kv_lds[16 * 512];
    const int tidx = threadIdx.x;
    const int bidh = blockIdx.x;
    const int s_q_idx = blockIdx.y;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int lane_idx = tidx & 63;
    const int g = lane_idx >> 4;
    const int row_m = lane_idx & 15;
    const int topk_length = topk_length_ptr ? __ldg(topk_length_ptr + s_q_idx) : topk;
    const int num_blocks = (topk_length + 15) >> 4;

    const bf16_t* gQ = q_ptr + static_cast<int64_t>(s_q_idx) * stride_q_s + static_cast<int64_t>(bidh * 64) * stride_q_h;
    const int32_t* gIndices = indices_ptr + static_cast<int64_t>(s_q_idx) * stride_idx_s;

    struct PtrWrapper { uint32_t lo; uint32_t hi; };
    PtrWrapper pq;
    *reinterpret_cast<uint64_t*>(&pq) = reinterpret_cast<uint64_t>(gQ);
    pq.hi |= (static_cast<uint32_t>(stride_q_h * 2) << 16);
    pq.hi |= 0x40000000u;
    u32x4_t desc_q = {pq.lo, pq.hi, 64u, 0x00020000u};

    PtrWrapper pk;
    *reinterpret_cast<uint64_t*>(&pk) = reinterpret_cast<uint64_t>(kv_ptr);
    pk.hi |= (static_cast<uint32_t>(stride_kv_s * 2) << 16);
    pk.hi |= 0x40000000u;
    u32x4_t desc_kv = {pk.lo, pk.hi, static_cast<uint32_t>(s_kv), 0x00020000u};

    Bf16x8 q_reg[16];
    const int q_row = warp_idx * 16 + row_m;
    const int q_col_base = g * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i].v8 = reinterpret_cast<bf16x8_t>(
            __builtin_amdgcn_buffer_load_dwordx4(desc_q, q_row, q_col_base + i * 64, false, false));
    }

    f32x4_t acco[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acco[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_shift = -INFINITY, true_max_log2 = -INFINITY, row_sum = 0.0f;

    const int load_r = lane_idx >> 2;
    const int load_c_phys = lane_idx & 3;
    const int load_c_log = load_c_phys ^ ((load_r >> 1) & 3);
    const int load_col_bytes = (warp_idx * 32 + load_c_log * 8) * 2;
    const int k_read_c_phys = g ^ ((row_m >> 1) & 3);
    const bf16_t* k_lds_read_base = kv_lds + row_m * 32 + k_read_c_phys * 8;
    const int v_read_r = lane_idx >> 2;
    const int v_read_c_phys = (lane_idx & 3) ^ ((v_read_r >> 1) & 3);
    __attribute__((address_space(3))) __fp16* v_lds_read_ptr =
        (__attribute__((address_space(3))) __fp16*)(
            static_cast<uintptr_t>(reinterpret_cast<size_t>(kv_lds + v_read_r * 32 + v_read_c_phys * 8)));
    const int lds_base_wave = __builtin_amdgcn_readfirstlane(
        static_cast<int>(reinterpret_cast<size_t>(kv_lds)) + warp_idx * 1024);

    int next_raw = -1;
    if (num_blocks > 0 && lane_idx < 16) {
        if (lane_idx < topk_length) next_raw = __ldg(gIndices + lane_idx);
    }

    for (int b = 0; b < num_blocks; ++b) {
        const int raw = next_raw;
        const bool ok = (raw >= 0 && raw < s_kv);
        const uint32_t cur_valid_mask = static_cast<uint32_t>(__ballot(ok)) & 0xFFFFu;
        const int row_idx = __shfl(ok ? raw : s_kv, load_r, 64);

        u32x2_t v_idx = {static_cast<uint32_t>(row_idx), static_cast<uint32_t>(load_col_bytes)};
        #pragma unroll
        for (int n_group = 0; n_group < 4; ++n_group) {
            const int lds_addr = lds_base_wave + n_group * 4096;
            const int s_off = n_group * 256;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_mov_b32 m0, %1 \n\t s_nop 0 \n\t buffer_load_dwordx4 %0, %2, %3 , idxen offen offset:0, lds \n"
                :: "v"(v_idx), "s"(lds_addr), "s"(desc_kv), "s"(s_off));
            __builtin_amdgcn_sched_barrier(0);
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) \n\t s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);

        next_raw = -1;
        if (b + 1 < num_blocks && lane_idx < 16) {
            const int offs = (b + 1) * 16 + lane_idx;
            if (offs < topk_length) next_raw = __ldg(gIndices + offs);
        }

        f32x4_t acc0 = qk_dot_16_4acc(q_reg, k_lds_read_base);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] = ((cur_valid_mask >> (g + 4 * e)) & 1u) ? (acc0[e] * sm_scale_log2) : -INFINITY;
        }
        float local_max_log2 = fmaxf(fmaxf(acc0[0], acc0[1]), fmaxf(acc0[2], acc0[3]));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 32, 64));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 16, 64));
        lazy_update_and_rescale(local_max_log2, m_shift, true_max_log2, row_sum, acco);

        const float shift_safe = (m_shift == -INFINITY) ? 0.0f : m_shift;
        float s0[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) s0[e] = __builtin_amdgcn_exp2f(acc0[e] - shift_safe);
        row_sum += (s0[0] + s0[1]) + (s0[2] + s0[3]);
        bf16x4_t p0 = transpose_4x4_bf16_c_to_a(
            float2bf16_bits(s0[0]), float2bf16_bits(s0[1]),
            float2bf16_bits(s0[2]), float2bf16_bits(s0[3]), g);

        #define PV16_STEP(D_IDX) { \
            Bf16x8 v0; \
            v0.v8 = __builtin_amdgcn_ds_read_m32x16f16_alt(v_lds_read_ptr, (D_IDX) * 1024); \
            acco[(D_IDX) * 2]     = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[0], acco[(D_IDX) * 2]); \
            acco[(D_IDX) * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[1], acco[(D_IDX) * 2 + 1]); \
        }
        PV16_STEP(0);  PV16_STEP(1);  PV16_STEP(2);  PV16_STEP(3);
        PV16_STEP(4);  PV16_STEP(5);  PV16_STEP(6);  PV16_STEP(7);
        PV16_STEP(8);  PV16_STEP(9);  PV16_STEP(10); PV16_STEP(11);
        PV16_STEP(12); PV16_STEP(13); PV16_STEP(14); PV16_STEP(15);
        #undef PV16_STEP

        if (b + 1 < num_blocks) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_barrier \n\t");
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    row_sum += __shfl_xor(row_sum, 32, 64);
    row_sum += __shfl_xor(row_sum, 16, 64);
    const bool bad_sum = (row_sum == 0.0f || row_sum != row_sum || m_shift == -INFINITY);
    const float inv_sum = bad_sum ? 1.0f : (1.0f / row_sum);
    const float inv_log2e = 1.0f / LOG2E_F;
    const float lse_val = bad_sum ? INFINITY : (m_shift * inv_log2e + __logf(row_sum));
    float total_scale = inv_sum;
    const int head_idx = bidh * 64 + warp_idx * 16 + row_m;
    if (attn_sink_ptr) {
        float sink_val = __ldg(attn_sink_ptr + head_idx);
        if (is_pos_inf(sink_val)) total_scale = 0.0f;
        else if (!is_pos_inf(lse_val)) {
            float sink_delta = (lse_val - sink_val) * LOG2E_F;
            float e = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            total_scale *= (sink_delta >= 0.0f ? 1.0f : e) / (1.0f + e);
        }
    }

    bf16_t* gO_row = out_ptr + (static_cast<int64_t>(s_q_idx) * h_q + head_idx) * 512;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        uint32_t c0 = static_cast<uint32_t>(float2bf16_bits(acco[ni * 2][0] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_bits(acco[ni * 2 + 1][0] * total_scale)) << 16);
        uint32_t c1 = static_cast<uint32_t>(float2bf16_bits(acco[ni * 2][1] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_bits(acco[ni * 2 + 1][1] * total_scale)) << 16);
        uint32_t c2 = static_cast<uint32_t>(float2bf16_bits(acco[ni * 2][2] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_bits(acco[ni * 2 + 1][2] * total_scale)) << 16);
        uint32_t c3 = static_cast<uint32_t>(float2bf16_bits(acco[ni * 2][3] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_bits(acco[ni * 2 + 1][3] * total_scale)) << 16);

        uint32_t t0 = (g & 1) ? c0 : c1;
        uint32_t t1 = (g & 1) ? c2 : c3;
        uint32_t p0 = __shfl_xor(t0, 16, 64);
        uint32_t p1 = __shfl_xor(t1, 16, 64);
        uint32_t m0 = (g & 1) ? p0 : c0;
        uint32_t m1 = (g & 1) ? c1 : p0;
        uint32_t m2 = (g & 1) ? p1 : c2;
        uint32_t m3 = (g & 1) ? c3 : p1;

        uint32_t s_a = (g & 2) ? m0 : m2;
        uint32_t s_b = (g & 2) ? m1 : m3;
        uint32_t q_a = __shfl_xor(s_a, 32, 64);
        uint32_t q_b = __shfl_xor(s_b, 32, 64);
        u32x4_t out128;
        if ((g & 2) == 0) {
            out128[0] = m0; out128[1] = m1; out128[2] = q_a; out128[3] = q_b;
        } else {
            out128[0] = q_a; out128[1] = q_b; out128[2] = m2; out128[3] = m3;
        }
        *reinterpret_cast<u32x4_t*>(gO_row + ni * 32 + g * 8) = out128;
    }
}


std::vector<at::Tensor> fused_qrope_woa(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length,
    const at::Tensor &freqs_real,
    const at::Tensor &positions,
    int m_pad)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3, "q must be CUDA BF16 3D");
    TORCH_CHECK(q.size(1) == 64 && q.size(2) == 512 && q.stride(2) == 1, "q must be [s_q, 64, 512] contiguous on dim 2");
    TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kBFloat16 && (kv.dim() == 2 || (kv.dim() == 3 && kv.size(1) == 1)), "kv must be CUDA BF16 [s_kv, (1,) 512]");
    TORCH_CHECK(kv.size(-1) == 512 && kv.stride(-1) == 1, "kv last dim must be 512 contiguous");
    TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt && (indices.dim() == 2 || (indices.dim() == 3 && indices.size(1) == 1)), "indices must be CUDA int32 [s_q, (1,) topk]");
    TORCH_CHECK(indices.size(0) == q.size(0) && indices.stride(-1) == 1, "indices shape/stride mismatch");
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.scalar_type() == at::kFloat && freqs_real.dim() == 2 && freqs_real.size(1) == 64 && freqs_real.stride(1) == 1, "freqs_real must be CUDA float32 [max_pos, 64]");
    TORCH_CHECK(positions.is_cuda() && positions.dim() == 1 && positions.size(0) == q.size(0) && positions.is_contiguous(), "positions must be CUDA 1D contiguous matching s_q");
    TORCH_CHECK(positions.scalar_type() == at::kLong || positions.scalar_type() == at::kInt, "positions must be int32 or int64");

    at::DeviceGuard guard(q.device());
    const int s_q = static_cast<int>(q.size(0));
    if (s_q == 0) {
        return {
            torch::empty({8, 0, 4096}, q.options().dtype(torch::kChar)),
            torch::empty({8, 0}, q.options().dtype(torch::kFloat))
        };
    }
    TORCH_CHECK(m_pad >= s_q, "m_pad must be >= s_q");
    const int s_kv = static_cast<int>(kv.size(0));
    const int topk = static_cast<int>(indices.size(-1));

    const float* sink_ptr = nullptr;
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->scalar_type() == at::kFloat && attn_sink->numel() >= 64 && attn_sink->is_contiguous(), "attn_sink invalid");
        sink_ptr = attn_sink->data_ptr<float>();
    }
    const int32_t* tkl_ptr = nullptr;
    if (topk_length.has_value()) {
        TORCH_CHECK(topk_length->is_cuda() && topk_length->scalar_type() == at::kInt && topk_length->numel() >= s_q && topk_length->is_contiguous(), "topk_length invalid");
        tkl_ptr = topk_length->data_ptr<int32_t>();
    }

    at::Tensor q_gm = torch::empty({8, m_pad, 4096}, q.options().dtype(torch::kChar));
    at::Tensor xs_gm = torch::empty({8, m_pad}, q.options().dtype(torch::kFloat));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid(1, m_pad, 1);
    dim3 block(256, 1, 1);

    if (positions.scalar_type() == at::kLong) {
        sparse_mla_fused_qrope_woa_kernel<int64_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const bf16_t*>(q.data_ptr()),
            reinterpret_cast<const bf16_t*>(kv.data_ptr()),
            indices.data_ptr<int32_t>(),
            sink_ptr, tkl_ptr,
            freqs_real.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            q_gm.data_ptr<int8_t>(),
            xs_gm.data_ptr<float>(),
            s_q, m_pad, s_kv, topk,
            static_cast<int>(q.stride(0)),
            static_cast<int>(q.stride(1)),
            static_cast<int>(kv.stride(0)),
            static_cast<int>(indices.stride(0)),
            static_cast<int64_t>(freqs_real.stride(0)),
            sm_scale * LOG2E_F);
    } else {
        sparse_mla_fused_qrope_woa_kernel<int32_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const bf16_t*>(q.data_ptr()),
            reinterpret_cast<const bf16_t*>(kv.data_ptr()),
            indices.data_ptr<int32_t>(),
            sink_ptr, tkl_ptr,
            freqs_real.data_ptr<float>(),
            positions.data_ptr<int32_t>(),
            q_gm.data_ptr<int8_t>(),
            xs_gm.data_ptr<float>(),
            s_q, m_pad, s_kv, topk,
            static_cast<int>(q.stride(0)),
            static_cast<int>(q.stride(1)),
            static_cast<int>(kv.stride(0)),
            static_cast<int>(indices.stride(0)),
            static_cast<int64_t>(freqs_real.stride(0)),
            sm_scale * LOG2E_F);
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "sparse_mla_fused_qrope_woa_kernel launch failed");
    return {q_gm, xs_gm};
}

at::Tensor bf16_nolse(
    const at::Tensor &q,
    const at::Tensor &kv,
    const at::Tensor &indices,
    float sm_scale,
    const std::optional<at::Tensor> &attn_sink,
    const std::optional<at::Tensor> &topk_length)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3, "q must be CUDA BF16 3D");
    TORCH_CHECK((q.size(1) % 64) == 0 && q.size(1) > 0 && q.size(2) == 512 && q.stride(2) == 1, "q must be [s_q, 64*k, 512]");
    TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == at::kBFloat16 && (kv.dim() == 2 || (kv.dim() == 3 && kv.size(1) == 1)), "kv must be CUDA BF16 [s_kv, (1,) 512]");
    TORCH_CHECK(kv.size(-1) == 512 && kv.stride(-1) == 1, "kv last dim must be 512 contiguous");
    TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt && (indices.dim() == 2 || (indices.dim() == 3 && indices.size(1) == 1)), "indices must be CUDA int32 [s_q, (1,) topk]");
    TORCH_CHECK(indices.size(0) == q.size(0) && indices.stride(-1) == 1, "indices shape/stride mismatch");

    at::DeviceGuard guard(q.device());
    const int s_q = static_cast<int>(q.size(0));
    const int h_q = static_cast<int>(q.size(1));
    at::Tensor out = torch::empty({s_q, h_q, 512}, q.options());
    if (s_q == 0) return out;

    const int s_kv = static_cast<int>(kv.size(0));
    const int topk = static_cast<int>(indices.size(-1));
    const float* sink_ptr = nullptr;
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->scalar_type() == at::kFloat && attn_sink->numel() >= h_q && attn_sink->is_contiguous(), "attn_sink invalid");
        sink_ptr = attn_sink->data_ptr<float>();
    }
    const int32_t* tkl_ptr = nullptr;
    if (topk_length.has_value()) {
        TORCH_CHECK(topk_length->is_cuda() && topk_length->scalar_type() == at::kInt && topk_length->numel() >= s_q && topk_length->is_contiguous(), "topk_length invalid");
        tkl_ptr = topk_length->data_ptr<int32_t>();
    }

    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid(h_q / 64, s_q, 1);
    dim3 block(256, 1, 1);
    sparse_mla_bf16_nolse_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const bf16_t*>(q.data_ptr()),
        reinterpret_cast<const bf16_t*>(kv.data_ptr()),
        indices.data_ptr<int32_t>(),
        sink_ptr, tkl_ptr,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        s_q, s_kv, h_q, topk,
        static_cast<int>(q.stride(0)),
        static_cast<int>(q.stride(1)),
        static_cast<int>(kv.stride(0)),
        static_cast<int>(indices.stride(0)),
        sm_scale * LOG2E_F);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "sparse_mla_bf16_nolse_kernel launch failed");
    return out;
}


// ---- Wave D4: Direct-FP8-paged-KV single-pass LDS Sparse MLA Decode ----
template <bool Fnuz>
__device__ __forceinline__ uint16_t decode_fp8_scaled_bf16_gen(uint32_t bits, uint32_t scale) {
    const uint32_t magnitude = bits & 0x7fu;
    const uint16_t sign = static_cast<uint16_t>((bits & 0x80u) << 8);
    if (Fnuz ? bits == 0x80u : magnitude == 0x7fu) return 0x7fc0u;
    if (scale == 255u) return magnitude == 0u ? 0x7fc0u : static_cast<uint16_t>(sign | 0x7f80u);
    if (magnitude == 0u || scale == 0u) return sign;
    int exponent;
    uint32_t significand;
    if (magnitude >= 8u) {
        exponent = static_cast<int>(magnitude >> 3) + static_cast<int>(scale) - (Fnuz ? 8 : 7);
        significand = 0x80u | ((magnitude & 7u) << 4);
    } else {
        const int leading = 31 - __clz(magnitude);
        exponent = static_cast<int>(scale) + leading - (Fnuz ? 10 : 9);
        significand = magnitude << (7 - leading);
    }
    if (exponent >= 255) return static_cast<uint16_t>(sign | 0x7f80u);
    if (exponent > 0) return static_cast<uint16_t>(sign | (exponent << 7) | (significand & 0x7fu));
    const int shift = 1 - exponent;
    if (shift >= 9) return sign;
    const uint32_t truncated = significand >> shift;
    const uint32_t remainder = significand & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rounded = truncated + (remainder > half || (remainder == half && (truncated & 1u)));
    return static_cast<uint16_t>(sign | rounded);
}

template <bool Fnuz>
__device__ __forceinline__ uint32_t decode_fp8_scaled_bf16_pair(uint32_t packed, int scale) {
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
    const uint32_t nan_bits = Fnuz ? (sign_bits & ~nonzero_bits) : ((magnitudes + 0x7f817f81u) & 0x80008000u);
    const uint32_t nan_mask = (nan_bits << 1) - (nan_bits >> 15);
    return (value & ~nan_mask) | (0x7fc07fc0u & nan_mask);
}

template <bool Fnuz>
__device__ __forceinline__ uint4 decode_fp8x8_to_bf16x8(uint2 p2, uint32_t scale) {
    uint4 out;
    if (scale >= 11u && scale <= 246u) {
        out.x = decode_fp8_scaled_bf16_pair<Fnuz>(p2.x, static_cast<int>(scale));
        out.y = decode_fp8_scaled_bf16_pair<Fnuz>(p2.x >> 16, static_cast<int>(scale));
        out.z = decode_fp8_scaled_bf16_pair<Fnuz>(p2.y, static_cast<int>(scale));
        out.w = decode_fp8_scaled_bf16_pair<Fnuz>(p2.y >> 16, static_cast<int>(scale));
    } else {
        uint32_t pk[2] = {p2.x, p2.y};
        uint32_t res[4];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t bytes = pk[pair >> 1] >> ((pair & 1) * 16);
            res[pair] = static_cast<uint32_t>(decode_fp8_scaled_bf16_gen<Fnuz>(bytes & 255u, scale)) |
                       (static_cast<uint32_t>(decode_fp8_scaled_bf16_gen<Fnuz>((bytes >> 8) & 255u, scale)) << 16);
        }
        out = make_uint4(res[0], res[1], res[2], res[3]);
    }
    return out;
}

template <bool Fnuz>
__device__ __forceinline__ void load_v4_fp8_tile_to_lds(
    const uint8_t* __restrict__ cache_ptr,
    int page_size,
    int page_shift,
    int64_t page_stride_bytes,
    int row_idx,
    int warp_idx,
    int lane_idx,
    int load_c_log,
    bf16_t* kv_lds)
{
    uint4* lds_dst = reinterpret_cast<uint4*>(kv_lds + warp_idx * 512 + lane_idx * 8);
    if (row_idx < 0) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        lds_dst[0] = z4;
        lds_dst[256] = z4;
        lds_dst[512] = z4;
        lds_dst[768] = z4;
        return;
    }
    const int page = (page_shift >= 0) ? (row_idx >> page_shift) : (row_idx / page_size);
    const int in_page = (page_shift >= 0) ? (row_idx & (page_size - 1)) : (row_idx - page * page_size);
    const uint8_t* page_ptr = cache_ptr + static_cast<int64_t>(page) * page_stride_bytes;
    const uint8_t* data_ptr = page_ptr + static_cast<int64_t>(in_page) * 576;
    const uint64_t s8 = *reinterpret_cast<const uint64_t*>(
        page_ptr + static_cast<int64_t>(page_size) * 576 + static_cast<int64_t>(in_page) * 8);

    const int sub_col = warp_idx * 32 + load_c_log * 8;
    const uint2 p0 = *reinterpret_cast<const uint2*>(data_ptr + sub_col);
    const uint2 p1 = *reinterpret_cast<const uint2*>(data_ptr + 128 + sub_col);
    const uint2 p2 = *reinterpret_cast<const uint2*>(data_ptr + 256 + sub_col);
    uint2 p3 = make_uint2(0u, 0u);
    uint4 r3 = make_uint4(0u, 0u, 0u, 0u);
    if (warp_idx < 2) {
        p3 = *reinterpret_cast<const uint2*>(data_ptr + 384 + sub_col);
    } else {
        r3 = *reinterpret_cast<const uint4*>(
            data_ptr + 448 + ((warp_idx - 2) * 32 + load_c_log * 8) * 2);
    }

    const int half_w = warp_idx >> 1;
    const uint32_t sc0 = static_cast<uint32_t>((s8 >> (half_w * 8)) & 0xFFu);
    const uint32_t sc1 = static_cast<uint32_t>((s8 >> ((2 + half_w) * 8)) & 0xFFu);
    const uint32_t sc2 = static_cast<uint32_t>((s8 >> ((4 + half_w) * 8)) & 0xFFu);

    lds_dst[0]   = decode_fp8x8_to_bf16x8<Fnuz>(p0, sc0);
    lds_dst[256] = decode_fp8x8_to_bf16x8<Fnuz>(p1, sc1);
    lds_dst[512] = decode_fp8x8_to_bf16x8<Fnuz>(p2, sc2);
    if (warp_idx < 2) {
        const uint32_t sc3 = static_cast<uint32_t>((s8 >> 48) & 0xFFu);
        lds_dst[768] = decode_fp8x8_to_bf16x8<Fnuz>(p3, sc3);
    } else {
        lds_dst[768] = r3;
    }
}

__device__ __forceinline__ void store_acco_bf16_row(
    const f32x4_t acco[32],
    float total_scale,
    int g,
    bf16_t* __restrict__ gO_row)
{
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        uint32_t c0 = static_cast<uint32_t>(float2bf16_rn(acco[ni * 2][0] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_rn(acco[ni * 2 + 1][0] * total_scale)) << 16);
        uint32_t c1 = static_cast<uint32_t>(float2bf16_rn(acco[ni * 2][1] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_rn(acco[ni * 2 + 1][1] * total_scale)) << 16);
        uint32_t c2 = static_cast<uint32_t>(float2bf16_rn(acco[ni * 2][2] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_rn(acco[ni * 2 + 1][2] * total_scale)) << 16);
        uint32_t c3 = static_cast<uint32_t>(float2bf16_rn(acco[ni * 2][3] * total_scale)) |
                     (static_cast<uint32_t>(float2bf16_rn(acco[ni * 2 + 1][3] * total_scale)) << 16);

        uint32_t t0 = (g & 1) ? c0 : c1;
        uint32_t t1 = (g & 1) ? c2 : c3;
        uint32_t p0 = __shfl_xor(t0, 16, 64);
        uint32_t p1 = __shfl_xor(t1, 16, 64);
        uint32_t m0 = (g & 1) ? p0 : c0;
        uint32_t m1 = (g & 1) ? c1 : p0;
        uint32_t m2 = (g & 1) ? p1 : c2;
        uint32_t m3 = (g & 1) ? c3 : p1;

        uint32_t s_a = (g & 2) ? m0 : m2;
        uint32_t s_b = (g & 2) ? m1 : m3;
        uint32_t q_a = __shfl_xor(s_a, 32, 64);
        uint32_t q_b = __shfl_xor(s_b, 32, 64);
        u32x4_t out128;
        if ((g & 2) == 0) {
            out128[0] = m0; out128[1] = m1; out128[2] = q_a; out128[3] = q_b;
        } else {
            out128[0] = q_a; out128[1] = q_b; out128[2] = m2; out128[3] = m3;
        }
        *reinterpret_cast<u32x4_t*>(gO_row + ni * 32 + g * 8) = out128;
    }
}

template <bool Fnuz, bool SplitK, bool FuseQRoPE = false, bool FuseWoaOut = false, typename PosT = int32_t>
__global__ void __launch_bounds__(256, 3)
sparse_mla_fp8_decode_kernel(
    const bf16_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ swa_cache_ptr,
    const int32_t* __restrict__ swa_idx_ptr,
    const int32_t* __restrict__ swa_tkl_ptr,
    int swa_num_pages, int swa_page_size, int swa_page_shift, int64_t swa_page_stride,
    int swa_topk, int swa_idx_stride,
    const uint8_t* __restrict__ extra_cache_ptr,
    const int32_t* __restrict__ extra_idx_ptr,
    const int32_t* __restrict__ extra_tkl_ptr,
    int extra_num_pages, int extra_page_size, int extra_page_shift, int64_t extra_page_stride,
    int extra_topk, int extra_idx_stride,
    const float* __restrict__ attn_sink_ptr,
    void* __restrict__ out_ptr,
    float* __restrict__ lse_ptr,
    int s_q, int h_q, int stride_q_s, int stride_q_h,
    float sm_scale_log2, int num_splits,
    const float* __restrict__ freqs_real_ptr = nullptr,
    const PosT* __restrict__ positions_ptr = nullptr,
    int64_t stride_fr = 0,
    int woa_pitch = 4096)
{
    __shared__ bf16_t kv_lds[16 * 512];
    const int tidx = threadIdx.x;
    const int bidh = blockIdx.x;
    const int s_q_idx = blockIdx.y;
    const int split_idx = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int warp_idx = __builtin_amdgcn_readfirstlane(tidx >> 6);
    const int lane_idx = tidx & 63;
    const int g = lane_idx >> 4;
    const int row_m = lane_idx & 15;
    const int head_idx = bidh * 64 + warp_idx * 16 + row_m;

    int swa_len = swa_tkl_ptr ? __ldg(swa_tkl_ptr + s_q_idx) : swa_topk;
    if (swa_len < 0) swa_len = 0;
    if (swa_len > swa_topk) swa_len = swa_topk;
    const int swa_blocks = (swa_len + 15) >> 4;

    int extra_len = 0;
    if (extra_cache_ptr != nullptr && extra_idx_ptr != nullptr) {
        extra_len = extra_tkl_ptr ? __ldg(extra_tkl_ptr + s_q_idx) : extra_topk;
        if (extra_len < 0) extra_len = 0;
        if (extra_len > extra_topk) extra_len = extra_topk;
    }
    const int extra_blocks = (extra_len + 15) >> 4;
    const int total_blocks = swa_blocks + extra_blocks;

    int b_start = 0;
    int b_end = total_blocks;
    if constexpr (SplitK) {
        const int blocks_per_split = (total_blocks + num_splits - 1) / num_splits;
        b_start = split_idx * blocks_per_split;
        b_end = b_start + blocks_per_split;
        if (b_end > total_blocks) b_end = total_blocks;
        if (b_start >= b_end) {
            if (g == 0) {
                lse_ptr[(static_cast<int64_t>(split_idx) * s_q + s_q_idx) * h_q + head_idx] = -INFINITY;
            }
            return;
        }
    }

    const bf16_t* gQ = q_ptr + static_cast<int64_t>(s_q_idx) * stride_q_s + static_cast<int64_t>(bidh * 64) * stride_q_h;
    struct PtrWrapper { uint32_t lo; uint32_t hi; };
    PtrWrapper pq;
    *reinterpret_cast<uint64_t*>(&pq) = reinterpret_cast<uint64_t>(gQ);
    pq.hi |= (static_cast<uint32_t>(stride_q_h * 2) << 16);
    pq.hi |= 0x40000000u;
    u32x4_t desc_q = {pq.lo, pq.hi, 64u, 0x00020000u};

    Bf16x8 q_reg[16];
    const int q_row = warp_idx * 16 + row_m;
    const int q_col_base = g * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i].v8 = reinterpret_cast<bf16x8_t>(
            __builtin_amdgcn_buffer_load_dwordx4(desc_q, q_row, q_col_base + i * 64, false, false));
    }
    int64_t pos = 0;
    if constexpr (FuseQRoPE || FuseWoaOut) {
        pos = static_cast<int64_t>(__ldg(positions_ptr + s_q_idx));
    }
    if constexpr (FuseQRoPE) {
        const float4* fr = reinterpret_cast<const float4*>(freqs_real_ptr + pos * stride_fr);
        apply_fwd_rope_bf16x8(q_reg[14], __ldg(fr + g * 2), __ldg(fr + g * 2 + 1));
        apply_fwd_rope_bf16x8(q_reg[15], __ldg(fr + 8 + g * 2), __ldg(fr + 8 + g * 2 + 1));
    }

    f32x4_t acco[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acco[i] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_shift = -INFINITY, true_max_log2 = -INFINITY, row_sum = 0.0f;

    const int load_r = lane_idx >> 2;
    const int load_c_phys = lane_idx & 3;
    const int load_c_log = load_c_phys ^ ((load_r >> 1) & 3);
    const int k_read_c_phys = g ^ ((row_m >> 1) & 3);
    const bf16_t* k_lds_read_base = kv_lds + row_m * 32 + k_read_c_phys * 8;
    const int v_read_r = lane_idx >> 2;
    const int v_read_c_phys = (lane_idx & 3) ^ ((v_read_r >> 1) & 3);
    __attribute__((address_space(3))) __fp16* v_lds_read_ptr =
        (__attribute__((address_space(3))) __fp16*)(
            static_cast<uintptr_t>(reinterpret_cast<size_t>(kv_lds + v_read_r * 32 + v_read_c_phys * 8)));

    const int32_t* gSwaIdx = swa_idx_ptr + static_cast<int64_t>(s_q_idx) * swa_idx_stride;
    const int32_t* gExtraIdx = extra_idx_ptr ? (extra_idx_ptr + static_cast<int64_t>(s_q_idx) * extra_idx_stride) : nullptr;
    const int swa_max_tok = swa_num_pages * swa_page_size;
    const int extra_max_tok = extra_num_pages * extra_page_size;

    int next_raw = -1;
    if (b_start < b_end && lane_idx < 16) {
        if (b_start < swa_blocks) {
            const int offs = b_start * 16 + lane_idx;
            if (offs < swa_len) next_raw = __ldg(gSwaIdx + offs);
        } else {
            const int offs = (b_start - swa_blocks) * 16 + lane_idx;
            if (offs < extra_len) next_raw = __ldg(gExtraIdx + offs);
        }
    }

    for (int b = b_start; b < b_end; ++b) {
        const bool is_extra = (b >= swa_blocks);
        const uint8_t* cache_ptr = is_extra ? extra_cache_ptr : swa_cache_ptr;
        const int page_size = is_extra ? extra_page_size : swa_page_size;
        const int page_shift = is_extra ? extra_page_shift : swa_page_shift;
        const int64_t page_stride = is_extra ? extra_page_stride : swa_page_stride;
        const int max_tok = is_extra ? extra_max_tok : swa_max_tok;

        const int raw = next_raw;
        const bool ok = (raw >= 0 && raw < max_tok);
        const uint32_t cur_valid_mask = static_cast<uint32_t>(__ballot(ok)) & 0xFFFFu;
        const int row_idx = __shfl(ok ? raw : -1, load_r, 64);

        load_v4_fp8_tile_to_lds<Fnuz>(
            cache_ptr, page_size, page_shift, page_stride,
            row_idx, warp_idx, lane_idx, load_c_log, kv_lds);

        next_raw = -1;
        if (b + 1 < b_end && lane_idx < 16) {
            const int nb = b + 1;
            if (nb < swa_blocks) {
                const int offs = nb * 16 + lane_idx;
                if (offs < swa_len) next_raw = __ldg(gSwaIdx + offs);
            } else {
                const int offs = (nb - swa_blocks) * 16 + lane_idx;
                if (offs < extra_len) next_raw = __ldg(gExtraIdx + offs);
            }
        }

        __syncthreads();

        f32x4_t acc0 = qk_dot_16_4acc(q_reg, k_lds_read_base);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] = ((cur_valid_mask >> (g + 4 * e)) & 1u) ? (acc0[e] * sm_scale_log2) : -INFINITY;
        }
        float local_max_log2 = fmaxf(fmaxf(acc0[0], acc0[1]), fmaxf(acc0[2], acc0[3]));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 32, 64));
        local_max_log2 = fmaxf(local_max_log2, __shfl_xor(local_max_log2, 16, 64));
        lazy_update_and_rescale(local_max_log2, m_shift, true_max_log2, row_sum, acco);

        const float shift_safe = (m_shift == -INFINITY) ? 0.0f : m_shift;
        float s0[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) s0[e] = __builtin_amdgcn_exp2f(acc0[e] - shift_safe);
        row_sum += (s0[0] + s0[1]) + (s0[2] + s0[3]);
        bf16x4_t p0 = transpose_4x4_bf16_c_to_a(
            float2bf16_bits(s0[0]), float2bf16_bits(s0[1]),
            float2bf16_bits(s0[2]), float2bf16_bits(s0[3]), g);

        #define PV16_STEP_FP8(D_IDX) { \
            Bf16x8 v0; \
            v0.v8 = __builtin_amdgcn_ds_read_m32x16f16_alt(v_lds_read_ptr, (D_IDX) * 1024); \
            acco[(D_IDX) * 2]     = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[0], acco[(D_IDX) * 2]); \
            acco[(D_IDX) * 2 + 1] = __builtin_amdgcn_mmac_f32_16x16x16bf16(p0, v0.v4[1], acco[(D_IDX) * 2 + 1]); \
        }
        PV16_STEP_FP8(0);  PV16_STEP_FP8(1);  PV16_STEP_FP8(2);  PV16_STEP_FP8(3);
        PV16_STEP_FP8(4);  PV16_STEP_FP8(5);  PV16_STEP_FP8(6);  PV16_STEP_FP8(7);
        PV16_STEP_FP8(8);  PV16_STEP_FP8(9);  PV16_STEP_FP8(10); PV16_STEP_FP8(11);
        PV16_STEP_FP8(12); PV16_STEP_FP8(13); PV16_STEP_FP8(14); PV16_STEP_FP8(15);
        #undef PV16_STEP_FP8

        if (b + 1 < b_end) {
            __syncthreads();
        }
    }

    row_sum += __shfl_xor(row_sum, 32, 64);
    row_sum += __shfl_xor(row_sum, 16, 64);
    const bool bad_sum = (row_sum == 0.0f || row_sum != row_sum || m_shift == -INFINITY);
    const float inv_sum = bad_sum ? 0.0f : (1.0f / row_sum);
    const float inv_log2e = 1.0f / LOG2E_F;
    const float lse_val = bad_sum ? (SplitK ? -INFINITY : INFINITY) : (m_shift * inv_log2e + __logf(row_sum));

    if constexpr (SplitK) {
        const int64_t base_head = (static_cast<int64_t>(split_idx) * s_q + s_q_idx) * h_q + head_idx;
        if (g == 0) lse_ptr[base_head] = lse_val;
        if (!bad_sum) {
            store_acco_bf16_row(acco, inv_sum, g, reinterpret_cast<bf16_t*>(out_ptr) + base_head * 512);
        }
    } else {
        float total_scale = bad_sum ? 0.0f : inv_sum;
        if (attn_sink_ptr && !bad_sum) {
            float sink_val = __ldg(attn_sink_ptr + head_idx);
            if (is_pos_inf(sink_val)) total_scale = 0.0f;
            else if (!is_pos_inf(lse_val)) {
                float sink_delta = (lse_val - sink_val) * LOG2E_F;
                float e = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                total_scale *= (sink_delta >= 0.0f ? 1.0f : e) / (1.0f + e);
            }
        }
        if constexpr (FuseWoaOut) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                acco[i].x *= total_scale; acco[i].y *= total_scale;
                acco[i].z *= total_scale; acco[i].w *= total_scale;
            }
            const float2* fr_f2 = reinterpret_cast<const float2*>(freqs_real_ptr + pos * stride_fr);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f14 = __ldg(fr_f2 + k * 4 + g);
                float x0 = acco[28][k], x1 = acco[29][k];
                acco[28][k] = x0 * f14.x + x1 * f14.y;
                acco[29][k] = x1 * f14.x - x0 * f14.y;
                float2 f15 = __ldg(fr_f2 + 16 + k * 4 + g);
                float y0 = acco[30][k], y1 = acco[31][k];
                acco[30][k] = y0 * f15.x + y1 * f15.y;
                acco[31][k] = y1 * f15.x - y0 * f15.y;
            }
            float row_max = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                row_max = fmaxf(row_max, fmaxf(fabsf(acco[i].x), fabsf(acco[i].y)));
                row_max = fmaxf(row_max, fmaxf(fabsf(acco[i].z), fabsf(acco[i].w)));
            }
            row_max = fmaxf(row_max, __shfl_xor(row_max, 1, 64));
            row_max = fmaxf(row_max, __shfl_xor(row_max, 2, 64));
            row_max = fmaxf(row_max, __shfl_xor(row_max, 4, 64));
            row_max = fmaxf(row_max, __shfl_xor(row_max, 16, 64));
            row_max = fmaxf(row_max, __shfl_xor(row_max, 32, 64));
            const float row_absmax = fmaxf(row_max, 1.0e-10f);
            const int grp = warp_idx * 2 + (row_m >> 3);
            const int local_h = row_m & 7;
            const int64_t out_row_idx = static_cast<int64_t>(s_q_idx) * 8 + grp;
            if (local_h == 0 && g == 0) lse_ptr[out_row_idx] = row_absmax / 127.0f;
            const float inv_scale = 127.0f / row_absmax;
            int8_t* dst_head = reinterpret_cast<int8_t*>(out_ptr) + out_row_idx * woa_pitch + local_h * 512;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                uint32_t p0 = quant_f32_to_u8(acco[ni * 2][0], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][0], inv_scale) << 8);
                uint32_t p1 = quant_f32_to_u8(acco[ni * 2][1], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][1], inv_scale) << 8);
                uint32_t p2 = quant_f32_to_u8(acco[ni * 2][2], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][2], inv_scale) << 8);
                uint32_t p3 = quant_f32_to_u8(acco[ni * 2][3], inv_scale) | (quant_f32_to_u8(acco[ni * 2 + 1][3], inv_scale) << 8);
                uint32_t send16 = ((g & 1) ? p0 : p1) | (((g & 1) ? p2 : p3) << 16);
                uint32_t recv16 = __shfl_xor(send16, 16, 64);
                uint32_t r0 = recv16 & 0xFFFFu, r1 = recv16 >> 16;
                uint32_t w01 = (g & 1) ? (r0 | (p1 << 16)) : (p0 | (r0 << 16));
                uint32_t w23 = (g & 1) ? (r1 | (p3 << 16)) : (p2 | (r1 << 16));
                uint32_t recv32 = __shfl_xor((g & 2) ? w01 : w23, 32, 64);
                u32x2_t out8 = ((g & 2) == 0) ? u32x2_t{w01, recv32} : u32x2_t{recv32, w23};
                *reinterpret_cast<u32x2_t*>(dst_head + ni * 32 + g * 8) = out8;
            }
        } else {
            bf16_t* gO_row = reinterpret_cast<bf16_t*>(out_ptr) + (static_cast<int64_t>(s_q_idx) * h_q + head_idx) * 512;
            store_acco_bf16_row(acco, total_scale, g, gO_row);
        }
    }
}

__global__ void __launch_bounds__(256)
sparse_mla_splitk_combine_bf16_kernel(
    const bf16_t* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    const float* __restrict__ attn_sink_ptr,
    bf16_t* __restrict__ out_ptr,
    int s_q, int h_q, int num_splits)
{
    const int s_q_idx = blockIdx.x;
    const int wave_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int head_idx = blockIdx.y * 4 + wave_id;
    if (head_idx >= h_q) return;

    const int64_t qh = static_cast<int64_t>(s_q_idx) * h_q + head_idx;
    const int64_t split_stride_qh = static_cast<int64_t>(s_q) * h_q;

    float max_lse = -INFINITY;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_lse[sp * split_stride_qh + qh];
        if (ls > max_lse) max_lse = ls;
    }

    bf16_t* gO_row = out_ptr + qh * 512;
    if (max_lse == -INFINITY) {
        u32x4_t z = {0u, 0u, 0u, 0u};
        *reinterpret_cast<u32x4_t*>(gO_row + lane * 8) = z;
        return;
    }

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
    float sum_w = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_lse[sp * split_stride_qh + qh];
        if (ls > -INFINITY) {
            const float w = __builtin_amdgcn_exp2f((ls - max_lse) * LOG2E_F);
            sum_w += w;
            const u32x4_t v = *reinterpret_cast<const u32x4_t*>(
                partial_o + (sp * split_stride_qh + qh) * 512 + lane * 8);
            acc0 += w * bf16_bits_to_float(static_cast<uint16_t>(v[0] & 0xFFFFu));
            acc1 += w * bf16_bits_to_float(static_cast<uint16_t>(v[0] >> 16));
            acc2 += w * bf16_bits_to_float(static_cast<uint16_t>(v[1] & 0xFFFFu));
            acc3 += w * bf16_bits_to_float(static_cast<uint16_t>(v[1] >> 16));
            acc4 += w * bf16_bits_to_float(static_cast<uint16_t>(v[2] & 0xFFFFu));
            acc5 += w * bf16_bits_to_float(static_cast<uint16_t>(v[2] >> 16));
            acc6 += w * bf16_bits_to_float(static_cast<uint16_t>(v[3] & 0xFFFFu));
            acc7 += w * bf16_bits_to_float(static_cast<uint16_t>(v[3] >> 16));
        }
    }

    float total_scale = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    const float total_lse = max_lse + __logf(sum_w);
    if (attn_sink_ptr && sum_w > 0.0f) {
        float sink_val = __ldg(attn_sink_ptr + head_idx);
        if (is_pos_inf(sink_val)) total_scale = 0.0f;
        else if (!is_pos_inf(total_lse)) {
            float sink_delta = (total_lse - sink_val) * LOG2E_F;
            float e = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
            total_scale *= (sink_delta >= 0.0f ? 1.0f : e) / (1.0f + e);
        }
    }

    u32x4_t out128;
    out128[0] = static_cast<uint32_t>(float2bf16_rn(acc0 * total_scale)) |
               (static_cast<uint32_t>(float2bf16_rn(acc1 * total_scale)) << 16);
    out128[1] = static_cast<uint32_t>(float2bf16_rn(acc2 * total_scale)) |
               (static_cast<uint32_t>(float2bf16_rn(acc3 * total_scale)) << 16);
    out128[2] = static_cast<uint32_t>(float2bf16_rn(acc4 * total_scale)) |
               (static_cast<uint32_t>(float2bf16_rn(acc5 * total_scale)) << 16);
    out128[3] = static_cast<uint32_t>(float2bf16_rn(acc6 * total_scale)) |
               (static_cast<uint32_t>(float2bf16_rn(acc7 * total_scale)) << 16);
    *reinterpret_cast<u32x4_t*>(gO_row + lane * 8) = out128;
}

at::Tensor fp8_decode(
    const at::Tensor &q,
    const at::Tensor &swa_k_cache,
    const at::Tensor &swa_indices,
    const std::optional<at::Tensor> &swa_topk_length,
    const std::optional<at::Tensor> &extra_k_cache,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    float sm_scale,
    const std::optional<at::Tensor> &attn_sink,
    bool fp8_fnuz,
    int split_k,
    const std::optional<at::Tensor> &partial_o_buf,
    const std::optional<at::Tensor> &partial_lse_buf)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3, "q must be CUDA BF16 [s_q, h_q, 512]");
    TORCH_CHECK((q.size(1) % 64) == 0 && q.size(1) > 0 && q.size(2) == 512 && q.stride(2) == 1, "q must be [s_q, 64*k, 512]");
    TORCH_CHECK(swa_k_cache.is_cuda() && swa_k_cache.element_size() == 1 && swa_k_cache.dim() == 4 &&
                swa_k_cache.size(2) == 1 && swa_k_cache.size(3) == 584 &&
                swa_k_cache.stride(3) == 1 && swa_k_cache.stride(2) == 584 && swa_k_cache.stride(1) == 584,
                "swa_k_cache must be 1-byte [num_pages, page_size, 1, 584] with contiguous inner dims");
    TORCH_CHECK(swa_indices.is_cuda() && swa_indices.scalar_type() == at::kInt &&
                (swa_indices.dim() == 2 || (swa_indices.dim() == 3 && swa_indices.size(1) == 1)) &&
                swa_indices.size(0) == q.size(0) && swa_indices.stride(-1) == 1,
                "swa_indices must be int32 [s_q, (1,) swa_topk]");

    at::DeviceGuard guard(q.device());
    const int s_q = static_cast<int>(q.size(0));
    const int h_q = static_cast<int>(q.size(1));
    at::Tensor out = torch::empty({s_q, h_q, 512}, q.options());
    if (s_q == 0) return out;

    const int swa_num_pages = static_cast<int>(swa_k_cache.size(0));
    const int swa_page_size = static_cast<int>(swa_k_cache.size(1));
    const int swa_page_shift = ((swa_page_size & (swa_page_size - 1)) == 0) ? __builtin_ctz(swa_page_size) : -1;
    const int64_t swa_page_stride = swa_k_cache.stride(0);
    const int swa_topk = static_cast<int>(swa_indices.size(-1));
    const int swa_idx_stride = static_cast<int>(swa_indices.stride(0));
    const int32_t* swa_tkl_ptr = nullptr;
    if (swa_topk_length.has_value()) {
        TORCH_CHECK(swa_topk_length->is_cuda() && swa_topk_length->scalar_type() == at::kInt &&
                    swa_topk_length->numel() >= s_q && swa_topk_length->is_contiguous(), "swa_topk_length invalid");
        swa_tkl_ptr = swa_topk_length->data_ptr<int32_t>();
    }

    const uint8_t* extra_cache_ptr = nullptr;
    const int32_t* extra_idx_ptr = nullptr;
    const int32_t* extra_tkl_ptr = nullptr;
    int extra_num_pages = 0, extra_page_size = 1, extra_page_shift = 0, extra_topk = 0, extra_idx_stride = 0;
    int64_t extra_page_stride = 0;
    if (extra_k_cache.has_value() && extra_indices.has_value()) {
        TORCH_CHECK(extra_k_cache->is_cuda() && extra_k_cache->element_size() == 1 && extra_k_cache->dim() == 4 &&
                    extra_k_cache->size(2) == 1 && extra_k_cache->size(3) == 584 &&
                    extra_k_cache->stride(3) == 1 && extra_k_cache->stride(2) == 584 && extra_k_cache->stride(1) == 584,
                    "extra_k_cache invalid");
        TORCH_CHECK(extra_indices->is_cuda() && extra_indices->scalar_type() == at::kInt &&
                    (extra_indices->dim() == 2 || (extra_indices->dim() == 3 && extra_indices->size(1) == 1)) &&
                    extra_indices->size(0) == s_q && extra_indices->stride(-1) == 1,
                    "extra_indices invalid");
        extra_cache_ptr = reinterpret_cast<const uint8_t*>(extra_k_cache->data_ptr());
        extra_idx_ptr = extra_indices->data_ptr<int32_t>();
        extra_num_pages = static_cast<int>(extra_k_cache->size(0));
        extra_page_size = static_cast<int>(extra_k_cache->size(1));
        extra_page_shift = ((extra_page_size & (extra_page_size - 1)) == 0) ? __builtin_ctz(extra_page_size) : -1;
        extra_page_stride = extra_k_cache->stride(0);
        extra_topk = static_cast<int>(extra_indices->size(-1));
        extra_idx_stride = static_cast<int>(extra_indices->stride(0));
        if (extra_topk_length.has_value()) {
            TORCH_CHECK(extra_topk_length->is_cuda() && extra_topk_length->scalar_type() == at::kInt &&
                        extra_topk_length->numel() >= s_q && extra_topk_length->is_contiguous(), "extra_topk_length invalid");
            extra_tkl_ptr = extra_topk_length->data_ptr<int32_t>();
        }
    }

    const float* sink_ptr = nullptr;
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->scalar_type() == at::kFloat &&
                    attn_sink->numel() >= h_q && attn_sink->is_contiguous(), "attn_sink invalid");
        sink_ptr = attn_sink->data_ptr<float>();
    }

    if (split_k <= 0) {
        const int base_ctas = (h_q / 64) * s_q;
        if (extra_cache_ptr == nullptr) {
            split_k = (base_ctas >= 48) ? 1 : ((base_ctas >= 32) ? 2 : std::min(4, std::max(1, 240 / base_ctas)));
        } else {
            const int max_sk = std::max(1, (swa_topk + extra_topk + 63) / 64);
            split_k = std::min(std::min(max_sk, 10), std::max(1, 240 / base_ctas));
        }
    }
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    auto launch = [&](auto fnuz_tag, auto split_tag) {
        constexpr bool FN = decltype(fnuz_tag)::value;
        constexpr bool SP = decltype(split_tag)::value;
        if constexpr (!SP) {
            dim3 grid(h_q / 64, s_q, 1);
            dim3 block(256, 1, 1);
            sparse_mla_fp8_decode_kernel<FN, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(q.data_ptr()),
                reinterpret_cast<const uint8_t*>(swa_k_cache.data_ptr()),
                swa_indices.data_ptr<int32_t>(), swa_tkl_ptr,
                swa_num_pages, swa_page_size, swa_page_shift, swa_page_stride,
                swa_topk, swa_idx_stride,
                extra_cache_ptr, extra_idx_ptr, extra_tkl_ptr,
                extra_num_pages, extra_page_size, extra_page_shift, extra_page_stride,
                extra_topk, extra_idx_stride,
                sink_ptr, out.data_ptr(), nullptr,
                s_q, h_q, static_cast<int>(q.stride(0)), static_cast<int>(q.stride(1)),
                sm_scale * LOG2E_F, 1);
        } else {
            const int64_t need_o = static_cast<int64_t>(split_k) * s_q * h_q * 512;
            const int64_t need_lse = static_cast<int64_t>(split_k) * s_q * h_q;
            at::Tensor partial_o = (partial_o_buf.has_value() && partial_o_buf->numel() >= need_o &&
                partial_o_buf->scalar_type() == at::kBFloat16 && partial_o_buf->is_contiguous())
                ? *partial_o_buf : torch::empty({split_k, s_q, h_q, 512}, q.options().dtype(at::kBFloat16));
            at::Tensor partial_lse = (partial_lse_buf.has_value() && partial_lse_buf->numel() >= need_lse &&
                partial_lse_buf->scalar_type() == at::kFloat && partial_lse_buf->is_contiguous())
                ? *partial_lse_buf : torch::empty({split_k, s_q, h_q}, q.options().dtype(at::kFloat));
            dim3 grid(h_q / 64, s_q, split_k);
            dim3 block(256, 1, 1);
            sparse_mla_fp8_decode_kernel<FN, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(q.data_ptr()),
                reinterpret_cast<const uint8_t*>(swa_k_cache.data_ptr()),
                swa_indices.data_ptr<int32_t>(), swa_tkl_ptr,
                swa_num_pages, swa_page_size, swa_page_shift, swa_page_stride,
                swa_topk, swa_idx_stride,
                extra_cache_ptr, extra_idx_ptr, extra_tkl_ptr,
                extra_num_pages, extra_page_size, extra_page_shift, extra_page_stride,
                extra_topk, extra_idx_stride,
                nullptr, partial_o.data_ptr(), partial_lse.data_ptr<float>(),
                s_q, h_q, static_cast<int>(q.stride(0)), static_cast<int>(q.stride(1)),
                sm_scale * LOG2E_F, split_k);
            dim3 cgrid(s_q, (h_q + 3) / 4, 1);
            dim3 cblock(256, 1, 1);
            sparse_mla_splitk_combine_bf16_kernel<<<cgrid, cblock, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(partial_o.data_ptr()), partial_lse.data_ptr<float>(),
                sink_ptr, reinterpret_cast<bf16_t*>(out.data_ptr()),
                s_q, h_q, split_k);
        }
    };

    if (split_k == 1) {
        if (fp8_fnuz) launch(std::true_type{}, std::false_type{});
        else          launch(std::false_type{}, std::false_type{});
    } else {
        if (fp8_fnuz) launch(std::true_type{}, std::true_type{});
        else          launch(std::false_type{}, std::true_type{});
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "sparse_mla_fp8_decode launch failed");
    return out;
}


template <typename T> struct PosTag { using type = T; };

template <typename PosT>
__global__ void __launch_bounds__(256)
sparse_mla_splitk_combine_woa_int8_kernel(
    const bf16_t* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    const float* __restrict__ attn_sink_ptr,
    const float* __restrict__ freqs_real_ptr,
    const PosT* __restrict__ positions_ptr,
    int8_t* __restrict__ q_out_ptr,
    float* __restrict__ xs_out_ptr,
    int s_q, int h_q, int num_splits,
    int64_t stride_fr, int woa_pitch)
{
    __shared__ float s_gmax[4];
    const int s_q_idx = blockIdx.x;
    const int grp = blockIdx.y;
    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int64_t split_stride_qh = static_cast<int64_t>(s_q) * h_q;

    float4 f0 = make_float4(1.f, 0.f, 1.f, 0.f);
    float4 f1 = make_float4(1.f, 0.f, 1.f, 0.f);
    if (lane >= 56) {
        const int64_t pos = static_cast<int64_t>(__ldg(positions_ptr + s_q_idx));
        const float4* fr4 = reinterpret_cast<const float4*>(freqs_real_ptr + pos * stride_fr + (lane - 56) * 8);
        f0 = __ldg(fr4);
        f1 = __ldg(fr4 + 1);
    }

    float v[2][8];
    float mx = 0.0f;
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        const int local_h = wave * 2 + hi;
        const int head_idx = grp * 8 + local_h;
        const int64_t qh = static_cast<int64_t>(s_q_idx) * h_q + head_idx;

        float max_lse = -INFINITY;
        for (int sp = 0; sp < num_splits; ++sp) {
            const float ls = partial_lse[sp * split_stride_qh + qh];
            if (ls > max_lse) max_lse = ls;
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) v[hi][i] = 0.0f;

        if (max_lse > -INFINITY) {
            float sum_w = 0.0f;
            for (int sp = 0; sp < num_splits; ++sp) {
                const float ls = partial_lse[sp * split_stride_qh + qh];
                if (ls > -INFINITY) {
                    const float w = __builtin_amdgcn_exp2f((ls - max_lse) * LOG2E_F);
                    sum_w += w;
                    const u32x4_t raw = *reinterpret_cast<const u32x4_t*>(
                        partial_o + (sp * split_stride_qh + qh) * 512 + lane * 8);
                    v[hi][0] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[0] & 0xFFFFu));
                    v[hi][1] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[0] >> 16));
                    v[hi][2] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[1] & 0xFFFFu));
                    v[hi][3] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[1] >> 16));
                    v[hi][4] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[2] & 0xFFFFu));
                    v[hi][5] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[2] >> 16));
                    v[hi][6] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[3] & 0xFFFFu));
                    v[hi][7] += w * bf16_bits_to_float(static_cast<uint16_t>(raw[3] >> 16));
                }
            }
            float total_scale = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            const float total_lse = max_lse + __logf(sum_w);
            if (attn_sink_ptr && sum_w > 0.0f) {
                float sink_val = __ldg(attn_sink_ptr + head_idx);
                if (is_pos_inf(sink_val)) total_scale = 0.0f;
                else if (!is_pos_inf(total_lse)) {
                    float sink_delta = (total_lse - sink_val) * LOG2E_F;
                    float e = __builtin_amdgcn_exp2f(-fabsf(sink_delta));
                    total_scale *= (sink_delta >= 0.0f ? 1.0f : e) / (1.0f + e);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[hi][i] *= total_scale;

            if (lane >= 56) {
                auto inv_rot = [](float& a, float& b, float c, float s) {
                    float na = a * c + b * s;
                    float nb = b * c - a * s;
                    a = na; b = nb;
                };
                inv_rot(v[hi][0], v[hi][1], f0.x, f0.y);
                inv_rot(v[hi][2], v[hi][3], f0.z, f0.w);
                inv_rot(v[hi][4], v[hi][5], f1.x, f1.y);
                inv_rot(v[hi][6], v[hi][7], f1.z, f1.w);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[hi][i]));
    }

    #pragma unroll
    for (int mask = 32; mask > 0; mask >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, mask, 64));
    }
    if (lane == 0) s_gmax[wave] = mx;
    __syncthreads();

    const float gmax = fmaxf(fmaxf(s_gmax[0], s_gmax[1]), fmaxf(s_gmax[2], s_gmax[3]));
    const float row_absmax = fmaxf(gmax, 1.0e-10f);
    const int64_t out_row_idx = static_cast<int64_t>(s_q_idx) * 8 + grp;
    if (wave == 0 && lane == 0) xs_out_ptr[out_row_idx] = row_absmax / 127.0f;
    const float inv_scale = 127.0f / row_absmax;

    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        const int local_h = wave * 2 + hi;
        uint32_t w0 = quant_f32_to_u8(v[hi][0], inv_scale)
                    | (quant_f32_to_u8(v[hi][1], inv_scale) << 8)
                    | (quant_f32_to_u8(v[hi][2], inv_scale) << 16)
                    | (quant_f32_to_u8(v[hi][3], inv_scale) << 24);
        uint32_t w1 = quant_f32_to_u8(v[hi][4], inv_scale)
                    | (quant_f32_to_u8(v[hi][5], inv_scale) << 8)
                    | (quant_f32_to_u8(v[hi][6], inv_scale) << 16)
                    | (quant_f32_to_u8(v[hi][7], inv_scale) << 24);
        int8_t* dst = q_out_ptr + out_row_idx * woa_pitch + local_h * 512 + lane * 8;
        *reinterpret_cast<u32x2_t*>(dst) = u32x2_t{w0, w1};
    }
}

std::pair<at::Tensor, at::Tensor> fp8_decode_woa_int8(
    const at::Tensor &q,
    const at::Tensor &swa_k_cache,
    const at::Tensor &swa_indices,
    const std::optional<at::Tensor> &swa_topk_length,
    const std::optional<at::Tensor> &extra_k_cache,
    const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length,
    float sm_scale,
    const std::optional<at::Tensor> &attn_sink,
    const at::Tensor &freqs_real,
    const at::Tensor &positions,
    int woa_pitch,
    bool fp8_fnuz,
    int split_k,
    const std::optional<at::Tensor> &partial_o_buf,
    const std::optional<at::Tensor> &partial_lse_buf)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3, "q must be CUDA BF16 [s_q, 64, 512]");
    TORCH_CHECK(q.size(1) == 64 && q.size(2) == 512 && q.stride(2) == 1, "fp8_decode_woa_int8 requires h_q == 64, d == 512");
    TORCH_CHECK(woa_pitch >= 4096 && (woa_pitch % 8) == 0, "woa_pitch must be >= 4096 and multiple of 8");
    TORCH_CHECK(freqs_real.is_cuda() && freqs_real.scalar_type() == at::kFloat && freqs_real.dim() == 2 &&
                freqs_real.size(1) == 64 && freqs_real.stride(1) == 1, "freqs_real must be fp32 [max_pos, 64]");
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 &&
                positions.size(0) >= q.size(0) && (positions.scalar_type() == at::kInt || positions.scalar_type() == at::kLong),
                "positions must be int32/int64 [s_q]");
    TORCH_CHECK(swa_k_cache.is_cuda() && swa_k_cache.element_size() == 1 && swa_k_cache.dim() == 4 &&
                swa_k_cache.size(2) == 1 && swa_k_cache.size(3) == 584 &&
                swa_k_cache.stride(3) == 1 && swa_k_cache.stride(2) == 584 && swa_k_cache.stride(1) == 584,
                "swa_k_cache invalid");
    TORCH_CHECK(swa_indices.is_cuda() && swa_indices.scalar_type() == at::kInt &&
                (swa_indices.dim() == 2 || (swa_indices.dim() == 3 && swa_indices.size(1) == 1)) &&
                swa_indices.size(0) == q.size(0) && swa_indices.stride(-1) == 1, "swa_indices invalid");

    at::DeviceGuard guard(q.device());
    const int s_q = static_cast<int>(q.size(0));
    const int h_q = 64;
    at::Tensor qstorage = torch::empty({s_q, 8, woa_pitch}, q.options().dtype(at::kChar));
    at::Tensor xs = torch::empty({s_q, 8, 1}, q.options().dtype(at::kFloat));
    if (s_q == 0) return {qstorage.slice(2, 0, 4096), xs};

    const int swa_num_pages = static_cast<int>(swa_k_cache.size(0));
    const int swa_page_size = static_cast<int>(swa_k_cache.size(1));
    const int swa_page_shift = ((swa_page_size & (swa_page_size - 1)) == 0) ? __builtin_ctz(swa_page_size) : -1;
    const int64_t swa_page_stride = swa_k_cache.stride(0);
    const int swa_topk = static_cast<int>(swa_indices.size(-1));
    const int swa_idx_stride = static_cast<int>(swa_indices.stride(0));
    const int32_t* swa_tkl_ptr = nullptr;
    if (swa_topk_length.has_value()) {
        TORCH_CHECK(swa_topk_length->is_cuda() && swa_topk_length->scalar_type() == at::kInt &&
                    swa_topk_length->numel() >= s_q && swa_topk_length->is_contiguous(), "swa_topk_length invalid");
        swa_tkl_ptr = swa_topk_length->data_ptr<int32_t>();
    }

    const uint8_t* extra_cache_ptr = nullptr;
    const int32_t* extra_idx_ptr = nullptr;
    const int32_t* extra_tkl_ptr = nullptr;
    int extra_num_pages = 0, extra_page_size = 1, extra_page_shift = 0, extra_topk = 0, extra_idx_stride = 0;
    int64_t extra_page_stride = 0;
    if (extra_k_cache.has_value() && extra_indices.has_value()) {
        TORCH_CHECK(extra_k_cache->is_cuda() && extra_k_cache->element_size() == 1 && extra_k_cache->dim() == 4 &&
                    extra_k_cache->size(2) == 1 && extra_k_cache->size(3) == 584 &&
                    extra_k_cache->stride(3) == 1 && extra_k_cache->stride(2) == 584 && extra_k_cache->stride(1) == 584,
                    "extra_k_cache invalid");
        TORCH_CHECK(extra_indices->is_cuda() && extra_indices->scalar_type() == at::kInt &&
                    (extra_indices->dim() == 2 || (extra_indices->dim() == 3 && extra_indices->size(1) == 1)) &&
                    extra_indices->size(0) == s_q && extra_indices->stride(-1) == 1, "extra_indices invalid");
        extra_cache_ptr = reinterpret_cast<const uint8_t*>(extra_k_cache->data_ptr());
        extra_idx_ptr = extra_indices->data_ptr<int32_t>();
        extra_num_pages = static_cast<int>(extra_k_cache->size(0));
        extra_page_size = static_cast<int>(extra_k_cache->size(1));
        extra_page_shift = ((extra_page_size & (extra_page_size - 1)) == 0) ? __builtin_ctz(extra_page_size) : -1;
        extra_page_stride = extra_k_cache->stride(0);
        extra_topk = static_cast<int>(extra_indices->size(-1));
        extra_idx_stride = static_cast<int>(extra_indices->stride(0));
        if (extra_topk_length.has_value()) {
            TORCH_CHECK(extra_topk_length->is_cuda() && extra_topk_length->scalar_type() == at::kInt &&
                        extra_topk_length->numel() >= s_q && extra_topk_length->is_contiguous(), "extra_topk_length invalid");
            extra_tkl_ptr = extra_topk_length->data_ptr<int32_t>();
        }
    }

    const float* sink_ptr = nullptr;
    if (attn_sink.has_value()) {
        TORCH_CHECK(attn_sink->is_cuda() && attn_sink->scalar_type() == at::kFloat &&
                    attn_sink->numel() >= h_q && attn_sink->is_contiguous(), "attn_sink invalid");
        sink_ptr = attn_sink->data_ptr<float>();
    }

    if (split_k <= 0) {
        const int base_ctas = s_q;
        if (extra_cache_ptr == nullptr) {
            split_k = (base_ctas >= 48) ? 1 : ((base_ctas >= 32) ? 2 : std::min(4, std::max(1, 240 / base_ctas)));
        } else {
            const int max_sk = std::max(1, (swa_topk + extra_topk + 63) / 64);
            split_k = std::min(std::min(max_sk, 10), std::max(1, 240 / base_ctas));
        }
    }
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    const int64_t stride_fr = freqs_real.stride(0);

    auto launch = [&](auto fnuz_tag, auto split_tag, auto pos_tag) {
        constexpr bool FN = decltype(fnuz_tag)::value;
        constexpr bool SP = decltype(split_tag)::value;
        using PosT = typename decltype(pos_tag)::type;
        const PosT* pos_ptr = positions.data_ptr<PosT>();
        if constexpr (!SP) {
            dim3 grid(1, s_q, 1);
            dim3 block(256, 1, 1);
            sparse_mla_fp8_decode_kernel<FN, false, true, true, PosT><<<grid, block, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(q.data_ptr()),
                reinterpret_cast<const uint8_t*>(swa_k_cache.data_ptr()),
                swa_indices.data_ptr<int32_t>(), swa_tkl_ptr,
                swa_num_pages, swa_page_size, swa_page_shift, swa_page_stride,
                swa_topk, swa_idx_stride,
                extra_cache_ptr, extra_idx_ptr, extra_tkl_ptr,
                extra_num_pages, extra_page_size, extra_page_shift, extra_page_stride,
                extra_topk, extra_idx_stride,
                sink_ptr, qstorage.data_ptr(), xs.data_ptr<float>(),
                s_q, h_q, static_cast<int>(q.stride(0)), static_cast<int>(q.stride(1)),
                sm_scale * LOG2E_F, 1,
                freqs_real.data_ptr<float>(), pos_ptr, stride_fr, woa_pitch);
        } else {
            const int64_t need_o = static_cast<int64_t>(split_k) * s_q * h_q * 512;
            const int64_t need_lse = static_cast<int64_t>(split_k) * s_q * h_q;
            at::Tensor partial_o = (partial_o_buf.has_value() && partial_o_buf->numel() >= need_o &&
                partial_o_buf->scalar_type() == at::kBFloat16 && partial_o_buf->is_contiguous())
                ? *partial_o_buf : torch::empty({split_k, s_q, h_q, 512}, q.options().dtype(at::kBFloat16));
            at::Tensor partial_lse = (partial_lse_buf.has_value() && partial_lse_buf->numel() >= need_lse &&
                partial_lse_buf->scalar_type() == at::kFloat && partial_lse_buf->is_contiguous())
                ? *partial_lse_buf : torch::empty({split_k, s_q, h_q}, q.options().dtype(at::kFloat));
            dim3 grid(1, s_q, split_k);
            dim3 block(256, 1, 1);
            sparse_mla_fp8_decode_kernel<FN, true, true, false, PosT><<<grid, block, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(q.data_ptr()),
                reinterpret_cast<const uint8_t*>(swa_k_cache.data_ptr()),
                swa_indices.data_ptr<int32_t>(), swa_tkl_ptr,
                swa_num_pages, swa_page_size, swa_page_shift, swa_page_stride,
                swa_topk, swa_idx_stride,
                extra_cache_ptr, extra_idx_ptr, extra_tkl_ptr,
                extra_num_pages, extra_page_size, extra_page_shift, extra_page_stride,
                extra_topk, extra_idx_stride,
                nullptr, partial_o.data_ptr(), partial_lse.data_ptr<float>(),
                s_q, h_q, static_cast<int>(q.stride(0)), static_cast<int>(q.stride(1)),
                sm_scale * LOG2E_F, split_k,
                freqs_real.data_ptr<float>(), pos_ptr, stride_fr, woa_pitch);
            dim3 cgrid(s_q, 8, 1);
            dim3 cblock(256, 1, 1);
            sparse_mla_splitk_combine_woa_int8_kernel<PosT><<<cgrid, cblock, 0, stream>>>(
                reinterpret_cast<const bf16_t*>(partial_o.data_ptr()), partial_lse.data_ptr<float>(),
                sink_ptr, freqs_real.data_ptr<float>(), pos_ptr,
                qstorage.data_ptr<int8_t>(), xs.data_ptr<float>(),
                s_q, h_q, split_k, stride_fr, woa_pitch);
        }
    };

    auto dispatch_pos = [&](auto fnuz_tag, auto split_tag) {
        if (positions.scalar_type() == at::kInt) launch(fnuz_tag, split_tag, PosTag<int32_t>{});
        else                                     launch(fnuz_tag, split_tag, PosTag<int64_t>{});
    };
    if (split_k == 1) {
        if (fp8_fnuz) dispatch_pos(std::true_type{}, std::false_type{});
        else          dispatch_pos(std::false_type{}, std::false_type{});
    } else {
        if (fp8_fnuz) dispatch_pos(std::true_type{}, std::true_type{});
        else          dispatch_pos(std::false_type{}, std::true_type{});
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "sparse_mla_fp8_decode_woa_int8 launch failed");
    return {qstorage.slice(2, 0, 4096), xs};
}

} // namespace sparse_mla_s32

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_qrope_woa", &sparse_mla_s32::fused_qrope_woa,
          "Fused Q-RoPE + Sparse MLA (b16_lazy4 + idx prefetch) + O-InvRoPE + Transpose + Per-Group INT8 Quant");
    m.def("bf16_nolse", &sparse_mla_s32::bf16_nolse,
          "Sparse MLA BF16 output without LSE (b16_lazy4 + idx prefetch)");
    m.def("fp8_decode", &sparse_mla_s32::fp8_decode,
          "Direct-FP8-paged-KV single-pass LDS Sparse MLA Decode (single-loop + BF16 RNE split-K)",
          py::arg("q"), py::arg("swa_k_cache"), py::arg("swa_indices"),
          py::arg("swa_topk_length") = std::nullopt,
          py::arg("extra_k_cache") = std::nullopt,
          py::arg("extra_indices") = std::nullopt,
          py::arg("extra_topk_length") = std::nullopt,
          py::arg("sm_scale") = 1.0f,
          py::arg("attn_sink") = std::nullopt,
          py::arg("fp8_fnuz") = false,
          py::arg("split_k") = 0,
          py::arg("partial_o_buf") = std::nullopt,
          py::arg("partial_lse_buf") = std::nullopt);
    m.def("fp8_decode_woa_int8", &sparse_mla_s32::fp8_decode_woa_int8,
          "Fused Q-RoPE + Direct-FP8 Sparse MLA Decode + O-InvRoPE + Token-Major Pitched wo_a INT8 Quant",
          py::arg("q"), py::arg("swa_k_cache"), py::arg("swa_indices"),
          py::arg("swa_topk_length") = std::nullopt,
          py::arg("extra_k_cache") = std::nullopt,
          py::arg("extra_indices") = std::nullopt,
          py::arg("extra_topk_length") = std::nullopt,
          py::arg("sm_scale") = 1.0f,
          py::arg("attn_sink") = std::nullopt,
          py::arg("freqs_real"),
          py::arg("positions"),
          py::arg("woa_pitch") = 4096,
          py::arg("fp8_fnuz") = false,
          py::arg("split_k") = 0,
          py::arg("partial_o_buf") = std::nullopt,
          py::arg("partial_lse_buf") = std::nullopt);
}
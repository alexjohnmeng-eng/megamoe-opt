#pragma once

#include <algorithm>
#include <stdint.h>
#include "w4a8_intrinsics.h"

#ifndef lgkmcnt_wait
#define lgkmcnt_wait(X)                    \
  __builtin_amdgcn_sched_barrier(0);       \
  asm volatile("s_waitcnt lgkmcnt(%0)"     \
               :                           \
               : "I"(X));                  \
  __builtin_amdgcn_sched_barrier(0);
#endif

namespace w4a8_nwave_contiguous {

constexpr int kComputeWaves = 8;
constexpr int kLoaderWaves = 4;
constexpr int kThreads = (kComputeWaves + kLoaderWaves) * 64;

__forceinline__ __device__ uint32_t input_srd_stride() { return 0x40400000; }

namespace detail {

__forceinline__ __device__ void ds_read_b128(
    char* lds, const int lds_byte_offset, vec<int, 4>& dst) {
  const int lds_addr =
      static_cast<int>(reinterpret_cast<size_t>(lds)) + lds_byte_offset;
  asm volatile("ds_read_b128 %0, %1\n\t" : "=v"(dst) : "v"(lds_addr));
}

template <int M_TILES>
constexpr int a_stage_bytes() {
  return M_TILES * 4096;
}

template <int STAGE_M_TILES>
__forceinline__ __device__ void load_a_direct4(
    const intx4& global_ptr,
    const int lds_base,
    const int (&a_row_offsets)[4],
    const int stage,
    const int k_start,
    const int loader_wave_id) {
  static_assert(STAGE_M_TILES == 4 || STAGE_M_TILES == 8,
                "load_a_direct4 supports BM64/BM128 stages");
  constexpr int A_STAGE_BYTES = a_stage_bytes<STAGE_M_TILES>();
  constexpr int A_M_TILE_BYTES = 4096;
  constexpr int A_K_TILE_BYTES = 1024;
  const int lds_stage_base =
      lds_base + stage * A_STAGE_BYTES + loader_wave_id * A_K_TILE_BYTES;
  const int lds0 = lds_stage_base + 0 * A_M_TILE_BYTES;
  const int lds1 = lds_stage_base + 1 * A_M_TILE_BYTES;
  const int lds2 = lds_stage_base + 2 * A_M_TILE_BYTES;
  const int lds3 = lds_stage_base + 3 * A_M_TILE_BYTES;
  const int s_offset = k_start + loader_wave_id * 64;
  asm volatile(
      "s_mov_b32 m0, %4\n\t"
      "buffer_load_dwordx4 %0, %8, %9, offen offset:0, lds\n\t"
      "s_mov_b32 m0, %5\n\t"
      "buffer_load_dwordx4 %1, %8, %9, offen offset:0, lds\n\t"
      "s_mov_b32 m0, %6\n\t"
      "buffer_load_dwordx4 %2, %8, %9, offen offset:0, lds\n\t"
      "s_mov_b32 m0, %7\n\t"
      "buffer_load_dwordx4 %3, %8, %9, offen offset:0, lds\n\t"
      :
      : "v"(a_row_offsets[0]),
        "v"(a_row_offsets[1]),
        "v"(a_row_offsets[2]),
        "v"(a_row_offsets[3]),
        "s"(lds0),
        "s"(lds1),
        "s"(lds2),
        "s"(lds3),
        "s"(global_ptr),
        "s"(s_offset)
      : "memory");
}

template <int M_TILES>
__forceinline__ __device__ void load_a_to_lds_direct(
    const intx4& global_ptr,
    const int lds_base,
    const int (&a_row_offsets)[M_TILES],
    const int stage,
    const int k_start,
    const int loader_wave_id) {
  constexpr int A_M_TILE_BYTES = 4096;
  static_assert(M_TILES == 4 || M_TILES == 8,
                "load_a_to_lds_direct supports BM64/BM128");
  int offsets0[4] = {
      a_row_offsets[0], a_row_offsets[1], a_row_offsets[2], a_row_offsets[3]};
  load_a_direct4<M_TILES>(
      global_ptr, lds_base, offsets0, stage, k_start, loader_wave_id);
  if constexpr (M_TILES == 8) {
    int offsets1[4] = {
        a_row_offsets[4], a_row_offsets[5], a_row_offsets[6], a_row_offsets[7]};
    load_a_direct4<M_TILES>(
        global_ptr, lds_base + 4 * A_M_TILE_BYTES, offsets1, stage, k_start,
        loader_wave_id);
  }
}

template <int M_TILES>
__forceinline__ __device__ void load_a_tiles_contiguous(
    const char* __restrict__ input,
    char* A_lds,
    const int physical_warp_id,
    const int block_m_base,
    const uint32_t size_m,
    const uint32_t size_k) {
  constexpr int K_LOOP_STEP = 256;
  const int kloops = int(size_k) / K_LOOP_STEP;
  static_assert(M_TILES == 4 || M_TILES == 8,
                "load_a_tiles_contiguous supports BM64/BM128");
  const int lane_id = threadIdx.x & 63;
  const int row_id = lane_id & 15;
  const int col_id = lane_id >> 4;
  const int loader_wave_id = physical_warp_id - kComputeWaves;

  const char* a_block_ptr = input + uint64_t(block_m_base) * size_k;
  const int remaining_rows = int(size_m) - block_m_base;

  int a_row_offsets[M_TILES];
#pragma unroll
  for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
    const int m_idx = m_tile * 16 + row_id;
    const int local_row = (m_idx < remaining_rows) ? m_idx : (remaining_rows - 1);
    a_row_offsets[m_tile] = local_row * int(size_k) + col_id * 16;
  }

  const uint64_t a_addr = reinterpret_cast<uint64_t>(a_block_ptr);
  intx4 a_global_ptr;
  a_global_ptr[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a_addr));
  a_global_ptr[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a_addr >> 32)) + input_srd_stride();
  a_global_ptr[2] = 0x80000000;
  a_global_ptr[3] = 0x00020000;

  const int a_lds_base = __builtin_amdgcn_readfirstlane(
      static_cast<int>(reinterpret_cast<size_t>(A_lds)));
  load_a_to_lds_direct<M_TILES>(
      a_global_ptr, a_lds_base, a_row_offsets, 0, 0, loader_wave_id);

  for (int kloop = 0; kloop < kloops; ++kloop) {
    const int next_slot = (kloop & 1) ^ 1;
    vmcnt_only_wait(0);
    lgkmcnt_wait(0);
    asm volatile("s_barrier\n" ::: "memory");
    if (kloop + 1 < kloops) {
      load_a_to_lds_direct<M_TILES>(
          a_global_ptr, a_lds_base, a_row_offsets, next_slot,
          (kloop + 1) * K_LOOP_STEP, loader_wave_id);
    }
    __builtin_amdgcn_sched_barrier(0);
    vmcnt_only_wait(0);
  }
}

template <int M_TILES>
__forceinline__ __device__ void read_a_mtile_kgroup(
    char* A_lds,
    union_vec_opt<char, 16>& A_frag,
    const int current_slot,
    const int m_tile,
    const int k_read,
    const int row_id,
    const int col_id) {
  constexpr int A_STAGE_BYTES = a_stage_bytes<M_TILES>();
  constexpr int A_M_TILE_BYTES = 4096;
  constexpr int A_K_TILE_BYTES = 1024;
  const int a_lds_offset =
      current_slot * A_STAGE_BYTES + m_tile * A_M_TILE_BYTES +
      k_read * A_K_TILE_BYTES + col_id * 256 + row_id * 16;
  ds_read_b128(A_lds, a_lds_offset, A_frag.int4_array[0]);
}

__forceinline__ __device__ void set_mmac_prio() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_setprio 1\n" ::: "memory");
}

__forceinline__ __device__ void clear_mmac_prio() {
  asm volatile("s_setprio 0\n" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <int M_TILES, int N_MFMA_TILES>
__forceinline__ __device__ void mmac_rolling(
    char* A_lds,
    union_vec_opt<char, 64> B_reg[N_MFMA_TILES],
    intx4 C_reg[M_TILES * N_MFMA_TILES],
    const int current_slot,
    const int row_id,
    const int col_id) {
  static_assert(M_TILES == 4 || M_TILES == 8);
  static_assert(N_MFMA_TILES == 2 || N_MFMA_TILES == 4);
#pragma unroll
  for (int m_tile = 0; m_tile < M_TILES; ++m_tile) {
    union_vec_opt<char, 16> A_frag[2];
    read_a_mtile_kgroup<M_TILES>(A_lds, A_frag[0], current_slot, m_tile, 0, row_id, col_id);
    read_a_mtile_kgroup<M_TILES>(A_lds, A_frag[1], current_slot, m_tile, 1, row_id, col_id);
    lgkmcnt_wait(1);
#pragma unroll
    for (int it = 0; it < N_MFMA_TILES; ++it) {
      const int c_idx = m_tile * N_MFMA_TILES + it;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        C_reg[c_idx] = mmac<char>(
            *(vec<char, 8>*)(&B_reg[it].int8t_array[kk]),
            *(vec<char, 8>*)(&A_frag[0].int8t_array[kk]),
            C_reg[c_idx]);
      }
    }
    read_a_mtile_kgroup<M_TILES>(A_lds, A_frag[0], current_slot, m_tile, 2, row_id, col_id);
    lgkmcnt_wait(1);
#pragma unroll
    for (int it = 0; it < N_MFMA_TILES; ++it) {
      const int c_idx = m_tile * N_MFMA_TILES + it;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        C_reg[c_idx] = mmac<char>(
            *(vec<char, 8>*)(&B_reg[it].int8t_array[2 + kk]),
            *(vec<char, 8>*)(&A_frag[1].int8t_array[kk]),
            C_reg[c_idx]);
      }
    }
    read_a_mtile_kgroup<M_TILES>(A_lds, A_frag[1], current_slot, m_tile, 3, row_id, col_id);
    lgkmcnt_wait(1);
#pragma unroll
    for (int it = 0; it < N_MFMA_TILES; ++it) {
      const int c_idx = m_tile * N_MFMA_TILES + it;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        C_reg[c_idx] = mmac<char>(
            *(vec<char, 8>*)(&B_reg[it].int8t_array[4 + kk]),
            *(vec<char, 8>*)(&A_frag[0].int8t_array[kk]),
            C_reg[c_idx]);
      }
    }
    lgkmcnt_wait(0);
#pragma unroll
    for (int it = 0; it < N_MFMA_TILES; ++it) {
      const int c_idx = m_tile * N_MFMA_TILES + it;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        C_reg[c_idx] = mmac<char>(
            *(vec<char, 8>*)(&B_reg[it].int8t_array[6 + kk]),
            *(vec<char, 8>*)(&A_frag[1].int8t_array[kk]),
            C_reg[c_idx]);
      }
    }
  }
}

template <int N_PAIRS>
__forceinline__ __device__ void load_unpack_b_w4(
    const char* __restrict__ qweight,
    union_vec_opt<char, 64> B_reg[N_PAIRS * 2],
    const int warp_n_id,
    const int lane_id,
    const int k_base,
    const uint32_t size_n) {
  const int row_id = lane_id & 15;
  const int col_id = lane_id >> 4;
  union {
    vec<int, 4> v;
    uint32_t i[4];
  } tmp[N_PAIRS][4];

#pragma unroll
  for (int n_tile = 0; n_tile < N_PAIRS; ++n_tile) {
    const int n32 = warp_n_id * N_PAIRS + n_tile;
    const int v_offset = n32 * 1024 + row_id * 16 + col_id * 256;
#pragma unroll
    for (int k_chunk = 0; k_chunk < 4; ++k_chunk) {
      buffer_load_reg_dwordx4_w4a8<true>(
          qweight, tmp[n_tile][k_chunk].v,
          (k_base / 2) * int(size_n) + k_chunk * 32 * int(size_n),
          v_offset);
    }
  }
  vmcnt_only_wait(0);

#pragma unroll
  for (int n_tile = 0; n_tile < N_PAIRS; ++n_tile) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int b_idx = n_tile * 2 + it;
#pragma unroll
      for (int k_chunk = 0; k_chunk < 4; ++k_chunk) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const uint32_t packed = tmp[n_tile][k_chunk].i[it * 2 + pair];
          const uint32_t high = packed & 0xf0f0f0f0u;
          const uint32_t low = (packed << 4) & 0xf0f0f0f0u;
          B_reg[b_idx].int2_array[k_chunk * 2 + pair][0] = *reinterpret_cast<const int*>(&high);
          B_reg[b_idx].int2_array[k_chunk * 2 + pair][1] = *reinterpret_cast<const int*>(&low);
        }
      }
    }
  }
}

template <typename scalar_t, int M_TILES, int BLOCK_N, bool PREFETCH_B>
__forceinline__ __device__ void compute_contiguous(
    const char* __restrict__ qweight,
    scalar_t* __restrict__ g_output,
    const float* __restrict__ input_scale,
    const float* __restrict__ g_weight_scale,
    const int32_t* __restrict__ m_indices,
    char* A_lds,
    const int physical_warp_id,
    const int expert_id,
    const int block_m_base,
    const bool full_contiguous_block,
    const uint32_t size_m,
    const uint32_t size_n,
    const uint32_t size_k,
    const uint32_t stride_asm) {
  static_assert(M_TILES == 4 || M_TILES == 8);
  static_assert(BLOCK_N == 256 || BLOCK_N == 512);
  constexpr int WARP_N = BLOCK_N / kComputeWaves;
  constexpr int N_PAIRS = WARP_N / 32;
  constexpr int N_MFMA_TILES = N_PAIRS * 2;
  constexpr int K_LOOP_STEP = 256;
  const int kloops = int(size_k) / K_LOOP_STEP;

  const int lane_id = threadIdx.x & 63;
  const int row_id = lane_id & 15;
  const int col_id = lane_id >> 4;
  const int warp_n_id = physical_warp_id;

  union_vec_opt<char, 64> B_reg[N_MFMA_TILES];
  intx4 C_reg[M_TILES * N_MFMA_TILES] = {0};

  load_unpack_b_w4<N_PAIRS>(qweight, B_reg, warp_n_id, lane_id, 0, size_n);

  for (int kloop = 0; kloop < kloops; ++kloop) {
    const int a_current_slot = kloop & 1;
    lgkmcnt_wait(0);
    asm volatile("s_barrier" ::: "memory");
    vmcnt_only_wait(0);
    set_mmac_prio();
    mmac_rolling<M_TILES, N_MFMA_TILES>(A_lds, B_reg, C_reg, a_current_slot, row_id, col_id);
    clear_mmac_prio();
    __builtin_amdgcn_sched_barrier(0);
    if (kloop + 1 < kloops) {
      load_unpack_b_w4<N_PAIRS>(
          qweight, B_reg, warp_n_id, lane_id, (kloop + 1) * K_LOOP_STEP, size_n);
    }
  }

  __builtin_amdgcn_sched_barrier(0);
  vmcnt_only_wait(0);

  // Match w4a8_gemm.cu ABC_ORDER=false epilogue:
  // mmac(B, A, C) produces row = block_m_base + min_tile_m*16 + row_id,
  // and 8 consecutive N columns per 32-col n_pair: col_id*8 + reg_id*2 + pair_id.
  float b_scales[N_PAIRS][8];
  int n_bases[N_PAIRS];
#pragma unroll
  for (int n_pair = 0; n_pair < N_PAIRS; ++n_pair) {
    n_bases[n_pair] = warp_n_id * WARP_N + n_pair * 32 + col_id * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      b_scales[n_pair][i] = g_weight_scale[n_bases[n_pair] + i];
    }
  }

  auto store_row = [&](int min_tile_m, int row) {
    const float scale = input_scale[row * stride_asm];
#pragma unroll
    for (int n_pair = 0; n_pair < N_PAIRS; ++n_pair) {
      const int tile_base = min_tile_m * N_MFMA_TILES + n_pair * 2;
      vec_element_8<scalar_t> packed_store_value;
#pragma unroll
      for (int reg_id = 0; reg_id < 4; ++reg_id) {
#pragma unroll
        for (int pair_id = 0; pair_id < 2; ++pair_id) {
          const int acc = C_reg[tile_base + pair_id][reg_id] / 16;
          const float scaled =
              static_cast<float>(acc) * scale * b_scales[n_pair][reg_id * 2 + pair_id];
          packed_store_value.data[reg_id * 2 + pair_id] = b32_to_b16<scalar_t>(scaled);
        }
      }
      *reinterpret_cast<vec_element_8<scalar_t>*>(
          &g_output[uint64_t(row) * size_n + uint64_t(n_bases[n_pair])]) = packed_store_value;
    }
  };

  if (full_contiguous_block) {
#pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_TILES; ++min_tile_m) {
      const int row = block_m_base + min_tile_m * 16 + row_id;
      store_row(min_tile_m, row);
    }
  } else {
#pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_TILES; ++min_tile_m) {
      const int row = block_m_base + min_tile_m * 16 + row_id;
      if (row < int(size_m) && m_indices[row] == expert_id) {
        store_row(min_tile_m, row);
      }
    }
  }
}

}  // namespace detail

template <typename scalar_t, int BLOCK_M, int BLOCK_N, bool PREFETCH_B = false>
__global__ __launch_bounds__(kThreads, 1) void W4A8_NWAVE_CONTIGUOUS(
    const char* __restrict__ input,
    const char* __restrict__ qweight,
    scalar_t* __restrict__ output,
    const float* __restrict__ input_scale,
    const float* __restrict__ weight_scale,
    const int32_t* __restrict__ m_indices,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t stride_asm,
    uint32_t stride_bse,
    uint32_t num_experts) {
  constexpr int M_TILES = BLOCK_M / 16;
  const int bidx = blockIdx.z;
  const int bidy = blockIdx.y;
  const int block_m_base = bidx * BLOCK_M;
  if (block_m_base >= int(size_m)) return;

  const int expert_id = __builtin_amdgcn_readfirstlane(m_indices[block_m_base]);
  if (expert_id < 0 || expert_id >= int(num_experts)) return;

  const bool full_contiguous_block =
      block_m_base + BLOCK_M <= int(size_m) &&
      m_indices[block_m_base + BLOCK_M - 1] == expert_id;

  extern __shared__ char smem[];
  const int physical_warp_id = __builtin_amdgcn_readfirstlane(int(threadIdx.x / 64));

  if (physical_warp_id < kComputeWaves) {
    const uint64_t expert_offset = uint64_t(size_n) * size_k / 2 * expert_id;
    const uint64_t qweight_offset = expert_offset + uint64_t(bidy) * BLOCK_N * 32;
    const char* g_qweight = qweight + qweight_offset;
    scalar_t* g_output = output + uint64_t(bidy) * BLOCK_N;
    const uint64_t weight_scale_offset =
        uint64_t(stride_bse) * expert_id + uint64_t(bidy) * BLOCK_N;
    const float* g_weight_scale = weight_scale + weight_scale_offset;

    detail::compute_contiguous<scalar_t, M_TILES, BLOCK_N, PREFETCH_B>(
        g_qweight, g_output, input_scale, g_weight_scale, m_indices, smem,
        physical_warp_id, expert_id, block_m_base, full_contiguous_block,
        size_m, size_n, size_k, stride_asm);
  } else {
    detail::load_a_tiles_contiguous<M_TILES>(
        input, smem, physical_warp_id, block_m_base, size_m, size_k);
  }
}

template <int BLOCK_M, int BLOCK_N, bool PREFETCH_B, typename T, typename T_hidden>
void launch_w4a8_nwave_contiguous(
    const T* ptr_A,
    const T* ptr_B0,
    T_hidden* ptr_C,
    const float* ptr_A_scale,
    const float* ptr_B_scale,
    const int32_t* m_indices,
    uint32_t size_m,
    uint32_t size_n,
    uint32_t size_k,
    uint32_t stride_asm,
    uint32_t stride_bse,
    uint32_t num_experts) {
  constexpr int M_TILES = BLOCK_M / 16;
  constexpr int kSharedBytes = 2 * detail::a_stage_bytes<M_TILES>();
  const dim3 block(kThreads, 1, 1);
  const dim3 grid(1, (size_n + BLOCK_N - 1) / BLOCK_N, (size_m + BLOCK_M - 1) / BLOCK_M);
  const hipStream_t stream = at::cuda::getCurrentHIPStream();
  W4A8_NWAVE_CONTIGUOUS<T_hidden, BLOCK_M, BLOCK_N, PREFETCH_B><<<grid, block, kSharedBytes, stream>>>(
      reinterpret_cast<const char*>(ptr_A),
      reinterpret_cast<const char*>(ptr_B0),
      ptr_C,
      ptr_A_scale,
      ptr_B_scale,
      m_indices,
      size_m,
      size_n,
      size_k,
      stride_asm,
      stride_bse,
      num_experts);
}

}  // namespace w4a8_nwave_contiguous

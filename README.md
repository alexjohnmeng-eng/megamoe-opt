# megamoe_src (DCU gfx936 Custom Kernels)

Custom HIP/C++ kernel overlay shared by both Prefill and Decode workers for DeepSeek-V4.1 on DCU (`gfx936`).

## Custom Extensions Built Here

1. `megamoe.dcu_megamoe_opt.w4a8_ext` (`setup.py`, `MEGAMOE_BUILD_W4A8=1`)
   - `csrc/kernels/w4a8_route.cu`: pybind11 bindings & custom HIP kernels (MoE route/gather/scatter/combine/quant, EPLB/load_aware/VL routing, WoA inverse-RoPE/transpose/INT8 quant, HIP-IPC CP all-gather & vocab embed reduce-scatter, staging page_map/remap/active_pages/nonzero_static, strided norms/RoPE, wave V4 dequant).
   - `csrc/kernels/mega_mhc_gfx936.cu`: 3-stage BF16-packed gfx936 Mega-mHC kernels.
   - `csrc/kernels/fp8_fp4_mqa_logits.cu`: dense-fill FP8/FP4 MQA logits kernel.
   - `csrc/kernels/w4a8_gemm.cu`, `w4a8_w2_lds_peer.cu`, `mega_moe_baseline_hip.cu`: W4A8 MoE fallback/peer kernels.
2. `megamoe.dcu_megamoe_opt.sparse_mla_s32_ext` (`build_sparse_mla_s32.sh`)
   - `csrc/kernels/sparse_mla_s32.cu`: single-pass LDS fused Q-RoPE + Sparse MLA + WoA INT8 prequant (`fused_qrope_woa`, `bf16_nolse`), built via `aicc` with `-mllvm=-support-768-vgprs=true`.

Base prebuilt MegaMoE extensions (`megamoe/_C.*.so`, `K1_fused`, `K2_fused`, `K3_fused`) stay in-place alongside these custom `.so` artifacts.

## Build & Verify (Inside `fj1112` Container)

```bash
cd /share_dev/fjmeng2/sglang-test-1125/optlibs/megamoe_src

# Build both extensions and verify all exported symbols
./build_kernels.sh

# Clean rebuild of both extensions
./build_kernels.sh --clean all

# Build a single extension
./build_kernels.sh w4a8
./build_kernels.sh sparse_mla

# Verify current in-place .so artifacts without rebuilding
./build_kernels.sh check
```

## Runtime Loading

Both Prefill (`benchmark/dsv41/dcu/prefill_cp8_chunk31.sh` / `launch_p_opt_perf.sh`) and Decode (`launch_d_1127_decode.sh` / `benchmark/dsv41/dcu/decode_dp8_ep8.sh`) prepend this directory ahead of `/share_dev/fjmeng2/sglang-das/python` in `PYTHONPATH`:

```bash
export PYTHONPATH="/share_dev/fjmeng2/sglang-test-1125/optlibs/megamoe_src:/share_dev/fjmeng2/sglang-das/python"
```

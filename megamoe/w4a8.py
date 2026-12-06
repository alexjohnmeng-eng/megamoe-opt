"""Packed INT4 / INT8 HIPC MegaMoE for EP8 prefill."""

import logging
import os

import torch

from .dcu_megamoe_opt import w4a8_ext
from .dcu_megamoe_opt.K3_fused.k3_fused import rank_barrier

logger = logging.getLogger(__name__)


def _stage_w4a8_inputs(x, ids, weights, buffer):
    """Stage inputs with fused reference quantization on supported layouts."""
    tokens, hidden = x.shape
    if tokens == 0:
        return
    if tokens > buffer.x.shape[0] or hidden != buffer.x.shape[1]:
        raise ValueError("W4A8 input exceeds the staging buffer shape")
    if (ids.ndim != 2 or weights.shape != ids.shape or ids.shape[0] != tokens
            or ids.shape[1] != buffer.topk_idx.shape[1]
            or ids.shape[1] != buffer.topk_weights.shape[1]
            or buffer.topk_idx.shape[0] < tokens or buffer.topk_weights.shape[0] < tokens
            or buffer.x_sf.numel() < tokens):
        raise ValueError("W4A8 staging route shape mismatch")
    if any(t.device != buffer.x.device for t in (x, ids, weights, buffer.x_sf,
                                                buffer.topk_idx, buffer.topk_weights)):
        raise ValueError("W4A8 staging tensors must share a device")
    if (x.dtype == torch.bfloat16
            and (x.shape[1] == 4096 or (x.shape[1] == 5120 and os.environ.get("MEGAMOE_W4A8_FUSED_STAGING_5120", "1") == "1"))
            and ids.shape[1] == 6 and x.is_contiguous()
            and ids.is_contiguous() and weights.is_contiguous()):
        from ._w4a8_staging import stage_inputs
        stage_inputs(x, ids, weights, buffer)
    else:
        from lightop.quant import per_token_quant_int8
        qx, scale = per_token_quant_int8(x.contiguous())
        buffer.x[:tokens].copy_(qx)
        buffer.x_sf[:tokens].copy_(scale.reshape(-1))
        buffer.topk_idx[:tokens].copy_(ids)
        buffer.topk_weights[:tokens].copy_(weights)


_DEEPGEMM_W4A8_HIPC_OP = None


def _get_deepgemm_w4a8_hipc_op():
    global _DEEPGEMM_W4A8_HIPC_OP
    if _DEEPGEMM_W4A8_HIPC_OP is None:
        from deepgemm import op as deepgemm_op
        _DEEPGEMM_W4A8_HIPC_OP = deepgemm_op.m_grouped_marlin_w4a8_gemm_nt_contiguous_hipc
    return _DEEPGEMM_W4A8_HIPC_OP


_DEEPGEMM_W4A8_MASKED_HIPC_FN = None


def _get_deepgemm_w4a8_masked_hipc_fn():
    global _DEEPGEMM_W4A8_MASKED_HIPC_FN
    if _DEEPGEMM_W4A8_MASKED_HIPC_FN is None:
        import deepgemm
        _DEEPGEMM_W4A8_MASKED_HIPC_FN = deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc
    return _DEEPGEMM_W4A8_MASKED_HIPC_FN


def grouped_gemm(x, weight, out, indices, *, block_m=64, n_loop=4, mode_override=None):
    """Expert-contiguous GEMM; segment starts must be aligned to ``block_m``."""
    if out.shape[0] == 0:
        return out
    if mode_override is not None:
        mode_int = int(mode_override)
        if mode_int in (1002, 1006):
            return _get_deepgemm_w4a8_hipc_op()(
                x[0], weight[0], out, x[1], weight[1], indices, mode_int
            )
        return w4a8_ext.gemm(x[0], weight[0], out, x[1], weight[1], indices, mode_int)
    narrow_block = os.environ.get("MEGAMOE_W4A8_NARROW_BLOCK", "0") == "1"
    if block_m not in (32, 64, 128, 256) or n_loop not in (1, 2, 4) or (block_m == 256 and n_loop == 4 and not narrow_block):
        raise ValueError("unsupported W4A8 tile")
    if x[0].shape[1] % 128 or out.shape[1] % 512:
        raise ValueError("W4A8 HIPC requires K divisible by 128 and N by 512")
    mode = 10000 + block_m * 10 + n_loop
    if (block_m, n_loop) in ((64, 1), (64, 2), (64, 4), (128, 2)) and os.environ.get("MEGAMOE_W4A8_VECTOR_A", "0") == "1":
        mode += 40000
    elif block_m == 128 and n_loop in (1, 2) and os.environ.get("MEGAMOE_W4A8_WIDE_WAVE", "0") == "1":
        mode += 30000
    elif narrow_block and block_m in (64, 128, 256) and n_loop == 4:
        mode += 20000
    elif mode == 10644 and os.environ.get("MEGAMOE_W4A8_LDS_SWIZZLE", "0") == "1":
        mode = 20644
    if block_m == 64 and n_loop == 4:
        _stages = os.environ.get("MEGAMOE_W4A8_STAGES", "0")
        if _stages == "3":
            mode = 60064
        elif _stages == "4":
            mode = 70064
        elif _stages == "wk32":
            mode = 61064
        elif _stages == "bk32":
            mode = 62064
        elif _stages == "nl2":
            mode = 60062
        elif _stages == "bn256":
            mode = 63062
    return w4a8_ext.gemm(x[0], weight[0], out, x[1], weight[1], indices, mode)


def _check_weights(weights, experts, n, k, device):
    w, scale = weights
    if (w.dtype != torch.int8 or w.shape != (experts, n, k // 2)
            or not w.is_contiguous() or w.device != device):
        raise ValueError("W4A8 weights must be contiguous device INT4 HIPC bytes [E,N,K/2]")
    if (scale.dtype != torch.float32 or scale.shape not in ((experts, n), (experts, n, 1))
            or not scale.is_contiguous() or scale.device != device):
        raise ValueError("W4A8 weight scales must be contiguous device FP32 [E,N] or [E,N,1]")


def _w4a8_mega_moe_masked(
    y, l1_weights, l2_weights, sym_buffer, *,
    activation_clamp=None, combine_group_map=None,
    routed_scaling_factor=1.0, shared_out=None,
    launch_shared_hook=None, active_capacity=None,
    is_capturing=False,
):
    """Graph-capturable masked W4A8 HIPC MegaMoE path for Decode / Verify."""
    p = sym_buffer
    rank, ranks = p.group.rank(), p.group.size()
    tokens, hidden = y.shape
    local_experts = p.num_experts // ranks
    intermediate = p.intermediate_hidden

    if combine_group_map is not None:
        raise ValueError("Masked W4A8 decode requires combine_group_map=None (set SGLANG_HCU_W4A8_EPLB_RANK_PARTIALS=1)")
    if not (1 <= p.num_topk <= 8) or hidden != 5120 or intermediate != 2304 or local_experts > 64:
        raise ValueError(
            f"Masked W4A8 decode expects 1<=topk<=8, H=5120, I=2304, local_E<=64; "
            f"got topk={p.num_topk}, H={hidden}, I={intermediate}, local_E={local_experts}"
        )
    if activation_clamp is None:
        raise ValueError("Masked W4A8 decode requires activation_clamp")

    _check_weights(l1_weights, local_experts, 2 * intermediate, hidden, y.device)
    _check_weights(l2_weights, local_experts, hidden, intermediate, y.device)

    if is_capturing or active_capacity is None or os.environ.get("MEGAMOE_W4A8_ACTIVE_CAP", "1") != "1":
        # During CUDA graph capture, a rank replaying a small shape (e.g. bs=1 or IDLE)
        # may run alongside peers at max_bs (up to p.num_max_tokens_per_rank), so every
        # captured graph MUST scan up to p.num_max_tokens_per_rank.
        eff_active_cap = p.num_max_tokens_per_rank
    else:
        eff_active_cap = min(p.num_max_tokens_per_rank, max(4, ((int(active_capacity) + 3) // 4) * 4))

    args = (ranks, p.num_experts, p.num_max_tokens_per_rank, p.num_topk, hidden, rank)
    active_routes = ranks * eff_active_cap * p.num_topk

    if not hasattr(p, "_w4a8_inverse"):
        p._w4a8_inverse = torch.empty(
            ranks * p.num_max_tokens_per_rank * p.num_topk,
            device=y.device, dtype=torch.int32,
        )
        p._w4a8_route_weights = torch.empty_like(p._w4a8_inverse, dtype=torch.float32)
    inverse = p._w4a8_inverse[:active_routes]
    route_weights = p._w4a8_route_weights[:active_routes]

    # Allocate persistent masked workspaces on SymmBuffer (pointer-stable across CUDA graph replay).
    # M_cap must cover worst-case tokens routed to a single local expert (<= ranks * num_max_tokens_per_rank).
    m_cap_env = int(os.environ.get("MEGAMOE_W4A8_MASKED_MCAP", "0"))
    m_cap = m_cap_env if m_cap_env > 0 else min(ranks * p.num_max_tokens_per_rank, 512)
    m_cap = max(m_cap, ranks * eff_active_cap)
    # Align m_cap to 64 for clean masked HIPC strides
    m_cap = ((m_cap + 63) // 64) * 64
    mkey = (local_experts, m_cap, hidden, intermediate)
    mcached = getattr(p, "_w4a8_masked_workspace", None)
    if mcached is None or mcached[0] != mkey:
        p._w4a8_masked_workspace = None
        masked_m = torch.zeros((local_experts,), dtype=torch.int32, device=y.device)
        work_offsets = torch.empty((local_experts + 1,), dtype=torch.int32, device=y.device)
        x_masked = torch.empty((local_experts, m_cap, hidden), dtype=torch.int8, device=y.device)
        x_sf_masked = torch.empty((local_experts, m_cap, 1), dtype=torch.float32, device=y.device)
        gate_up_masked = torch.empty((local_experts, m_cap, 2 * intermediate), dtype=torch.bfloat16, device=y.device)
        act_masked = torch.empty((local_experts, m_cap, intermediate), dtype=torch.int8, device=y.device)
        act_sf_masked = torch.empty((local_experts, m_cap, 1), dtype=torch.float32, device=y.device)
        down_masked = torch.empty((local_experts, m_cap, hidden), dtype=torch.bfloat16, device=y.device)
        graph_rt_out = torch.zeros((1,), dtype=torch.int32, device=y.device)
        mcached = (
            mkey, masked_m, work_offsets, x_masked, x_sf_masked,
            gate_up_masked, act_masked, act_sf_masked, down_masked, graph_rt_out,
        )
        p._w4a8_masked_workspace = mcached
    (
        _, masked_m, work_offsets, x_masked, x_sf_masked,
        gate_up_masked, act_masked, act_sf_masked, down_masked, graph_rt_out,
    ) = mcached

    # Pre-barrier: during graph capture, propagate live runtime token count from sym_buffer.cuda_graph_num_tokens
    if os.environ.get("MEGAMOE_SKIP_PRE_BARRIER", "0") != "1":
        if is_capturing and getattr(p, "cuda_graph_num_tokens", None) is not None:
            rank_barrier(
                p,
                rank_idx=rank,
                num_ranks=ranks,
                graph_runtime_num_tokens=p.cuda_graph_num_tokens,
                graph_runtime_num_tokens_out=graph_rt_out,
                graph_max_tokens=tokens,
            )
        else:
            rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)

    zero_memset = os.environ.get("MEGAMOE_W4A8_MASKED_ZERO_MEMSET", "0") == "1"

    # 1. Single-pass route counting + worklist + 1-wave-per-token gather into [local_E, M_cap, H]
    w4a8_ext.gather_routes_masked(
        p.buffer, masked_m, work_offsets, inverse, route_weights,
        x_masked, x_sf_masked, *args, eff_active_cap,
        None, zero_memset,
    )

    # 2. Masked W4A8 HIPC GEMM 1 (w13): scales must be [local_E, N, 1] (scale / 16, NO x16!)
    masked_gemm = _get_deepgemm_w4a8_masked_hipc_fn()
    w13_w, w13_s = l1_weights
    w2_w, w2_s = l2_weights
    if w13_s.dim() == 2:
        w13_s = w13_s.unsqueeze(-1)
    if w2_s.dim() == 2:
        w2_s = w2_s.unsqueeze(-1)

    exp_m_env = int(os.environ.get("MEGAMOE_W4A8_MASKED_EXPECTED_M", "0"))
    if exp_m_env > 0:
        expected_m = min(m_cap, exp_m_env)
    else:
        # Expected tokens per expert across all ranks: ceil(ranks * tokens_per_rank * topk / num_experts)
        est_tok = max(tokens, 1) if is_capturing else eff_active_cap
        expected_m = min(m_cap, max(1, (ranks * est_tok * p.num_topk + p.num_experts - 1) // p.num_experts))

    def _select_masked_cfg(prefix, n_dim, k_dim):
        # Explicit env override wins; otherwise adaptively select gfx936-tuned MODE
        # by (N, K, expected_m) so DeepSeek-V4.1 shapes (N4608xK5120, N5120xK2304)
        # do not fall back to generic deepgemm DEFAULT.json (which picks 1161).
        m_str = os.environ.get(f"MEGAMOE_W4A8_MASKED_MODE_{prefix}", "").strip()
        pm_str = os.environ.get(f"MEGAMOE_W4A8_MASKED_PM_{prefix}", "").strip()
        if m_str:
            cfg = {"MODE": int(m_str)}
            if pm_str:
                cfg["PERSISTENT_MULTIPLIER"] = int(pm_str)
            return cfg
        auto_mode = None
        if n_dim == 4608 and k_dim == 5120:
            if expected_m <= 32:
                auto_mode = 1322
            elif expected_m <= 128:
                auto_mode = 1642
            else:
                auto_mode = 1644
        elif n_dim == 5120 and k_dim == 2304:
            if expected_m <= 16:
                auto_mode = 1162
            elif expected_m <= 32:
                auto_mode = 1322
            elif expected_m <= 128:
                auto_mode = 1642
            else:
                auto_mode = 1644
        if auto_mode is None and not pm_str:
            return None
        cfg = {}
        if auto_mode is not None:
            cfg["MODE"] = auto_mode
        if pm_str:
            cfg["PERSISTENT_MULTIPLIER"] = int(pm_str)
        return cfg

    cfg1 = _select_masked_cfg("1", 2 * intermediate, hidden)
    cfg2 = _select_masked_cfg("2", hidden, intermediate)

    masked_gemm(
        (x_masked, x_sf_masked),
        (w13_w, w13_s),
        gate_up_masked,
        masked_m,
        expected_m,
        config=cfg1,
    )

    # 3. Flattened 1-wave-per-valid-row SwiGLU + clamp + INT8 quant
    w4a8_ext.silu_mul_clamp_quant_masked_d2304(
        gate_up_masked,
        float(activation_clamp),
        work_offsets,
        act_masked,
        act_sf_masked,
    )

    # 4. Masked W4A8 HIPC GEMM 2 (w2)
    masked_gemm(
        (act_masked, act_sf_masked),
        (w2_w, w2_s),
        down_masked,
        masked_m,
        expected_m,
        config=cfg2,
    )

    # 5. Optional shared-expert overlap event + scatter rank partials
    ev_shared_start = None
    if launch_shared_hook is not None:
        ev_shared_start = getattr(p, "_w4a8_ev_shared_start", None)
        if ev_shared_start is None:
            ev_shared_start = torch.cuda.Event()
            p._w4a8_ev_shared_start = ev_shared_start
        ev_shared_start.record(torch.cuda.current_stream())

    w4a8_ext.scatter_rank_partials(
        p.buffer,
        inverse,
        route_weights,
        down_masked.view(local_experts * m_cap, hidden),
        *args,
        eff_active_cap,
    )
    if launch_shared_hook is not None:
        p._w4a8_pending_shared_ev = ev_shared_start

    # 6. Post-scatter barrier + combine
    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)
    if launch_shared_hook is not None:
        ev_start = getattr(p, "_w4a8_pending_shared_ev", None)
        p._w4a8_pending_shared_ev = None
        hook_out = launch_shared_hook(ev_start)
        if shared_out is None and hook_out is not None:
            shared_out = hook_out

    if tokens or zero_memset:
        w4a8_ext.combine_routes(
            p.buffer,
            None,
            y,
            *args,
            True,
            True,
            float(routed_scaling_factor),
            shared_out,
            masked_m if zero_memset else None,
        )


def w4a8_mega_moe(y, l1_weights, l2_weights, sym_buffer,
                  cumulative_local_expert_recv_stats=None, *, activation_clamp=None,
                  combine_group_map=None, gemm_config=None,
                  routed_scaling_factor=1.0, shared_out=None,
                  launch_shared_hook=None, active_capacity=None):
    """Consume staged INT8 inputs and physical expert IDs in ``sym_buffer``.

    Weights use DeepGEMM's HIPC N32 packing and true per-channel scales.
    ``y.shape[0]`` is this rank's token count; ranks may have different counts.
    All ranks must call, including ranks with no local input tokens.
    ``combine_group_map`` maps physical experts to their canonical EP rank
    for the two-level BF16 reduction, preserving baseline rounding under EPLB.
    """
    if sym_buffer.quant_mode != "w4a8":
        raise ValueError("W4A8 requires SymmBuffer(quant_mode='w4a8')")
    is_capturing = torch.cuda.is_current_stream_capturing()
    if os.environ.get("MEGAMOE_W4A8_MASKED_DECODE", "0") == "1":
        if cumulative_local_expert_recv_stats is not None:
            raise NotImplementedError("Use SGLang's logical expert distribution recorder for offline EPLB")
        return _w4a8_mega_moe_masked(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp=activation_clamp,
            combine_group_map=combine_group_map,
            routed_scaling_factor=routed_scaling_factor,
            shared_out=shared_out,
            launch_shared_hook=launch_shared_hook,
            active_capacity=active_capacity,
            is_capturing=is_capturing,
        )
    if is_capturing:
        raise ValueError("W4A8 HIPC currently supports eager prefill only")
    p = sym_buffer
    rank, ranks = p.group.rank(), p.group.size()
    tokens, hidden = y.shape
    if (y.dtype != torch.bfloat16 or y.device != p.buffer.device or not y.is_contiguous()
            or hidden != p.hidden or tokens > p.num_max_tokens_per_rank):
        raise ValueError("invalid W4A8 output shape, dtype, device or layout")
    local_experts = p.num_experts // ranks
    intermediate = p.intermediate_hidden
    if gemm_config is None:
        block_m = int(os.environ.get("MEGAMOE_W4A8_BLOCK_M", "64"))
        n_loop = int(os.environ.get("MEGAMOE_W4A8_N_LOOP", "4"))
        # Per-GEMM overrides: l1 (gate_up) and l2 (down) have different K/N and
        # therefore different weight-traffic behavior.
        block_m2 = int(os.environ.get("MEGAMOE_W4A8_BLOCK_M_2", str(block_m)))
        n_loop2 = int(os.environ.get("MEGAMOE_W4A8_N_LOOP_2", str(n_loop)))
        gemm_config = ((block_m, n_loop), (block_m2, n_loop2))
    (block_m1, n_loop1), (block_m2, n_loop2) = gemm_config
    mode1_env = os.environ.get("MEGAMOE_W4A8_MODE_1", "")
    mode2_env = os.environ.get("MEGAMOE_W4A8_MODE_2", "")
    mode1 = int(mode1_env) if mode1_env else None
    mode2 = int(mode2_env) if mode2_env else None
    def _mode_align(m, default_bm):
        if m is None:
            return default_bm
        if m == 1006:
            return 128
        if m == 1002:
            return 64
        if m in (80128, 81128, 82128, 83128):
            return 128
        if m in (80064, 81064, 82064, 83064):
            return 64
        bm = (m // 10) % 1000
        return bm if bm in (32, 64, 128, 256) else default_bm
    if active_capacity is None or os.environ.get("MEGAMOE_W4A8_ACTIVE_CAP", "1") != "1":
        eff_active_cap = p.num_max_tokens_per_rank
    else:
        eff_active_cap = min(p.num_max_tokens_per_rank, max(4, ((int(active_capacity) + 3) // 4) * 4))
    if eff_active_cap <= 64:
        sm1 = os.environ.get("MEGAMOE_W4A8_SMALL_MODE_1", "")
        sm2 = os.environ.get("MEGAMOE_W4A8_SMALL_MODE_2", "")
        if sm1:
            mode1 = int(sm1)
        if sm2:
            mode2 = int(sm2)
    align1 = _mode_align(mode1, block_m1)
    align2 = _mode_align(mode2, block_m2)
    alignment = max(64, align1, align2)
    _check_weights(l1_weights, local_experts, 2 * intermediate, hidden, y.device)
    _check_weights(l2_weights, local_experts, hidden, intermediate, y.device)
    if cumulative_local_expert_recv_stats is not None:
        raise NotImplementedError("Use SGLang's logical expert distribution recorder for offline EPLB")
    args = (ranks, p.num_experts, p.num_max_tokens_per_rank, p.num_topk, hidden, rank)
    use_w2_lds_peer = (
        os.environ.get("MEGAMOE_W4A8_W2_LDS_PEER", "0") == "1"
        and ranks == 8 and hidden == 5120 and intermediate == 2304
        and p.num_topk == 6 and local_experts <= 64
        and p.num_max_tokens_per_rank % 4 == 0 and alignment <= 256
        and hasattr(w4a8_ext, "w2_peer_predecoded_64n4")
    )
    rank_partials = (not use_w2_lds_peer and p.num_topk == 6 and combine_group_map is None and
                     os.environ.get("MEGAMOE_W4A8_RANK_PARTIALS", "1") == "1")
    inverse = None
    route_weights = None
    mapped_gather = (p.num_topk == 6 and activation_clamp is not None
                     and os.environ.get("MEGAMOE_W4A8_DEVICE_ROWS", "1") == "1")
    active_routes = ranks * eff_active_cap * p.num_topk
    if rank_partials or mapped_gather:
        if not hasattr(p, "_w4a8_inverse"):
            p._w4a8_inverse = torch.empty(ranks * p.num_max_tokens_per_rank * p.num_topk,
                                          device=y.device, dtype=torch.int32)
            p._w4a8_route_weights = torch.empty_like(p._w4a8_inverse, dtype=torch.float32)
        inverse = p._w4a8_inverse[:active_routes]
        route_weights = p._w4a8_route_weights[:active_routes]
    reuse_combine = os.environ.get("MEGAMOE_W4A8_REUSE_COMBINE", "1") == "1"
    if not reuse_combine:
        p.combine.zero_()
    if os.environ.get("MEGAMOE_SKIP_PRE_BARRIER","0")!="1":
        rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)
    if os.environ.get("MEGAMOE_W4A8_PROBE_DOUBLE_BARRIER","0")=="1":
        rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)
    offsets = w4a8_ext.count_routes(p.buffer, *args, alignment, eff_active_cap)
    device_rows = activation_clamp is not None and os.environ.get("MEGAMOE_W4A8_DEVICE_ROWS", "1") == "1"
    max_align = max(alignment, 128)
    max_routes_full = ranks * p.num_max_tokens_per_rank * p.num_topk
    max_rows_full = ((max_routes_full + local_experts * (max_align - 1) + max_align - 1)
                     // max_align) * max_align
    rows = ((active_routes + local_experts * (alignment - 1) + alignment - 1)
            // alignment) * alignment
    p._w4a8_active_rows = offsets[-1:]
    key = (max_rows_full, hidden, intermediate)
    cached = getattr(p, "_w4a8_workspace", None)
    if cached is None or cached[0] != key:
        p._w4a8_workspace = None
        cached = None
        routes_full = torch.empty(max_rows_full, dtype=torch.int32, device=y.device)
        indices_full = torch.empty_like(routes_full)
        quant_storage = torch.empty(max_rows_full * max(hidden, intermediate), dtype=torch.int8, device=y.device)
        gemm_storage = torch.empty(max_rows_full * max(2 * intermediate, hidden), dtype=torch.bfloat16, device=y.device)
        scale_full = torch.empty(max_rows_full, dtype=torch.float32, device=y.device)
        cached = (key, routes_full, indices_full, quant_storage, gemm_storage, scale_full)
        p._w4a8_workspace = cached
        p._w4a8_workspace_allocations = getattr(p, "_w4a8_workspace_allocations", 0) + 1
        if os.environ.get("MEGAMOE_ENABLE_LOGGING", "0") == "1":
            logger.info("W4A8 workspace rank=%d capacity_rows=%d bytes=%d",
                        rank, max_rows_full, max_rows_full * (max(hidden, intermediate) + 2 * max(2 * intermediate, hidden) + 12))
    _, routes_full, indices_full, quant_storage, gemm_storage, scale_full = cached
    routes = routes_full[:rows]
    indices = indices_full[:rows]
    x = quant_storage[:rows * hidden].view(rows, hidden)
    act = quant_storage[:rows * intermediate].view(rows, intermediate)
    gate_up = gemm_storage[:rows * 2 * intermediate].view(rows, 2 * intermediate)
    down = gemm_storage[:rows * hidden].view(rows, hidden)
    scale = scale_full[:rows]
    act_scale = scale.view(rows, 1)
    routes_arg = None if (not use_w2_lds_peer and rank_partials and device_rows and inverse is not None and p.num_topk <= 8 and hidden == 5120) else routes
    w4a8_ext.gather_routes(p.buffer, offsets, routes_arg, indices, x, scale, *args,
                           device_rows, inverse, route_weights, eff_active_cap)
    if rows:
        if not device_rows:
            gate_up.zero_()
        grouped_gemm((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1, mode_override=mode1)
        # Match the framework reference's BF16 activation and INT8 rounding.
        from lightop import fuse_silu_mul_clamp_quant
        from lightop.activation import fuse_silu_mul_quant

        if device_rows:
            if intermediate == 2304 and os.environ.get("MEGAMOE_W4A8_FAST_ACT", "1") == "1" and hasattr(w4a8_ext, "silu_mul_clamp_quant_d2304"):
                w4a8_ext.silu_mul_clamp_quant_d2304(
                    gate_up, float(activation_clamp), offsets[-1:], act, scale, indices)
            else:
                from lightop import fuse_silu_mul_clamp_quant_ep
                fuse_silu_mul_clamp_quant_ep(
                    gate_up.unsqueeze(0), float(activation_clamp), offsets[-1:],
                    expect_m=min(rows, 4096), output=act.unsqueeze(0), scales=act_scale.unsqueeze(0))
        elif activation_clamp is None:
            act, act_scale = fuse_silu_mul_quant(gate_up)
        else:
            act, act_scale = fuse_silu_mul_clamp_quant(gate_up, float(activation_clamp))
        if use_w2_lds_peer:
            peers = getattr(p, "_w4a8_w2_peers", None)
            if peers is None:
                peers = w4a8_ext.w2_production_peer_table(p.buffer)
                p._w4a8_w2_peers = peers
            status = getattr(p, "_w4a8_w2_status", None)
            if status is None:
                status = torch.zeros(1, dtype=torch.int32, device=y.device)
                p._w4a8_w2_status = status
            row_bases = getattr(p, "_w4a8_w2_row_bases", None)
            if row_bases is None or row_bases.numel() != rows:
                row_bases = torch.empty(rows, dtype=torch.int64, device=y.device)
                p._w4a8_w2_row_bases = row_bases
            w4a8_ext.w2_prepare_row_bases(
                indices, routes, p.buffer, peers, status, row_bases,
                p.num_max_tokens_per_rank, rank, local_experts,
            )
            w4a8_ext.w2_peer_predecoded_64n4(
                act, l2_weights[0], act_scale, l2_weights[1], indices,
                p.buffer, row_bases, status, p.num_max_tokens_per_rank, rank,
            )
        else:
            grouped_gemm((act, act_scale), l2_weights, down, indices, block_m=block_m2, n_loop=n_loop2, mode_override=mode2)
            ev_shared_start = None
            if launch_shared_hook is not None:
                ev_shared_start = getattr(p, "_w4a8_ev_shared_start", None)
                if ev_shared_start is None:
                    ev_shared_start = torch.cuda.Event()
                    p._w4a8_ev_shared_start = ev_shared_start
                ev_shared_start.record(torch.cuda.current_stream())
            if rank_partials:
                w4a8_ext.scatter_rank_partials(p.buffer, inverse, route_weights, down, *args, eff_active_cap)
            else:
                w4a8_ext.scatter_routes(p.buffer, routes, down, *args,
                                       os.environ.get("MEGAMOE_W4A8_VECTOR_SCATTER", "1") == "1", eff_active_cap)
            if launch_shared_hook is not None:
                p._w4a8_pending_shared_ev = ev_shared_start
    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)
    if launch_shared_hook is not None:
        ev_start = getattr(p, "_w4a8_pending_shared_ev", None)
        p._w4a8_pending_shared_ev = None
        hook_out = launch_shared_hook(ev_start)
        if shared_out is None and hook_out is not None:
            shared_out = hook_out
    if tokens:
        w4a8_ext.combine_routes(p.buffer, combine_group_map, y, *args,
                                os.environ.get("MEGAMOE_W4A8_COMPACT_COMBINE", "1") == "1", rank_partials,
                                float(routed_scaling_factor), shared_out)
    # Combine reads only local slots. The next start barrier gates peer reuse,
    # and all earlier peer input reads have finished at the post-scatter barrier.
    if not reuse_combine:
        rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=18)

# Stubs for module: _C

from typing import Any, Optional
import torch


def set_num_sms(*args, **kwargs) -> Any: ...


def get_num_sms(*args, **kwargs) -> Any: ...


def set_tc_util(*args, **kwargs) -> Any: ...


def get_tc_util(*args, **kwargs) -> Any: ...


def set_pdl(*args, **kwargs) -> Any: ...


def get_pdl(*args, **kwargs) -> Any: ...


def set_ignore_compile_dims(*args, **kwargs) -> Any: ...


def set_block_size_multiple_of(*args, **kwargs) -> Any: ...


def init(*args, **kwargs) -> Any: ...


def set_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_theoretical_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_hip_ipc_handle(
    tensor: torch.Tensor
) -> bytes: ...


def allocate_hip_ipc_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_ipc_signal_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_fabric_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_fabric_signal_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def open_hip_ipc_handles(
    handles: list[bytes],
    local_rank: int
) -> list[int]: ...


def open_hip_fabric_handles(
    handles: list[bytes],
    local_rank: int
) -> list[int]: ...


def close_hip_ipc_handles(
    ptrs: list[int]
) -> None: ...


def close_hip_fabric_handles(
    ptrs: list[int]
) -> None: ...


def free_hip_ipc_buffer(
    ptr_value: int
) -> None: ...


def free_hip_ipc_signal_buffer(
    ptr_value: int
) -> None: ...


def cublaslt_gemm_nt(*args, **kwargs) -> Any: ...


def cublaslt_gemm_nn(*args, **kwargs) -> Any: ...


def cublaslt_gemm_tn(*args, **kwargs) -> Any: ...


def cublaslt_gemm_tt(*args, **kwargs) -> Any: ...


def set_num_sms(*args, **kwargs) -> Any: ...


def get_num_sms(*args, **kwargs) -> Any: ...


def set_tc_util(*args, **kwargs) -> Any: ...


def get_tc_util(*args, **kwargs) -> Any: ...


def set_pdl(*args, **kwargs) -> Any: ...


def get_pdl(*args, **kwargs) -> Any: ...


def set_ignore_compile_dims(*args, **kwargs) -> Any: ...


def set_block_size_multiple_of(*args, **kwargs) -> Any: ...


def init(*args, **kwargs) -> Any: ...


def set_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_theoretical_mk_alignment_for_contiguous_layout(*args, **kwargs) -> Any: ...


def get_hip_ipc_handle(
    tensor: torch.Tensor
) -> bytes: ...


def allocate_hip_ipc_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_ipc_signal_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_fabric_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def allocate_hip_fabric_signal_buffer(
    num_bytes: int
) -> tuple[Any, ...]: ...


def open_hip_ipc_handles(
    handles: list[bytes],
    local_rank: int
) -> list[int]: ...


def open_hip_fabric_handles(
    handles: list[bytes],
    local_rank: int
) -> list[int]: ...


def close_hip_ipc_handles(
    ptrs: list[int]
) -> None: ...


def close_hip_fabric_handles(
    ptrs: list[int]
) -> None: ...


def free_hip_ipc_buffer(
    ptr_value: int
) -> None: ...


def free_hip_ipc_signal_buffer(
    ptr_value: int
) -> None: ...


def cublaslt_gemm_nt(*args, **kwargs) -> Any: ...


def cublaslt_gemm_nn(*args, **kwargs) -> Any: ...


def cublaslt_gemm_tn(*args, **kwargs) -> Any: ...


def cublaslt_gemm_tt(*args, **kwargs) -> Any: ...


def get_token_alignment_for_mega_moe() -> int: ...


def get_symm_buffer_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    arg6: bool,
    arg7: str,
    use_int8_dispatch: bool = False
) -> tuple[int]: ...


def get_mega_moe_route_scratch_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    arg6: bool,
    arg7: str,
    ll_capacity_tokens_per_rank: int = -1,
    enable_ll_scratch: bool = True,
    use_int8_dispatch: bool = False
) -> int: ...


def get_mega_moe_hip_build_config() -> dict[str, Any]: ...


def set_mega_moe_peer_ptrs(
    sym_buffer: torch.Tensor,
    sym_buffer_ptrs: list[int],
    signal_ptrs: list[int]
) -> None: ...


def mega_moe_pre_dispatch(
    MEGA_MOE_PREDISPATCH_API_ARGS: Any
) -> None: ...


def mega_moe_pre_dispatch_int8(
    MEGA_MOE_PREDISPATCH_API_ARGS: Any
) -> None: ...


def transform_sf_into_required_layout(
    sf: torch.Tensor,
    arg1: int,
    arg2: int,
    arg3: tuple[int, int, int],
    arg4: Optional[int] = None,
    arg5: Optional[bool] = None,
    arg6: bool = False
) -> torch.Tensor: ...


def deepep_deepgemm_preprocess_channelwise(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    all_tokens: int
) -> tuple[Any, ...]: ...


def deepep_deepgemm_postprocess_channelwise(
    recv_y: torch.Tensor,
    l2_out: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    output_index: torch.Tensor,
    apply_topk_weights: bool = False
) -> None: ...


def get_token_alignment_for_mega_moe() -> int: ...


def get_symm_buffer_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    arg6: bool,
    arg7: str,
    use_int8_dispatch: bool = False
) -> tuple[int]: ...


def get_mega_moe_route_scratch_size_for_mega_moe(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    arg6: bool,
    arg7: str,
    ll_capacity_tokens_per_rank: int = -1,
    enable_ll_scratch: bool = True,
    use_int8_dispatch: bool = False
) -> int: ...


def get_mega_moe_hip_build_config() -> dict[str, Any]: ...


def set_mega_moe_peer_ptrs(
    sym_buffer: torch.Tensor,
    sym_buffer_ptrs: list[int],
    signal_ptrs: list[int]
) -> None: ...


def mega_moe_pre_dispatch(
    MEGA_MOE_PREDISPATCH_API_ARGS: Any
) -> None: ...


def mega_moe_pre_dispatch_int8(
    MEGA_MOE_PREDISPATCH_API_ARGS: Any
) -> None: ...


def transform_sf_into_required_layout(
    sf: torch.Tensor,
    arg1: int,
    arg2: int,
    arg3: tuple[int, int, int],
    arg4: Optional[int] = None,
    arg5: Optional[bool] = None,
    arg6: bool = False
) -> torch.Tensor: ...


def deepep_deepgemm_preprocess_channelwise(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    all_tokens: int
) -> tuple[Any, ...]: ...


def deepep_deepgemm_postprocess_channelwise(
    recv_y: torch.Tensor,
    l2_out: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    output_index: torch.Tensor,
    apply_topk_weights: bool = False
) -> None: ...


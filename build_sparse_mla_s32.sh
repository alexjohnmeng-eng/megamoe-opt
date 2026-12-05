#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
ARCH="${PYTORCH_ROCM_ARCH:-gfx936}"
SRC="$ROOT/megamoe/dcu_megamoe_opt/csrc/kernels/sparse_mla_s32.cu"
EXT_SUFFIX="$(python3 -c "import sysconfig; print(sysconfig.get_config_var(\"EXT_SUFFIX\"))")"
OUT="$ROOT/megamoe/dcu_megamoe_opt/sparse_mla_s32_ext${EXT_SUFFIX}"
PYINC="$(python3 -c "import sysconfig; print(sysconfig.get_path(\"include\"))")"
TORCH_DIR="$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")"
ABI="$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")"
CODE_OBJ=5
if [ -f /opt/dtk/dcc/dccgcn/bitcode/oclc_abi_version_600.bc ]; then CODE_OBJ=6; fi

aicc -O3 -std=c++17 -DNDEBUG -DUSE_ROCM -D__HIP_PLATFORM_AMD__ \
  -DTORCH_EXTENSION_NAME=sparse_mla_s32_ext \
  -ffast-math -fno-finite-math-only -Rpass-analysis=kernel-resource-usage \
  --offload-arch="$ARCH" -mcode-object-version="$CODE_OBJ" \
  -mllvm=-support-768-vgprs=true \
  -mllvm=-disable-machine-sink \
  -mllvm=-disable-code-sink \
  -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false \
  -mllvm=-allow-gvn-convergent-call=true \
  -mllvm=-disallow-uniform-vmed3-combine=true \
  -mllvm=-hcu-pre-emit-load-store-opt=false \
  -mllvm=-amdgpu-early-inline-all=true \
  -mllvm=-amdgpu-function-calls=false \
  --gpu-max-threads-per-block=256 \
  -fPIC -D_GLIBCXX_USE_CXX11_ABI="$ABI" \
  -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" -I"$TORCH_DIR/include/THH" -I"$PYINC" \
  -shared "$SRC" \
  -L"$TORCH_DIR/lib" -L/opt/dtk/lib -L/opt/dtk/hip/lib \
  -lc10 -ltorch -ltorch_cpu -ltorch_python -lc10_hip -ltorch_hip -lamdhip64 \
  -Wl,-rpath,"$TORCH_DIR/lib" \
  -o "$OUT" 2>&1 | tee "$ROOT/build_sparse_mla_s32.log"

grep -E "remark:|vgpr|sgpr|Scratch|LDS|Occupancy" "$ROOT/build_sparse_mla_s32.log" || true
ls -lh "$OUT"

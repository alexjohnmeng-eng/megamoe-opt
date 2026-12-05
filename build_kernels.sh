#!/usr/bin/env bash
# Unified build & verification script for DCU custom HIP kernels in megamoe_src.
# Builds:
#   - megamoe.dcu_megamoe_opt.w4a8_ext           (via setup.py, MEGAMOE_BUILD_W4A8=1)
#   - megamoe.dcu_megamoe_opt.sparse_mla_s32_ext (via build_sparse_mla_s32.sh / aicc)
#   - megamoe.dcu_megamoe_opt.fp4_mqa_int8_ext   (via build_fp4_mqa_int8.sh / aicc)
#
# Usage:
#   ./build_kernels.sh [all|w4a8|sparse_mla|fp4_mqa_int8|check] [--clean] [--arch gfx936] [--jobs 16] [--no-check]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="all"
CLEAN=0
DO_CHECK=1
ARCH="${PYTORCH_ROCM_ARCH:-gfx936}"
JOBS="${MAX_JOBS:-16}"

usage() {
  cat <<USAGE
Usage: $(basename "$0") [TARGET] [OPTIONS]

Targets:
  all           Build w4a8_ext, sparse_mla_s32_ext, and fp4_mqa_int8_ext (default)
  w4a8          Build only megamoe.dcu_megamoe_opt.w4a8_ext
  sparse_mla    Build only megamoe.dcu_megamoe_opt.sparse_mla_s32_ext
  fp4_mqa_int8  Build only megamoe.dcu_megamoe_opt.fp4_mqa_int8_ext
  check         Skip build; verify in-place .so loading and exported symbols

Options:
  --clean       Remove build/ directory before compiling w4a8_ext
  --arch ARCH   Target ROCm/DCU arch (default: gfx936)
  --jobs N      Parallel compilation jobs (default: 16)
  --no-check    Skip post-build import & symbol verification
  -h, --help    Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    all|w4a8|sparse_mla|fp4_mqa_int8|check)
      TARGET="$1"; shift ;;
    --clean)
      CLEAN=1; shift ;;
    --arch)
      ARCH="$2"; shift 2 ;;
    --jobs)
      JOBS="$2"; shift 2 ;;
    --no-check)
      DO_CHECK=0; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

cd "$ROOT"

build_w4a8() {
  echo "=== [1/3] Building w4a8_ext (arch=${ARCH}, jobs=${JOBS}, clean=${CLEAN}) ==="
  local t0=$SECONDS
  if [[ "$CLEAN" == "1" ]]; then
    rm -rf "$ROOT/build"
  fi
  PYTORCH_ROCM_ARCH="$ARCH" MEGAMOE_BUILD_W4A8=1 MAX_JOBS="$JOBS" \
    python3 "$ROOT/setup.py" build_ext --inplace 2>&1 | tee "$ROOT/build_w4a8_ext.log"
  echo "=== w4a8_ext built in $((SECONDS - t0))s ==="
}

build_sparse_mla() {
  echo "=== [2/3] Building sparse_mla_s32_ext (arch=${ARCH}) ==="
  local t0=$SECONDS
  PYTORCH_ROCM_ARCH="$ARCH" bash "$ROOT/build_sparse_mla_s32.sh"
  echo "=== sparse_mla_s32_ext built in $((SECONDS - t0))s ==="
}

build_fp4_mqa_int8() {
  echo "=== [3/3] Building fp4_mqa_int8_ext (arch=${ARCH}) ==="
  local t0=$SECONDS
  PYTORCH_ROCM_ARCH="$ARCH" bash "$ROOT/build_fp4_mqa_int8.sh"
  echo "=== fp4_mqa_int8_ext built in $((SECONDS - t0))s ==="
}

verify_extensions() {
  echo "=== Verifying megamoe_src extensions and exported symbols ==="
  PYTHONPATH="$ROOT" python3 - << "PY"
import hashlib
import importlib
import pathlib
import re

root = pathlib.Path.cwd().resolve()
kdir = root / "megamoe" / "dcu_megamoe_opt" / "csrc" / "kernels"

def check_mod(name):
    mod = importlib.import_module(name)
    fpath = pathlib.Path(mod.__file__).resolve()
    try:
        fpath.relative_to(root)
    except ValueError:
        raise SystemExit(f"[FAIL] {name} loaded from outside megamoe_src: {fpath}")
    h = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16] if fpath.suffix == ".so" else "-"
    sz_kb = fpath.stat().st_size // 1024
    print(f"  [OK] {name} -> {fpath.relative_to(root)} ({sz_kb} KB, sha256:{h})")
    return mod

check_mod("megamoe")
check_mod("megamoe._C")
w4a8_ext = check_mod("megamoe.dcu_megamoe_opt.w4a8_ext")
smla_ext = check_mod("megamoe.dcu_megamoe_opt.sparse_mla_s32_ext")
mqa_ext = check_mod("megamoe.dcu_megamoe_opt.fp4_mqa_int8_ext")

def parse_defs(cu_file):
    txt = (kdir / cu_file).read_text(errors="ignore")
    return re.findall(r"m\.def\(\s*\"([^\"]+)\"", txt)

for label, mod, cu in [
    ("w4a8_ext", w4a8_ext, "w4a8_route.cu"),
    ("sparse_mla_s32_ext", smla_ext, "sparse_mla_s32.cu"),
    ("fp4_mqa_int8_ext", mqa_ext, "fp4_mqa_int8_gfx936.cu"),
]:
    expected = parse_defs(cu)
    missing = [s for s in expected if not hasattr(mod, s)]
    if missing:
        raise SystemExit(f"[FAIL] {label} missing symbols: {missing}")
    print(f"  [OK] {label} exports verified: {len(expected)}/{len(expected)}")
PY
}

case "$TARGET" in
  all)
    build_w4a8
    build_sparse_mla
    build_fp4_mqa_int8
    [[ "$DO_CHECK" == "1" ]] && verify_extensions
    ;;
  w4a8)
    build_w4a8
    [[ "$DO_CHECK" == "1" ]] && verify_extensions
    ;;
  sparse_mla)
    build_sparse_mla
    [[ "$DO_CHECK" == "1" ]] && verify_extensions
    ;;
  fp4_mqa_int8)
    build_fp4_mqa_int8
    [[ "$DO_CHECK" == "1" ]] && verify_extensions
    ;;
  check)
    verify_extensions
    ;;
esac

import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = os.path.dirname(os.path.abspath(__file__))
pkg = os.path.join(root, "megamoe")
d = os.path.join(pkg, "dcu_megamoe_opt")

common_inc = [
    os.path.join(d, "include"),
    os.path.join(d, "csrc"),
    os.path.join(d, "csrc", "kernels"),
    os.path.join(d, "K1_fused"),
    os.path.join(d, "K2_fused"),
    os.path.join(d, "K3_fused"),
]
nvcc = ["-O3", "-std=c++17"]

ext_modules = []

if os.environ.get("MEGAMOE_BUILD_W4A8", "0") == "1":
    ext_modules.append(
        CUDAExtension(
            "megamoe.dcu_megamoe_opt.w4a8_ext",
            [
                os.path.join(d, "csrc", "kernels", "w4a8_route.cu"),
                os.path.join(d, "csrc", "kernels", "w4a8_gemm.cu"),
                os.path.join(d, "csrc", "kernels", "w4a8_w2_lds_peer.cu"),
                os.path.join(d, "csrc", "kernels", "mega_mhc_gfx936.cu"),
                os.path.join(d, "csrc", "kernels", "mega_moe_baseline_hip.cu"),
                os.path.join(d, "csrc", "kernels", "fp8_fp4_mqa_logits.cu"),
            ],
            include_dirs=common_inc,
            extra_compile_args={"cxx": nvcc, "nvcc": nvcc},
        )
    )

setup(name="megamoe", version="0.1", packages=["megamoe"], ext_modules=ext_modules,
      cmdclass={"build_ext": BuildExtension})

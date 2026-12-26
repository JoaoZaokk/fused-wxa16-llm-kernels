# Copyright 2026 JoaoZaokk
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused WxA16 GEMV & LLM elementwise CUDA kernels (pure C ABI, zero libtorch lock-in)."""

from .ops import (
    fused_geglu_bf16,
    fused_gemv_fp8_e4m3_per_ch,
    fused_gemv_int4_g32_sym,
    fused_gemv_int4_g128_asym,
    fused_gemv_int4_g128_gptq,
    fused_gemv_int4_g128_sym,
    fused_gemv_int8_per_ch,
    fused_gemv_nvfp4_g16,
    fused_hadamard_bf16,
    fused_rmsnorm_bf16,
    fused_rope_neox_bf16,
    fused_swiglu_bf16,
    get_library_path,
    pack_int4_g128_asym,
    pack_int4_g128_sym,
    repack_gptq_to_rowmajor,
)
from .patcher import patch_llm_fused
from .static_kv_cudagraph import CUDAGraphDecoder, SimpleStaticKVCache

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "get_library_path",
    "fused_gemv_int8_per_ch",
    "fused_gemv_fp8_e4m3_per_ch",
    "fused_gemv_int4_g32_sym",
    "fused_gemv_int4_g128_sym",
    "fused_gemv_int4_g128_asym",
    "fused_gemv_int4_g128_gptq",
    "fused_gemv_nvfp4_g16",
    "fused_rmsnorm_bf16",
    "fused_swiglu_bf16",
    "fused_geglu_bf16",
    "fused_rope_neox_bf16",
    "fused_hadamard_bf16",
    "pack_int4_g128_sym",
    "pack_int4_g128_asym",
    "repack_gptq_to_rowmajor",
    "patch_llm_fused",
    "SimpleStaticKVCache",
    "CUDAGraphDecoder",
]

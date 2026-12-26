---
license: apache-2.0
library_name: kernels
tags:
  - fused-kernels
  - sm86
  - pytorch
  - kernels
  - cuda
  - quantization
  - gemv
  - w4a16
  - int4
  - int8
  - fp8
  - nvfp4
  - rmsnorm
  - swiglu
  - geglu
  - rope
  - hadamard
---

# `fused-wxa16-llm-kernels`

Pure `extern "C"` ABI fused WxA16 GEMV & LLM elementwise CUDA kernels loaded via `ctypes` — **zero `libtorch` C++ ABI lock-in**, usable from any PyTorch / CUDA / Python version on Linux (`x86_64`).

Compiled as a multi-architecture fatbin (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, + PTX `compute_120`) with `nvcc 13.5 -O3 --shared -Xcompiler -fPIC` and **0 bytes register spill** across all kernels and architectures. Static `cudart` linkage: only `libstdc++`, `libm`, `libgcc_s`, and `libc` are dynamically linked.

## Included Kernels

| Kernel | Description | Formats / Shapes |
|---|---|---|
| `fused_gemv_int8_per_ch` | INT8 per-channel GEMV (`BF16` I/O, `M=1..8`) | `q: [N, K] int8`, `scale: [N] fp32` |
| `fused_gemv_fp8_e4m3_per_ch` | FP8 `e4m3fn` per-channel GEMV (exact IEEE decode via smem LUT, Ampere → Blackwell) | `q: [N, K] uint8/fp8`, `scale: [N] fp32` |
| `fused_gemv_int4_g32_sym` | Symmetric INT4 (`g=32`, `zp=8`) GEMV (`M=1..8`) | `qp: [N, K/2] uint8`, `sb: [N, K/32] fp16`, `sg: [1] fp32` |
| `fused_gemv_int4_g128_sym` | Symmetric INT4 (`g=128`, `zp=8`, signed scales preserved) coalesced GEMV (`M=1..8`) | `qp: [N, K/2] uint8`, `sb: [N, K/128] fp16`, optional `sg` |
| `fused_gemv_int4_g128_asym` | Asymmetric INT4 (`g=128`, `(q - zp) * s`) coalesced GEMV (`M=1..8`) | `qp: [N, K/2] uint8`, `sb: [N, K/128] fp16`, `zp: [N, K/128] uint8` |
| `fused_gemv_int4_g128_gptq` | Zero-repack native GPTQ / AutoRound `[K/8, N] int32` GEMV (`M=1..8`) | `qweight: [K/8, N] int32`, `scales: [K/128, N] fp16`, optional `qzeros` |
| `fused_gemv_nvfp4_g16` | NVFP4 (`E2M1` + `FP8 e4m3fn`, `g=16`) GEMV via BF16x2 LUT (`M=1..8`) | `qp: [N, K/2] uint8`, `sb: [N, K/16] uint8`, `sg: [1] fp32` |
| `fused_rmsnorm_bf16` | Fused RMSNorm (standard `w`, Gemma/Qwen3.5 `w + 1.0`, unscaled, BF16 or FP32 weights) | Arbitrary `[rows, cols]` BF16 |
| `fused_swiglu_bf16` | Vectorized `silu(gate) * up` (`BF16` I/O, `FP32` math) | Arbitrary contiguous BF16 |
| `fused_geglu_bf16` | Vectorized `gelu_tanh(gate) * up` (`BF16` I/O, `FP32` math) | Arbitrary contiguous BF16 |
| `fused_rope_neox_bf16` | In-place Q+K NeoX (`rotate_half`) RoPE with partial rotary dim & BF16/FP32 `cos/sin` | `Q: [B, Hq, S, D]`, `K: [B, Hk, S, D]` |
| `fused_hadamard_bf16` | Register + warp-shuffle normalized block Walsh-Hadamard transform (0 smem, 0 barriers for `B <= 256`) | Power-of-2 `block_size` in `{2..256}`, in-place or out-of-place |

Also includes:
- `pack_int4_g128_sym`, `pack_int4_g128_asym`, `repack_gptq_to_rowmajor`
- `patch_llm_fused(model)` — auto-detects `Gemma2/3/4`, `Qwen2/3/3.5`, `Llama`, `Mistral`, `Nemotron`, `MiniCPM`, `Dory`, `MiMo` and patches `RMSNorm` + `SwiGLU`/`GeGLU` with automatic one-shot parity verification
- `SimpleStaticKVCache` & `CUDAGraphDecoder` — zero-branch CUDA-Graph-safe static KV cache helpers

## Quick Start

```python
import torch
from kernels import get_kernel

k = get_kernel(
    "JoaoZaokk/fused-wxa16-llm-kernels",
    version=1,
    trust_remote_code=True,
)

# 1. Auto-patch RMSNorm + SwiGLU / GeGLU on a Hugging Face model
report = k.patch_llm_fused(model, verify_once=True)
print(report)

# 2. Direct fused GEMV (e.g. INT4 group_size=128 symmetric)
x = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
w = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16)
qp, sb = k.pack_int4_g128_sym(w)
y = k.fused_gemv_int4_g128_sym(x, qp, sb)

# 3. Direct zero-repack or repacked AutoRound / GPTQ layer
# y = k.fused_gemv_int4_g128_gptq(x, qweight, scales, qzeros, sym=False, zp_offset=1)
# qp, sb, zb = k.repack_gptq_to_rowmajor(qweight, scales, qzeros, sym=False, zp_offset=1)
# y = k.fused_gemv_int4_g128_asym(x, qp, sb, zb)
```

> **Note:** Prebuilt `libfused_wxa16_llm.so` targets `sm_80 / sm_86 / sm_89 / sm_90 / sm_120` (CUDA 13.5 toolkit, static cudart). You can also recompile from `csrc/fused_wxa16.cu` for any CUDA version:
> ```bash
> nvcc -O3 --shared -Xcompiler -fPIC \
>   -gencode arch=compute_80,code=sm_80 \
>   -gencode arch=compute_86,code=sm_86 \
>   -gencode arch=compute_89,code=sm_89 \
>   -gencode arch=compute_90,code=sm_90 \
>   -gencode arch=compute_120,code=sm_120 \
>   -gencode arch=compute_120,code=compute_120 \
>   csrc/fused_wxa16.cu -o libfused_wxa16_llm.so
> ```

## Benchmarks — RTX 3090 (`sm_86`, `torch 2.15.0+cu132`)

Full raw results in [`benchmarks/bench_sm86.json`](benchmarks/bench_sm86.json).

### Parity Summary (188/188 checks passed)

- Every kernel passed `cos_sim >= 0.9999` across `M in {1, 2, 4, 8}` and shapes `3840x4096`, `14336x3840`, `15360x3840`, `4096x12288`, `2560x6912` (minimum `cos_sim = 0.9999900`).
- Bit-exact BF16 (`max_abs_diff = 0.0`) on `rmsnorm_unscaled`, `swiglu_bf16`, `geglu_bf16`, `rope_neox_bf16`, and `hadamard_b2/4/8/16/64/256`.

### Kernel Micro-Benchmarks (CUDA Events, median of 5 × 80 iters)

| Kernel | Shape | Fused (ms) | Eager (ms) | Effective GB/s | Speedup vs Eager |
|---|---:|---:|---:|---:|---:|
| `fused_gemv_int8_per_ch` | `15360x3840` | 0.1645 | 1.5635 | 359.1 | 9.50× |
| `fused_gemv_fp8_e4m3_per_ch` | `15360x3840` | 0.0730 | 1.6551 | 809.2 | 22.67× |
| `fused_gemv_int4_g32_sym` | `15360x3840` | 0.0418 | 4.0846 | 795.5 | 97.83× |
| `fused_gemv_int4_g128_sym` | `15360x3840` | 0.0387 | 3.3499 | 787.5 | 86.63× |
| `fused_gemv_int4_g128_asym` | `15360x3840` | 0.0401 | 3.3485 | 770.8 | 83.50× |
| `fused_gemv_int4_g128_gptq` | `12288x4096` | 0.0793 | 2.8728 | 327.7 | 36.23× |
| `fused_gemv_nvfp4_g16` | `15360x3840` | 0.0592 | 4.6849 | 561.4 | 79.19× |
| `fused_rmsnorm_bf16` | `512x4096` | 0.0127 | 0.1429 | 660.6 | 11.24× |
| `fused_swiglu_bf16` | `512x12288` | 0.0480 | 0.0816 | 786.0 | 1.70× |
| `fused_geglu_bf16` | `512x15360` | 0.0600 | 0.1022 | 786.5 | 1.70× |
| `fused_rope_neox_bf16` | `1x32/8x512x128` | 0.0199 | 0.1014 | 540.0 | 5.09× |
| `fused_hadamard_bf16_b128` | `512x4096` | 0.0098 | 0.0139 | 856.7 | 1.42× |

*(Note: on idle-clocks-warm desktop runs, `fused_gemv_int8_per_ch` also measured `0.0707 ms / 835.6 GB/s / 22.62×` in an earlier run; the table above records the exact single-run values saved in `benchmarks/bench_sm86.json`.)*

### Real Model Verification

1. **Real AutoRound W4A16 layer** (`Qwen3_5` 9B `layers.0.mlp.gate_proj`, `12288x4096`, `auto_round:auto_gptq`, signed scales):
   - Zero-repack `fused_gemv_int4_g128_gptq`: `cos_sim = 0.9999956`, `0.1074 ms`
   - Repacked `fused_gemv_int4_g128_asym`: `cos_sim = 0.9999957`, `0.0624 ms` vs `0.2389 ms` cuBLAS BF16 `F.linear` (**3.83× faster**)
2. **Real `Qwen3_5ForConditionalGeneration` (9B BF16) E2E `patch_llm_fused(model)`**:
   - Auto-detected `family="qwen3_5"`, patched **81 `Qwen3_5RMSNorm`** (`max_abs_diff = 0.0`) and **32 `Qwen3_5MLP` (`SwiGLU`)** layers.
   - Decode throughput (48 tokens, greedy): **`31.51 tok/s` → `35.43 tok/s` (`1.124×`)** using only norm + SwiGLU fusion (with pure-PyTorch `causal_conv1d` / `gated_delta_rule` fallbacks).
   - Greedy token agreement: `32/48` (exact match through token 32; divergence at token 33 from 1-ULP FP32 `silu` tie-break rounding).

## Packing Format Reference

- **`int4_g32_sym` / `int4_g128_sym`**: `q_packed [N, K/2] uint8` — low nibble (`b & 0xF`) is even column `2*i`, high nibble (`b >> 4`) is odd column `2*i+1`, representing `nibble - 8` (`[-8..+7]`). Block scales `s_blk [N, K/G] fp16`. `int4_g128_sym` preserves signed scales (AutoRound/GPTQ friendly).
- **`int4_g128_asym`**: Same nibble layout with `z_blk [N, K/128] uint8`; dequantized as `(nibble - z_blk) * s_blk`.
- **`int4_g128_gptq`**: Native AutoRound/GPTQ `qweight [K/8, N] int32` (8 nibbles packed along `K`), `scales [K/128, N] fp16`, optional `qzeros [K/128, N/8] int32` (`zp_offset=1` for GPTQ v1 / `auto_round:auto_gptq`).
- **`nvfp4_g16`**: `q_packed [N, K/2] uint8` storing IEEE E2M1 codes (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), `s_blk [N, K/16] uint8/fp8_e4m3fn`, `s_global [1] fp32`.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).

## Mirrors & Installation

- **GitHub (source + prebuilt `.so` Release `v1.0.0`):** https://github.com/JoaoZaokk/fused-wxa16-llm-kernels
- **Hugging Face (`library_name: kernels`):** https://huggingface.co/JoaoZaokk/fused-wxa16-llm-kernels

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

local_dir = snapshot_download("JoaoZaokk/fused-wxa16-llm-kernels", revision="v1")
k = get_local_kernel(Path(local_dir))
```

> Note: published as a public `model` repository with `library_name: kernels` and `tags: [kernels]` because `repo_type="kernel"` repository creation is currently restricted on this HF account.

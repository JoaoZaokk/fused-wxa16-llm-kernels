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
"""Pure ctypes bindings for libfused_wxa16_llm.so (zero libtorch ABI dependency)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch

_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None


def _load_library() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    candidates = [
        Path(__file__).resolve().parent / "libfused_wxa16_llm.so",
    ]
    last_err: Optional[Exception] = None
    for path in candidates:
        if path.exists():
            try:
                lib = ctypes.CDLL(str(path))
                _bind_signatures(lib)
                _LIB = lib
                _LIB_PATH = path
                return lib
            except Exception as exc:  # pragma: no cover
                last_err = exc
    raise RuntimeError(
        f"Failed to load libfused_wxa16_llm.so from {candidates}: {last_err}"
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cf = ctypes.c_float
    cu64 = ctypes.c_uint64

    lib.launch_fused_int8_per_ch.argtypes = [vp, vp, vp, vp, ci, ci, ci, cu64]
    lib.launch_fused_int8_per_ch.restype = ci

    lib.launch_fused_fp8_per_ch.argtypes = [vp, vp, vp, vp, ci, ci, ci, cu64]
    lib.launch_fused_fp8_per_ch.restype = ci

    lib.launch_fused_nvfp4_g16.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, cu64]
    lib.launch_fused_nvfp4_g16.restype = ci

    lib.launch_fused_int4_g32.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, cu64]
    lib.launch_fused_int4_g32.restype = ci

    lib.launch_fused_int4_g128_sym.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, cu64]
    lib.launch_fused_int4_g128_sym.restype = ci

    lib.launch_fused_int4_g128_asym.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cu64]
    lib.launch_fused_int4_g128_asym.restype = ci

    lib.launch_fused_int4_g128_gptq.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cu64]
    lib.launch_fused_int4_g128_gptq.restype = ci

    lib.launch_fused_rmsnorm_bf16.argtypes = [vp, vp, vp, ci, ci, cf, ci, ci, ci, cu64]
    lib.launch_fused_rmsnorm_bf16.restype = ci

    lib.launch_fused_swiglu_bf16.argtypes = [vp, vp, vp, ci64, cu64]
    lib.launch_fused_swiglu_bf16.restype = ci

    lib.launch_fused_geglu_bf16.argtypes = [vp, vp, vp, ci64, cu64]
    lib.launch_fused_geglu_bf16.restype = ci

    lib.launch_fused_rope_neox_bf16.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, ci64, ci, cu64
    ]
    lib.launch_fused_rope_neox_bf16.restype = ci

    lib.launch_fused_hadamard_bf16.argtypes = [vp, vp, ci64, ci, cu64]
    lib.launch_fused_hadamard_bf16.restype = ci


def get_library_path() -> Optional[Path]:
    _load_library()
    return _LIB_PATH


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _check_bf16_cuda_2d(x: torch.Tensor, name: str = "x") -> torch.Tensor:
    if not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be a CUDA bfloat16 tensor, got {x.device} {x.dtype}")
    return x if x.is_contiguous() else x.contiguous()


# ---------------------------------------------------------------------------
# WxA16 GEMV ops (M=1..8, BF16 I/O)
# ---------------------------------------------------------------------------

def fused_gemv_int8_per_ch(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused INT8 per-channel GEMV: out = x @ (q * scale[:, None]).T.

    Args:
        x: [..., K] bfloat16 CUDA (1 <= prod(leading) <= 8, K % 16 == 0)
        q: [N, K] int8 CUDA contiguous
        scale: [N] float32 CUDA contiguous
    """
    lib = _load_library()
    orig_shape = x.shape
    K = int(q.shape[1])
    N = int(q.shape[0])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    q_c = q if q.is_contiguous() else q.contiguous()
    sc_c = scale if scale.is_contiguous() else scale.contiguous()
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_int8_per_ch(
        x2.data_ptr(), q_c.data_ptr(), sc_c.data_ptr(), out.data_ptr(),
        M, N, K, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_int8_per_ch failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_fp8_e4m3_per_ch(
    x: torch.Tensor,
    q: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused FP8 E4M3FN per-channel GEMV (exact IEEE decode on sm_80/86/89/90/120).

    Args:
        x: [..., K] bfloat16 CUDA (1 <= M <= 8, K % 16 == 0)
        q: [N, K] uint8 or float8_e4m3fn CUDA contiguous
        scale: [N] float32 CUDA contiguous
    """
    lib = _load_library()
    orig_shape = x.shape
    K = int(q.shape[1])
    N = int(q.shape[0])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    q_c = q if q.is_contiguous() else q.contiguous()
    sc_c = scale if scale.is_contiguous() else scale.contiguous()
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_fp8_per_ch(
        x2.data_ptr(), q_c.data_ptr(), sc_c.data_ptr(), out.data_ptr(),
        M, N, K, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_fp8_per_ch failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_nvfp4_g16(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    s_blk: torch.Tensor,
    s_global: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused NVFP4 (E2M1 + FP8 E4M3FN group_size=16) GEMV.

    Args:
        x: [..., K] bfloat16 CUDA (1 <= M <= 8, K % 16 == 0)
        q_packed: [N, K/2] uint8 (low nibble=even col, high nibble=odd col)
        s_blk: [N, K/16] uint8 or float8_e4m3fn
        s_global: optional [1] float32 (defaults to 1.0 when None)
    """
    lib = _load_library()
    orig_shape = x.shape
    N = int(q_packed.shape[0])
    K_half = int(q_packed.shape[1])
    K = K_half * 2
    ng = int(s_blk.shape[1])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    qp = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    sb = s_blk if s_blk.is_contiguous() else s_blk.contiguous()
    sg_ptr = s_global.data_ptr() if s_global is not None else 0
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_nvfp4_g16(
        x2.data_ptr(), qp.data_ptr(), sb.data_ptr(), sg_ptr, out.data_ptr(),
        M, N, K_half, ng, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_nvfp4_g16 failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_int4_g32_sym(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    s_blk: torch.Tensor,
    s_global: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused symmetric INT4 (group_size=32, zero_point=8) GEMV.

    Packing: q_packed [N, K/2] uint8 with low nibble=even col, high nibble=odd col.
    """
    lib = _load_library()
    orig_shape = x.shape
    N = int(q_packed.shape[0])
    K_half = int(q_packed.shape[1])
    K = K_half * 2
    ng = int(s_blk.shape[1])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    qp = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    sb = s_blk if s_blk.is_contiguous() else s_blk.contiguous()
    sg_ptr = s_global.data_ptr() if s_global is not None else 0
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_int4_g32(
        x2.data_ptr(), qp.data_ptr(), sb.data_ptr(), sg_ptr, out.data_ptr(),
        M, N, K_half, ng, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_int4_g32 failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_int4_g128_sym(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    s_blk: torch.Tensor,
    s_global: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused symmetric INT4 (group_size=128, zero_point=8) GEMV.

    Packing: q_packed [N, K/2] uint8 with low nibble=even col, high nibble=odd col.
    s_blk: [N, K/128] float16 (signed scales preserved for AutoRound / GPTQ / AWQ).
    """
    lib = _load_library()
    orig_shape = x.shape
    N = int(q_packed.shape[0])
    K_half = int(q_packed.shape[1])
    K = K_half * 2
    ng = int(s_blk.shape[1])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    qp = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    sb = s_blk if s_blk.is_contiguous() else s_blk.contiguous()
    sg_ptr = s_global.data_ptr() if s_global is not None else 0
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_int4_g128_sym(
        x2.data_ptr(), qp.data_ptr(), sb.data_ptr(), sg_ptr, out.data_ptr(),
        M, N, K_half, ng, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_int4_g128_sym failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_int4_g128_asym(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    s_blk: torch.Tensor,
    z_blk: torch.Tensor,
    s_global: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused asymmetric INT4 (group_size=128) GEMV: w = (nibble - z_blk) * s_blk * s_global.

    Packing: q_packed [N, K/2] uint8 (low nibble=even col, high nibble=odd col).
    s_blk: [N, K/128] float16. z_blk: [N, K/128] uint8 (exact integer zero point 0..15).
    """
    lib = _load_library()
    orig_shape = x.shape
    N = int(q_packed.shape[0])
    K_half = int(q_packed.shape[1])
    K = K_half * 2
    ng = int(s_blk.shape[1])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    qp = q_packed if q_packed.is_contiguous() else q_packed.contiguous()
    sb = s_blk if s_blk.is_contiguous() else s_blk.contiguous()
    zb = z_blk if z_blk.is_contiguous() else z_blk.contiguous()
    sg_ptr = s_global.data_ptr() if s_global is not None else 0
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_int4_g128_asym(
        x2.data_ptr(), qp.data_ptr(), sb.data_ptr(), zb.data_ptr(), sg_ptr, out.data_ptr(),
        M, N, K_half, ng, _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_int4_g128_asym failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


def fused_gemv_int4_g128_gptq(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    sym: bool = True,
    zp_offset: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-repack fused GEMV for native AutoRound / GPTQ int32 checkpoints.

    Args:
        x: [..., K] bfloat16 CUDA (1 <= M <= 8, K % 128 == 0)
        qweight: [K/8, N] int32 CUDA contiguous (8 4-bit nibbles packed along K)
        scales: [K/128, N] float16 CUDA contiguous
        qzeros: optional [K/128, N/8] int32 CUDA contiguous
        sym: if True, uses fixed zero-point 8 (ignoring qzeros)
        zp_offset: 1 for GPTQ v1 / auto_round:auto_gptq (qzeros stores zp - 1), 0 for v2
    """
    lib = _load_library()
    orig_shape = x.shape
    K = int(qweight.shape[0]) * 8
    N = int(qweight.shape[1])
    x2 = _check_bf16_cuda_2d(x, "x").view(-1, K)
    M = int(x2.shape[0])
    qw = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc = scales if scales.is_contiguous() else scales.contiguous()
    qz_ptr = 0
    if (not sym) and (qzeros is not None):
        qz = qzeros if qzeros.is_contiguous() else qzeros.contiguous()
        qz_ptr = qz.data_ptr()
    if out is None:
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    rc = lib.launch_fused_int4_g128_gptq(
        x2.data_ptr(), qw.data_ptr(), sc.data_ptr(), qz_ptr, out.data_ptr(),
        M, N, K, int(sym), int(zp_offset), _stream(x2.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_int4_g128_gptq failed with rc={rc} (M={M}, N={N}, K={K})")
    return out.view(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# Packing / repacking helpers
# ---------------------------------------------------------------------------

def pack_int4_g128_sym(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, K] float/bf16 tensor into row-major symmetric INT4 g128."""
    N, K = w.shape
    assert K % 128 == 0
    wg = w.float().view(N, K // 128, 128)
    s_blk = (wg.abs().amax(dim=-1) / 7.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(wg / s_blk.float().unsqueeze(-1) + 8.0).clamp(0, 15).to(torch.uint8)
    q = q.view(N, K // 2, 2)
    q_packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return q_packed, s_blk.contiguous()


def pack_int4_g128_asym(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] float/bf16 tensor into row-major asymmetric INT4 g128."""
    N, K = w.shape
    assert K % 128 == 0
    wg = w.float().view(N, K // 128, 128)
    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)
    s_blk = ((w_max - w_min) / 15.0).clamp_min(1e-8).to(torch.float16)
    z_blk = torch.round(-w_min / s_blk.float()).clamp(0, 15).to(torch.uint8)
    q = torch.round(wg / s_blk.float().unsqueeze(-1) + z_blk.float().unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q = q.view(N, K // 2, 2)
    q_packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return q_packed, s_blk.contiguous(), z_blk.contiguous()


def repack_gptq_to_rowmajor(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    sym: bool = True,
    zp_offset: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Repack GPTQ/AutoRound [K/8, N] int32 weights to coalesced row-major [N, K/2] uint8."""
    K8, N = qweight.shape
    K = K8 * 8
    ng = scales.shape[0]
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    # Unpack [K/8, N] -> [K, N] uint8
    q_kn = ((qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(K, N).to(torch.uint8)
    # Transpose to [N, K] and pack pairs along K
    q_nk = q_kn.t().contiguous().view(N, K // 2, 2)
    q_packed = (q_nk[..., 0] | (q_nk[..., 1] << 4)).contiguous()
    s_blk = scales.t().contiguous().to(torch.float16)
    if sym or qzeros is None:
        return q_packed, s_blk, None
    z_gn = ((qzeros.unsqueeze(-1) >> shifts.view(1, 1, 8)) & 0xF).reshape(ng, -1)[:, :N].to(torch.int32)
    z_blk = (z_gn + zp_offset).clamp(0, 15).t().contiguous().to(torch.uint8)
    return q_packed, s_blk, z_blk


# ---------------------------------------------------------------------------
# Fused LLM elementwise / norm / rotary / Hadamard ops
# ---------------------------------------------------------------------------

def fused_rmsnorm_bf16(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    add_unit_offset: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused RMSNorm for BF16 CUDA tensors (standard, Gemma w+1.0, or unscaled)."""
    lib = _load_library()
    x_c = _check_bf16_cuda_2d(x, "x")
    cols = int(x_c.shape[-1])
    rows = x_c.numel() // cols
    if out is None:
        out = torch.empty_like(x_c)
    if weight is not None:
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        w_ptr = w_c.data_ptr()
        w_f32 = 1 if w_c.dtype == torch.float32 else 0
        with_scale = 1
    else:
        w_ptr = 0
        w_f32 = 0
        with_scale = 0
    rc = lib.launch_fused_rmsnorm_bf16(
        x_c.data_ptr(), w_ptr, out.data_ptr(),
        rows, cols, float(eps), with_scale, w_f32, int(add_unit_offset),
        _stream(x_c.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_rmsnorm_bf16 failed with rc={rc}")
    return out


def fused_swiglu_bf16(
    gate: torch.Tensor,
    up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused SwiGLU: out = silu(gate) * up (BF16 I/O, FP32 math)."""
    lib = _load_library()
    g = _check_bf16_cuda_2d(gate, "gate")
    u = _check_bf16_cuda_2d(up, "up")
    if g.shape != u.shape:
        raise ValueError(f"gate/up shape mismatch: {g.shape} vs {u.shape}")
    if out is None:
        out = torch.empty_like(g)
    rc = lib.launch_fused_swiglu_bf16(
        g.data_ptr(), u.data_ptr(), out.data_ptr(), g.numel(), _stream(g.device)
    )
    if rc != 0:
        raise ValueError(f"launch_fused_swiglu_bf16 failed with rc={rc}")
    return out


def fused_geglu_bf16(
    gate: torch.Tensor,
    up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused GeGLU (tanh approximation): out = gelu_tanh(gate) * up (BF16 I/O, FP32 math)."""
    lib = _load_library()
    g = _check_bf16_cuda_2d(gate, "gate")
    u = _check_bf16_cuda_2d(up, "up")
    if g.shape != u.shape:
        raise ValueError(f"gate/up shape mismatch: {g.shape} vs {u.shape}")
    if out is None:
        out = torch.empty_like(g)
    rc = lib.launch_fused_geglu_bf16(
        g.data_ptr(), u.data_ptr(), out.data_ptr(), g.numel(), _stream(g.device)
    )
    if rc != 0:
        raise ValueError(f"launch_fused_geglu_bf16 failed with rc={rc}")
    return out


def fused_rope_neox_bf16(
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """In-place NeoX (rotate_half) RoPE on Q [B, Hq, S, D] and K [B, Hk, S, D].

    Supports partial rotary dim: cos/sin shape [S, rot_dim] or [B, S, rot_dim]
    with rot_dim <= D and even. Supports BF16 or FP32 cos/sin.
    """
    lib = _load_library()
    ref = q if q is not None else k
    if ref is None:
        raise ValueError("At least one of q or k must be provided")
    if ref.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, S, D] tensors, got shape {ref.shape}")
    B, _, S, D = ref.shape
    Hq = int(q.shape[1]) if q is not None else 0
    Hk = int(k.shape[1]) if k is not None else 0
    if q is not None:
        q = _check_bf16_cuda_2d(q, "q")
    if k is not None:
        k = _check_bf16_cuda_2d(k, "k")
    cos_c = cos if cos.is_contiguous() else cos.contiguous()
    sin_c = sin if sin.is_contiguous() else sin.contiguous()
    rot_dim = int(cos_c.shape[-1])
    if cos_c.ndim == 2:
        cos_batch_stride = 0
    elif cos_c.ndim == 3:
        cos_batch_stride = int(cos_c.shape[1]) * rot_dim if cos_c.shape[0] > 1 else 0
    elif cos_c.ndim == 4:
        # Handle [B, 1, S, rot_dim]
        cos_batch_stride = int(cos_c.shape[2]) * rot_dim if cos_c.shape[0] > 1 else 0
    else:
        raise ValueError(f"Unsupported cos shape: {cos_c.shape}")
    cs_is_f32 = 1 if cos_c.dtype == torch.float32 else 0
    rc = lib.launch_fused_rope_neox_bf16(
        q.data_ptr() if q is not None else 0,
        k.data_ptr() if k is not None else 0,
        cos_c.data_ptr(),
        sin_c.data_ptr(),
        B, Hq, Hk, S, D, rot_dim, cos_batch_stride, cs_is_f32,
        _stream(ref.device),
    )
    if rc != 0:
        raise ValueError(f"launch_fused_rope_neox_bf16 failed with rc={rc}")
    return q, k


def fused_hadamard_bf16(
    x: torch.Tensor,
    block_size: int = 128,
    inplace: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast normalized block Walsh-Hadamard transform (power-of-2 block_size <= 256)."""
    lib = _load_library()
    x_c = _check_bf16_cuda_2d(x, "x")
    if inplace:
        out = x_c
    elif out is None:
        out = torch.empty_like(x_c)
    rc = lib.launch_fused_hadamard_bf16(
        x_c.data_ptr(), out.data_ptr(), x_c.numel(), int(block_size), _stream(x_c.device)
    )
    if rc != 0:
        raise ValueError(
            f"launch_fused_hadamard_bf16 failed with rc={rc} "
            f"(numel={x_c.numel()}, block_size={block_size})"
        )
    return out

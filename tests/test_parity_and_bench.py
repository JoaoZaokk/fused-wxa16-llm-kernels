# Copyright 2026 JoaoZaokk
# Licensed under the Apache License, Version 2.0 (the "License").
"""Full parity test and CUDA-event micro-benchmark suite for fused-wxa16-llm."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "torch-ext") not in sys.path:
    sys.path.insert(0, str(ROOT / "torch-ext"))

import fused_wxa16_llm as fw  # noqa: E402


def bench_cuda(fn: Callable[[], Any], warmup: int = 30, iters: int = 80, reps: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(iters):
            fn()
        ev_end.record()
        torch.cuda.synchronize()
        samples.append(float(ev_start.elapsed_time(ev_end)) / iters)
    samples.sort()
    return samples[len(samples) // 2]


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def fp8_e4m3fn_dequant_ref(q_u8: torch.Tensor) -> torch.Tensor:
    return q_u8.view(torch.float8_e4m3fn).float()


def e2m1_dequant_ref(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=codes.device,
        dtype=torch.float32,
    )
    return table[codes.long()]


def hadamard_matrix(block: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(block))).to(device=device, dtype=torch.float32)


def run_all() -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    torch.manual_seed(42)

    results: Dict[str, Any] = {
        "gpu": props.name,
        "cc": f"{props.major}.{props.minor}",
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "lib_path": str(fw.get_library_path().name),
        "parity": [],
        "benchmarks": [],
    }

    gemv_shapes = [
        (3840, 4096),
        (14336, 3840),
        (15360, 3840),
        (4096, 12288),
        (2560, 6912),
    ]
    ms = [1, 2, 4, 8]

    def record_parity(op: str, shape: str, m: int, cs: float, ma: float, min_cs: float = 0.9999) -> None:
        ok = cs >= min_cs
        results["parity"].append({
            "op": op, "shape": shape, "M": m,
            "cos_sim": round(cs, 7), "max_abs_diff": round(ma, 6), "pass": ok,
        })
        if not ok:
            raise AssertionError(f"Parity FAIL {op} {shape} M={m}: cos={cs} max_abs={ma}")

    print(f"=== Device: {props.name} (sm_{props.major}{props.minor}) | torch {torch.__version__} ===")
    # Stabilize GPU clocks before running micro-benchmarks
    _wa = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    for _ in range(15):
        _ = _wa @ _wa
    torch.cuda.synchronize()
    del _wa

    # 1. int8_per_ch
    for N, K in gemv_shapes:
        q = torch.randint(-127, 128, (N, K), device=device, dtype=torch.int8)
        sc = (torch.rand(N, device=device, dtype=torch.float32) * 0.02 + 0.001)
        w_ref = (q.float() * sc.unsqueeze(1)).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_int8_per_ch(x, q, sc)
            record_parity("int8_per_ch", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got))
        # Bench M=1
        x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
        bytes_rw = q.numel() * 1 + sc.numel() * 4 + x1.numel() * 2 + N * 2
        if (N, K) == (15360, 3840):
            t_fused = bench_cuda(lambda: fw.fused_gemv_int8_per_ch(x1, q, sc))
            t_eager = bench_cuda(lambda: F.linear(x1, (q.float() * sc.unsqueeze(1)).bfloat16()))
            results["benchmarks"].append({
                "op": "fused_gemv_int8_per_ch", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 2. fp8_e4m3_per_ch
    for N, K in gemv_shapes:
        q_f32 = torch.randn(N, K, device=device, dtype=torch.float32).clamp(-200, 200)
        q_fp8 = q_f32.to(torch.float8_e4m3fn)
        q_u8 = q_fp8.view(torch.uint8)
        sc = (torch.rand(N, device=device, dtype=torch.float32) * 0.01 + 0.0005)
        w_ref = (q_fp8.float() * sc.unsqueeze(1)).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_fp8_e4m3_per_ch(x, q_u8, sc)
            record_parity("fp8_e4m3_per_ch", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got))
        if (N, K) == (15360, 3840):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = q_u8.numel() * 1 + sc.numel() * 4 + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_fp8_e4m3_per_ch(x1, q_u8, sc))
            t_eager = bench_cuda(lambda: F.linear(x1, (q_u8.view(torch.float8_e4m3fn).float() * sc.unsqueeze(1)).bfloat16()))
            results["benchmarks"].append({
                "op": "fused_gemv_fp8_e4m3_per_ch", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 3. int4_g32_sym
    for N, K in gemv_shapes:
        ng = K // 32
        qp = torch.randint(0, 256, (N, K // 2), device=device, dtype=torch.uint8)
        sb = (torch.rand(N, ng, device=device, dtype=torch.float32) * 0.05 + 0.001).to(torch.float16)
        sg = torch.tensor([0.75], device=device, dtype=torch.float32)
        lo = (qp & 0x0F).float() - 8.0
        hi = (qp >> 4).float() - 8.0
        w_f = torch.stack([lo, hi], dim=-1).view(N, ng, 32)
        w_ref = (w_f * sb.float().clamp_min(1e-6).unsqueeze(-1) * sg).view(N, K).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_int4_g32_sym(x, qp, sb, sg)
            record_parity("int4_g32_sym", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got))
        if (N, K) == (15360, 3840):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = qp.numel() + sb.numel() * 2 + 4 + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_int4_g32_sym(x1, qp, sb, sg))
            def _eager_i4_32():
                l = (qp & 0x0F).float() - 8.0
                h = (qp >> 4).float() - 8.0
                w = (torch.stack([l, h], dim=-1).view(N, ng, 32) * sb.float().clamp_min(1e-6).unsqueeze(-1) * sg).view(N, K).bfloat16()
                return F.linear(x1, w)
            t_eager = bench_cuda(_eager_i4_32, warmup=5, iters=30)
            results["benchmarks"].append({
                "op": "fused_gemv_int4_g32_sym", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 4. int4_g128_sym (including signed AutoRound-style scales!)
    for N, K in gemv_shapes:
        ng = K // 128
        qp = torch.randint(0, 256, (N, K // 2), device=device, dtype=torch.uint8)
        sb = (torch.randn(N, ng, device=device, dtype=torch.float32) * 0.02).to(torch.float16)
        lo = (qp & 0x0F).float() - 8.0
        hi = (qp >> 4).float() - 8.0
        w_ref = (torch.stack([lo, hi], dim=-1).view(N, ng, 128) * sb.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_int4_g128_sym(x, qp, sb, None)
            record_parity("int4_g128_sym", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got))
        if (N, K) == (15360, 3840):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = qp.numel() + sb.numel() * 2 + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_int4_g128_sym(x1, qp, sb, None))
            def _eager_i4_128s():
                l = (qp & 0x0F).float() - 8.0
                h = (qp >> 4).float() - 8.0
                w = (torch.stack([l, h], dim=-1).view(N, ng, 128) * sb.float().unsqueeze(-1)).view(N, K).bfloat16()
                return F.linear(x1, w)
            t_eager = bench_cuda(_eager_i4_128s, warmup=5, iters=30)
            results["benchmarks"].append({
                "op": "fused_gemv_int4_g128_sym", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 5. int4_g128_asym
    for N, K in gemv_shapes:
        ng = K // 128
        qp = torch.randint(0, 256, (N, K // 2), device=device, dtype=torch.uint8)
        sb = (torch.randn(N, ng, device=device, dtype=torch.float32) * 0.02).to(torch.float16)
        zb = torch.randint(0, 16, (N, ng), device=device, dtype=torch.uint8)
        lo = (qp & 0x0F).float()
        hi = (qp >> 4).float()
        w_ref = ((torch.stack([lo, hi], dim=-1).view(N, ng, 128) - zb.float().unsqueeze(-1)) * sb.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_int4_g128_asym(x, qp, sb, zb, None)
            record_parity("int4_g128_asym", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got))
        if (N, K) == (15360, 3840):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = qp.numel() + sb.numel() * 2 + zb.numel() + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_int4_g128_asym(x1, qp, sb, zb, None))
            def _eager_i4_128a():
                l = (qp & 0x0F).float()
                h = (qp >> 4).float()
                w = ((torch.stack([l, h], dim=-1).view(N, ng, 128) - zb.float().unsqueeze(-1)) * sb.float().unsqueeze(-1)).view(N, K).bfloat16()
                return F.linear(x1, w)
            t_eager = bench_cuda(_eager_i4_128a, warmup=5, iters=30)
            results["benchmarks"].append({
                "op": "fused_gemv_int4_g128_asym", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 5b. int4_g128_gptq (zero-repack AutoRound/GPTQ [K/8, N] int32, sym + asym!)
    for N, K in [(12288, 4096), (4096, 12288)]:
        ng = K // 128
        qw = torch.randint(-2**31, 2**31 - 1, (K // 8, N), device=device, dtype=torch.int32)
        sc = (torch.randn(ng, N, device=device, dtype=torch.float32) * 0.02).to(torch.float16)
        qz = torch.randint(-2**31, 2**31 - 1, (ng, N // 8), device=device, dtype=torch.int32)
        shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
        w_kn = ((qw.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(K, N).float()
        w_sym = ((w_kn - 8.0).view(ng, 128, N) * sc.float().unsqueeze(1)).view(K, N).t().contiguous().bfloat16()
        z_gn = (((qz.unsqueeze(-1) >> shifts.view(1, 1, 8)) & 0xF).reshape(ng, N).float() + 1.0)
        w_asym = ((w_kn.view(ng, 128, N) - z_gn.unsqueeze(1)) * sc.float().unsqueeze(1)).view(K, N).t().contiguous().bfloat16()
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            record_parity("int4_g128_gptq_sym", f"{N}x{K}", M, cos_sim(F.linear(x, w_sym), fw.fused_gemv_int4_g128_gptq(x, qw, sc, None, sym=True)), max_abs(F.linear(x, w_sym), fw.fused_gemv_int4_g128_gptq(x, qw, sc, None, sym=True)))
            record_parity("int4_g128_gptq_asym", f"{N}x{K}", M, cos_sim(F.linear(x, w_asym), fw.fused_gemv_int4_g128_gptq(x, qw, sc, qz, sym=False, zp_offset=1)), max_abs(F.linear(x, w_asym), fw.fused_gemv_int4_g128_gptq(x, qw, sc, qz, sym=False, zp_offset=1)))
        if (N, K) == (12288, 4096):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = qw.numel() * 4 + sc.numel() * 2 + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_int4_g128_gptq(x1, qw, sc, None, sym=True))
            def _eager_gptq():
                wk = ((qw.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(K, N).float()
                w = ((wk - 8.0).view(ng, 128, N) * sc.float().unsqueeze(1)).view(K, N).bfloat16()
                return (x1 @ w)
            t_eager = bench_cuda(_eager_gptq, warmup=5, iters=30)
            results["benchmarks"].append({
                "op": "fused_gemv_int4_g128_gptq", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 6. nvfp4_g16
    for N, K in gemv_shapes:
        ng = K // 16
        qp = torch.randint(0, 256, (N, K // 2), device=device, dtype=torch.uint8)
        sb_f = (torch.rand(N, ng, device=device, dtype=torch.float32) * 0.5 + 0.01)
        sb_fp8 = sb_f.to(torch.float8_e4m3fn)
        sb_u8 = sb_fp8.view(torch.uint8)
        sg = torch.tensor([0.5], device=device, dtype=torch.float32)
        lo = e2m1_dequant_ref(qp & 0x0F)
        hi = e2m1_dequant_ref(qp >> 4)
        w_ref = (torch.stack([lo, hi], dim=-1).view(N, ng, 16) * sb_fp8.float().clamp_min(1e-6).unsqueeze(-1) * sg).view(N, K).to(torch.bfloat16)
        for M in ms:
            x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
            ref = F.linear(x, w_ref)
            got = fw.fused_gemv_nvfp4_g16(x, qp, sb_u8, sg)
            record_parity("nvfp4_g16", f"{N}x{K}", M, cos_sim(ref, got), max_abs(ref, got), min_cs=0.9999)
        if (N, K) == (15360, 3840):
            x1 = torch.randn(1, K, device=device, dtype=torch.bfloat16)
            bytes_rw = qp.numel() + sb_u8.numel() + 4 + x1.numel() * 2 + N * 2
            t_fused = bench_cuda(lambda: fw.fused_gemv_nvfp4_g16(x1, qp, sb_u8, sg))
            def _eager_nvfp4():
                l = e2m1_dequant_ref(qp & 0x0F)
                h = e2m1_dequant_ref(qp >> 4)
                w = (torch.stack([l, h], dim=-1).view(N, ng, 16) * sb_u8.view(torch.float8_e4m3fn).float().clamp_min(1e-6).unsqueeze(-1) * sg).view(N, K).bfloat16()
                return F.linear(x1, w)
            t_eager = bench_cuda(_eager_nvfp4, warmup=5, iters=30)
            results["benchmarks"].append({
                "op": "fused_gemv_nvfp4_g16", "shape": f"{N}x{K}", "M": 1,
                "fused_ms": round(t_fused, 4), "eager_ms": round(t_eager, 4),
                "gbs": round(bytes_rw / (t_fused * 1e6), 1),
                "speedup": round(t_eager / t_fused, 2),
            })

    # 7. fused_rmsnorm_bf16 (standard, gemma w+1, unscaled, f32 weight)
    for rows, cols in [(1, 3840), (1, 4096), (32, 4096), (256, 3840), (1, 256)]:
        x = torch.randn(rows, cols, device=device, dtype=torch.bfloat16)
        w_bf16 = torch.randn(cols, device=device, dtype=torch.bfloat16) * 0.2
        w_f32 = w_bf16.float()
        eps = 1e-6
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        ref_std = (x.float() * rms * w_bf16.float()).bfloat16()
        ref_gemma = (x.float() * rms * (w_bf16.float() + 1.0)).bfloat16()
        ref_nosc = (x.float() * rms).bfloat16()
        record_parity("rmsnorm_std_bf16", f"{rows}x{cols}", rows, cos_sim(ref_std, fw.fused_rmsnorm_bf16(x, w_bf16, eps=eps)), max_abs(ref_std, fw.fused_rmsnorm_bf16(x, w_bf16, eps=eps)))
        record_parity("rmsnorm_gemma_bf16", f"{rows}x{cols}", rows, cos_sim(ref_gemma, fw.fused_rmsnorm_bf16(x, w_bf16, eps=eps, add_unit_offset=True)), max_abs(ref_gemma, fw.fused_rmsnorm_bf16(x, w_bf16, eps=eps, add_unit_offset=True)))
        record_parity("rmsnorm_gemma_f32w", f"{rows}x{cols}", rows, cos_sim(ref_gemma, fw.fused_rmsnorm_bf16(x, w_f32, eps=eps, add_unit_offset=True)), max_abs(ref_gemma, fw.fused_rmsnorm_bf16(x, w_f32, eps=eps, add_unit_offset=True)))
        record_parity("rmsnorm_unscaled", f"{rows}x{cols}", rows, cos_sim(ref_nosc, fw.fused_rmsnorm_bf16(x, None, eps=eps)), max_abs(ref_nosc, fw.fused_rmsnorm_bf16(x, None, eps=eps)))
    x_b = torch.randn(512, 4096, device=device, dtype=torch.bfloat16)
    w_b = torch.randn(4096, device=device, dtype=torch.bfloat16)
    t_f = bench_cuda(lambda: fw.fused_rmsnorm_bf16(x_b, w_b, eps=1e-6))
    t_e = bench_cuda(lambda: (x_b.float() * torch.rsqrt(x_b.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w_b.float()).bfloat16())
    bytes_rw = x_b.numel() * 4 + w_b.numel() * 2
    results["benchmarks"].append({
        "op": "fused_rmsnorm_bf16", "shape": "512x4096", "M": 512,
        "fused_ms": round(t_f, 4), "eager_ms": round(t_e, 4),
        "gbs": round(bytes_rw / (t_f * 1e6), 1),
        "speedup": round(t_e / t_f, 2),
    })

    # 8. fused_swiglu_bf16
    for rows, inter in [(1, 14336), (1, 12288), (512, 12288), (256, 15360), (7, 1029)]:
        g = torch.randn(rows, inter, device=device, dtype=torch.bfloat16)
        u = torch.randn(rows, inter, device=device, dtype=torch.bfloat16)
        ref = (F.silu(g.float()) * u.float()).bfloat16()
        got = fw.fused_swiglu_bf16(g, u)
        record_parity("swiglu_bf16", f"{rows}x{inter}", rows, cos_sim(ref, got), max_abs(ref, got))
    gb = torch.randn(512, 12288, device=device, dtype=torch.bfloat16)
    ub = torch.randn(512, 12288, device=device, dtype=torch.bfloat16)
    t_f = bench_cuda(lambda: fw.fused_swiglu_bf16(gb, ub))
    t_e = bench_cuda(lambda: F.silu(gb) * ub)
    bytes_rw = gb.numel() * 6  # read gate + read up + write out
    results["benchmarks"].append({
        "op": "fused_swiglu_bf16", "shape": "512x12288", "M": 512,
        "fused_ms": round(t_f, 4), "eager_ms": round(t_e, 4),
        "gbs": round(bytes_rw / (t_f * 1e6), 1),
        "speedup": round(t_e / t_f, 2),
    })

    # 9. fused_geglu_bf16
    for rows, inter in [(1, 15360), (1, 14336), (512, 15360), (7, 1029)]:
        g = torch.randn(rows, inter, device=device, dtype=torch.bfloat16)
        u = torch.randn(rows, inter, device=device, dtype=torch.bfloat16)
        ref = (F.gelu(g.float(), approximate="tanh") * u.float()).bfloat16()
        got = fw.fused_geglu_bf16(g, u)
        record_parity("geglu_bf16", f"{rows}x{inter}", rows, cos_sim(ref, got), max_abs(ref, got))
    gb = torch.randn(512, 15360, device=device, dtype=torch.bfloat16)
    ub = torch.randn(512, 15360, device=device, dtype=torch.bfloat16)
    t_f = bench_cuda(lambda: fw.fused_geglu_bf16(gb, ub))
    t_e = bench_cuda(lambda: F.gelu(gb, approximate="tanh") * ub)
    bytes_rw = gb.numel() * 6
    results["benchmarks"].append({
        "op": "fused_geglu_bf16", "shape": "512x15360", "M": 512,
        "fused_ms": round(t_f, 4), "eager_ms": round(t_e, 4),
        "gbs": round(bytes_rw / (t_f * 1e6), 1),
        "speedup": round(t_e / t_f, 2),
    })

    # 10. fused_rope_neox_bf16 (full + partial RoPE, BF16 + FP32 cos/sin)
    def _rotate_half(t: torch.Tensor) -> torch.Tensor:
        t1 = t[..., : t.shape[-1] // 2]
        t2 = t[..., t.shape[-1] // 2 :]
        return torch.cat((-t2, t1), dim=-1)

    for (B, Hq, Hk, S, D, rot) in [(1, 16, 4, 1, 256, 64), (2, 32, 8, 128, 128, 128), (1, 16, 8, 512, 256, 256)]:
        for cs_dt in (torch.bfloat16, torch.float32):
            q = torch.randn(B, Hq, S, D, device=device, dtype=torch.bfloat16)
            k = torch.randn(B, Hk, S, D, device=device, dtype=torch.bfloat16)
            ang = torch.randn(B, S, rot // 2, device=device, dtype=torch.float32)
            emb = torch.cat([ang, ang], dim=-1)
            cos = emb.cos().to(cs_dt)
            sin = emb.sin().to(cs_dt)
            c4 = cos.unsqueeze(1).float()
            s4 = sin.unsqueeze(1).float()
            qr = q.clone()
            kr = k.clone()
            qr[..., :rot] = (qr[..., :rot].float() * c4 + _rotate_half(qr[..., :rot].float()) * s4).bfloat16()
            kr[..., :rot] = (kr[..., :rot].float() * c4 + _rotate_half(kr[..., :rot].float()) * s4).bfloat16()
            qg, kg = q.clone(), k.clone()
            fw.fused_rope_neox_bf16(qg, kg, cos, sin)
            cs_lbl = "f32" if cs_dt == torch.float32 else "bf16"
            record_parity(f"rope_neox_{cs_lbl}", f"{B}x{Hq}/{Hk}x{S}x{D}(r={rot})", S, min(cos_sim(qr, qg), cos_sim(kr, kg)), max(max_abs(qr, qg), max_abs(kr, kg)))
    qb = torch.randn(1, 32, 512, 128, device=device, dtype=torch.bfloat16)
    kb = torch.randn(1, 8, 512, 128, device=device, dtype=torch.bfloat16)
    angb = torch.randn(1, 512, 64, device=device, dtype=torch.float32)
    embb = torch.cat([angb, angb], dim=-1)
    cosb, sinb = embb.cos().bfloat16(), embb.sin().bfloat16()
    t_f = bench_cuda(lambda: fw.fused_rope_neox_bf16(qb, kb, cosb, sinb))
    def _eager_rope():
        c = cosb.unsqueeze(1)
        s = sinb.unsqueeze(1)
        return (qb * c + _rotate_half(qb) * s), (kb * c + _rotate_half(kb) * s)
    t_e = bench_cuda(_eager_rope)
    bytes_rw = (qb.numel() + kb.numel()) * 4 + (cosb.numel() + sinb.numel()) * 2
    results["benchmarks"].append({
        "op": "fused_rope_neox_bf16", "shape": "1x32/8x512x128", "M": 512,
        "fused_ms": round(t_f, 4), "eager_ms": round(t_e, 4),
        "gbs": round(bytes_rw / (t_f * 1e6), 1),
        "speedup": round(t_e / t_f, 2),
    })

    # 11. fused_hadamard_bf16 (all powers of 2 from 2 to 256, out-of-place & in-place!)
    for blk in (2, 4, 8, 16, 32, 64, 128, 256):
        cols = 4096 if blk <= 256 else blk
        rows = 64
        x = torch.randn(rows, cols, device=device, dtype=torch.bfloat16)
        h = hadamard_matrix(blk, device)
        ref = torch.matmul(x.float().view(-1, cols // blk, blk), h).view(rows, cols).bfloat16()
        got = fw.fused_hadamard_bf16(x, block_size=blk, inplace=False)
        record_parity(f"hadamard_b{blk}", f"{rows}x{cols}", rows, cos_sim(ref, got), max_abs(ref, got))
        x_ip = x.clone()
        fw.fused_hadamard_bf16(x_ip, block_size=blk, inplace=True)
        record_parity(f"hadamard_b{blk}_ip", f"{rows}x{cols}", rows, cos_sim(ref, x_ip), max_abs(ref, x_ip))
    xb = torch.randn(512, 4096, device=device, dtype=torch.bfloat16)
    hb = hadamard_matrix(128, device).bfloat16()
    t_f = bench_cuda(lambda: fw.fused_hadamard_bf16(xb, block_size=128))
    t_e = bench_cuda(lambda: torch.matmul(xb.view(-1, 32, 128), hb).view(512, 4096))
    bytes_rw = xb.numel() * 4
    results["benchmarks"].append({
        "op": "fused_hadamard_bf16_b128", "shape": "512x4096", "M": 512,
        "fused_ms": round(t_f, 4), "eager_ms": round(t_e, 4),
        "gbs": round(bytes_rw / (t_f * 1e6), 1),
        "speedup": round(t_e / t_f, 2),
    })

    # Verify odd-tail safety for warp Hadamard (1 warp partially populated)
    x_tail = torch.randn(1, 16, device=device, dtype=torch.bfloat16)
    h16 = hadamard_matrix(16, device)
    ref_tail = (x_tail.float() @ h16).bfloat16()
    got_tail = fw.fused_hadamard_bf16(x_tail, block_size=16)
    record_parity("hadamard_b16_tail", "1x16", 1, cos_sim(ref_tail, got_tail), max_abs(ref_tail, got_tail))

    # Save benchmark JSON
    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_json = bench_dir / "bench_sm86.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")

    n_pass = sum(1 for r in results["parity"] if r["pass"])
    min_cs = min(r["cos_sim"] for r in results["parity"])
    max_diff = max(r["max_abs_diff"] for r in results["parity"])
    print(f"\n=== PARITY: {n_pass}/{len(results['parity'])} PASS | min cos_sim={min_cs:.7f} | max_abs_diff={max_diff:.6f} ===")
    print(f"{'Kernel':<30} {'Shape':<16} {'Fused ms':>9} {'Eager ms':>9} {'GB/s':>8} {'Speedup':>8}")
    print("-" * 86)
    for b in results["benchmarks"]:
        print(f"{b['op']:<30} {b['shape']:<16} {b['fused_ms']:>9.4f} {b['eager_ms']:>9.4f} {b['gbs']:>8.1f} {b['speedup']:>7.2f}x")
    print(f"Saved: {out_json}")
    return results


if __name__ == "__main__":
    run_all()

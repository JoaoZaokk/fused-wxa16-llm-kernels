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
"""Auto-detecting fused kernel patcher for popular HuggingFace LLM architectures."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import (
    fused_geglu_bf16,
    fused_rmsnorm_bf16,
    fused_swiglu_bf16,
)

# Architectures whose RMSNorm adds a unit offset (+1.0) to stored weights
_UNIT_OFFSET_RMSNORM_CLASSES = {
    "GemmaRMSNorm",
    "Gemma2RMSNorm",
    "Gemma3RMSNorm",
    "Gemma3nRMSNorm",
    "Gemma4RMSNorm",
    "Qwen3_5RMSNorm",
    "Qwen3_5RMSNormGated",
}

_STANDARD_RMSNORM_CLASSES = {
    "Gemma4UnifiedRMSNorm",
    "Qwen2RMSNorm",
    "Qwen3RMSNorm",
    "Qwen3MoeRMSNorm",
    "Qwen3NextRMSNorm",
    "LlamaRMSNorm",
    "MistralRMSNorm",
    "NemotronRMSNorm",
    "NemotronHRMSNorm",
    "MiniCPMRMSNorm",
    "MiniCPM3RMSNorm",
    "MiMoRMSNorm",
    "DoryRMSNorm",
    "RMSNorm",
}

_SWIGLU_MLP_CLASSES = {
    "Qwen2MLP",
    "Qwen3MLP",
    "Qwen3_5MLP",
    "Qwen3MoeMLP",
    "LlamaMLP",
    "MistralMLP",
    "NemotronMLP",
    "MiniCPMMLP",
    "MiMoMLP",
    "DoryMLP",
}

_GEGLU_MLP_CLASSES = {
    "GemmaMLP",
    "Gemma2MLP",
    "Gemma3MLP",
    "Gemma4MLP",
    "Gemma4TextMLP",
}


def _detect_family(model: nn.Module) -> str:
    cls_name = type(model).__name__.lower()
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "")).lower() if cfg is not None else ""
    joined = f"{cls_name} {model_type}"
    for family in ("gemma4", "gemma3", "gemma2", "gemma", "qwen3_5", "qwen3", "qwen2", "mimo", "nemotron", "minicpm", "dory", "llama"):
        if family in joined:
            return family
    return "generic"


def _patch_rmsnorm(model: nn.Module, verify_once: bool = True) -> Dict[str, Any]:
    patched = 0
    verified: Dict[str, float] = {}

    for name, mod in model.named_modules():
        cls = type(mod).__name__
        is_unit = cls in _UNIT_OFFSET_RMSNORM_CLASSES
        is_std = cls in _STANDARD_RMSNORM_CLASSES
        if not (is_unit or is_std):
            continue
        # Skip gated RMSNorm modules that expect an extra gate arg
        if "Gated" in cls:
            continue

        eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
        if eps is None:
            continue
        eps = float(eps)
        has_weight_param = hasattr(mod, "weight") and mod.weight is not None
        with_scale = bool(getattr(mod, "with_scale", has_weight_param))
        if with_scale and not has_weight_param:
            continue

        orig_fwd = mod.forward

        if verify_once and has_weight_param and mod.weight.is_cuda:
            key = f"{cls}:scale={with_scale}:unit={is_unit}"
            if key not in verified:
                cols = int(mod.weight.numel())
                x_test = torch.randn(1, 3, cols, device=mod.weight.device, dtype=torch.bfloat16)
                with torch.no_grad():
                    ref = orig_fwd(x_test)
                    got = fused_rmsnorm_bf16(
                        x_test,
                        mod.weight if with_scale else None,
                        eps=eps,
                        add_unit_offset=is_unit,
                    )
                    diff = float((ref.float() - got.float()).abs().max().item())
                if diff > 5e-2:
                    # Auto-skip incompatible variant (e.g., model stores weight without +1 offset)
                    if is_unit:
                        got_std = fused_rmsnorm_bf16(
                            x_test,
                            mod.weight if with_scale else None,
                            eps=eps,
                            add_unit_offset=False,
                        )
                        diff_std = float((ref.float() - got_std.float()).abs().max().item())
                        if diff_std <= 5e-2:
                            is_unit = False
                            diff = diff_std
                        else:
                            verified[key] = -1.0
                            continue
                    else:
                        verified[key] = -1.0
                        continue
                verified[key] = diff
            elif verified[key] < 0.0:
                continue

        def _make_fwd(m: nn.Module, _orig: Any, _eps: float, _ws: bool, _unit: bool):
            def _fast_rmsnorm_fwd(hidden_states: torch.Tensor) -> torch.Tensor:
                if (
                    hidden_states.is_cuda
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.numel() > 0
                ):
                    w = m.weight if _ws else None
                    return fused_rmsnorm_bf16(
                        hidden_states, w, eps=_eps, add_unit_offset=_unit
                    )
                return _orig(hidden_states)

            return _fast_rmsnorm_fwd

        mod.forward = _make_fwd(mod, orig_fwd, eps, with_scale, is_unit)
        patched += 1

    return {"patched": patched, "verified_max_abs_diff": verified}


def _patch_gated_mlps(model: nn.Module) -> Dict[str, Any]:
    swiglu_patched = 0
    geglu_patched = 0

    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
            continue
        is_swiglu = cls in _SWIGLU_MLP_CLASSES
        is_geglu = cls in _GEGLU_MLP_CLASSES
        if not (is_swiglu or is_geglu):
            continue

        orig_fwd = mod.forward
        act_fn = fused_swiglu_bf16 if is_swiglu else fused_geglu_bf16

        def _make_mlp_fwd(m: nn.Module, _orig: Any, _act: Any):
            def _fast_mlp_fwd(x: torch.Tensor) -> torch.Tensor:
                if x.is_cuda and x.dtype == torch.bfloat16 and not torch.is_grad_enabled():
                    g = m.gate_proj(x)
                    u = m.up_proj(x)
                    if g.is_cuda and g.dtype == torch.bfloat16 and u.dtype == torch.bfloat16:
                        return m.down_proj(_act(g, u))
                return _orig(x)

            return _fast_mlp_fwd

        mod.forward = _make_mlp_fwd(mod, orig_fwd, act_fn)
        if is_swiglu:
            swiglu_patched += 1
        else:
            geglu_patched += 1

    return {"swiglu_patched": swiglu_patched, "geglu_patched": geglu_patched}


def _patch_lora_bf16_cache(model: nn.Module) -> int:
    """Enable cached BF16 LoRA weights on modules exposing invalidate_lora_cache()."""
    count = 0
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling"):
            if not getattr(mod, "_lora_bf16_patched", False) and not hasattr(mod, "_lora_A_bf16"):
                mod._lora_A_bf16 = None
                mod._lora_B_scaled_bf16 = None
                mod._lora_bf16_patched = True
                count += 1
    return count


def patch_llm_fused(
    model: nn.Module,
    verify_once: bool = True,
    patch_rmsnorm: bool = True,
    patch_mlp: bool = True,
) -> Dict[str, Any]:
    """Auto-detect LLM family and patch RMSNorm + SwiGLU/GeGLU with fused CUDA kernels.

    Supports Gemma2/3/4, Qwen2/3/3.5, Llama, Mistral, Nemotron, MiniCPM, Dory, MiMo.
    Always verifies numerical parity once per distinct RMSNorm class when CUDA weights
    are resident, and automatically skips any incompatible norm variant.
    """
    family = _detect_family(model)
    report: Dict[str, Any] = {
        "family": family,
        "rmsnorm": {"patched": 0, "verified_max_abs_diff": {}},
        "mlp": {"swiglu_patched": 0, "geglu_patched": 0},
        "lora_cache_ready": 0,
    }
    if patch_rmsnorm:
        report["rmsnorm"] = _patch_rmsnorm(model, verify_once=verify_once)
    if patch_mlp:
        report["mlp"] = _patch_gated_mlps(model)
    report["lora_cache_ready"] = _patch_lora_bf16_cache(model)
    return report

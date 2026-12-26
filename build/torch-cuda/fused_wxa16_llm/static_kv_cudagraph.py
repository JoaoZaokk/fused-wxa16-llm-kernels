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
"""Zero-branch CUDA-Graph-safe Static KV cache and decode graph runner."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class SimpleStaticKVCache:
    """Zero-branch static KV cache safe for CUDA Graph capture and replay."""

    def __init__(self, n_layers: int, max_cache_len: int, device: torch.device) -> None:
        self.max_cache_len = int(max_cache_len)
        self.device = device
        self.n_layers = int(n_layers)
        self.keys: List[Optional[torch.Tensor]] = [None] * self.n_layers
        self.values: List[Optional[torch.Tensor]] = [None] * self.n_layers
        self.pos = torch.zeros(1, device=device, dtype=torch.long)
        self._seq_len = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seq_len

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self._seq_len

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0) -> Tuple[int, int]:
        return self.max_cache_len, 0

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.n_layers

    @property
    def is_compileable(self) -> bool:
        return True

    def reset(self) -> None:
        self._seq_len = 0
        self.pos.zero_()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.keys[layer_idx] is None:
            B, H, _, D = key_states.shape
            self.keys[layer_idx] = torch.zeros(
                (B, H, self.max_cache_len, D),
                device=key_states.device,
                dtype=key_states.dtype,
            )
            self.values[layer_idx] = torch.zeros(
                (B, H, self.max_cache_len, D),
                device=value_states.device,
                dtype=value_states.dtype,
            )
        kv_len = int(key_states.shape[-2])
        if kv_len == 1:
            self.keys[layer_idx].index_copy_(2, self.pos, key_states)
            self.values[layer_idx].index_copy_(2, self.pos, value_states)
        else:
            self.keys[layer_idx][:, :, :kv_len, :].copy_(key_states)
            self.values[layer_idx][:, :, :kv_len, :].copy_(value_states)
        return self.keys[layer_idx], self.values[layer_idx]


class CUDAGraphDecoder:
    """Reusable CUDA Graph decoder helper for HuggingFace CausalLM / VLM backbones."""

    def __init__(
        self,
        step_fn: Callable[[torch.Tensor, torch.Tensor, SimpleStaticKVCache], torch.Tensor],
        n_layers: int,
        device: torch.device,
        max_cache_len: int = 2048,
        bsz: int = 1,
    ) -> None:
        self.step_fn = step_fn
        self.device = device
        self.bsz = int(bsz)
        self.max_cache_len = int(max_cache_len)
        self.cache = SimpleStaticKVCache(n_layers=n_layers, max_cache_len=max_cache_len, device=device)
        self.tok_buf = torch.zeros((bsz, 1), device=device, dtype=torch.long)
        self.pos_buf = torch.zeros((bsz, 1), device=device, dtype=torch.long)
        self.out_logits_buf: Optional[torch.Tensor] = None
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.captured = False
        self._capture_stream = torch.cuda.Stream(device=device)

    def capture(self, initial_pos: int) -> None:
        if self.captured:
            return
        s = self._capture_stream
        self.cache.pos.fill_(initial_pos)
        self.cache._seq_len = initial_pos
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                _ = self.step_fn(self.tok_buf, self.pos_buf, self.cache)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.cache.pos.fill_(initial_pos)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), torch.no_grad():
            self.out_logits_buf = self.step_fn(self.tok_buf, self.pos_buf, self.cache)
        torch.cuda.synchronize(self.device)
        self.graph = g
        self.captured = True

    def replay(self, token_ids: torch.Tensor, position_ids: torch.Tensor, cache_pos: int) -> torch.Tensor:
        if not self.captured:
            self.tok_buf.copy_(token_ids)
            self.pos_buf.copy_(position_ids)
            self.capture(cache_pos)
        self.tok_buf.copy_(token_ids)
        self.pos_buf.copy_(position_ids)
        self.cache.pos.fill_(cache_pos)
        assert self.graph is not None and self.out_logits_buf is not None
        self.graph.replay()
        return self.out_logits_buf

# Copyright 2026 JoaoZaokk
# Licensed under the Apache License, Version 2.0 (the "License").
"""Hugging Face Kernels Hub noarch entry point for fused-wxa16-llm."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent / "fused_wxa16_llm"
_PKG_NAME = "_kernel_fused_wxa16_llm"

if _PKG_NAME in sys.modules:
    _pkg = sys.modules[_PKG_NAME]
else:
    _spec = importlib.util.spec_from_file_location(
        _PKG_NAME,
        _PKG_DIR / "__init__.py",
        submodule_search_locations=[str(_PKG_DIR)],
    )
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load fused_wxa16_llm from {_PKG_DIR}")
    _pkg = importlib.util.module_from_spec(_spec)
    sys.modules[_PKG_NAME] = _pkg
    _spec.loader.exec_module(_pkg)

__version__ = _pkg.__version__
__all__ = list(_pkg.__all__)

for _name in __all__:
    globals()[_name] = getattr(_pkg, _name)

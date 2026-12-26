"""Container inspector and portable `.fadapt` (FADAPT01) LoRA tooling for Neutrino-2."""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "fadapt_tool": ("fadapt_tool", None),
    "inspect_fv51": ("inspect_fv51", None),
    "FLAG_BFLOAT16": ("fadapt_tool", "FLAG_BFLOAT16"),
    "FLAG_FLOAT16": ("fadapt_tool", "FLAG_FLOAT16"),
    "FLAG_PRE_SCALED_B": ("fadapt_tool", "FLAG_PRE_SCALED_B"),
    "MAGIC_FADAPT01": ("fadapt_tool", "MAGIC_FADAPT01"),
    "MAX_RANK": ("fadapt_tool", "MAX_RANK"),
    "MIN_RANK": ("fadapt_tool", "MIN_RANK"),
    "MLX_INKLING2_MODULE_ALIASES": ("fadapt_tool", "MLX_INKLING2_MODULE_ALIASES"),
    "MODULE_SPECS": ("fadapt_tool", "MODULE_SPECS"),
    "NUM_LAYERS": ("fadapt_tool", "NUM_LAYERS"),
    "PEFT_MODULE_ALIASES": ("fadapt_tool", "PEFT_MODULE_ALIASES"),
    "LoraPair": ("fadapt_tool", "LoraPair"),
    "convert_mlx_safetensors": ("fadapt_tool", "convert_mlx_safetensors"),
    "convert_peft_safetensors": ("fadapt_tool", "convert_peft_safetensors"),
    "make_zero_adapter": ("fadapt_tool", "make_zero_adapter"),
    "merge_fadapt": ("fadapt_tool", "merge_fadapt"),
    "pack_fadapt": ("fadapt_tool", "pack_fadapt"),
    "read_fadapt_tensors": ("fadapt_tool", "read_fadapt_tensors"),
    "validate_fadapt": ("fadapt_tool", "validate_fadapt"),
    "ContainerHeader": ("inspect_fv51", "ContainerHeader"),
    "load_header": ("inspect_fv51", "load_header"),
    "parse_header_bytes": ("inspect_fv51", "parse_header_bytes"),
    "parse_moe_meta": ("inspect_fv51", "parse_moe_meta"),
    "summarize_header": ("inspect_fv51", "summarize_header"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    mod = importlib.import_module(f".{mod_name}", __name__)
    return mod if attr is None else getattr(mod, attr)

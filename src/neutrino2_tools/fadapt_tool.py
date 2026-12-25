#!/usr/bin/env python3
"""Pack, inspect, validate, and convert portable `.fadapt` (FADAPT01) LoRA adapters.

Exact binary format determined from `libfermion_n2.dylib` (`_fv51_load_adapter`,
`map_adapter_module`, and `ensure_lora_psos_and_scratch`):

  Header (32 bytes, little-endian):
    0x00..0x07  magic         = b"FADAPT01"
    0x08..0x0B  version       = uint32 (must be 1)
    0x0C..0x0F  flags         = uint32 bitfield:
                                  bit 1 (0x02): pre_scaled_b (forces scale=1.0)
                                  bit 2 (0x04): dtype=float16 override
                                  bit 3 (0x08): dtype=bfloat16 override (precedence over bit 2)
    0x10..0x17  manifest_len  = uint64 byte length of UTF-8 JSON manifest
    0x18..0x1F  payload_off   = uint64 file offset where tensor payload begins
                                (must satisfy 32 + manifest_len <= payload_off <= file_size)

  JSON manifest at [32 .. 32 + manifest_len]:
    rank (1..256), alpha (float), scale (optional float), pre_scaled_b (bool),
    dtype ("float16" | "bfloat16"), name, adapter_id, target_modules, tensors[]

  Each entry in tensors[]:
    {"layer": int(0..23), "module": str, "role": "A"|"B",
     "shape": [rows, cols], "offset": uint64 (rel to payload_off), "nbytes": uint64}
    - Role "A": shape == [rank, in_features],  nbytes == rows * cols * 2
    - Role "B": shape == [out_features, rank], nbytes == rows * cols * 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAGIC_FADAPT01 = b"FADAPT01"
HEADER_STRUCT = struct.Struct("<8sIIQQ")
VERSION = 1

FLAG_PRE_SCALED_B = 1 << 1  # 0x02
FLAG_FLOAT16 = 1 << 2       # 0x04
FLAG_BFLOAT16 = 1 << 3      # 0x08

NUM_LAYERS = 24
MIN_RANK = 1
MAX_RANK = 256
DEFAULT_ALIGN = 64

# Exact module table from map_adapter_module() in libfermion_n2.dylib:
# module_name -> (slot_id, in_features, out_features)
MODULE_SPECS: dict[str, tuple[int, int, int]] = {
    "q_proj": (0, 2304, 3072),
    "k_proj": (1, 2304, 1024),
    "v_proj": (2, 2304, 1024),
    "o_proj": (3, 3072, 2304),
    "o_gate": (4, 2304, 3072),
    "mlp_resid": (5, 2304, 2304),
    "rpb_proj": (6, 2304, 384),
    "mlp_gate": (7, 2304, 128),
}

# Common HuggingFace / PEFT submodule aliases -> Neutrino-2 FADAPT01 module name.
PEFT_MODULE_ALIASES: dict[str, str] = {
    "self_attn.q_proj": "q_proj",
    "self_attn.q_proj.linear": "q_proj",
    "q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.k_proj.linear": "k_proj",
    "k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.v_proj.linear": "v_proj",
    "v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
    "self_attn.o_proj.linear": "o_proj",
    "o_proj": "o_proj",
    "self_attn.o_proj.gate_proj": "o_gate",
    "self_attn.o_gate": "o_gate",
    "o_gate": "o_gate",
    "mlp_resid": "mlp_resid",
    "self_attn.relative_position_bias.linear": "rpb_proj",
    "rpb_proj": "rpb_proj",
    "mlp.gate": "mlp_gate",
    "mlp_gate": "mlp_gate",
}

# Exact mlx_vlm.models.inkling2.language submodule names -> Neutrino-2 FADAPT01 module name.
# Verified against mlx_vlm 0.8.6 (`Attention.__init__`: q_proj, k_proj, v_proj, r_proj, o_proj, gate_proj).
MLX_INKLING2_MODULE_ALIASES: dict[str, str] = {
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
    "self_attn.gate_proj": "o_gate",
    "self_attn.r_proj": "rpb_proj",
    "self_attn.o_gate": "o_gate",
    "self_attn.rpb_proj": "rpb_proj",
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "o_proj": "o_proj",
    "gate_proj": "o_gate",
    "r_proj": "rpb_proj",
    "o_gate": "o_gate",
    "rpb_proj": "rpb_proj",
    "mlp_resid": "mlp_resid",
    "mlp.gate": "mlp_gate",
    "mlp_gate": "mlp_gate",
}

_MLX_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lora_a.weight", "A"),
    (".lora_b.weight", "B"),
    (".lora_A.weight", "A"),
    (".lora_B.weight", "B"),
    (".lora_a", "A"),
    (".lora_b", "B"),
    (".lora_A", "A"),
    (".lora_B", "B"),
    (".A", "A"),
    (".B", "B"),
)


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return (n + align - 1) & ~(align - 1)


def fnv1a_64(data: bytes) -> int:
    """Compute the 64-bit FNV-1a digest over up to the first 64 KiB (matches libfermion_n2)."""
    h = 0xCBF29CE484222325
    for b in data[:65536]:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert float32 array to raw little-endian bfloat16 bytes (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    bf16 = ((u32 + rounding_bias) >> 16).astype("<u2")
    return bf16.tobytes()


def bf16_bytes_to_float32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Decode raw little-endian bfloat16 bytes into float32 numpy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def encode_matrix_bytes(mat: np.ndarray, dtype: str) -> bytes:
    arr = np.asarray(mat)
    if dtype == "float16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if dtype == "bfloat16":
        return float32_to_bf16_bytes(arr.astype(np.float32, copy=False))
    raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'bfloat16'")


def decode_matrix_bytes(raw: bytes, shape: tuple[int, int], dtype: str) -> np.ndarray:
    if dtype == "float16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "bfloat16":
        return bf16_bytes_to_float32(raw, shape)
    raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'bfloat16'")


@dataclass
class LoraPair:
    layer: int
    module: str
    a: np.ndarray  # shape [rank, in_features]
    b: np.ndarray  # shape [out_features, rank]


def validate_pair(pair: LoraPair) -> None:
    if not (0 <= pair.layer < NUM_LAYERS):
        raise ValueError(f"Layer {pair.layer} out of range [0, {NUM_LAYERS - 1}]")
    if pair.module not in MODULE_SPECS:
        raise ValueError(
            f"Unsupported module {pair.module!r}; valid: {sorted(MODULE_SPECS)}"
        )
    _, in_dim, out_dim = MODULE_SPECS[pair.module]
    if pair.a.ndim != 2 or pair.b.ndim != 2:
        raise ValueError(
            f"L{pair.layer:02d}.{pair.module}: A and B must be 2D matrices"
        )
    ra, in_a = pair.a.shape
    out_b, rb = pair.b.shape
    if in_a != in_dim or ra <= 0:
        raise ValueError(
            f"Bad A shape [{ra},{in_a}] for L{pair.layer:02d}.{pair.module} (expected [r,{in_dim}])"
        )
    if out_b != out_dim or rb <= 0:
        raise ValueError(
            f"Bad B shape [{out_b},{rb}] for L{pair.layer:02d}.{pair.module} (expected [{out_dim},r])"
        )
    if ra != rb:
        raise ValueError(
            f"Rank mismatch for L{pair.layer:02d}.{pair.module}: A has r={ra}, B has r={rb}"
        )
    if not (MIN_RANK <= ra <= MAX_RANK):
        raise ValueError(f"Unsupported LoRA rank {ra} (must be in [{MIN_RANK}, {MAX_RANK}])")


def pack_fadapt(
    pairs: list[LoraPair],
    output_path: str | Path,
    *,
    name: str = "custom",
    adapter_id: str = "",
    alpha: float | None = None,
    scale: float | None = None,
    pre_scaled_b: bool = False,
    dtype: str = "float16",
    align: int = DEFAULT_ALIGN,
    set_dtype_flag: bool = True,
) -> dict[str, Any]:
    """Serialize validated LoRA (A, B) pairs into a FADAPT01 `.fadapt` file."""
    if not pairs:
        raise ValueError("Cannot write FADAPT01 with zero (A, B) pairs")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'bfloat16'")

    max_rank = 0
    seen_slots: set[tuple[int, str]] = set()
    for p in pairs:
        validate_pair(p)
        key = (p.layer, p.module)
        if key in seen_slots:
            raise ValueError(f"Duplicate LoRA pair for L{p.layer:02d}.{p.module}")
        seen_slots.add(key)
        max_rank = max(max_rank, int(p.a.shape[0]))

    if not (MIN_RANK <= max_rank <= MAX_RANK):
        raise ValueError(f"Unsupported LoRA rank {max_rank} (must be in [{MIN_RANK}, {MAX_RANK}])")

    eff_alpha = float(max_rank if alpha is None else alpha)
    eff_scale = 1.0 if pre_scaled_b else (
        float(scale) if (scale is not None and scale > 0.0) else eff_alpha / float(max_rank)
    )

    payload_parts: list[bytes] = []
    tensor_entries: list[dict[str, Any]] = []
    cursor = 0

    for p in sorted(pairs, key=lambda x: (x.layer, MODULE_SPECS[x.module][0])):
        for role, mat in (("A", p.a), ("B", p.b)):
            cursor_aligned = _align_up(cursor, align)
            if cursor_aligned > cursor:
                payload_parts.append(b"\x00" * (cursor_aligned - cursor))
                cursor = cursor_aligned
            raw = encode_matrix_bytes(mat, dtype)
            shape = [int(mat.shape[0]), int(mat.shape[1])]
            tensor_entries.append(
                {
                    "name": f"L{p.layer:02d}.{p.module}.{role}",
                    "layer": int(p.layer),
                    "module": p.module,
                    "role": role,
                    "shape": shape,
                    "offset": cursor,
                    "nbytes": len(raw),
                }
            )
            payload_parts.append(raw)
            cursor += len(raw)

    target_modules = sorted({p.module for p in pairs}, key=lambda m: MODULE_SPECS[m][0])
    manifest: dict[str, Any] = {
        "name": name,
        "adapter_id": adapter_id or hashlib.sha256(
            f"{name}:{max_rank}:{eff_alpha}:{len(pairs)}".encode("utf-8")
        ).hexdigest()[:16],
        "rank": max_rank,
        "alpha": eff_alpha,
        "pre_scaled_b": bool(pre_scaled_b),
        "dtype": dtype,
        "target_modules": target_modules,
        "tensors": tensor_entries,
    }
    if not pre_scaled_b and scale is not None:
        manifest["scale"] = float(scale)

    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    payload_off = _align_up(HEADER_STRUCT.size + len(manifest_bytes), max(align, 64))
    pad_after_manifest = b"\x00" * (payload_off - (HEADER_STRUCT.size + len(manifest_bytes)))

    flags = 0
    if pre_scaled_b:
        flags |= FLAG_PRE_SCALED_B
    if set_dtype_flag:
        flags |= FLAG_BFLOAT16 if dtype == "bfloat16" else FLAG_FLOAT16

    header_bytes = HEADER_STRUCT.pack(
        MAGIC_FADAPT01, VERSION, flags, len(manifest_bytes), payload_off
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header_bytes)
        f.write(manifest_bytes)
        f.write(pad_after_manifest)
        for chunk in payload_parts:
            f.write(chunk)

    total_bytes = out_path.stat().st_size
    return {
        "path": str(out_path),
        "name": name,
        "adapter_id": manifest["adapter_id"],
        "rank": max_rank,
        "alpha": eff_alpha,
        "scale": eff_scale,
        "pre_scaled_b": bool(pre_scaled_b),
        "dtype": dtype,
        "flags": flags,
        "n_pairs": len(pairs),
        "target_modules": target_modules,
        "manifest_len": len(manifest_bytes),
        "payload_off": payload_off,
        "nbytes": total_bytes,
    }


def validate_fadapt(path: str | Path) -> dict[str, Any]:
    """Validate a `.fadapt` file using the exact checks in `_fv51_load_adapter`."""
    p = Path(path)
    data = p.read_bytes()
    file_size = len(data)
    if file_size < HEADER_STRUCT.size:
        raise ValueError(f"File too small ({file_size} < 32)")

    magic, version, flags, manifest_len, payload_off = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC_FADAPT01 or version != VERSION:
        raise ValueError(f"Invalid FADAPT01 header (magic={magic!r}, version={version})")
    if HEADER_STRUCT.size + manifest_len > payload_off or payload_off > file_size:
        raise ValueError(
            f"Corrupt manifest/payload offsets (manifest_len={manifest_len}, "
            f"payload_off={payload_off}, file_size={file_size})"
        )

    manifest = json.loads(data[32 : 32 + manifest_len].decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Invalid JSON manifest (root is not an object)")

    rank = int(manifest.get("rank", 0))
    alpha = float(manifest["alpha"]) if manifest.get("alpha") is not None else float(rank)
    pre_scaled_b = bool(flags & FLAG_PRE_SCALED_B) or bool(manifest.get("pre_scaled_b", False))
    if flags & FLAG_BFLOAT16:
        dtype = "bfloat16"
    elif flags & FLAG_FLOAT16:
        dtype = "float16"
    else:
        dtype = "bfloat16" if manifest.get("dtype") == "bfloat16" else "float16"

    if not (MIN_RANK <= rank <= MAX_RANK):
        raise ValueError(f"Unsupported LoRA rank {rank}")

    if pre_scaled_b:
        eff_scale = 1.0
    elif manifest.get("scale") is not None and float(manifest["scale"]) > 0.0:
        eff_scale = float(manifest["scale"])
    else:
        eff_scale = alpha / float(rank)

    tensors = manifest.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("No tensors in manifest")

    slots: dict[tuple[int, str], dict[str, tuple[int, int, int, int]]] = {}
    skipped: list[str] = []
    for t in tensors:
        if not isinstance(t, dict):
            continue
        layer = int(t.get("layer", -1))
        mod = t.get("module")
        role = t.get("role")
        shape = t.get("shape")
        if not (0 <= layer < NUM_LAYERS):
            continue
        if not isinstance(mod, str) or not isinstance(role, str):
            continue
        if not isinstance(shape, list) or len(shape) != 2:
            continue
        if mod not in MODULE_SPECS:
            skipped.append(mod)
            continue
        _, in_dim, out_dim = MODULE_SPECS[mod]
        off = int(t.get("offset", 0))
        nb = int(t.get("nbytes", 0))
        abs_off = payload_off + off
        if abs_off + nb > file_size:
            raise ValueError(f"Tensor {t.get('name', '?')!r} out of bounds")
        rows, cols = int(shape[0]), int(shape[1])
        if role == "A":
            if cols != in_dim or rows <= 0 or nb != rows * cols * 2:
                raise ValueError(f"Bad A shape [{rows},{cols}] (nbytes={nb}) for L{layer:02d}.{mod}")
            rank = max(rank, rows)
        elif role == "B":
            if rows != out_dim or cols <= 0 or nb != rows * cols * 2:
                raise ValueError(f"Bad B shape [{rows},{cols}] (nbytes={nb}) for L{layer:02d}.{mod}")
            rank = max(rank, cols)
        else:
            continue
        slots.setdefault((layer, mod), {})[role] = (abs_off, nb, rows, cols)

    n_pairs = sum(1 for roles in slots.values() if "A" in roles and "B" in roles)
    if n_pairs == 0:
        raise ValueError("Zero complete (A, B) LoRA pairs found")

    return {
        "name": manifest.get("name", "custom"),
        "adapter_id": manifest.get("adapter_id", ""),
        "path": str(p),
        "rank": rank,
        "alpha": alpha,
        "scale": eff_scale,
        "pre_scaled_b": pre_scaled_b,
        "dtype": dtype,
        "flags": flags,
        "target_modules": manifest.get("target_modules", []),
        "n_pairs": n_pairs,
        "skipped_modules": skipped,
        "nbytes": file_size,
        "fnv1a_head64k": f"0x{fnv1a_64(data):016x}",
        "slots": slots,
    }


def read_fadapt_tensors(path: str | Path) -> tuple[dict[str, Any], list[LoraPair]]:
    """Read and decode all complete (A, B) LoRA pairs from a `.fadapt` file."""
    info = validate_fadapt(path)
    data = Path(path).read_bytes()
    dtype = info["dtype"]
    pairs: list[LoraPair] = []
    for (layer, mod), roles in sorted(info["slots"].items(), key=lambda kv: (kv[0][0], MODULE_SPECS[kv[0][1]][0])):
        if "A" not in roles or "B" not in roles:
            continue
        a_off, a_nb, ar, ac = roles["A"]
        b_off, b_nb, br, bc = roles["B"]
        a = decode_matrix_bytes(data[a_off : a_off + a_nb], (ar, ac), dtype)
        b = decode_matrix_bytes(data[b_off : b_off + b_nb], (br, bc), dtype)
        pairs.append(LoraPair(layer=layer, module=mod, a=a, b=b))
    return info, pairs


def make_zero_adapter(
    output_path: str | Path,
    *,
    layers: list[int] | None = None,
    modules: list[str] | None = None,
    rank: int = 8,
    alpha: float | None = None,
    dtype: str = "float16",
    name: str = "zero-identity",
    pre_scaled_b: bool = False,
) -> dict[str, Any]:
    """Create a valid zero-delta (identity) `.fadapt` adapter for runtime smoke tests."""
    sel_layers = layers if layers is not None else [0]
    sel_modules = modules if modules is not None else ["q_proj", "k_proj", "v_proj", "o_proj"]
    pairs: list[LoraPair] = []
    for layer in sel_layers:
        for mod in sel_modules:
            _, in_dim, out_dim = MODULE_SPECS[mod]
            pairs.append(
                LoraPair(
                    layer=layer,
                    module=mod,
                    a=np.zeros((rank, in_dim), dtype=np.float32),
                    b=np.zeros((out_dim, rank), dtype=np.float32),
                )
            )
    return pack_fadapt(
        pairs,
        output_path,
        name=name,
        alpha=alpha if alpha is not None else float(rank),
        dtype=dtype,
        pre_scaled_b=pre_scaled_b,
    )


_LAYER_RX = re.compile(r"(?:^|[._])(?:layers[._]|L)(\d+)[._](.+)$")


def convert_peft_safetensors(
    peft_dir: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    dtype: str = "float16",
    pre_scaled_b: bool = False,
) -> dict[str, Any]:
    """Convert a HuggingFace PEFT adapter directory (`adapter_model.safetensors` + `adapter_config.json`)."""
    try:
        from safetensors.numpy import load_file
    except ImportError as exc:
        raise RuntimeError("safetensors is required to convert PEFT checkpoints") from exc

    pdir = Path(peft_dir)
    cfg_path = pdir / "adapter_config.json"
    st_path = pdir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    alpha = cfg.get("lora_alpha")
    tensors = load_file(str(st_path))

    grouped: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    unmatched: list[str] = []
    for key, arr in tensors.items():
        role: str | None = None
        base = key
        for suffix, r in (
            (".lora_A.weight", "A"),
            (".lora_B.weight", "B"),
            (".lora_a.weight", "A"),
            (".lora_b.weight", "B"),
            (".lora_A.default.weight", "A"),
            (".lora_B.default.weight", "B"),
        ):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                role = r
                break
        if role is None:
            unmatched.append(key)
            continue
        m = _LAYER_RX.search(base)
        if not m:
            unmatched.append(key)
            continue
        layer = int(m.group(1))
        raw_mod = m.group(2)
        mod = PEFT_MODULE_ALIASES.get(raw_mod)
        if mod is None:
            unmatched.append(key)
            continue
        grouped.setdefault((layer, mod), {})[role] = arr

    pairs: list[LoraPair] = []
    for (layer, mod), ab in sorted(grouped.items()):
        if "A" in ab and "B" in ab:
            pairs.append(LoraPair(layer=layer, module=mod, a=ab["A"], b=ab["B"]))
    if not pairs:
        raise ValueError(f"No matching Neutrino-2 LoRA pairs found in {st_path}; unmatched={unmatched[:5]}")

    info = pack_fadapt(
        pairs,
        output_path,
        name=name or pdir.name,
        alpha=float(alpha) if alpha is not None else None,
        dtype=dtype,
        pre_scaled_b=pre_scaled_b,
    )
    info["unmatched_keys"] = unmatched
    return info


def _load_safetensors_numpy(st_path: Path) -> dict[str, np.ndarray]:
    """Load safetensors as numpy arrays, handling bfloat16 tensors cleanly."""
    try:
        from safetensors.numpy import load_file
    except ImportError as exc:
        raise RuntimeError("safetensors is required to convert adapter checkpoints") from exc
    try:
        return load_file(str(st_path))
    except TypeError:
        # safetensors.numpy cannot directly represent bfloat16; fall back via MLX or torch.
        try:
            import mlx.core as mx
            raw = mx.load(str(st_path))
            return {k: np.array(v.astype(mx.float32)) for k, v in raw.items()}
        except ImportError:
            import torch
            from safetensors.torch import load_file as torch_load_file
            raw = torch_load_file(str(st_path))
            return {k: v.detach().cpu().float().numpy() for k, v in raw.items()}


def _resolve_mlx_source(mlx_path: str | Path) -> tuple[Path, Path | None]:
    p = Path(mlx_path)
    if p.is_file():
        cfg = p.parent / "adapter_config.json"
        return p, cfg if cfg.is_file() else None
    if p.is_dir():
        for cand in ("adapters.safetensors", "adapter_model.safetensors"):
            st = p / cand
            if st.is_file():
                cfg = p / "adapter_config.json"
                return st, cfg if cfg.is_file() else None
        raise FileNotFoundError(
            f"No adapters.safetensors or adapter_model.safetensors found in {p}"
        )
    raise FileNotFoundError(f"MLX adapter path not found: {p}")


def _extract_mlx_scale_alpha(
    cfg: dict[str, Any],
    max_rank: int,
    *,
    alpha_override: float | None,
    scale_override: float | None,
) -> tuple[float, float]:
    """Resolve effective (alpha, scale) for MLX LoRA conversion.

    Note: `mlx_vlm.trainer.peft.lora_layers.LoRALinear` stores an explicit `scale`
    (default 20.0, NOT alpha/rank), whereas `LoRaLayer` computes `scale = alpha / rank`.
    """
    if scale_override is not None:
        if scale_override <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale_override}")
        eff_scale = float(scale_override)
        eff_alpha = float(alpha_override) if alpha_override is not None else eff_scale * max_rank
        return eff_alpha, eff_scale
    if alpha_override is not None:
        eff_alpha = float(alpha_override)
        return eff_alpha, eff_alpha / float(max_rank)

    lora_params = cfg.get("lora_parameters") if isinstance(cfg.get("lora_parameters"), dict) else {}
    if cfg.get("scale") is not None:
        eff_scale = float(cfg["scale"])
        return eff_scale * max_rank, eff_scale
    if lora_params.get("scale") is not None:
        eff_scale = float(lora_params["scale"])
        return eff_scale * max_rank, eff_scale
    if cfg.get("lora_alpha") is not None:
        eff_alpha = float(cfg["lora_alpha"])
        return eff_alpha, eff_alpha / float(max_rank)
    if lora_params.get("alpha") is not None:
        eff_alpha = float(lora_params["alpha"])
        return eff_alpha, eff_alpha / float(max_rank)
    if cfg.get("alpha") is not None:
        eff_alpha = float(cfg["alpha"])
        return eff_alpha, eff_alpha / float(max_rank)
    return float(max_rank), 1.0


def convert_mlx_safetensors(
    mlx_path: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    alpha: float | None = None,
    scale: float | None = None,
    dtype: str = "float16",
    pre_scaled_b: bool = False,
) -> dict[str, Any]:
    """Convert an `mlx_vlm` Inkling-2 LoRA adapter (safetensors file or dir) to `.fadapt`.

    MLX `LoRALinear` stores:
      - `lora_a`: [in_features, rank]
      - `lora_b`: [rank, out_features]
      computing `(x @ lora_a) @ lora_b * scale`.

    FADAPT01 stores the transpose:
      - `A`: [rank, in_features]  = lora_a.T
      - `B`: [out_features, rank] = lora_b.T
      computing `scale * ((x @ A.T) @ B.T)`.
    """
    st_path, cfg_path = _resolve_mlx_source(mlx_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {}
    tensors = _load_safetensors_numpy(st_path)

    grouped: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    unmatched: list[str] = []
    for key, arr in tensors.items():
        role: str | None = None
        base = key
        for suffix, r in _MLX_SUFFIXES:
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                role = r
                break
        if role is None:
            unmatched.append(key)
            continue
        m = _LAYER_RX.search(base)
        if not m:
            unmatched.append(key)
            continue
        layer = int(m.group(1))
        raw_mod = m.group(2)
        mod = MLX_INKLING2_MODULE_ALIASES.get(raw_mod)
        if mod is None:
            unmatched.append(key)
            continue
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D MLX LoRA matrix for {key!r}, got shape {arr.shape}")
        grouped.setdefault((layer, mod), {})[role] = arr

    pairs: list[LoraPair] = []
    max_rank = 0
    for (layer, mod), ab in sorted(grouped.items()):
        if "A" not in ab or "B" not in ab:
            continue
        _, in_dim, out_dim = MODULE_SPECS[mod]
        la, lb = ab["A"], ab["B"]
        # Enforce strict MLX layout ([in_features, r] and [r, out_features]) before transposing.
        if la.shape[0] != in_dim or not (MIN_RANK <= la.shape[1] <= MAX_RANK):
            raise ValueError(
                f"Bad MLX lora_a shape {list(la.shape)} for L{layer:02d}.{mod} "
                f"(expected [{in_dim}, r] with 1 <= r <= {MAX_RANK}; "
                f"use 'from-peft' if matrices are already PyTorch-layout [r, {in_dim}])"
            )
        if lb.shape[1] != out_dim or not (MIN_RANK <= lb.shape[0] <= MAX_RANK):
            raise ValueError(
                f"Bad MLX lora_b shape {list(lb.shape)} for L{layer:02d}.{mod} "
                f"(expected [r, {out_dim}] with 1 <= r <= {MAX_RANK}; "
                f"use 'from-peft' if matrices are already PyTorch-layout [{out_dim}, r])"
            )
        if la.shape[1] != lb.shape[0]:
            raise ValueError(
                f"MLX rank mismatch for L{layer:02d}.{mod}: "
                f"lora_a has r={la.shape[1]}, lora_b has r={lb.shape[0]}"
            )
        # Transpose MLX -> FADAPT01 layout.
        a_t = np.ascontiguousarray(la.T)
        b_t = np.ascontiguousarray(lb.T)
        max_rank = max(max_rank, int(a_t.shape[0]))
        pairs.append(LoraPair(layer=layer, module=mod, a=a_t, b=b_t))

    if not pairs:
        raise ValueError(
            f"No matching Neutrino-2 MLX LoRA pairs found in {st_path}; unmatched={unmatched[:5]}"
        )

    eff_alpha, eff_scale = _extract_mlx_scale_alpha(
        cfg, max_rank, alpha_override=alpha, scale_override=scale
    )
    default_name = st_path.parent.name if st_path.parent.name else st_path.stem
    info = pack_fadapt(
        pairs,
        output_path,
        name=name or default_name,
        alpha=eff_alpha,
        scale=eff_scale if not pre_scaled_b else None,
        pre_scaled_b=pre_scaled_b,
        dtype=dtype,
    )
    info["source_format"] = "mlx"
    info["transposed"] = True
    info["unmatched_keys"] = unmatched
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FADAPT01 (.fadapt) LoRA adapter utility.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Validate and inspect a .fadapt file")
    p_ins.add_argument("path", type=Path)

    p_zero = sub.add_parser("make-zero", help="Create a zero-weight identity test adapter")
    p_zero.add_argument("output", type=Path)
    p_zero.add_argument("--layers", default="0", help="Comma-separated layer indices or 'all'")
    p_zero.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj", help="Comma-separated modules")
    p_zero.add_argument("--rank", type=int, default=8)
    p_zero.add_argument("--alpha", type=float, default=None)
    p_zero.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p_zero.add_argument("--name", default="zero-identity")
    p_zero.add_argument("--pre-scaled-b", action="store_true")

    p_peft = sub.add_parser("from-peft", help="Convert a PEFT safetensors adapter directory to .fadapt")
    p_peft.add_argument("peft_dir", type=Path)
    p_peft.add_argument("output", type=Path)
    p_peft.add_argument("--name", default=None)
    p_peft.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p_peft.add_argument("--pre-scaled-b", action="store_true")

    p_mlx = sub.add_parser(
        "from-mlx",
        help="Convert an mlx_vlm Inkling-2 LoRA adapter (safetensors file or dir) to .fadapt",
    )
    p_mlx.add_argument("mlx_path", type=Path, help="Path to adapters.safetensors or adapter directory")
    p_mlx.add_argument("output", type=Path)
    p_mlx.add_argument("--name", default=None)
    p_mlx.add_argument("--alpha", type=float, default=None, help="Override LoRA alpha (scale = alpha / rank)")
    p_mlx.add_argument("--scale", type=float, default=None, help="Override explicit MLX LoRA scale factor")
    p_mlx.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    p_mlx.add_argument("--pre-scaled-b", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        info = validate_fadapt(args.path)
        info.pop("slots", None)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "make-zero":
        layers = list(range(NUM_LAYERS)) if args.layers == "all" else [
            int(x) for x in args.layers.split(",") if x.strip()
        ]
        modules = [x.strip() for x in args.modules.split(",") if x.strip()]
        info = make_zero_adapter(
            args.output,
            layers=layers,
            modules=modules,
            rank=args.rank,
            alpha=args.alpha,
            dtype=args.dtype,
            name=args.name,
            pre_scaled_b=args.pre_scaled_b,
        )
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "from-peft":
        info = convert_peft_safetensors(
            args.peft_dir,
            args.output,
            name=args.name,
            dtype=args.dtype,
            pre_scaled_b=args.pre_scaled_b,
        )
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "from-mlx":
        info = convert_mlx_safetensors(
            args.mlx_path,
            args.output,
            name=args.name,
            alpha=args.alpha,
            scale=args.scale,
            dtype=args.dtype,
            pre_scaled_b=args.pre_scaled_b,
        )
        print(json.dumps(info, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

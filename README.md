# neutrino2-tools

Container header inspector (`FV51MAC1`, `FERMV510`, `FEAG3M01`, `FERMSPC1`) and portable `.fadapt` (`FADAPT01`) LoRA adapter tooling for **Neutrino-2** (`Inkling2LoopForConditionalGeneration`).

Built strictly for neural network weight and adapter serialization format interoperability.

## Install

```bash
# Core inspector & .fadapt packer/validator (numpy only)
pip install -e .

# With safetensors conversion (from-peft)
pip install -e ".[safetensors]"

# With MLX bfloat16 safetensors conversion (from-mlx)
pip install -e ".[mlx]"

# With dev/test dependencies
pip install -e ".[dev]"
```

## Documentation

- [`docs/fv51_spec.md`](docs/fv51_spec.md) — `FV51MAC1`, `FERMV510`, `FEAG3M01`, and `FERMSPC1` container layouts, tensor tables, quantization schemes (`NF4 g128`, 5-bit `g64`, `v51_hyb_l16_tb` 1.0–2.0 bpw MoE lattice VQ), `r51` rotation metadata, and TRTC v4 / `FV5`/`FV5B` comparison.
- [`docs/fadapt_spec.md`](docs/fadapt_spec.md) — Complete `FADAPT01` (`.fadapt`) binary format spec: 32-byte header, flags, JSON manifest schema, 8 supported modules & shapes, rank/layer limits, scaling semantics, Metal kernels, and error codes (`-1` to `-15`).

## CLI Usage

### 1. Inspect container headers (`neutrino2-inspect`)

Works on local `.weights` files, remote HTTP(S) URLs (via small Range requests — does **not** download the full model), or previously extracted JSON headers:

```bash
# Inspect local cached Neutrino-2 Mac weights
neutrino2-inspect ~/.fermion/models/neutrino-2-mac.weights

# Inspect remote Hugging Face container header (~124 KB Range request)
neutrino2-inspect https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights

# Emit JSON summary or filter entries by regex
neutrino2-inspect ~/.fermion/models/neutrino-2-mac.weights --json
neutrino2-inspect ~/.fermion/models/neutrino-2-mac.weights --list-tensors 'L06\.attn\.k'
```

### 2. Build, inspect, and convert `.fadapt` LoRA adapters (`neutrino2-fadapt`)

```bash
# Generate a zero-delta identity adapter for runtime smoke testing
neutrino2-fadapt make-zero ./zero.fadapt \
  --layers 0,6,17,23 \
  --modules q_proj,k_proj,v_proj,o_proj,o_gate,mlp_resid,rpb_proj,mlp_gate \
  --rank 8 --alpha 16 --dtype float16

# Validate and inspect a .fadapt file (checks header, offsets, shapes, nbytes)
neutrino2-fadapt inspect ./zero.fadapt

# Convert a HuggingFace PEFT adapter directory (adapter_model.safetensors)
neutrino2-fadapt from-peft ./my_peft_adapter ./my_adapter.fadapt --dtype float16

# Convert an mlx_vlm Inkling-2 LoRA adapter (auto-transposes lora_a/lora_b)
neutrino2-fadapt from-mlx ./my_mlx_adapter/adapters.safetensors ./my_adapter.fadapt \
  --alpha 16 --dtype float16

# Merge two or more .fadapt adapters (concat, thin-QR svd, or ties-svd)
neutrino2-fadapt merge \
  --input ./adapter_a.fadapt:0.50 \
  --input ./adapter_b.fadapt:0.30 \
  --input ./adapter_c.fadapt:0.20 \
  --output ./soup.fadapt \
  --method svd --rank 64 --dtype bfloat16

# Serve Neutrino-2 with your portable adapter
fermion serve neutrino-2 --adapter ./my_adapter.fadapt
```

> **Important MLX Note:** `mlx_vlm.trainer.peft.lora_layers.LoRALinear` stores `lora_a: [in_features, rank]` and `lora_b: [rank, out_features]` with a default `scale = 20.0` (not `alpha / rank`). `neutrino2-fadapt from-mlx` enforces MLX orientation, transposes into `FADAPT01` layout (`A: [rank, in_features]`, `B: [out_features, rank]`), and lets you pass `--scale` or `--alpha` explicitly to ensure exact parity.

## Supported `FADAPT01` Modules

| `module` | `in_features` | `out_features` | `mlx_vlm` `inkling2` name |
|---|---:|---:|---|
| `q_proj` | `2304` | `3072` | `self_attn.q_proj` |
| `k_proj` | `2304` | `1024` | `self_attn.k_proj` |
| `v_proj` | `2304` | `1024` | `self_attn.v_proj` |
| `o_proj` | `3072` | `2304` | `self_attn.o_proj` |
| `o_gate` | `2304` | `3072` | `self_attn.gate_proj` |
| `mlp_resid` | `2304` | `2304` | *(residual hook)* |
| `rpb_proj` | `2304` | `384` | `self_attn.r_proj` |
| `mlp_gate` | `2304` | `128` | *(router-logit hook)* |

Physical layers `0..23` are supported; looped core layers `L06..L17` (`num_passes = 3`) share the same adapter pair across all loop passes. Rank must satisfy `1 <= rank <= 256`.

## Tests

All tests use synthetic fixtures only — no downloads, GPU, or proprietary files required:

```bash
pytest -v
```

## License & Attribution

- This repository's original source code, tests, and documentation are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- **Neutrino-2**, its model weights, and the Fermion runtime are owned by **Fermion Research**. This repository contains **no** Fermion model weights, binaries, or extracted header dumps. Users working with Neutrino-2 or any Derivatives must comply with the **Fermion Community License 1.1**.

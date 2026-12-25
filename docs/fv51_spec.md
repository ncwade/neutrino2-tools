# Neutrino-2 Container & Quantization Format Specification (`FV51MAC1`, `FERMV510`, `FEAG3M01`, `FERMSPC1`)

*Scope: strictly neural network weight serialization format interoperability (header layout, tensor table, quantization block sizes, rotation metadata, and looped-layer mapping).*

## 1. Published Container Family

Verified via HTTP Range requests against Hugging Face (`FermionResearch/Neutrino-2` and `FermionResearch/Neutrino-2-Draft`, manifest `schema_version: 1.2.0`, dated `2026-12-23`):

| File | Repo | Size (bytes) | Magic (8B) | Header Encoding | Format Tag |
|---|---|---:|---|---|---|
| `neutrino-2-mac.weights` | `FermionResearch/Neutrino-2` | `4,841,920,896` | `FV51MAC1` | Uncompressed UTF-8 JSON | `fermion_v51_mac_v1` |
| `neutrino-2-server.weights` | `FermionResearch/Neutrino-2` | `4,795,427,584` | `FERMV510` | zlib-compressed UTF-8 JSON at offset 44 | `fermion_v51_wire_v1` |
| `neutrino-2-draft-mac.weights` | `FermionResearch/Neutrino-2-Draft` | `137,539,456` | `FEAG3M01` | Uncompressed UTF-8 JSON | `fermion_v51_eagle3_v2_nf4_mac_v2` |
| `neutrino-2-draft-server.weights` | `FermionResearch/Neutrino-2-Draft` | `136,455,910` | `FERMSPC1` | zlib-compressed UTF-8 JSON at offset 44 | `fermion_fspec_v1` |

> **Note:** The Hugging Face file is `neutrino-2-draft-mac.weights` (`FEAG3M01`, v2); the `fermion` client caches it locally as `neutrino-2-draft-mac-v4.weights` (still magic `FEAG3M01`, 90 entries, `137,539,456` bytes).

## 2. Binary Preamble Layouts

### 2.1 `FV51MAC1` and `FEAG3M01` (Apple Silicon Runtime)

```text
Offset  Size  Type       Field
0x00    8     char[8]    magic ("FV51MAC1" or "FEAG3M01")
0x08    8     uint64 LE  json_len
0x10    N     utf8       JSON manifest (no trailing NUL required)
...     pad   zeros      padded to first tensor offset
                         FV51MAC1: json_len = 123,596 (0x0001e2cc), first tensor @ 0x400000 (4,194,304)
                         FEAG3M01: json_len = 12,773 (0x000031e5)
```

In `FV51MAC1`, tensors are aligned to 64–4096 byte boundaries (histogram across 1,149 entries: 64B: 96, 128B: 539, 256B: 488, 512B: 15, 1024B: 6, 2048B: 2, 4096B: 3). Total tensor payload: `4,837,721,426` bytes; total gap padding: `5,166` bytes; last tensor ends exactly at EOF (`4,841,920,896`).

### 2.2 `FERMV510` and `FERMSPC1` (NVIDIA Server Wire Format)

```text
Offset  Size  Type       Field
0x00    8     char[8]    magic ("FERMV510" or "FERMSPC1")
0x08    4     uint32 LE  zlib_len (FERMV510: 58,227; FERMSPC1: 3,510)
0x0C    4     uint32 LE  opaque metadata / checksum word (FERMV510: 0xf98c749c; FERMSPC1: 0x943dfe6e)
0x10    28    uint8[28]  opaque preamble bytes (uninterpreted by JSON header parser)
0x2C    Z     bytes      zlib stream (`78 da ...`) decompressing to UTF-8 JSON manifest
                         FERMV510: 266,491 bytes JSON, header_bytes = 272,736
                         FERMSPC1: 15,945 bytes JSON
```

## 3. Top-Level JSON Schema (`FV51MAC1`)

Keys: `format`, `source_fv51` (`"v51_qad_r2.fv51"`), `config`, `attn_bits`, `head_meta`, `embed_meta`, `n_side` (`475`), `entries` (`1,149` records of `{name, offset, nbytes, dtype, shape}`).

### Model Architecture (`config.text_config`)
- **Class:** `Inkling2LoopForConditionalGeneration` (`model_type: "inkling2_loop"`, ~26.4B effective parameters)
- **Dimensions:** `hidden_size=2304`, `num_hidden_layers=24`, `num_attention_heads=24`, `num_key_value_heads=8`, `head_dim=128`, `d_rel=16`, `rel_extent=1024`, `vocab_size=201024` (`unpadded_vocab_size=200058`), `model_max_length=1048576`
- **MoE:** `n_routed_experts=128`, `num_experts_per_tok=8`, `n_shared_experts=0`, `intermediate_size=1152`, `route_scale=8.0`, `use_gate_bias=true`, `mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0`
- **Loop Config:** `core_start=6`, `core_end=18` (**physical layers `L06..L17`**, 12 layers), `num_passes=3`, `gate_rank=64`, `is_varloop=false` (effective depth = 6 + 12×3 + 6 = 48 layer evaluations)
- **Local / Global Attention:** `local_layer_ids` excludes `[5, 11, 17, 23]` (every 6th layer is global; sliding window `1024` on local layers); `sconv_kernel_size=4`, `n_layers_per_attn_res_block=6`, `final_logit_softcapping=30.0`, `rms_norm_eps=1e-6`

## 4. Tensor Catalog (`FV51MAC1`, 1,149 entries)

| Pattern | Count | Dtype | Shape | Total Size | Scheme / Notes |
|---|---:|---|---|---:|---|
| `Lxx.moe.gu_pay` | 24 | `\|u1` | variable | `2,719.73 MB` | `v51_hyb_l16_tb` gate+up experts (avg **1.3342 bpw**) |
| `Lxx.moe.dn_pay` | 24 | `\|u1` | variable | `1,371.15 MB` | `v51_hyb_l16_tb` down experts (avg **1.3453 bpw**) |
| `Lxx.moe.gu_al` / `dn_al` | 48 | `<f2` | `[128, 2304]` | `28.31 MB` | Per-expert per-channel scales (`alpha`) |
| `Lxx.moe.meta` | 24 | `<u4` | `[128, 4]` | `0.05 MB` | `(gu_rate, dn_rate, gu_byte_off, dn_byte_off)` |
| `Lxx.attn.{q,o,og}.pay` | 72 | `\|u1` | `[3538944]` | `254.80 MB` | NF4 `g128` (4-bit, `3072×2304/2`) |
| `Lxx.attn.{q,o,og}.sc` | 72 | `<f2` | `[55296]` | `7.96 MB` | NF4 `g128` scales (`3072×18` fp16) |
| `Lxx.attn.{k,v}.pay` | 48 | `\|u1` | `[1179648]` / `[1474560]` | `63.70 MB` | 4-bit `g128` on `L00..L05, L18..L23`; **5-bit `g64`** on `L06..L17` |
| `Lxx.attn.{k,v}.sc` | 48 | `<f2` | `[18432]` / `[36864]` | `2.65 MB` | Scales matching `g128` (4-bit) / `g64` (5-bit) |
| `Lxx.attn.rel.pay` / `.sc` | 48 | `\|u1`/`<f2` | `[442368]` / `[6912]` | `10.95 MB` | Relative position bias proj (`384×2304`, NF4 `g128`) |
| `Lxx.attn.{q,o}.eora_{A,B}` | 48 | `<f2` | `r=32` | `8.26 MB` | EoRA error compensation **only on looped core `L06..L17`** |
| `Lxx.sg.*` / `Lxx.Q.*` | 192 | `<f4` | `[2304]`/`[3072]`/`[1152]`, `[9,9]`/`[3,3]` | `~0.9 MB` | `r51` preprocessing scales & orthogonal rotation matrices |
| `embed.*` | 9 | mixed | `200,058` vocab | `125.60 MB` | Tiered: `t0=58` (fp32), `q4=16384` (4b g128), `q3=32768` (3b g128), `tail=150848` (r7, 1.75 bpw) |
| `head.*` | 8 | mixed | `200,058` vocab | `157.01 MB` | Tiered: `t0=58` (fp16), `t1=32768` (nf4 g128), `t2=65536` (nf3 g128), `t3=101696` (r8, 2.00 bpw) |
| `side.*` | 475 | `<f2`/`<f4` | various | `84.40 MB` | Norms, AttnRes queries, `sconv`, `sink_proj`, routers, **loop message gates** (`L06..L17`) |
| `router_bias` | 1 | `<f4` | `[24, 128]` | `0.01 MB` | `e_score_correction_bias` |
| `exp_lut_i8` / `exp_cb128k` | 2 | `\|i1`/`<f2` | `[1024,4]` / `[16384,4]` | `0.14 MB` | Shared 4D lattice codebook for MoE experts |
| `vocab_lut_i8` / `vocab_cb128k` | 2 | `\|i1`/`<f2` | `[1024,4]` / `[16384,4]` | `0.14 MB` | Shared 4D lattice codebook for embed/head tails |

## 5. Quantization Schemes & Rotation (`r51`)

### 5.1 MoE Hybrid Lattice VQ (`v51_hyb_l16_tb`)
Verified directly against `L00.moe.meta` (fetched via HTTP Range) and `FERMV510` server header:
- Every expert matrix (`gu`: `[2304, 2304]`, `dn`: `[2304, 1152]`) is split into **576-element sub-rows** (`gu`: `9,216` blocks/expert; `dn`: `4,608` blocks/expert).
- Each expert has an independent rate `r ∈ {4, 5, 6, 7, 8}` stored in `Lxx.moe.meta[e] = (gu_rate, dn_rate, gu_byte_off, dn_byte_off)`.
- **Exact bitrate formula:** `bytes_per_576 = 18 * r`, i.e. **`r * 0.25` bits per weight**:

| Rate `r` | Bytes / 576 weights | Bits / weight | Bytes / expert (`gu`) | Bytes / expert (`dn`) |
|---:|---:|---:|---:|---:|
| 4 | 72 | 1.000 bpw | `663,552` | `331,776` |
| 5 | 90 | 1.250 bpw | `829,440` | `414,720` |
| 6 | 108 | 1.500 bpw | `995,328` | `497,664` |
| 7 | 126 | 1.750 bpw | `1,161,216` | `580,608` |
| 8 | 144 | 2.000 bpw | `1,327,104` | `663,552` |

- Average across all 24 layers in `FV51MAC1`: **`1.3379 bpw`** combined (`4,090,881,024` bytes for all 24×128 experts!).
- The same formula governs vocabulary tails:
  - `embed.tail_p`: shape `[150848, 4, 126]` (`tail_r=7` → `1.750 bpw`, `4×576 = 2304` weights/token).
  - `head.t3_pay`: shape `[101696, 576]` (`tail_r=8` → `2.000 bpw`, `4×144 = 576` bytes/token).
- `exp_lut_i8` / `exp_cb128k` (and `vocab_*`) define 16,384 4D lattice vectors decoded by Metal kernels (`fv51_moe_gu_*`, `fv51_moe_dn_*`, `fv51_lmhead_t3_hyb_r8_*`).

### 5.2 Block-Hadamard Orthogonal Rotation (`r51`)
From `Lxx.sg.*`, `Lxx.Q.*`, and metallib kernel names (`fv51_rmsnorm_r51_*`, `fv51_attn_merge_ogate_fwht128`):
- Hidden dimension `2304 = 18 × 128`, `1152 = 9 × 128`, `3072 = 24 × 128` (`3 × 1024`).
- Each activation vector is scaled by `sg`, passed through `FWHT128`, and mixed across blocks by the small orthogonal `<f4` matrix `Q` (`[9, 9]` for `attn_in`, `gu`, `dn`, `embed`, `head`; `[3, 3]` for `o_in`, verified orthogonal in `L00.Q.o_in`).

## 6. Comparison: Open TRTC v4 / `FV5`/`FV5B` vs `FV51MAC1`

| Dimension | TRTC v4 (`loader.py`) | `FV5`/`FV5B` (`fermionresearch/llama.cpp`) | `FV51MAC1` (`neutrino-2-mac.weights`) |
|---|---|---|---|
| Target models | Dense ternary (Neutrino-0.6B/8B) | GGUF-wrapped TRTC v4 | Looped MoE (`Inkling2LoopForConditionalGeneration`, 26.4B) |
| Magic / header | `0x43545254` (`TRTC`), 60B fixed struct | Standard GGUF (`general.file_type=42`) | `FV51MAC1`, 16B preamble + 123.6 KB JSON |
| Linear weight format | 3 bit-planes + `(s_lo, s_hi)` f32/row | `GGML_TYPE_FV5` (ID 43, 3.25 bpw) | Attention: NF4 g128 / 5-bit g64 + EoRA r=32; MoE: `v51_hyb_l16_tb` (1.0–2.0 bpw) |
| Embed / LM head | int8 + f32 row scale | `GGML_TYPE_FV5B` (ID 44, 8.125 bpw) | 4-tier frequency-split (fp16/fp32, q4 g128, q3 g128, lattice r7/r8) |
| Activation rotation | None | None (`vec_dot_type=F32`) | `r51` (`sg` + `FWHT128` + `Q`) |
| Public Python dequant | Yes (`hf_ternary/loader.py`) | Yes (C/CUDA kernels on GitHub) | **No** — requires inverting `v51_hyb_l16_tb` codebook bitstream inside Metal shaders |

## 7. Feasibility of Full Weight Dequantization / Repacking

- **Attention (`q,k,v,o,og,rel` + `eora`) & `side.*`:** **High feasibility** — standard NF4/5-bit scales, fp16/fp32 side tensors, and explicit `sg`/`Q` matrices.
- **MoE (`v51_hyb_l16_tb`) & Vocab tails:** **Medium feasibility, high effort** — container metadata, codebooks (`exp_cb128k`, `vocab_cb128k`), per-expert bitrates, and byte offsets are completely documented, *but* the inner bit-level index packing inside each `18*r`-byte sub-row is only implemented in compiled Metal (`fermion_n2.metallib`) / CUDA kernels and would require reversing those AIR shaders to reproduce bit-exact dequantization.
- **Practical Recommendation:** For fine-tuning Neutrino-2 locally, **use `.fadapt` (`FADAPT01`) LoRA adapters** instead of repacking `FV51MAC1`. See [fadapt_spec.md](fadapt_spec.md).

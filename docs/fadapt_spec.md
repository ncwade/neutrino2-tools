# Portable LoRA Adapter Format Specification (`.fadapt` / `FADAPT01`)

*Derived directly from `libfermion_n2.dylib` symbols `_fv51_load_adapter`, `_ZL18map_adapter_module`, `_ZL28ensure_lora_psos_and_scratch`, and `_ZL16encode_lora_gemm`. Scope is strictly file-format interoperability for loading custom LoRA adapters via `fermion serve neutrino-2 --adapter <path.fadapt>`.*

## 1. Binary Header Layout (32 bytes, little-endian)

```text
Offset  Size  Type       Field         Constraints
0x00    8     char[8]    magic         Must equal b"FADAPT01" (0x3130545041444146 LE)
0x08    4     uint32 LE  version       Must equal 1
0x0C    4     uint32 LE  flags         Bitfield (see below)
0x10    8     uint64 LE  manifest_len  Byte length of UTF-8 JSON manifest at offset 0x20
0x18    8     uint64 LE  payload_off   File offset where tensor payload begins
```

**Header checks performed by `_fv51_load_adapter`:**
1. `file_size >= 32` (else error `-3`)
2. `magic == b"FADAPT01"` and `version == 1` (else error `-5`)
3. `manifest_len + 32 <= payload_off` and `payload_off <= file_size` (else error `-6`)

**Header `flags` bitfield:**
| Bit | Mask | Meaning | Precedence |
|---:|---|---|---|
| 1 | `0x02` | `pre_scaled_b = true` | Overrides JSON `"pre_scaled_b"`; forces `scale = 1.0` |
| 2 | `0x04` | `dtype = "float16"` | Overrides JSON `"dtype"` if bit 3 is 0 |
| 3 | `0x08` | `dtype = "bfloat16"` | Checked **before** bit 2; overrides JSON `"dtype"` |

**Checksums:** **None.** The loader does **not** verify any checksum on load. It computes a 64-bit FNV-1a hash (`offset=0xcbf29ce484222325`, `prime=0x100000001b3`) over the first `min(file_size, 65536)` bytes and stores it internally as a cache signature.

## 2. JSON Manifest Schema (`[0x20 .. 0x20 + manifest_len]`)

Parsed via `NSJSONSerialization`; root must be a JSON object (else error `-7`).

| Key | Type | Required | Default / Behavior |
|---|---|---|---|
| `rank` | uint | Yes | Must satisfy **`1 <= rank <= 256`** (else error `-8`). Updated to `max(rank, tensor_rank)` as tensors load. |
| `alpha` | float | No | Defaults to `float(rank)`. |
| `scale` | float | No | Ignored when `pre_scaled_b=true`. Otherwise if present and `> 0.0`, used directly; else defaults to `alpha / rank`. |
| `pre_scaled_b` | bool | No | Defaults to `false` (unless flag bit 1 is set). If `true`, `scale = 1.0`. |
| `dtype` | string | No | `"float16"` or `"bfloat16"` (defaults to `"float16"` unless overridden by flag bits 2/3). |
| `name` | string | No | Display name in `fv51_adapter_info` (defaults to `"custom"`). |
| `adapter_id` | string | No | Optional identifier string (defaults to `""`). |
| `target_modules` | string[] | No | Metadata array echoed in `fv51_adapter_info` (defaults to `[]`). |
| `tensors` | object[] | Yes | Non-empty array of tensor descriptors (else error `-10`). |

### Tensor Entry Schema (`tensors[i]`)

| Key | Type | Notes |
|---|---|---|
| `layer` | int | Physical layer index **`0 <= layer <= 23`** (out-of-range entries are silently skipped). |
| `module` | string | Must match one of the 8 supported module names below (unknown names log a warning and are skipped). |
| `role` | string | `"A"` or `"B"`. |
| `shape` | `[int, int]` | Must be length-2 array (see exact shapes below). |
| `offset` | uint64 | **Relative to `payload_off`** (absolute offset = `payload_off + offset`). |
| `nbytes` | uint64 | Must satisfy `payload_off + offset + nbytes <= file_size` (else error `-11`) and **`nbytes == shape[0] * shape[1] * 2`**. |
| `name` | string | Optional, used only in out-of-bounds error log (`"?"` if omitted). |

## 3. Supported Modules, Shapes & Slot IDs

Exact table from `map_adapter_module()` in `libfermion_n2.dylib`:

| `module` | Slot ID | `in_features` | `out_features` | Required `A` shape | Required `B` shape |
|---|---:|---:|---:|---|---|
| `q_proj` | 0 | `2304` | `3072` | `[r, 2304]` | `[3072, r]` |
| `k_proj` | 1 | `2304` | `1024` | `[r, 2304]` | `[1024, r]` |
| `v_proj` | 2 | `2304` | `1024` | `[r, 2304]` | `[1024, r]` |
| `o_proj` | 3 | `3072` | `2304` | `[r, 3072]` | `[2304, r]` |
| `o_gate` | 4 | `2304` | `3072` | `[r, 2304]` | `[3072, r]` |
| `mlp_resid` | 5 | `2304` | `2304` | `[r, 2304]` | `[2304, r]` |
| `rpb_proj` | 6 | `2304` | `384` | `[r, 2304]` | `[384, r]` |
| `mlp_gate` | 7 | `2304` | `128` | `[r, 2304]` | `[128, r]` |

- **Matrix layout:** row-major, 2 bytes/element (`<f2` for `float16`, raw `<u2` bit-pattern for `bfloat16`).
- **Paired requirement:** At least one `(layer, module)` slot must have **both** `"A"` and `"B"` loaded with valid shapes (else error `-14`).
- **Looped layer semantics:** LoRA slots are indexed strictly by physical layer `L ∈ [0, 23]`. For looped core layers `L06..L17` (`num_passes = 3`), the same `(A, B)` pair is applied on every loop pass.
- **Note on `mlp_resid` and `mlp_gate`:** Instead of adapting individual sparse MoE experts (`128 × 3` matrices), Neutrino-2 exposes a residual-level `mlp_resid` (`2304 → 2304`) adapter hook and a router-logit `mlp_gate` (`2304 → 128`) hook (applied via `fv51_lora_router_apply`).
- **SConv integration:** Q/K/V and residual deltas also dispatch `fv51_lora_sconv_delta_{1,tree,seq}` so causal short-conv state stays consistent when adapting `k_proj`/`v_proj`/`o_proj`.

## 4. Runtime GPU Kernels & `encode_lora_gemm`

On first adapter load, `ensure_lora_psos_and_scratch()` compiles 7 Metal pipelines from `fermion_n2.metallib`:
- `fv51_lora_A`, `fv51_lora_B`
- `fv51_lora_rmsnorm_2304`
- `fv51_lora_router_apply`
- `fv51_lora_sconv_delta_1`, `fv51_lora_sconv_delta_tree`, `fv51_lora_sconv_delta_seq`

And allocates three scratch `MTLBuffer`s: intermediate rank buffer (`max(rank, 64) * 2048` bytes), `0x480000` (4.5 MiB), and `0x2400` (9 KiB). The adapter file itself is `mmap`'d read-only and wrapped directly via `newBufferWithBytesNoCopy:` (zero copy on Apple Silicon unified memory).

`encode_lora_gemm` dispatches `fv51_lora_A` followed by `fv51_lora_B` with a 32-byte uniform struct containing: `n_tokens`, `in_features`, `out_features`, `rank`, `batch_stride`, `flags` (bit 0 = `is_bfloat16`, bit 1 = `in_is_f16`, bit 2 = `out_is_f16`), and `scale` (float32).

## 5. Return / Error Codes (`_fv51_load_adapter`)

| Code | Condition |
|---:|---|
| `0` | Success (populates `fv51_adapter_info` JSON & resets KV cache) |
| `-1` | Null context or empty path |
| `-2` | `open()` failed |
| `-3` | `fstat()` failed or `file_size < 32` |
| `-4` | `mmap()` failed |
| `-5` | Bad magic or `version != 1` |
| `-6` | `manifest_len + 32 > payload_off` or `payload_off > file_size` |
| `-7` | Invalid JSON or root is not an object |
| `-8` | `rank == 0` or `rank > 256` |
| `-9` | `MTLBuffer` creation failed |
| `-10` | Missing or empty `"tensors"` array |
| `-11` | Tensor `payload_off + offset + nbytes > file_size` |
| `-12` | Bad `A` shape or `nbytes != rows * cols * 2` |
| `-13` | Bad `B` shape or `nbytes != rows * cols * 2` |
| `-14` | Zero complete `(A, B)` pairs found |
| `-15` | Failed to create LoRA Metal PSOs or scratch buffers |

## 6. `fv51_adapter_info()` JSON Output

On success, `fv51_adapter_info(ctx)` returns a JSON object with 11 keys:
`name`, `adapter_id`, `path`, `rank`, `alpha`, `scale`, `pre_scaled_b`, `dtype`, `target_modules`, `n_pairs`, `nbytes`.
(`fermion/_neutrino2/runtime.py` adds `mb = round(nbytes / 1048576, 2)` when printing the startup log.)

## 7. End-to-End Runtime Verification

Tested directly via `ColliderNativeEngine.load_adapter()` (`fv51_load_adapter` in `libfermion_n2.dylib`) against `~/.fermion/models/neutrino-2-mac.weights` on Apple M3 Pro:

| Test Adapter | Config | `rc` | `max_abs_diff` vs Baseline |
|---|---|---:|---:|
| `zero_fp16.fadapt` | All 8 modules × L`{0,6,17,23}` (32 pairs), `r=8`, `alpha=16`, `float16` | `0` | `0.000000e+00` (exact) |
| `zero_bf16.fadapt` | `q_proj,o_proj` × L`{6,12}` (4 pairs), `r=4`, `pre_scaled_b=True`, `bfloat16` | `0` | `0.000000e+00` (exact) |
| `nonzero_fp16.fadapt` | `L00.q_proj` (1 pair), `r=8`, `alpha=16`, `N(0, 0.05)`, `float16` | `0` | `0.9262` (live delta) |
| After `unload_adapter()` | Adapter removed | — | `0.000000e+00` (exact) |

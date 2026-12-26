"""Purely synthetic unit tests for neutrino2-tools (no downloads or GPU required)."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from neutrino2_tools import fadapt_tool, inspect_fv51


# ---------------------------------------------------------------------------
# inspect_fv51 tests
# ---------------------------------------------------------------------------

def test_parse_synthetic_fv51mac1_header() -> None:
    manifest = {
        "format": "fermion_v51_mac_v1",
        "config": {
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "unpadded_vocab_size": 200058,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            },
        },
        "attn_bits": {"L00.q": 4, "L06.k": 5},
        "n_side": 1,
        "entries": [
            {
                "name": "L00.attn.q.pay",
                "offset": 4096,
                "nbytes": 3538944,
                "dtype": "|u1",
                "shape": [3538944],
            },
            {
                "name": "side.norm.weight",
                "offset": 3543040,
                "nbytes": 9216,
                "dtype": "<f4",
                "shape": [2304],
            },
        ],
    }
    raw_json = json.dumps(manifest).encode("utf-8")
    blob = b"FV51MAC1" + struct.pack("<Q", len(raw_json)) + raw_json
    hdr = inspect_fv51.parse_header_bytes(blob)
    assert hdr.magic == "FV51MAC1"
    assert hdr.format_name == "fermion_v51_mac_v1"
    assert hdr.n_entries == 2
    assert hdr.header_bytes == 16 + len(raw_json)
    summary = inspect_fv51.summarize_header(hdr)
    assert summary["attn_bit_counts"] == {4: 1, 5: 1}
    assert summary["total_tensor_bytes"] == 3538944 + 9216
    assert summary["architecture"]["loop_config"]["num_passes"] == 3
    report = inspect_fv51.format_text_report(summary)
    assert "FV51MAC1" in report


def test_parse_synthetic_fermv510_header() -> None:
    manifest = {
        "format": "fermion_v51_wire_v1",
        "total_bytes": 123456,
        "mg_mode": "q8_g64",
        "rt_mode": "q8_g64",
        "entries": [[["L00", "dn::alpha", "array", "<f2", [128, 2304]], 589824, "deadbeef"]],
    }
    z = zlib.compress(json.dumps(manifest).encode("utf-8"))
    blob = b"FERMV510" + struct.pack("<II", len(z), 0x12345678) + (b"\xAA" * 28) + z
    hdr = inspect_fv51.parse_header_bytes(blob)
    assert hdr.magic == "FERMV510"
    assert hdr.format_name == "fermion_v51_wire_v1"
    assert hdr.total_file_bytes == 123456
    assert hdr.preamble_fields["field_u32_12"] == "0x12345678"
    summary = inspect_fv51.summarize_header(hdr)
    assert summary["total_tensor_bytes"] == 589824


def test_parse_synthetic_feag3m01_and_fermspc1_headers() -> None:
    dm = {
        "format": "fermion_v51_eagle3_v2_nf4_mac_v2",
        "config": {"num_hidden_layers": 3},
        "entries": [{"name": "norm.weight", "offset": 4096, "nbytes": 9216, "dtype": "<f4", "shape": [2304]}],
    }
    dm_json = json.dumps(dm).encode("utf-8")
    dm_blob = b"FEAG3M01" + struct.pack("<Q", len(dm_json)) + dm_json
    dm_hdr = inspect_fv51.parse_header_bytes(dm_blob)
    assert dm_hdr.magic == "FEAG3M01"
    assert dm_hdr.n_entries == 1

    ds = {
        "format": "fermion_fspec_v1",
        "config": {"arch": "eagle3_v2_nf4_g128_v2"},
        "entries": [{"kind": "tensor", "name": "gate_rec", "size": 4608}],
    }
    ds_z = zlib.compress(json.dumps(ds).encode("utf-8"))
    ds_blob = b"FERMSPC1" + struct.pack("<II", len(ds_z), 0xABCDEF01) + (b"\x00" * 28) + ds_z
    ds_hdr = inspect_fv51.parse_header_bytes(ds_blob)
    assert ds_hdr.magic == "FERMSPC1"
    assert inspect_fv51.summarize_header(ds_hdr)["total_tensor_bytes"] == 4608


def test_parse_moe_meta_roundtrip() -> None:
    raw = b"".join([
        struct.pack("<4I", 4, 4, 0, 0),
        struct.pack("<4I", 6, 5, 663552, 331776),
    ])
    recs = inspect_fv51.parse_moe_meta(raw)
    assert recs[0]["gu_bytes"] == 663552
    assert recs[0]["dn_bytes"] == 331776
    assert recs[1]["gu_bytes"] == 995328
    assert recs[1]["dn_bytes"] == 414720


def test_load_header_from_local_file(tmp_path: Path) -> None:
    manifest = {
        "format": "fermion_v51_mac_v1",
        "config": {"text_config": {"hidden_size": 2304}},
        "entries": [],
    }
    raw_json = json.dumps(manifest).encode("utf-8")
    p = tmp_path / "sample.weights"
    p.write_bytes(b"FV51MAC1" + struct.pack("<Q", len(raw_json)) + raw_json)
    hdr = inspect_fv51.load_header(p)
    assert hdr.magic == "FV51MAC1"
    assert hdr.total_file_bytes == p.stat().st_size


# ---------------------------------------------------------------------------
# fadapt_tool tests
# ---------------------------------------------------------------------------

def test_zero_adapter_roundtrip_and_inspect(tmp_path: Path) -> None:
    out = tmp_path / "zero.fadapt"
    meta = fadapt_tool.make_zero_adapter(
        out,
        layers=[0, 6, 17, 23],
        modules=["q_proj", "k_proj", "v_proj", "o_proj", "o_gate", "mlp_resid", "rpb_proj", "mlp_gate"],
        rank=8,
        alpha=16.0,
        dtype="float16",
        name="unit-zero",
    )
    assert meta["n_pairs"] == 32
    assert meta["flags"] == fadapt_tool.FLAG_FLOAT16
    assert meta["scale"] == pytest.approx(2.0)

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["name"] == "unit-zero"
    assert info["rank"] == 8
    assert info["alpha"] == pytest.approx(16.0)
    assert info["scale"] == pytest.approx(2.0)
    assert info["dtype"] == "float16"
    assert info["n_pairs"] == 32
    assert len(pairs) == 32
    for p in pairs:
        assert np.all(p.a == 0.0)
        assert np.all(p.b == 0.0)

    hdr = inspect_fv51.load_header(out)
    assert hdr.magic == "FADAPT01"
    assert hdr.preamble_fields["version"] == 1
    assert hdr.preamble_fields["flag_fp16"] is True
    assert hdr.n_entries == 64


def test_bfloat16_and_pre_scaled_b_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(0, 0.02, size=(4, 2304)).astype(np.float32)
    b = rng.normal(0, 0.02, size=(128, 4)).astype(np.float32)
    out = tmp_path / "bf16.fadapt"
    meta = fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(layer=7, module="mlp_gate", a=a, b=b)],
        out,
        name="bf16-test",
        alpha=8.0,
        pre_scaled_b=True,
        dtype="bfloat16",
    )
    assert meta["flags"] == (fadapt_tool.FLAG_PRE_SCALED_B | fadapt_tool.FLAG_BFLOAT16)
    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["dtype"] == "bfloat16"
    assert info["pre_scaled_b"] is True
    assert info["scale"] == pytest.approx(1.0)
    assert np.allclose(pairs[0].a, a, atol=5e-4, rtol=1e-2)
    assert np.allclose(pairs[0].b, b, atol=5e-4, rtol=1e-2)


def test_convert_peft_safetensors(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    peft_dir = tmp_path / "peft_lora"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({"lora_alpha": 12, "r": 4}))
    rng = np.random.default_rng(7)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": rng.normal(0, 0.01, (4, 2304)).astype(np.float16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": rng.normal(0, 0.01, (3072, 4)).astype(np.float16),
        "base_model.model.model.layers.6.self_attn.o_proj.gate_proj.lora_A.weight": rng.normal(0, 0.01, (4, 2304)).astype(np.float16),
        "base_model.model.model.layers.6.self_attn.o_proj.gate_proj.lora_B.weight": rng.normal(0, 0.01, (3072, 4)).astype(np.float16),
        "base_model.model.lm_head.lora_A.weight": np.zeros((4, 2304), dtype=np.float16),
    }
    save_file(tensors, str(peft_dir / "adapter_model.safetensors"))

    out = tmp_path / "converted.fadapt"
    meta = fadapt_tool.convert_peft_safetensors(peft_dir, out, dtype="float16")
    assert meta["n_pairs"] == 2
    assert meta["target_modules"] == ["q_proj", "o_gate"]
    assert meta["scale"] == pytest.approx(3.0)
    assert len(meta["unmatched_keys"]) == 1

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["n_pairs"] == 2
    assert [(p.layer, p.module) for p in pairs] == [(0, "q_proj"), (6, "o_gate")]


def test_convert_mlx_safetensors_transpose_and_parity(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    rng = np.random.default_rng(2026)
    rank = 8
    scale = 2.5

    mlx_dir = tmp_path / "mlx_inkling2_lora"
    mlx_dir.mkdir()
    (mlx_dir / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": rank, "scale": scale}})
    )

    proj_map = [
        ("self_attn.q_proj", "q_proj", 2304, 3072),
        ("self_attn.k_proj", "k_proj", 2304, 1024),
        ("self_attn.v_proj", "v_proj", 2304, 1024),
        ("self_attn.o_proj", "o_proj", 3072, 2304),
        ("self_attn.gate_proj", "o_gate", 2304, 3072),
        ("self_attn.r_proj", "rpb_proj", 2304, 384),
    ]
    tensors: dict[str, np.ndarray] = {}
    mlx_ref: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mlx_mod, fadapt_mod, in_dim, out_dim in proj_map:
        la = rng.normal(0.0, 0.02, size=(in_dim, rank)).astype(np.float16)
        lb = rng.normal(0.0, 0.02, size=(rank, out_dim)).astype(np.float16)
        base = f"language_model.model.layers.6.{mlx_mod}"
        tensors[f"{base}.lora_a"] = la
        tensors[f"{base}.lora_b"] = lb
        mlx_ref[fadapt_mod] = (la, lb)
    tensors["vision_tower.blocks.0.attn.qkv.lora_a"] = np.zeros((1024, rank), dtype=np.float16)
    save_file(tensors, str(mlx_dir / "adapters.safetensors"))

    out = tmp_path / "from_mlx.fadapt"
    meta = fadapt_tool.convert_mlx_safetensors(mlx_dir, out, dtype="float16")
    assert meta["source_format"] == "mlx"
    assert meta["transposed"] is True
    assert meta["n_pairs"] == 6
    assert meta["rank"] == rank
    assert meta["scale"] == pytest.approx(scale)
    assert meta["alpha"] == pytest.approx(scale * rank)
    assert meta["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj", "o_gate", "rpb_proj"]
    assert len(meta["unmatched_keys"]) == 1

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["n_pairs"] == 6
    for pair in pairs:
        la, lb = mlx_ref[pair.module]
        in_dim = la.shape[0]
        assert pair.a.shape == (rank, in_dim)
        assert pair.b.shape == (lb.shape[1], rank)
        x = rng.normal(0.0, 1.0, size=(5, in_dim)).astype(np.float32)
        y_mlx = ((x @ la.astype(np.float32)) @ lb.astype(np.float32)) * scale
        y_fadapt = ((x @ pair.a.T) @ pair.b.T) * info["scale"]
        assert float(np.max(np.abs(y_mlx - y_fadapt))) < 1e-3


def test_convert_mlx_rejects_untransposed_peft_layout(tmp_path: Path) -> None:
    from safetensors.numpy import save_file

    st = tmp_path / "wrong_layout.safetensors"
    save_file(
        {
            "language_model.model.layers.0.self_attn.q_proj.lora_a": np.zeros((8, 2304), dtype=np.float16),
            "language_model.model.layers.0.self_attn.q_proj.lora_b": np.zeros((3072, 8), dtype=np.float16),
        },
        str(st),
    )
    with pytest.raises(ValueError, match="from-peft"):
        fadapt_tool.convert_mlx_safetensors(st, tmp_path / "bad.fadapt")


def test_fadapt_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rank"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "mlp_gate", np.zeros((257, 2304)), np.zeros((128, 257)))],
            tmp_path / "bad_rank.fadapt",
        )
    with pytest.raises(ValueError, match="Bad A shape"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "q_proj", np.zeros((8, 1024)), np.zeros((3072, 8)))],
            tmp_path / "bad_a.fadapt",
        )
    with pytest.raises(ValueError, match="Bad B shape"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(0, "q_proj", np.zeros((8, 2304)), np.zeros((1024, 8)))],
            tmp_path / "bad_b.fadapt",
        )
    with pytest.raises(ValueError, match="Layer"):
        fadapt_tool.pack_fadapt(
            [fadapt_tool.LoraPair(24, "q_proj", np.zeros((8, 2304)), np.zeros((3072, 8)))],
            tmp_path / "bad_layer.fadapt",
        )
    tiny = tmp_path / "tiny.fadapt"
    tiny.write_bytes(b"FADAPT01" + b"\x00" * 8)
    with pytest.raises(ValueError, match="too small"):
        fadapt_tool.validate_fadapt(tiny)
    badm = tmp_path / "badmagic.fadapt"
    badm.write_bytes(b"NOPE0000" + b"\x00" * 64)
    with pytest.raises(ValueError, match="Invalid FADAPT01 header"):
        fadapt_tool.validate_fadapt(badm)


# ---------------------------------------------------------------------------
# merge_fadapt tests
# ---------------------------------------------------------------------------

def test_merge_concat_exact_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    a1 = rng.normal(0.0, 0.05, size=(4, 2304)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(128, 4)).astype(np.float32)
    a1_rpb = rng.normal(0.0, 0.05, size=(4, 2304)).astype(np.float32)
    b1_rpb = rng.normal(0.0, 0.05, size=(384, 4)).astype(np.float32)

    a2 = rng.normal(0.0, 0.05, size=(6, 2304)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(128, 6)).astype(np.float32)

    p1 = tmp_path / "a1.fadapt"
    p2 = tmp_path / "a2.fadapt"
    fadapt_tool.pack_fadapt(
        [
            fadapt_tool.LoraPair(0, "mlp_gate", a1, b1),
            fadapt_tool.LoraPair(0, "rpb_proj", a1_rpb, b1_rpb),
        ],
        p1,
        alpha=8.0,
        dtype="float16",
        name="m1",
    )
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(0, "mlp_gate", a2, b2)],
        p2,
        alpha=3.0,
        dtype="bfloat16",
        name="m2",
    )

    out = tmp_path / "concat.fadapt"
    meta = fadapt_tool.merge_fadapt(
        [(p1, 0.6), (p2, 0.4)],
        out,
        method="concat",
        scale=1.2,
        dtype="bfloat16",
        name="concat-test",
    )
    assert meta["method"] == "concat"
    assert meta["pre_scaled_b"] is True
    assert meta["scale"] == pytest.approx(1.0)
    assert meta["flags"] & fadapt_tool.FLAG_PRE_SCALED_B
    assert meta["rank_per_slot_min"] == 4
    assert meta["rank_per_slot_max"] == 10
    assert meta["fro_energy_retained"] == pytest.approx(1.0)

    info, pairs = fadapt_tool.read_fadapt_tensors(out)
    assert info["pre_scaled_b"] is True
    assert info["scale"] == pytest.approx(1.0)
    by_mod = {p.module: p for p in pairs}
    assert set(by_mod.keys()) == {"mlp_gate", "rpb_proj"}

    _, p1_dec = fadapt_tool.read_fadapt_tensors(p1)
    _, p2_dec = fadapt_tool.read_fadapt_tensors(p2)
    p1_by_mod = {p.module: p for p in p1_dec}
    p2_by_mod = {p.module: p for p in p2_dec}
    ref_mg = 1.2 * (
        0.6 * 2.0 * (p1_by_mod["mlp_gate"].b @ p1_by_mod["mlp_gate"].a)
        + 0.4 * 0.5 * (p2_by_mod["mlp_gate"].b @ p2_by_mod["mlp_gate"].a)
    )
    got_mg = by_mod["mlp_gate"].b @ by_mod["mlp_gate"].a
    assert float(np.linalg.norm(got_mg - ref_mg) / np.linalg.norm(ref_mg)) < 1e-2

    big1 = tmp_path / "big1.fadapt"
    big2 = tmp_path / "big2.fadapt"
    fadapt_tool.make_zero_adapter(big1, layers=[0], modules=["mlp_gate"], rank=200)
    fadapt_tool.make_zero_adapter(big2, layers=[0], modules=["mlp_gate"], rank=60)
    with pytest.raises(ValueError, match="exceeds MAX_RANK"):
        fadapt_tool.merge_fadapt([(big1, 0.5), (big2, 0.5)], tmp_path / "too_big.fadapt", method="concat")


def test_merge_svd_full_and_truncated(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    p1 = tmp_path / "s1.fadapt"
    p2 = tmp_path / "s2.fadapt"
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(1, "mlp_gate", rng.normal(0, 0.04, (6, 2304)), rng.normal(0, 0.04, (128, 6)))],
        p1, alpha=6.0, dtype="bfloat16",
    )
    fadapt_tool.pack_fadapt(
        [fadapt_tool.LoraPair(1, "mlp_gate", rng.normal(0, 0.04, (6, 2304)), rng.normal(0, 0.04, (128, 6)))],
        p2, alpha=6.0, dtype="bfloat16",
    )

    out_cat = tmp_path / "cat.fadapt"
    out_full = tmp_path / "svd_full.fadapt"
    out_trunc = tmp_path / "svd_trunc.fadapt"
    fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_cat, method="concat", dtype="bfloat16")
    m_full = fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_full, method="svd", rank=12, dtype="bfloat16")
    m_trunc = fadapt_tool.merge_fadapt([(p1, 0.7), (p2, 0.3)], out_trunc, method="svd", rank=4, dtype="bfloat16")

    assert m_full["fro_energy_retained"] > 0.999
    assert 0.0 < m_trunc["fro_energy_retained"] < m_full["fro_energy_retained"]
    assert m_trunc["rank_per_slot_max"] == 4

    _, c_pairs = fadapt_tool.read_fadapt_tensors(out_cat)
    _, f_pairs = fadapt_tool.read_fadapt_tensors(out_full)
    ref = c_pairs[0].b @ c_pairs[0].a
    got = f_pairs[0].b @ f_pairs[0].a
    assert float(np.linalg.norm(got - ref) / np.linalg.norm(ref)) < 1.5e-2


def test_merge_ties_svd_resolves_sign_conflicts(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    u = rng.normal(0.0, 0.1, size=(128, 1)).astype(np.float32)
    v = rng.normal(0.0, 0.1, size=(1, 2304)).astype(np.float32)
    p1 = tmp_path / "t1.fadapt"
    p2 = tmp_path / "t2.fadapt"
    p3 = tmp_path / "t3.fadapt"
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, u)], p1, alpha=1.0, dtype="bfloat16")
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, u)], p2, alpha=1.0, dtype="bfloat16")
    fadapt_tool.pack_fadapt([fadapt_tool.LoraPair(0, "mlp_gate", v, -u)], p3, alpha=1.0, dtype="bfloat16")

    out = tmp_path / "ties.fadapt"
    meta = fadapt_tool.merge_fadapt(
        [(p1, 0.45), (p2, 0.30), (p3, 0.25)],
        out,
        method="ties-svd",
        rank=4,
        density=0.5,
        dtype="bfloat16",
    )
    assert meta["method"] == "ties-svd"
    assert meta["pre_scaled_b"] is True
    assert meta["scale"] == pytest.approx(1.0)
    assert meta["fro_energy_retained"] > 0.99
    assert meta["norm_ratio"] > 0.0

    _, pairs = fadapt_tool.read_fadapt_tensors(out)
    got = pairs[0].b @ pairs[0].a
    ref_dir = u @ v
    cos = float(np.sum(got * ref_dir) / (np.linalg.norm(got) * np.linalg.norm(ref_dir)))
    assert cos > 0.90

    out_full = tmp_path / "ties_full.fadapt"
    m_full = fadapt_tool.merge_fadapt(
        [(p1, 0.45), (p2, 0.30), (p3, 0.25)],
        out_full,
        method="ties-svd",
        rank=4,
        density=1.0,
        dtype="bfloat16",
    )
    assert m_full["norm_ratio"] >= meta["norm_ratio"]

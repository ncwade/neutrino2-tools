#!/usr/bin/env python3
"""Inspector for Fermion Neutrino-2 container headers and tensor tables.

Supports CPU-only inspection (local file or HTTP Range request) for:
  - FV51MAC1 (neutrino-2-mac.weights, uncompressed JSON header)
  - FERMV510 (neutrino-2-server.weights, zlib JSON header after 44-byte preamble)
  - FEAG3M01 (neutrino-2-draft-mac.weights, uncompressed JSON header)
  - FERMSPC1 (neutrino-2-draft-server.weights, zlib JSON header after 44-byte preamble)
  - FADAPT01 (*.fadapt LoRA adapters, 32-byte header + JSON manifest)
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import urllib.request
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MAGIC_FV51MAC1 = b"FV51MAC1"
MAGIC_FERMV510 = b"FERMV510"
MAGIC_FEAG3M01 = b"FEAG3M01"
MAGIC_FERMSPC1 = b"FERMSPC1"
MAGIC_FADAPT01 = b"FADAPT01"

SUPPORTED_MAGICS = {
    MAGIC_FV51MAC1,
    MAGIC_FERMV510,
    MAGIC_FEAG3M01,
    MAGIC_FERMSPC1,
    MAGIC_FADAPT01,
}

# Bytes per 576-weight sub-row in v51_hyb_l16_tb per variable bitrate r in {4..8}.
HYB_BYTES_PER_576 = {r: 18 * r for r in range(4, 9)}


@dataclass(frozen=True)
class ContainerHeader:
    magic: str
    header_bytes: int
    total_file_bytes: int | None
    preamble_fields: dict[str, Any]
    manifest: dict[str, Any]

    @property
    def format_name(self) -> str:
        return str(self.manifest.get("format", "unknown"))

    @property
    def n_entries(self) -> int:
        if self.magic == "FADAPT01":
            return len(self.manifest.get("tensors", []))
        return len(self.manifest.get("entries", []))


def _read_local_range(path: Path, start: int, end: int) -> tuple[bytes, int]:
    total = path.stat().st_size
    if start >= total:
        raise ValueError(f"Range start {start} >= file size {total}")
    clamped_end = min(end, total - 1)
    with path.open("rb") as f:
        f.seek(start)
        return f.read(clamped_end - start + 1), total


def _read_http_range(url: str, start: int, end: int, timeout: float = 30.0) -> tuple[bytes, int | None]:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        cr = resp.headers.get("Content-Range", "")
        total: int | None = None
        if "/" in cr:
            tail = cr.rsplit("/", 1)[1].strip()
            if tail.isdigit():
                total = int(tail)
        return data, total


def parse_header_bytes(
    probe: bytes,
    fetch_more: Callable[[int, int], tuple[bytes, int | None]] | None = None,
    total_size: int | None = None,
) -> ContainerHeader:
    """Parse any supported Fermion container header from an initial byte prefix."""
    if len(probe) < 16:
        raise ValueError(f"Header too small ({len(probe)} bytes; need >= 16)")
    magic_b = probe[:8]
    if magic_b not in SUPPORTED_MAGICS:
        raise ValueError(f"Unsupported magic bytes: {magic_b!r}")
    magic = magic_b.decode("ascii")

    def ensure(end_inclusive: int) -> bytes:
        nonlocal probe, total_size
        if len(probe) >= end_inclusive + 1:
            return probe
        if fetch_more is None:
            raise ValueError(
                f"Truncated {magic} header: have {len(probe)} bytes, need {end_inclusive + 1}"
            )
        extra, tot = fetch_more(0, end_inclusive)
        if tot is not None:
            total_size = tot
        probe = extra
        if len(probe) < end_inclusive + 1:
            raise ValueError(
                f"Short read for {magic} header: got {len(probe)}, need {end_inclusive + 1}"
            )
        return probe

    if magic_b in (MAGIC_FV51MAC1, MAGIC_FEAG3M01):
        (hdr_len,) = struct.unpack_from("<Q", probe, 8)
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Implausible {magic} header length: {hdr_len}")
        buf = ensure(16 + hdr_len - 1)
        manifest = json.loads(buf[16 : 16 + hdr_len].decode("utf-8"))
        return ContainerHeader(
            magic=magic,
            header_bytes=16 + hdr_len,
            total_file_bytes=total_size,
            preamble_fields={"json_len": hdr_len},
            manifest=manifest,
        )

    if magic_b in (MAGIC_FERMV510, MAGIC_FERMSPC1):
        zlen, field12 = struct.unpack_from("<II", probe, 8)
        if zlen == 0 or zlen > 64 * 1024 * 1024:
            raise ValueError(f"Implausible {magic} compressed header length: {zlen}")
        # Fixed 44-byte preamble: 8B magic + 4B zlen + 4B u32 + 28B opaque bytes, followed by zlib JSON.
        buf = ensure(44 + zlen - 1)
        preamble_extra = buf[16:44]
        decomp = zlib.decompress(buf[44 : 44 + zlen])
        manifest = json.loads(decomp.decode("utf-8"))
        return ContainerHeader(
            magic=magic,
            header_bytes=44 + zlen,
            total_file_bytes=total_size or manifest.get("total_bytes"),
            preamble_fields={
                "zlib_len": zlen,
                "field_u32_12": f"0x{field12:08x}",
                "preamble_hex_16_44": preamble_extra.hex(),
                "decompressed_bytes": len(decomp),
            },
            manifest=manifest,
        )

    # MAGIC_FADAPT01
    if len(probe) < 32:
        buf = ensure(31)
    else:
        buf = probe
    version, flags, manifest_len, payload_off = struct.unpack_from("<IIQQ", buf, 8)
    if version != 1:
        raise ValueError(f"Unsupported FADAPT01 version: {version}")
    if 32 + manifest_len > payload_off:
        raise ValueError(
            f"Corrupt FADAPT01 offsets: 32 + {manifest_len} > payload_off {payload_off}"
        )
    buf = ensure(32 + manifest_len - 1)
    manifest = json.loads(buf[32 : 32 + manifest_len].decode("utf-8"))
    return ContainerHeader(
        magic=magic,
        header_bytes=payload_off,
        total_file_bytes=total_size,
        preamble_fields={
            "version": version,
            "flags": flags,
            "manifest_len": manifest_len,
            "payload_off": payload_off,
            "flag_pre_scaled_b": bool(flags & 0x2),
            "flag_fp16": bool(flags & 0x4),
            "flag_bf16": bool(flags & 0x8),
        },
        manifest=manifest,
    )


def load_header(source: str | Path, timeout: float = 30.0) -> ContainerHeader:
    """Load and parse a container header from a local path, URL, or saved JSON dump."""
    src_str = str(source)
    if src_str.startswith(("http://", "https://")):
        probe, total = _read_http_range(src_str, 0, 511, timeout=timeout)
        return parse_header_bytes(
            probe,
            fetch_more=lambda s, e: _read_http_range(src_str, s, e, timeout=timeout),
            total_size=total,
        )
    path = Path(source).expanduser().resolve()
    # Allow passing an already-extracted JSON header dump for offline inspection.
    if path.suffix.lower() == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        fmt = str(manifest.get("format", ""))
        magic_map = {
            "fermion_v51_mac_v1": "FV51MAC1",
            "fermion_v51_wire_v1": "FERMV510",
            "fermion_v51_eagle3_v2_nf4_mac_v2": "FEAG3M01",
            "fermion_fspec_v1": "FERMSPC1",
        }
        return ContainerHeader(
            magic=magic_map.get(fmt, "JSON"),
            header_bytes=0,
            total_file_bytes=manifest.get("total_bytes"),
            preamble_fields={"source": "json_dump"},
            manifest=manifest,
        )
    probe, total = _read_local_range(path, 0, 511)
    return parse_header_bytes(
        probe,
        fetch_more=lambda s, e: _read_local_range(path, s, e),
        total_size=total,
    )


def parse_moe_meta(raw: bytes) -> list[dict[str, int]]:
    """Decode an FV51MAC1 `Lxx.moe.meta` buffer of shape [128, 4] uint32 LE."""
    if len(raw) % 16 != 0:
        raise ValueError(f"moe.meta length {len(raw)} is not a multiple of 16 bytes")
    experts = []
    for idx in range(len(raw) // 16):
        gu_rate, dn_rate, gu_off, dn_off = struct.unpack_from("<4I", raw, idx * 16)
        experts.append(
            {
                "expert": idx,
                "gu_rate": gu_rate,
                "dn_rate": dn_rate,
                "gu_offset": gu_off,
                "dn_offset": dn_off,
                "gu_bytes": 9216 * HYB_BYTES_PER_576[gu_rate] if gu_rate in HYB_BYTES_PER_576 else -1,
                "dn_bytes": 4608 * HYB_BYTES_PER_576[dn_rate] if dn_rate in HYB_BYTES_PER_576 else -1,
            }
        )
    return experts


def summarize_header(hdr: ContainerHeader) -> dict[str, Any]:
    """Produce a structured summary of container metadata and grouped tensor stats."""
    m = hdr.manifest
    out: dict[str, Any] = {
        "magic": hdr.magic,
        "format": hdr.format_name,
        "header_bytes": hdr.header_bytes,
        "total_file_bytes": hdr.total_file_bytes,
        "preamble": hdr.preamble_fields,
        "n_entries": hdr.n_entries,
    }

    if hdr.magic in ("FV51MAC1", "FEAG3M01"):
        entries = m.get("entries", [])
        groups: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "nbytes": 0, "dtypes": set(), "shapes": set()}
        )
        total_tensor_bytes = 0
        align_counts: Counter[int] = Counter()
        for e in entries:
            nb = int(e["nbytes"])
            off = int(e["offset"])
            total_tensor_bytes += nb
            pat = re.sub(r"L\d\d", "Lxx", re.sub(r"layers\.\d+\.", "layers.X.", e["name"]))
            g = groups[pat]
            g["count"] += 1
            g["nbytes"] += nb
            g["dtypes"].add(e["dtype"])
            g["shapes"].add(tuple(e["shape"]))
            for a in (4096, 1024, 256, 128, 64, 32, 16, 1):
                if off % a == 0:
                    align_counts[a] += 1
                    break
        out["total_tensor_bytes"] = total_tensor_bytes
        if entries:
            out["first_tensor_offset"] = min(int(e["offset"]) for e in entries)
            out["last_tensor_end"] = max(int(e["offset"]) + int(e["nbytes"]) for e in entries)
        out["alignment_histogram"] = dict(sorted(align_counts.items()))
        out["dtype_counts"] = dict(Counter(e["dtype"] for e in entries))
        if hdr.magic == "FV51MAC1":
            tc = (m.get("config") or {}).get("text_config") or {}
            out["architecture"] = {
                "architectures": (m.get("config") or {}).get("architectures"),
                "hidden_size": tc.get("hidden_size"),
                "num_hidden_layers": tc.get("num_hidden_layers"),
                "n_routed_experts": tc.get("n_routed_experts"),
                "num_experts_per_tok": tc.get("num_experts_per_tok"),
                "intermediate_size": tc.get("intermediate_size"),
                "unpadded_vocab_size": tc.get("unpadded_vocab_size"),
                "loop_config": tc.get("loop_config"),
            }
            out["head_meta"] = m.get("head_meta")
            out["embed_meta"] = m.get("embed_meta")
            out["n_side"] = m.get("n_side")
            attn_bits = m.get("attn_bits") or {}
            out["attn_bit_counts"] = dict(Counter(attn_bits.values()))
        else:
            out["config"] = m.get("config")
        out["groups"] = [
            {
                "pattern": pat,
                "count": g["count"],
                "nbytes": g["nbytes"],
                "dtypes": sorted(g["dtypes"]),
                "sample_shape": list(sorted(g["shapes"])[0]),
            }
            for pat, g in sorted(groups.items(), key=lambda kv: -kv[1]["nbytes"])
        ]
    elif hdr.magic == "FERMV510":
        entries = m.get("entries", [])
        out["mg_mode"] = m.get("mg_mode")
        out["rt_mode"] = m.get("rt_mode")
        out["total_tensor_bytes"] = sum(int(e[1]) for e in entries)
        by_kind: Counter[str] = Counter()
        for e in entries:
            meta = e[0]
            kind = meta[2] if len(meta) > 2 else "unknown"
            by_kind[str(kind)] += 1
        out["kind_counts"] = dict(by_kind)
    elif hdr.magic == "FERMSPC1":
        entries = m.get("entries", [])
        out["config"] = m.get("config")
        out["total_tensor_bytes"] = sum(int(e.get("size", 0)) for e in entries)
    elif hdr.magic == "FADAPT01":
        out["manifest"] = m
    return out


def format_text_report(summary: dict[str, Any], max_groups: int = 25) -> str:
    lines = [
        f"Magic:   {summary['magic']}",
        f"Format:  {summary['format']}",
        f"Entries: {summary['n_entries']}",
    ]
    if summary.get("header_bytes"):
        lines.append(f"Header:  {summary['header_bytes']:,} bytes")
    if summary.get("total_file_bytes") is not None:
        lines.append(f"File:    {summary['total_file_bytes']:,} bytes")
    if summary.get("total_tensor_bytes") is not None:
        lines.append(f"Payload: {summary['total_tensor_bytes']:,} bytes")
    if summary.get("preamble"):
        lines.append(f"Preamble: {summary['preamble']}")
    if summary.get("architecture"):
        lines.append(f"Arch:    {json.dumps(summary['architecture'])}")
    if summary.get("head_meta"):
        lines.append(f"Head:    {summary['head_meta']}  Embed: {summary.get('embed_meta')}")
    if summary.get("attn_bit_counts"):
        lines.append(f"Attn bits distribution: {summary['attn_bit_counts']}")
    if summary.get("dtype_counts"):
        lines.append(f"Dtypes:  {summary['dtype_counts']}")
    if summary.get("alignment_histogram"):
        lines.append(f"Aligns:  {summary['alignment_histogram']}")
    if summary.get("groups"):
        lines.append(f"\nTop tensor groups (showing {min(max_groups, len(summary['groups']))}/{len(summary['groups'])}):")
        for g in summary["groups"][:max_groups]:
            lines.append(
                f"  {g['pattern']:44s} n={g['count']:3d} "
                f"{','.join(g['dtypes']):4s} {str(g['sample_shape']):20s} "
                f"{g['nbytes'] / 1e6:8.2f} MB"
            )
    if summary.get("manifest"):
        lines.append("\nFADAPT01 Manifest:")
        lines.append(json.dumps(summary["manifest"], indent=2))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect Fermion Neutrino-2 weight/adapter headers.")
    ap.add_argument("source", help="Local path, HTTP(S) URL, or extracted JSON header path")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    ap.add_argument("--dump-manifest", type=Path, default=None, help="Write full parsed JSON manifest to path")
    ap.add_argument("--list-tensors", default=None, help="Regex filter to print matching entries")
    ap.add_argument("--max-groups", type=int, default=25, help="Max tensor groups to print")
    args = ap.parse_args(argv)

    hdr = load_header(args.source)
    if args.dump_manifest is not None:
        args.dump_manifest.write_text(json.dumps(hdr.manifest, indent=2) + "\n", encoding="utf-8")

    if args.list_tensors:
        rx = re.compile(args.list_tensors)
        entries = hdr.manifest.get("entries") or hdr.manifest.get("tensors") or []
        for e in entries:
            name = e["name"] if isinstance(e, dict) and "name" in e else str(e)
            if rx.search(name):
                print(json.dumps(e))
        return 0

    summary = summarize_header(hdr)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_text_report(summary, max_groups=args.max_groups))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

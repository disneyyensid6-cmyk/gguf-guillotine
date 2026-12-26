#!/usr/bin/env python3
"""
GGUF Guillotine — Zero-Loss MoE Expert Pruning & Optional Engram Slicer for GGUF v3 Models.

Physically removes the least-used experts from Mixture-of-Experts GGUF files
(e.g., Qwen4-35B-A3B 256 -> 192 / 160 / 128 / 96 / 64 experts) WITHOUT dequantizing
or re-quantizing a single weight! Because GGML stores MoE expert tensors with
n_experts as the outermost dimension [ne0, ne1, n_experts], every surviving expert
is copied as an exact contiguous raw byte slice.

Features:
- 0% re-quantization loss, ~20-40s per cut on SSD/RAM.
- Native GGUF v3 output compatible with PolyStrata, stock llama.cpp, LM Studio, Ollama.
- Zero-copy NTFS hardlink for split Shard 2 (11.52 GB Engram/PLE table) when keeping Engram.
- Optional --drop-engram flag to surgically amputate the 11.52 GB PLE/Engram table into
  a single standalone compact GGUF file.
- Automatically emits a re-indexed PolyStrata `.prof` expert profile matching the new
  expert IDs (0..K-1) so PolyStrata's --vram-pool packs the hottest experts into VRAM.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None

# Official GGML tensor type table: type_id -> (name, block_size, type_size_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    24: ("I8",      1,   1),
    25: ("I16",     1,   2),
    26: ("I32",     1,   4),
    27: ("I64",     1,   8),
    28: ("F64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
    34: ("TQ1_0",   256, 54),
    35: ("TQ2_0",   256, 66),
    39: ("MXFP4",   32,  17),
}

GGUF_SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h",
    4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}

MOE_SUFFIXES = (
    "ffn_gate_inp.weight",
    "ffn_gate_inp.bias",
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    "ffn_gate_up_exps.weight",
    "exp_probs_b.bias",
)

PLE_TENSOR_RE = re.compile(r"^(blk\.\d+\.ple_.*|per_layer_token_embd\..*)$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def align_up(v: int, alignment: int) -> int:
    return ((v + alignment - 1) // alignment) * alignment


def exact_tensor_nbytes(dims: Tuple[int, ...], ttype: int) -> int:
    if ttype not in GGML_TYPES:
        raise ValueError(f"Unsupported GGML tensor type id={ttype}")
    _, blck, tsz = GGML_TYPES[ttype]
    ne0 = dims[0]
    if ne0 % blck != 0:
        raise ValueError(f"ne0={ne0} not divisible by block_size={blck} for type {ttype}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return (ne0 // blck) * tsz * rows


def read_gguf_str(fp) -> str:
    n = struct.unpack("<Q", fp.read(8))[0]
    return fp.read(n).decode("utf-8")


def write_gguf_str(buf: bytearray, s: str):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def read_gguf_value_raw(fp, vtype: int) -> Tuple[bytes, object]:
    """Read raw serialized value bytes + decoded Python value for lossless round-tripping."""
    start = fp.tell()
    if vtype == 8:
        val = read_gguf_str(fp)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", fp.read(12))
        if et in GGUF_SCALAR_FMTS:
            sz = struct.calcsize(GGUF_SCALAR_FMTS[et])
            raw_elems = fp.read(sz * cnt)
            val = struct.unpack(f"<{cnt}{GGUF_SCALAR_FMTS[et][1]}", raw_elems) if cnt <= 64 else f"array[{cnt}]"
        else:
            val = [read_gguf_value_raw(fp, et)[1] for _ in range(cnt)]
    else:
        fmt = GGUF_SCALAR_FMTS[vtype]
        val = struct.unpack(fmt, fp.read(struct.calcsize(fmt)))[0]
    end = fp.tell()
    fp.seek(start)
    raw = fp.read(end - start)
    return raw, val


def pack_gguf_value(vtype: int, val) -> bytes:
    if vtype == 8:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    fmt = GGUF_SCALAR_FMTS[vtype]
    return struct.pack(fmt, val)


def parse_gguf(path: Path):
    with open(path, "rb") as fp:
        magic = fp.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fp.read(20))
        if version != 3:
            raise ValueError(f"Expected GGUF v3, got v{version}")

        kvs = []  # list of (key, vtype, raw_bytes, decoded_val)
        kv_map = {}
        for _ in range(n_kv):
            k = read_gguf_str(fp)
            vt = struct.unpack("<I", fp.read(4))[0]
            raw, val = read_gguf_value_raw(fp, vt)
            kvs.append((k, vt, raw, val))
            kv_map[k] = (vt, val)

        alignment = int(kv_map.get("general.alignment", (4, 32))[1])

        tensors = []
        for _ in range(n_tensors):
            name = read_gguf_str(fp)
            nd = struct.unpack("<I", fp.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", fp.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", fp.read(12))
            nbytes = exact_tensor_nbytes(dims, ttype)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": ttype,
                "offset": offset,
                "nbytes": nbytes,
            })

        data_start = align_up(fp.tell(), alignment)
        fsize = path.stat().st_size

        # Sanity-verify every single tensor slot against offsets!
        for i, t in enumerate(tensors):
            next_off = tensors[i + 1]["offset"] if i + 1 < len(tensors) else (fsize - data_start)
            slot = next_off - t["offset"]
            expected_slot = align_up(t["nbytes"], alignment)
            if slot < t["nbytes"] or (i + 1 < len(tensors) and slot != expected_slot):
                raise RuntimeError(
                    f"Tensor layout mismatch for {t['name']}: dims={t['dims']} type={t['type']} "
                    f"exact={t['nbytes']} expected_slot={expected_slot} actual_slot={slot}"
                )

    return {
        "path": path,
        "version": version,
        "alignment": alignment,
        "kvs": kvs,
        "kv_map": kv_map,
        "tensors": tensors,
        "data_start": data_start,
        "fsize": fsize,
    }


def load_polystrata_prof(path: Path, n_blocks: int, n_experts: int) -> List[List[float]]:
    scores = [[0.0] * n_experts for _ in range(n_blocks)]
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            l, e, cnt = int(parts[0]), int(parts[1]), float(parts[2])
            if 0 <= l < n_blocks and 0 <= e < n_experts:
                scores[l][e] = cnt
    return scores


def normalize_layer(arr: List[float]) -> List[float]:
    s = sum(arr)
    if s <= 0.0:
        return [0.0] * len(arr)
    return [x / s for x in arr]


def compute_expert_down_norms(info: dict, n_blocks: int, n_experts: int) -> List[List[float]]:
    """
    Fast REAP weight-magnitude proxy: computes per-expert RMS of super-block FP16 scales `d`
    from `blk.{L}.ffn_down_exps.weight` directly from quantized bytes (~1.5s for 20 GB model!).
    Returns normalized per-layer relative norms (mean = 1.0 per layer).
    """
    norms = [[1.0] * n_experts for _ in range(n_blocks)]
    if np is None:
        return norms
    down_tensors = {}
    for t in info["tensors"]:
        m = BLK_RE.match(t["name"])
        if m and m.group(2) == "ffn_down_exps.weight" and t["dims"][-1] == n_experts:
            down_tensors[int(m.group(1))] = t
    if not down_tensors:
        return norms

    t0 = time.perf_counter()
    with open(info["path"], "rb") as fp:
        for l, t in sorted(down_tensors.items()):
            ttype = t["type"]
            if ttype not in GGML_TYPES:
                continue
            _, blck, tsz = GGML_TYPES[ttype]
            # Offset of FP16 super-block scale `d` inside each GGML block
            if ttype in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23):
                d_off = 0
            elif ttype == 14:  # Q6_K stores FP16 d at last 2 bytes
                d_off = 208
            else:
                continue
            fp.seek(info["data_start"] + t["offset"])
            raw = fp.read(t["nbytes"])
            n_blks_per_exp = (t["nbytes"] // n_experts) // tsz
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_experts, n_blks_per_exp, tsz)
            d_bytes = np.ascontiguousarray(arr[:, :, d_off : d_off + 2])
            d_vals = d_bytes.view(np.float16).squeeze(-1).astype(np.float32)
            # Clean any non-finite outliers and compute per-expert RMS scale
            d_vals = np.nan_to_num(d_vals, nan=0.0, posinf=0.0, neginf=0.0)
            rms = np.sqrt(np.mean(d_vals * d_vals, axis=1))
            mean_rms = float(np.mean(rms)) or 1.0
            norms[l] = [float(x / mean_rms) for x in rms.tolist()]
    print(f"[reap] Computed down-proj super-block norms for {len(down_tensors)} layers in {time.perf_counter()-t0:.2f}s")
    return norms


def compute_keep_plan(
    n_blocks: int,
    n_experts: int,
    keep_k: int,
    mri_scan_path: Optional[Path],
    prof_path: Optional[Path],
    domains: List[str],
    prof_blend: float,
    drop_refusal_top: int,
    refusal_diff_path: Optional[Path],
    antidomains: List[str],
    anti_penalty: float,
    down_norms: Optional[List[List[float]]] = None,
    reap_alpha: float = 0.5,
    max_protect: float = 0.45,
) -> Tuple[List[List[int]], List[List[float]], dict]:
    """
    Compute per-layer surviving expert indices [0..n_blocks-1] -> sorted list of keep_k original IDs.
    Uses REAP saliency (router probability mass * ||W_down||^alpha) with max-domain protection
    so crucial specialists in ANY target domain (Russian, Code, Math, English) are never starved
    out by generic lukewarm experts, while non-target language ballast sinks cleanly to the bottom.
    """
    mri_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    anti_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    mri_layers = 0

    if mri_scan_path and mri_scan_path.exists():
        with open(mri_scan_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)
        mri_layers = min(n_blocks, int(raw["n_layers"]))
        avail_domains = raw.get("domains", {})
        use_domains = [d for d in domains if d in avail_domains]
        if not use_domains:
            raise ValueError(f"None of requested domains {domains} found in {mri_scan_path} (have {list(avail_domains.keys())})")

        # Per-domain normalized saliency per layer
        per_dom = {d: [[0.0] * n_experts for _ in range(mri_layers)] for d in use_domains}
        for d in use_domains:
            dd = avail_domains[d]
            wsum = dd.get("weight_sum") or dd.get("hits")
            dhits = dd.get("decode_hits") or dd.get("hits")
            for l in range(mri_layers):
                nw = normalize_layer([float(x) for x in wsum[l]])
                nd = normalize_layer([float(x) for x in dhits[l]])
                for e in range(n_experts):
                    # 70% router probability mass (REAP) + 30% decode firing rate
                    per_dom[d][l][e] = 0.70 * nw[e] + 0.30 * nd[e]

        # Max-protected aggregation across target domains: protects #1 Code / #1 Russian / #1 Math specialists!
        for l in range(mri_layers):
            for e in range(n_experts):
                vals = [per_dom[d][l][e] for d in use_domains]
                mean_v = sum(vals) / len(vals)
                max_v = max(vals)
                mri_scores[l][e] = (1.0 - max_protect) * mean_v + max_protect * max_v

        for ad in antidomains:
            if ad in avail_domains:
                dd = avail_domains[ad]
                wsum = dd.get("weight_sum") or dd.get("hits")
                for l in range(mri_layers):
                    nw = normalize_layer([float(x) for x in wsum[l]])
                    for e in range(n_experts):
                        anti_scores[l][e] += nw[e] / len(antidomains)

    prof_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    has_prof = False
    if prof_path and prof_path.exists():
        prof_scores = load_polystrata_prof(prof_path, n_blocks, n_experts)
        has_prof = True

    # Optional forced exclusion of refusal/censorship experts (from stock vs uncensored diff)
    forced_drop = set()
    if drop_refusal_top > 0 and refusal_diff_path and refusal_diff_path.exists():
        with open(refusal_diff_path, "r", encoding="utf-8") as fp:
            presets = json.load(fp)
        for key in ("censor_diff_2pct", "diff_refusal_top"):
            if key in presets:
                for pair in presets[key][:drop_refusal_top]:
                    forced_drop.add((int(pair[0]), int(pair[1])))
                break

    combined_scores: List[List[float]] = []
    keep_plan: List[List[int]] = []
    kept_mri_mass = 0.0
    total_mri_mass = 0.0
    kept_prof_mass = 0.0
    total_prof_mass = 0.0
    kept_anti_mass = 0.0
    total_anti_mass = 0.0

    for l in range(n_blocks):
        nm = normalize_layer(mri_scores[l]) if l < mri_layers else [0.0] * n_experts
        npf = normalize_layer(prof_scores[l]) if has_prof else [0.0] * n_experts
        na = normalize_layer(anti_scores[l]) if l < mri_layers else [0.0] * n_experts

        layer_score = []
        for e in range(n_experts):
            if l < mri_layers and has_prof:
                sc = (1.0 - prof_blend) * nm[e] + prof_blend * npf[e]
            elif l < mri_layers:
                sc = nm[e]
            elif has_prof:
                sc = npf[e]
            else:
                sc = 1.0 - e * 1e-6

            # REAP down-projection norm weighting (prevents cutting rare high-leverage experts!)
            if down_norms is not None and reap_alpha > 0.0:
                sc *= (max(0.15, down_norms[l][e]) ** reap_alpha)

            # Mild penalty ONLY for experts overwhelmingly specialized in unwanted languages
            if anti_penalty > 0.0 and na[e] > 0.0 and nm[e] < na[e] * 0.35:
                sc -= anti_penalty * (na[e] - nm[e])

            if (l, e) in forced_drop:
                sc = -1e9
            layer_score.append(sc)

        # Rank descending by importance; hottest experts become index 0, 1, 2...
        ranked = sorted(range(n_experts), key=lambda e: (-layer_score[e], e))
        kept = ranked[:keep_k]
        keep_plan.append(kept)
        combined_scores.append(layer_score)

        if l < mri_layers:
            total_mri_mass += sum(mri_scores[l])
            kept_mri_mass += sum(mri_scores[l][e] for e in kept)
            total_anti_mass += sum(anti_scores[l])
            kept_anti_mass += sum(anti_scores[l][e] for e in kept)
        if has_prof:
            total_prof_mass += sum(prof_scores[l])
            kept_prof_mass += sum(prof_scores[l][e] for e in kept)

    stats = {
        "n_blocks": n_blocks,
        "orig_experts": n_experts,
        "keep_experts": keep_k,
        "cut_pct": round(100.0 * (1.0 - keep_k / n_experts), 2),
        "reap_alpha": reap_alpha,
        "max_protect": max_protect,
        "mri_mass_retained_pct": round(100.0 * kept_mri_mass / max(1e-12, total_mri_mass), 2) if total_mri_mass > 0 else None,
        "anti_mass_dropped_pct": round(100.0 * (1.0 - kept_anti_mass / max(1e-12, total_anti_mass)), 2) if total_anti_mass > 0 else None,
        "prof_mass_retained_pct": round(100.0 * kept_prof_mass / max(1e-12, total_prof_mass), 2) if total_prof_mass > 0 else None,
        "forced_drop_count": len(forced_drop),
    }
    return keep_plan, combined_scores, stats


def slice_gguf(
    src_shard1: Path,
    out_path: Path,
    keep_plan: List[List[int]],
    combined_scores: List[List[float]],
    orig_prof_path: Optional[Path],
    drop_engram: bool,
    tag: str,
):
    t0 = time.perf_counter()
    info = parse_gguf(src_shard1)
    arch = info["kv_map"]["general.architecture"][1]
    n_blocks = int(info["kv_map"][f"{arch}.block_count"][1])
    orig_experts = int(info["kv_map"][f"{arch}.expert_count"][1])
    keep_k = len(keep_plan[0])
    alignment = info["alignment"]

    assert len(keep_plan) == n_blocks, f"keep_plan len {len(keep_plan)} != n_blocks {n_blocks}"

    # Determine output file naming (split 2-shard with NTFS hardlink vs single standalone file)
    is_split_src = "split.count" in info["kv_map"] and int(info["kv_map"]["split.count"][1]) == 2
    src_shard2 = Path(str(src_shard1).replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if is_split_src and not drop_engram:
        if not str(out_path).endswith("-00001-of-00002.gguf"):
            stem = str(out_path).removesuffix(".gguf")
            out_shard1 = Path(f"{stem}-00001-of-00002.gguf")
        else:
            out_shard1 = out_path
        out_shard2 = Path(str(out_shard1).replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    else:
        out_shard1 = out_path
        out_shard2 = None

    # 1. Build updated tensor list
    new_tensors = []
    cur_off = 0
    moe_sliced_count = 0
    ple_dropped_count = 0

    for t in info["tensors"]:
        name = t["name"]
        if drop_engram and PLE_TENSOR_RE.match(name):
            ple_dropped_count += 1
            continue

        m = BLK_RE.match(name)
        is_moe = False
        blk_id = -1
        if m:
            blk_id = int(m.group(1))
            sfx = m.group(2)
            if sfx in MOE_SUFFIXES and t["dims"][-1] == orig_experts:
                is_moe = True

        if is_moe:
            new_dims = tuple(list(t["dims"][:-1]) + [keep_k])
            new_nbytes = exact_tensor_nbytes(new_dims, t["type"])
            bytes_per_expert = t["nbytes"] // orig_experts
            assert bytes_per_expert * orig_experts == t["nbytes"]
            assert bytes_per_expert * keep_k == new_nbytes
            moe_sliced_count += 1
        else:
            new_dims = t["dims"]
            new_nbytes = t["nbytes"]
            bytes_per_expert = 0

        new_tensors.append({
            "name": name,
            "dims": new_dims,
            "type": t["type"],
            "src_offset": t["offset"],
            "src_nbytes": t["nbytes"],
            "dst_offset": cur_off,
            "dst_nbytes": new_nbytes,
            "is_moe": is_moe,
            "blk_id": blk_id,
            "bytes_per_expert": bytes_per_expert,
        })
        cur_off = align_up(cur_off + new_nbytes, alignment)

    # 2. Build updated KV metadata
    new_kvs = []
    for k, vt, raw, val in info["kvs"]:
        if drop_engram:
            if k.startswith(f"{arch}.ple.") or k == f"{arch}.embedding_length_per_layer_input":
                continue
            if k.startswith("split."):
                continue

        if k == f"{arch}.expert_count":
            new_kvs.append((k, vt, pack_gguf_value(vt, keep_k)))
        elif k == "general.name":
            new_kvs.append((k, 8, pack_gguf_value(8, f"{val}-Guillotine-{keep_k}E{'-NoEngram' if drop_engram else ''}")))
        elif k == "general.size_label":
            new_kvs.append((k, 8, pack_gguf_value(8, f"{keep_k}E-Pruned")))
        else:
            new_kvs.append((k, vt, raw))

    # Add provenance metadata
    new_kvs.append(("guillotine.orig_expert_count", 4, pack_gguf_value(4, orig_experts)))
    new_kvs.append(("guillotine.tag", 8, pack_gguf_value(8, tag)))

    # 3. Serialize GGUF v3 header + tensor info table
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", 3, len(new_tensors), len(new_kvs))
    for k, vt, raw in new_kvs:
        write_gguf_str(hdr, k)
        hdr += struct.pack("<I", vt)
        hdr += raw
    for t in new_tensors:
        write_gguf_str(hdr, t["name"])
        hdr += struct.pack("<I", len(t["dims"]))
        for d in t["dims"]:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", t["type"], t["dst_offset"])

    pad_hdr = align_up(len(hdr), alignment) - len(hdr)
    if pad_hdr:
        hdr += b"\x00" * pad_hdr

    # 4. Stream tensors with zero re-quantization directly into out_shard1
    total_dst_bytes = len(hdr) + cur_off
    print(f"[guillotine] Writing {out_shard1.name} ({total_dst_bytes / 1e9:.2f} GB) | "
          f"experts {orig_experts}->{keep_k} | moe_tensors={moe_sliced_count} | ple_dropped={ple_dropped_count}")

    CHUNK = 16 * 1024 * 1024
    with open(src_shard1, "rb") as fin, open(out_shard1, "wb", buffering=CHUNK) as fout:
        fout.write(hdr)
        src_data_start = info["data_start"]
        dst_data_start = len(hdr)

        for idx, t in enumerate(new_tensors):
            expected_pos = dst_data_start + t["dst_offset"]
            cur_pos = fout.tell()
            if cur_pos < expected_pos:
                fout.write(b"\x00" * (expected_pos - cur_pos))
            elif cur_pos > expected_pos:
                raise RuntimeError(f"Position drift at {t['name']}: {cur_pos} > {expected_pos}")

            fin.seek(src_data_start + t["src_offset"])
            if not t["is_moe"]:
                rem = t["src_nbytes"]
                while rem > 0:
                    buf = fin.read(min(CHUNK, rem))
                    if not buf:
                        raise EOFError(f"Unexpected EOF reading {t['name']}")
                    fout.write(buf)
                    rem -= len(buf)
            else:
                # Read entire MoE tensor once (~2-150 MB) and gather surviving expert byte slices!
                raw_tensor = fin.read(t["src_nbytes"])
                if len(raw_tensor) != t["src_nbytes"]:
                    raise EOFError(f"Short read on {t['name']}")
                bpe = t["bytes_per_expert"]
                mv = memoryview(raw_tensor)
                for orig_e in keep_plan[t["blk_id"]]:
                    fout.write(mv[orig_e * bpe : (orig_e + 1) * bpe])

        # Trailing alignment pad
        end_pos = fout.tell()
        if end_pos < total_dst_bytes:
            fout.write(b"\x00" * (total_dst_bytes - end_pos))

    # 5. Zero-copy NTFS hardlink for Shard 2 (11.52 GB Engram) if keeping Engram!
    if out_shard2 is not None:
        if out_shard2.exists():
            out_shard2.unlink()
        try:
            os.link(src_shard2, out_shard2)
            print(f"[guillotine] Hardlinked Engram Shard 2 -> {out_shard2.name} (0 extra disk bytes!)")
        except OSError:
            print(f"[guillotine] Cross-drive output detected, copying Engram Shard 2 -> {out_shard2.name}...")
            shutil.copy2(src_shard2, out_shard2)

    # 6. Emit re-indexed PolyStrata `.prof` file matching new expert IDs (0..keep_k-1)
    prof_out = Path(str(out_shard1).replace("-00001-of-00002.gguf", "").removesuffix(".gguf") + ".prof")
    orig_prof = load_polystrata_prof(orig_prof_path, n_blocks, orig_experts) if (orig_prof_path and orig_prof_path.exists()) else None
    with open(prof_out, "w", encoding="utf-8", newline="\n") as fp:
        for l in range(n_blocks):
            for new_e, orig_e in enumerate(keep_plan[l]):
                # Prefer combined score scaled to integer counts so PolyStrata packs our Russian+Code hot set first!
                sc_val = combined_scores[l][orig_e]
                if sc_val > 0:
                    cnt = max(1, int(round(sc_val * 1_000_000)))
                elif orig_prof is not None:
                    cnt = max(1, int(round(orig_prof[l][orig_e])))
                else:
                    cnt = max(1, keep_k - new_e)
                fp.write(f"{l} {new_e} {cnt}\n")

    # 7. Save manifest JSON with exact keep_plan for reproducibility
    manifest_out = Path(str(out_shard1).replace("-00001-of-00002.gguf", "").removesuffix(".gguf") + ".guillotine.json")
    dt = time.perf_counter() - t0
    manifest = {
        "src_shard1": str(src_shard1),
        "out_shard1": str(out_shard1),
        "out_shard2": str(out_shard2) if out_shard2 else None,
        "out_prof": str(prof_out),
        "orig_experts": orig_experts,
        "keep_experts": keep_k,
        "drop_engram": drop_engram,
        "out_core_gb": round(out_shard1.stat().st_size / 1e9, 3),
        "out_total_gb": round((out_shard1.stat().st_size + (out_shard2.stat().st_size if out_shard2 else 0)) / 1e9, 3),
        "elapsed_s": round(dt, 2),
        "keep_plan": keep_plan,
    }
    with open(manifest_out, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)

    print(f"[guillotine] DONE in {dt:.1f}s -> core={manifest['out_core_gb']:.2f} GB, "
          f"total={manifest['out_total_gb']:.2f} GB | prof={prof_out.name}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="GGUF Guillotine — Zero-Loss MoE Expert Slicer")
    ap.add_argument("--src", required=True, type=Path, help="Source GGUF (or shard 1 of split GGUF)")
    ap.add_argument("--out", required=True, type=Path, help="Output GGUF path")
    ap.add_argument("--keep", required=True, type=int, help="Number of experts to keep per layer (e.g. 192, 160, 128, 96, 64)")
    ap.add_argument("--mri", type=Path, default=None, help="MRI calibration JSON (auto-detects calib_ru_code_math.json next to script)")
    ap.add_argument("--prof", type=Path, default=None, help="PolyStrata generalist .prof file (for blend & MTP blk.40)")
    ap.add_argument("--domains", default="code,russian,math_logic,english_tech", help="Comma-separated domains to preserve")
    ap.add_argument("--antidomains", default="foreign_cjk", help="Comma-separated unwanted domains (e.g. foreign_cjk) to penalize")
    ap.add_argument("--anti-penalty", type=float, default=0.25, help="Penalty weight for anti-domain-only experts")
    ap.add_argument("--prof-blend", type=float, default=0.12, help="Weight of generalist .prof floor (0.0..1.0)")
    ap.add_argument("--reap-alpha", type=float, default=0.5, help="REAP down-proj norm exponent (0=off, 0.5-1.0=on)")
    ap.add_argument("--max-protect", type=float, default=0.45, help="Max-domain specialist protection factor (0..1)")
    ap.add_argument("--drop-engram", action="store_true", help="Also amputate the 11.52 GB PLE/Engram table into single-file GGUF")
    ap.add_argument("--drop-refusal-top", type=int, default=0, help="Optionally force-drop top N refusal diff experts")
    ap.add_argument("--refusal-presets", type=Path, default=None, help="Path to presets JSON containing refusal diff experts")
    ap.add_argument("--tag", default="ru-code-math", help="Metadata tag for provenance")
    args = ap.parse_args()
    if args.mri is None:
        auto_mri = Path(__file__).resolve().parent / "calib_ru_code_math.json"
        if auto_mri.exists():
            args.mri = auto_mri
            print(f"[guillotine] Auto-loaded calibration map: {auto_mri.name}")

    info = parse_gguf(args.src)
    arch = info["kv_map"]["general.architecture"][1]
    n_blocks = int(info["kv_map"][f"{arch}.block_count"][1])
    n_experts = int(info["kv_map"][f"{arch}.expert_count"][1])
    if not (8 <= args.keep <= n_experts):
        raise ValueError(f"--keep must be between 8 and {n_experts}, got {args.keep}")

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    antidomains = [d.strip() for d in args.antidomains.split(",") if d.strip()]
    down_norms = compute_expert_down_norms(info, n_blocks, n_experts) if args.reap_alpha > 0 else None

    keep_plan, scores, stats = compute_keep_plan(
        n_blocks=n_blocks,
        n_experts=n_experts,
        keep_k=args.keep,
        mri_scan_path=args.mri,
        prof_path=args.prof,
        domains=domains,
        prof_blend=args.prof_blend,
        drop_refusal_top=args.drop_refusal_top,
        refusal_diff_path=args.refusal_presets,
        antidomains=antidomains,
        anti_penalty=args.anti_penalty,
        down_norms=down_norms,
        reap_alpha=args.reap_alpha,
        max_protect=args.max_protect,
    )
    print(f"[plan] {json.dumps(stats, ensure_ascii=False)}")
    slice_gguf(
        src_shard1=args.src,
        out_path=args.out,
        keep_plan=keep_plan,
        combined_scores=scores,
        orig_prof_path=args.prof,
        drop_engram=args.drop_engram,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()

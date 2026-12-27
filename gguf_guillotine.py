#!/usr/bin/env python3
"""
GGUF Guillotine — Universal Zero-Loss MoE Expert Slicer for GGUF v3 Models.

Physically removes the least-used experts from ANY Mixture-of-Experts GGUF model
(Qwen 4, Qwen 3 MoE, DeepSeek V2/V3/R1/4.1, Mixtral, GLM-4.5, Llama 4, Kimi K2,
GPT-OSS, OLMoE, etc.) WITHOUT dequantizing or re-quantizing a single weight!

Because GGML stores MoE expert tensors with n_experts as the outermost dimension
`[ne0, ne1, n_experts]`, every surviving expert is copied as an exact contiguous raw
byte slice.

Features:
- 0% re-quantization loss, ~20-40s per cut on SSD/RAM.
- Universal MoE support: single-file GGUFs, Qwen 4 2-shard Engram GGUFs (0-copy
  NTFS/POSIX hardlink for Shard 2), AND multi-shard N-file GGUFs (DeepSeek-V3/R1,
  Qwen3-235B, GLM-4.5, etc.).
- Automatic handling of dense leading / alternating layers (DeepSeek-V3 blk.0..2,
  Llama 4 Maverick) and DeepSeek expert-group routing invariants.
- Fast REAP down-projection norm proxy (`||W_down||^alpha`) directly from raw
  GGML super-block scales (Q4_0..Q8_0, K-quants, I-quants, MXFP4, F16, BF16, F32).
- `--inspect` and `--dry-run` modes to preview exact structure & size savings
  before writing a single byte.
- Native GGUF v3 output compatible with PolyStrata, stock llama.cpp, LM Studio, Ollama.
- Automatically emits a re-indexed PolyStrata `.prof` expert profile matching the
  new expert IDs (0..K-1).
"""

import argparse
import json
import os
import re
import shutil
import struct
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
    "ffn_gate_exps.bias",
    "ffn_up_exps.weight",
    "ffn_up_exps.bias",
    "ffn_down_exps.weight",
    "ffn_down_exps.bias",
    "ffn_gate_up_exps.weight",
    "ffn_gate_up_exps.bias",
    "ffn_norm_exps.weight",
    "exp_probs_b.bias",
    "exp_probs_b_vl.bias",
)

PLE_TENSOR_RE = re.compile(r"^(blk\.\d+\.ple_.*|per_layer_token_embd\..*)$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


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


def parse_gguf(path: Path) -> dict:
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

        # Sanity-verify every single tensor slot against offsets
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


def discover_shards(src_shard1: Path, info0: dict) -> List[Path]:
    """Return ordered list of GGUF shards [shard_1, ..., shard_N]."""
    split_count = int(info0["kv_map"].get("split.count", (4, 1))[1])
    if split_count <= 1:
        return [src_shard1]
    m = SPLIT_RE.match(str(src_shard1))
    if not m:
        raise ValueError(
            f"GGUF header declares split.count={split_count}, but filename '{src_shard1.name}' "
            f"does not match '*-00001-of-{split_count:05d}.gguf'"
        )
    prefix = m.group(1)
    shards = []
    for idx in range(1, split_count + 1):
        p = Path(f"{prefix}-{idx:05d}-of-{split_count:05d}.gguf")
        if not p.exists():
            raise FileNotFoundError(f"Missing split GGUF shard {idx}/{split_count}: {p}")
        shards.append(p)
    return shards


def analyze_model(shards_info: List[dict]) -> dict:
    """Inspect parsed GGUF shard(s) and extract complete MoE geometry & byte breakdown."""
    kv = shards_info[0]["kv_map"]
    if "general.architecture" not in kv:
        raise ValueError("Missing general.architecture KV — make sure --src points to shard 1 (00001-of-NNNNN)")
    arch = str(kv["general.architecture"][1])
    n_blocks = int(kv[f"{arch}.block_count"][1])
    if f"{arch}.expert_count" not in kv:
        raise ValueError(f"Model architecture '{arch}' has no '{arch}.expert_count' — not an MoE model!")
    n_experts = int(kv[f"{arch}.expert_count"][1])

    raw_used = kv.get(f"{arch}.expert_used_count", (4, 1))[1]
    if isinstance(raw_used, (list, tuple)):
        top_k = max(int(x) for x in raw_used) if raw_used else 1
    else:
        top_k = int(raw_used)
    top_k = max(1, top_k)

    n_expert_groups = int(kv.get(f"{arch}.expert_group_count", (4, 0))[1])
    n_group_used = int(kv.get(f"{arch}.expert_group_used_count", (4, 0))[1])

    moe_layers = set()
    moe_bytes = 0
    non_moe_bytes = 0
    ple_bytes = 0
    moe_types = set()
    shard_has_moe = []

    for info in shards_info:
        has_moe = False
        for t in info["tensors"]:
            name = t["name"]
            if PLE_TENSOR_RE.match(name):
                ple_bytes += t["nbytes"]
            m = BLK_RE.match(name)
            if m and m.group(2) in MOE_SUFFIXES and t["dims"][-1] == n_experts:
                moe_layers.add(int(m.group(1)))
                moe_bytes += t["nbytes"]
                moe_types.add(GGML_TYPES[t["type"]][0])
                has_moe = True
            else:
                non_moe_bytes += t["nbytes"]
        shard_has_moe.append(has_moe)

    moe_layers_sorted = sorted(moe_layers)
    dense_layers = [l for l in range(n_blocks) if l not in moe_layers]

    return {
        "arch": arch,
        "name": str(kv.get("general.name", (8, shards_info[0]["path"].stem))[1]),
        "n_blocks": n_blocks,
        "n_experts": n_experts,
        "top_k": top_k,
        "n_expert_groups": n_expert_groups,
        "n_group_used": n_group_used,
        "n_shards": len(shards_info),
        "shard_has_moe": shard_has_moe,
        "moe_layers": moe_layers_sorted,
        "dense_layers": dense_layers,
        "moe_bytes": moe_bytes,
        "non_moe_bytes": non_moe_bytes,
        "ple_bytes": ple_bytes,
        "total_bytes": sum(s["fsize"] for s in shards_info),
        "moe_types": sorted(moe_types),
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


def compute_expert_down_norms(shards_info: List[dict], n_blocks: int, n_experts: int) -> List[List[float]]:
    """
    Fast REAP weight-magnitude proxy: computes per-expert RMS of super-block scales `d`
    (or raw weights for F16/BF16/F32/MXFP4) from `blk.{L}.ffn_down_exps.weight` directly
    from quantized bytes (~1.5s for a 20 GB model).
    Returns normalized per-layer relative norms (mean = 1.0 per layer).
    """
    norms = [[1.0] * n_experts for _ in range(n_blocks)]
    if np is None:
        return norms

    found_layers = 0
    t0 = time.perf_counter()

    for info in shards_info:
        down_tensors = {}
        for t in info["tensors"]:
            m = BLK_RE.match(t["name"])
            if m and m.group(2) == "ffn_down_exps.weight" and t["dims"][-1] == n_experts:
                down_tensors[int(m.group(1))] = t
        if not down_tensors:
            continue

        with open(info["path"], "rb") as fp:
            for l, t in sorted(down_tensors.items()):
                ttype = t["type"]
                if ttype not in GGML_TYPES:
                    continue
                _, _blck, tsz = GGML_TYPES[ttype]
                fp.seek(info["data_start"] + t["offset"])
                raw = fp.read(t["nbytes"])

                if ttype in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23):
                    d_off = 0
                    n_blks_per_exp = (t["nbytes"] // n_experts) // tsz
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_experts, n_blks_per_exp, tsz)
                    d_vals = np.ascontiguousarray(arr[:, :, d_off : d_off + 2]).view(np.float16).squeeze(-1).astype(np.float32)
                elif ttype == 14:  # Q6_K stores FP16 d at last 2 bytes
                    n_blks_per_exp = (t["nbytes"] // n_experts) // tsz
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_experts, n_blks_per_exp, tsz)
                    d_vals = np.ascontiguousarray(arr[:, :, 208:210]).view(np.float16).squeeze(-1).astype(np.float32)
                elif ttype == 39:  # MXFP4: E8M0 shared exponent at byte 0
                    n_blks_per_exp = (t["nbytes"] // n_experts) // tsz
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_experts, n_blks_per_exp, tsz)
                    exp_bits = arr[:, :, 0].astype(np.uint32) << 23
                    d_vals = exp_bits.view(np.float32)
                elif ttype == 1:   # F16
                    d_vals = np.frombuffer(raw, dtype=np.float16).reshape(n_experts, -1).astype(np.float32)
                elif ttype == 30:  # BF16
                    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(n_experts, -1)
                    d_vals = (u16.astype(np.uint32) << 16).view(np.float32)
                elif ttype == 0:   # F32
                    d_vals = np.frombuffer(raw, dtype=np.float32).reshape(n_experts, -1)
                else:
                    continue

                d_vals = np.nan_to_num(d_vals, nan=0.0, posinf=0.0, neginf=0.0)
                rms = np.sqrt(np.mean(d_vals * d_vals, axis=1))
                mean_rms = float(np.mean(rms)) or 1.0
                norms[l] = [float(x / mean_rms) for x in rms.tolist()]
                found_layers += 1

    if found_layers > 0:
        print(f"[reap] Computed down-proj norms for {found_layers} MoE layers in {time.perf_counter()-t0:.2f}s")
    return norms


def compute_keep_plan(
    n_blocks: int,
    n_experts: int,
    keep_k: int,
    moe_layers: List[int],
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
    n_expert_groups: int = 0,
    flatten_groups: bool = False,
) -> Tuple[List[List[int]], List[List[float]], dict]:
    """
    Compute per-layer surviving expert indices [0..n_blocks-1] -> list of keep_k original IDs.
    Uses REAP saliency (router probability mass * ||W_down||^alpha) with max-domain protection
    so crucial specialists in ANY target domain are never starved out by generic experts,
    while non-target language ballast sinks cleanly to the bottom.
    """
    mri_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    anti_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    mri_has_layer = [False] * n_blocks

    if mri_scan_path and mri_scan_path.exists():
        with open(mri_scan_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)
        cal_experts = int(raw["n_experts"])
        if cal_experts != n_experts:
            raise ValueError(
                f"Calibration file {mri_scan_path.name} has n_experts={cal_experts}, "
                f"but model has n_experts={n_experts}! Run scanner/calibrate_moe.py on this model first."
            )
        mri_layers = min(n_blocks, int(raw["n_layers"]))
        avail_domains = raw.get("domains", {})
        use_domains = [d for d in domains if d in avail_domains]
        if not use_domains:
            # If user didn't match default domain names on a custom corpus, use all non-anti domains
            use_domains = [d for d in avail_domains.keys() if d not in antidomains]
        if not use_domains:
            raise ValueError(
                f"None of requested domains {domains} found in {mri_scan_path} (have {list(avail_domains.keys())})"
            )

        per_dom = {d: [[0.0] * n_experts for _ in range(mri_layers)] for d in use_domains}
        for d in use_domains:
            dd = avail_domains[d]
            wsum = dd.get("weight_sum") or dd.get("hits")
            dhits = dd.get("decode_hits") or dd.get("hits")
            for l in range(min(mri_layers, len(wsum))):
                nw = normalize_layer([float(x) for x in wsum[l]])
                nd = normalize_layer([float(x) for x in dhits[l]])
                if sum(nw) > 0.0 or sum(nd) > 0.0:
                    mri_has_layer[l] = True
                for e in range(n_experts):
                    # 70% router probability mass (REAP) + 30% decode firing rate
                    per_dom[d][l][e] = 0.70 * nw[e] + 0.30 * nd[e]

        for l in range(mri_layers):
            if not mri_has_layer[l]:
                continue
            for e in range(n_experts):
                vals = [per_dom[d][l][e] for d in use_domains]
                mean_v = sum(vals) / len(vals)
                max_v = max(vals)
                mri_scores[l][e] = (1.0 - max_protect) * mean_v + max_protect * max_v

        active_anti = [ad for ad in antidomains if ad in avail_domains]
        for ad in active_anti:
            dd = avail_domains[ad]
            wsum = dd.get("weight_sum") or dd.get("hits")
            for l in range(min(mri_layers, len(wsum))):
                nw = normalize_layer([float(x) for x in wsum[l]])
                for e in range(n_experts):
                    anti_scores[l][e] += nw[e] / len(active_anti)

    prof_scores = [[0.0] * n_experts for _ in range(n_blocks)]
    has_prof = False
    if prof_path and prof_path.exists():
        prof_scores = load_polystrata_prof(prof_path, n_blocks, n_experts)
        has_prof = True

    forced_drop = set()
    if drop_refusal_top > 0 and refusal_diff_path and refusal_diff_path.exists():
        with open(refusal_diff_path, "r", encoding="utf-8") as fp:
            presets = json.load(fp)
        for key in ("censor_diff_2pct", "diff_refusal_top"):
            if key in presets:
                for pair in presets[key][:drop_refusal_top]:
                    forced_drop.add((int(pair[0]), int(pair[1])))
                break

    # DeepSeek-V3/R1 expert-group preservation check
    preserve_groups = (
        n_expert_groups > 1
        and not flatten_groups
        and (n_experts % n_expert_groups == 0)
        and (keep_k % n_expert_groups == 0)
        and (keep_k // n_expert_groups >= 2)
    )
    will_flatten_groups = (n_expert_groups > 1) and not preserve_groups

    moe_layer_set = set(moe_layers)
    combined_scores: List[List[float]] = []
    keep_plan: List[List[int]] = []
    kept_mri_mass = 0.0
    total_mri_mass = 0.0
    kept_prof_mass = 0.0
    total_prof_mass = 0.0
    kept_anti_mass = 0.0
    total_anti_mass = 0.0

    for l in range(n_blocks):
        nm = normalize_layer(mri_scores[l]) if mri_has_layer[l] else [0.0] * n_experts
        npf = normalize_layer(prof_scores[l]) if has_prof else [0.0] * n_experts
        na = normalize_layer(anti_scores[l]) if mri_has_layer[l] else [0.0] * n_experts

        layer_score = []
        for e in range(n_experts):
            if mri_has_layer[l] and has_prof:
                sc = (1.0 - prof_blend) * nm[e] + prof_blend * npf[e]
            elif mri_has_layer[l]:
                sc = nm[e]
            elif has_prof:
                sc = npf[e]
            else:
                sc = 1.0 - e * 1e-6

            if down_norms is not None and reap_alpha > 0.0:
                sc *= (max(0.15, down_norms[l][e]) ** reap_alpha)

            if anti_penalty > 0.0 and na[e] > 0.0 and nm[e] < na[e] * 0.35:
                sc -= anti_penalty * (na[e] - nm[e])

            if (l, e) in forced_drop:
                sc = -1e9
            layer_score.append(sc)

        if preserve_groups:
            # Prune strictly inside each expert group to keep DeepSeek-V3 group routing exact!
            orig_per_g = n_experts // n_expert_groups
            keep_per_g = keep_k // n_expert_groups
            kept = []
            for g in range(n_expert_groups):
                g_ids = list(range(g * orig_per_g, (g + 1) * orig_per_g))
                g_ranked = sorted(g_ids, key=lambda e: (-layer_score[e], e))
                kept.extend(g_ranked[:keep_per_g])
        else:
            ranked = sorted(range(n_experts), key=lambda e: (-layer_score[e], e))
            kept = ranked[:keep_k]

        keep_plan.append(kept)
        combined_scores.append(layer_score)

        if l in moe_layer_set:
            if mri_has_layer[l]:
                total_mri_mass += sum(mri_scores[l])
                kept_mri_mass += sum(mri_scores[l][e] for e in kept)
                total_anti_mass += sum(anti_scores[l])
                kept_anti_mass += sum(anti_scores[l][e] for e in kept)
            if has_prof:
                total_prof_mass += sum(prof_scores[l])
                kept_prof_mass += sum(prof_scores[l][e] for e in kept)

    stats = {
        "n_blocks": n_blocks,
        "moe_layers_count": len(moe_layers),
        "orig_experts": n_experts,
        "keep_experts": keep_k,
        "cut_pct": round(100.0 * (1.0 - keep_k / n_experts), 2),
        "reap_alpha": reap_alpha,
        "max_protect": max_protect,
        "expert_groups_mode": (
            f"preserved ({n_expert_groups}x{keep_k // n_expert_groups})" if preserve_groups
            else ("flattened_to_1" if will_flatten_groups else "none")
        ),
        "mri_mass_retained_pct": round(100.0 * kept_mri_mass / max(1e-12, total_mri_mass), 2) if total_mri_mass > 0 else None,
        "anti_mass_dropped_pct": round(100.0 * (1.0 - kept_anti_mass / max(1e-12, total_anti_mass)), 2) if total_anti_mass > 0 else None,
        "prof_mass_retained_pct": round(100.0 * kept_prof_mass / max(1e-12, total_prof_mass), 2) if total_prof_mass > 0 else None,
        "forced_drop_count": len(forced_drop),
        "flatten_groups_kv": will_flatten_groups,
    }
    return keep_plan, combined_scores, stats


def resolve_output_shard_paths(out_path: Path, n_shards: int, drop_engram: bool) -> List[Path]:
    if n_shards <= 1 or drop_engram:
        return [out_path]
    m = SPLIT_RE.match(str(out_path))
    if m:
        stem = m.group(1)
    else:
        stem = str(out_path).removesuffix(".gguf")
    return [Path(f"{stem}-{i:05d}-of-{n_shards:05d}.gguf") for i in range(1, n_shards + 1)]


def slice_single_shard(
    info: dict,
    out_shard: Path,
    arch: str,
    orig_experts: int,
    keep_k: int,
    keep_plan: List[List[int]],
    drop_engram: bool,
    flatten_groups_kv: bool,
    tag: str,
    is_shard0: bool,
) -> Tuple[int, int]:
    alignment = info["alignment"]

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
            if sfx in MOE_SUFFIXES and t["dims"][-1] == orig_experts and blk_id < len(keep_plan):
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

        if is_shard0 and k == f"{arch}.expert_count":
            new_kvs.append((k, vt, pack_gguf_value(vt, keep_k)))
        elif is_shard0 and flatten_groups_kv and k in (f"{arch}.expert_group_count", f"{arch}.expert_group_used_count"):
            new_kvs.append((k, vt, pack_gguf_value(vt, 1)))
        elif is_shard0 and k == "general.name":
            new_kvs.append((k, 8, pack_gguf_value(8, f"{val}-Guillotine-{keep_k}E{'-NoEngram' if drop_engram else ''}")))
        elif is_shard0 and k == "general.size_label":
            new_kvs.append((k, 8, pack_gguf_value(8, f"{keep_k}E-Pruned")))
        else:
            new_kvs.append((k, vt, raw))

    if is_shard0:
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

    # 4. Stream tensors with zero re-quantization
    total_dst_bytes = len(hdr) + cur_off
    print(f"[guillotine] Writing {out_shard.name} ({total_dst_bytes / 1e9:.2f} GB) | "
          f"experts {orig_experts}->{keep_k} | moe_tensors={moe_sliced_count} | ple_dropped={ple_dropped_count}")

    CHUNK = 16 * 1024 * 1024
    with open(info["path"], "rb") as fin, open(out_shard, "wb", buffering=CHUNK) as fout:
        fout.write(hdr)
        src_data_start = info["data_start"]
        dst_data_start = len(hdr)

        for t in new_tensors:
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
                raw_tensor = fin.read(t["src_nbytes"])
                if len(raw_tensor) != t["src_nbytes"]:
                    raise EOFError(f"Short read on {t['name']}")
                bpe = t["bytes_per_expert"]
                mv = memoryview(raw_tensor)
                for orig_e in keep_plan[t["blk_id"]]:
                    fout.write(mv[orig_e * bpe : (orig_e + 1) * bpe])

        end_pos = fout.tell()
        if end_pos < total_dst_bytes:
            fout.write(b"\x00" * (total_dst_bytes - end_pos))

    return moe_sliced_count, ple_dropped_count


def slice_gguf(
    shards_info: List[dict],
    meta: dict,
    out_path: Path,
    keep_plan: List[List[int]],
    combined_scores: List[List[float]],
    orig_prof_path: Optional[Path],
    drop_engram: bool,
    flatten_groups_kv: bool,
    tag: str,
) -> dict:
    t0 = time.perf_counter()
    arch = meta["arch"]
    n_blocks = meta["n_blocks"]
    orig_experts = meta["n_experts"]
    keep_k = len(keep_plan[0])
    n_shards = len(shards_info)

    assert len(keep_plan) == n_blocks, f"keep_plan len {len(keep_plan)} != n_blocks {n_blocks}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_shards = resolve_output_shard_paths(out_path, n_shards, drop_engram)

    if drop_engram and n_shards > 2:
        raise ValueError("--drop-engram is only supported for 1- or 2-shard Engram/PLE models")

    total_moe_sliced = 0
    for idx, out_shard in enumerate(out_shards):
        info = shards_info[idx]
        if idx == 0 or meta["shard_has_moe"][idx]:
            mc, _ = slice_single_shard(
                info=info,
                out_shard=out_shard,
                arch=arch,
                orig_experts=orig_experts,
                keep_k=keep_k,
                keep_plan=keep_plan,
                drop_engram=drop_engram,
                flatten_groups_kv=flatten_groups_kv,
                tag=tag,
                is_shard0=(idx == 0),
            )
            total_moe_sliced += mc
        else:
            # Non-MoE companion shard (e.g. Qwen 4 11.52 GB Engram Shard 2): zero-copy hardlink!
            if out_shard.exists():
                out_shard.unlink()
            try:
                os.link(info["path"], out_shard)
                print(f"[guillotine] Hardlinked non-MoE Shard {idx+1}/{n_shards} -> {out_shard.name} (0 extra disk bytes!)")
            except OSError:
                print(f"[guillotine] Cross-drive output detected, copying Shard {idx+1}/{n_shards} -> {out_shard.name}...")
                shutil.copy2(info["path"], out_shard)

    # Emit re-indexed PolyStrata `.prof` matching new expert IDs (0..keep_k-1)
    out_stem = SPLIT_RE.sub(r"\1", str(out_shards[0])).removesuffix(".gguf")
    prof_out = Path(out_stem + ".prof")
    orig_prof = load_polystrata_prof(orig_prof_path, n_blocks, orig_experts) if (orig_prof_path and orig_prof_path.exists()) else None
    with open(prof_out, "w", encoding="utf-8", newline="\n") as fp:
        for l in meta["moe_layers"]:
            for new_e, orig_e in enumerate(keep_plan[l]):
                sc_val = combined_scores[l][orig_e]
                if sc_val > 0:
                    cnt = max(1, int(round(sc_val * 1_000_000)))
                elif orig_prof is not None:
                    cnt = max(1, int(round(orig_prof[l][orig_e])))
                else:
                    cnt = max(1, keep_k - new_e)
                fp.write(f"{l} {new_e} {cnt}\n")

    manifest_out = Path(out_stem + ".guillotine.json")
    dt = time.perf_counter() - t0
    out_sizes = [p.stat().st_size for p in out_shards]
    manifest = {
        "arch": arch,
        "src_shards": [str(s["path"]) for s in shards_info],
        "out_shards": [str(p) for p in out_shards],
        "out_prof": str(prof_out),
        "orig_experts": orig_experts,
        "keep_experts": keep_k,
        "moe_layers": meta["moe_layers"],
        "moe_tensors_sliced": total_moe_sliced,
        "drop_engram": drop_engram,
        "flatten_groups_kv": flatten_groups_kv,
        "out_shard1_gb": round(out_sizes[0] / 1e9, 3),
        "out_total_gb": round(sum(out_sizes) / 1e9, 3),
        "elapsed_s": round(dt, 2),
        "keep_plan": keep_plan,
    }
    with open(manifest_out, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)

    print(f"[guillotine] DONE in {dt:.1f}s -> shard1={manifest['out_shard1_gb']:.2f} GB, "
          f"total={manifest['out_total_gb']:.2f} GB | prof={prof_out.name}")
    return manifest


def print_inspection(meta: dict):
    print("\n=== GGUF Guillotine — Model Inspection ===")
    print(f"  Name:          {meta['name']}")
    print(f"  Architecture:  {meta['arch']}")
    print(f"  Shards:        {meta['n_shards']} (MoE in shards: {[i+1 for i, h in enumerate(meta['shard_has_moe']) if h]})")
    print(f"  Blocks:        {meta['n_blocks']} total | {len(meta['moe_layers'])} MoE | {len(meta['dense_layers'])} dense")
    if meta["dense_layers"]:
        print(f"  Dense layers:  {meta['dense_layers'][:12]}{' ...' if len(meta['dense_layers']) > 12 else ''}")
    print(f"  Experts:       {meta['n_experts']} total | top_k={meta['top_k']}"
          + (f" | groups={meta['n_expert_groups']} (used={meta['n_group_used']})" if meta["n_expert_groups"] > 1 else ""))
    print(f"  MoE dtypes:    {', '.join(meta['moe_types'])}")
    print(f"  Total size:    {meta['total_bytes'] / 1e9:.2f} GB "
          f"(MoE weights: {meta['moe_bytes'] / 1e9:.2f} GB, Non-MoE: {meta['non_moe_bytes'] / 1e9:.2f} GB"
          + (f", Engram/PLE: {meta['ple_bytes'] / 1e9:.2f} GB" if meta["ple_bytes"] > 0 else "") + ")")

    print("\n  Projected pruned sizes (zero re-quantization):")
    for frac in (0.75, 0.625, 0.50, 0.375):
        k = max(meta["top_k"], int(round(meta["n_experts"] * frac)))
        if meta["n_expert_groups"] > 1:
            g = meta["n_expert_groups"]
            k = max(g * 2, (k // g) * g)
        if k >= meta["n_experts"]:
            continue
        saved = meta["moe_bytes"] * (1.0 - k / meta["n_experts"])
        proj = meta["total_bytes"] - saved
        print(f"    --keep {k:<4d} (-{(1.0 - k/meta['n_experts'])*100:4.1f}%): {proj/1e9:6.2f} GB  (saves {saved/1e9:5.2f} GB)")


def main():
    ap = argparse.ArgumentParser(description="GGUF Guillotine — Universal Zero-Loss MoE Expert Slicer")
    ap.add_argument("--src", required=True, type=Path, help="Source GGUF (or shard 1 of split GGUF)")
    ap.add_argument("--out", type=Path, default=None, help="Output GGUF path (required unless --inspect or --dry-run)")
    ap.add_argument("--keep", type=int, default=None, help="Number of experts to keep per MoE layer (e.g. 160, 128, 96, 64)")
    ap.add_argument("--mri", type=Path, default=None, help="Calibration JSON from scanner/calibrate_moe.py")
    ap.add_argument("--prof", type=Path, default=None, help="Optional PolyStrata generalist .prof file")
    ap.add_argument("--domains", default="code,web_html_css,tool_calling,russian,math_logic,english_tech", help="Comma-separated domains to preserve")
    ap.add_argument("--antidomains", default="foreign_cjk", help="Comma-separated unwanted domains to penalize")
    ap.add_argument("--anti-penalty", type=float, default=0.25, help="Penalty weight for anti-domain-only experts")
    ap.add_argument("--prof-blend", type=float, default=0.15, help="Weight of generalist .prof floor (0.0..1.0)")
    ap.add_argument("--reap-alpha", type=float, default=0.5, help="REAP down-proj norm exponent (0=off, 0.5-1.0=on)")
    ap.add_argument("--max-protect", type=float, default=0.55, help="Max-domain specialist protection factor (0..1)")
    ap.add_argument("--flatten-groups", action="store_true", help="Flatten DeepSeek expert groups (expert_group_count=1) to allow any --keep")
    ap.add_argument("--drop-engram", action="store_true", help="Also amputate PLE/Engram table into single-file GGUF")
    ap.add_argument("--drop-refusal-top", type=int, default=0, help="Optionally force-drop top N refusal diff experts")
    ap.add_argument("--refusal-presets", type=Path, default=None, help="Path to presets JSON containing refusal diff experts")
    ap.add_argument("--tag", default="ru-code-math", help="Metadata tag for provenance")
    ap.add_argument("--inspect", action="store_true", help="Inspect GGUF MoE architecture & projected savings without slicing")
    ap.add_argument("--dry-run", action="store_true", help="Compute full REAP plan & projected size without writing files")
    args = ap.parse_args()

    info0 = parse_gguf(args.src)
    shard_paths = discover_shards(args.src, info0)
    shards_info = [info0] + [parse_gguf(p) for p in shard_paths[1:]]
    meta = analyze_model(shards_info)

    if args.inspect:
        print_inspection(meta)
        return

    if args.keep is None:
        ap.error("--keep is required (or pass --inspect to view model info)")
    if not args.dry_run and args.out is None:
        ap.error("--out is required (or pass --dry-run to preview plan)")

    n_blocks = meta["n_blocks"]
    n_experts = meta["n_experts"]
    top_k = meta["top_k"]

    if not (top_k <= args.keep <= n_experts):
        raise ValueError(f"--keep must be between top_k={top_k} and n_experts={n_experts}, got {args.keep}")

    # Smart auto-load of bundled Qwen 4 calibration JSON ONLY if geometry matches!
    if args.mri is None:
        auto_mri = Path(__file__).resolve().parent / "calib_ru_code_math.json"
        if auto_mri.exists():
            try:
                hdr_cal = json.loads(auto_mri.read_text(encoding="utf-8"))
                if int(hdr_cal.get("n_experts", -1)) == n_experts and int(hdr_cal.get("n_layers", -1)) in (n_blocks, n_blocks - 1):
                    args.mri = auto_mri
                    print(f"[guillotine] Auto-loaded matching calibration map: {auto_mri.name}")
                else:
                    print(
                        f"[guillotine] NOTE: Bundled {auto_mri.name} is for {hdr_cal.get('n_layers')}L x {hdr_cal.get('n_experts')}E, "
                        f"not {n_blocks}L x {n_experts}E."
                    )
                    if args.prof is None:
                        raise ValueError(
                            "No matching --mri calibration JSON provided for this model! "
                            "Generate one first with: python scanner/calibrate_moe.py --model <your.gguf> --out calib_model.json"
                        )
            except ValueError:
                raise
            except Exception:
                pass

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    antidomains = [d.strip() for d in args.antidomains.split(",") if d.strip()]
    down_norms = compute_expert_down_norms(shards_info, n_blocks, n_experts) if args.reap_alpha > 0 else None

    keep_plan, scores, stats = compute_keep_plan(
        n_blocks=n_blocks,
        n_experts=n_experts,
        keep_k=args.keep,
        moe_layers=meta["moe_layers"],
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
        n_expert_groups=meta["n_expert_groups"],
        flatten_groups=args.flatten_groups,
    )

    saved_bytes = meta["moe_bytes"] * (1.0 - args.keep / n_experts)
    proj_total = meta["total_bytes"] - saved_bytes - (meta["ple_bytes"] if args.drop_engram else 0)
    stats["projected_total_gb"] = round(proj_total / 1e9, 2)
    stats["projected_saved_gb"] = round((saved_bytes + (meta["ple_bytes"] if args.drop_engram else 0)) / 1e9, 2)
    print(f"[plan] {json.dumps(stats, ensure_ascii=False)}")

    if args.dry_run:
        print("[guillotine] --dry-run complete (no files written).")
        return

    slice_gguf(
        shards_info=shards_info,
        meta=meta,
        out_path=args.out,
        keep_plan=keep_plan,
        combined_scores=scores,
        orig_prof_path=args.prof,
        drop_engram=args.drop_engram,
        flatten_groups_kv=stats["flatten_groups_kv"],
        tag=args.tag,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Hugging Face Hub GGUF model browser with hardware-fit filtering (stdlib only).

Used by 'studio models hf' (top models) and 'studio models search <query>'.
Talks to the public Hugging Face Hub API; no token is required. If HF_TOKEN is
set it is sent as a bearer token and never printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import re
import shutil
import socket
import sys
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HF_BASE = "https://huggingface.co"
USER_AGENT = "local-ai-studio-hf-search"
HTTP_TIMEOUT = 12.0
GB = 1_000_000_000  # decimal GB, matching data/models_catalog.json sizes

# Overhead for compute buffers + a modest KV cache (q8_0 KV), in GB.
# Calibrated against the curated catalog: e.g. gpt-oss 20B MXFP4 (12.11 GB) and
# Devstral 24B Q3_K_M (11.47 GB) are the 16 GB tier picks; Devstral 24B Q4_K_M
# (14.33 GB) needs the 24 GB tier.
OVERHEAD_BASE_GB = 1.2
OVERHEAD_FRACTION = 0.10
OS_RAM_RESERVE_GB = 4.0
OFFLOAD_VRAM_FACTOR = 2.0
MIN_MODEL_BYTES = 100_000_000  # smaller .gguf files are adapters/heads, not runnable models

FIT_VRAM = "FITS VRAM"
FIT_OFFLOAD = "RAM+GPU"
FIT_TOO_BIG = "TOO BIG"

SORT_KEYS = {
    "downloads": "downloads",
    "trending": "trendingScore",
    "likes": "likes",
    "modified": "lastModified",
    "lastmodified": "lastModified",
    "relevance": None,
}

# Quality score per quant (higher = better quality). UD-* dynamic quants are
# scored like their base quant.
QUANT_QUALITY: dict[str, float] = {
    "F32": 100, "FP32": 100, "F16": 98, "FP16": 98, "BF16": 98,
    "Q8_K_XL": 91, "Q8_0": 90, "Q8_K": 90, "Q8_1": 90,
    "Q6_K_XL": 85, "Q6_K": 84, "Q6_K_L": 84,
    "Q5_K_XL": 80, "Q5_K_L": 79, "Q5_K_M": 78, "Q5_K_S": 76, "Q5_1": 75, "Q5_0": 74,
    "Q4_K_XL": 71, "Q4_K_L": 70, "Q4_K_M": 69, "MXFP4": 68, "MXFP4_MOE": 68,
    "Q4_K_S": 66, "IQ4_XS": 65, "IQ4_NL": 64, "IQ4_NL_XL": 64, "Q4_1": 62, "Q4_0": 61,
    "Q3_K_XL": 56, "Q3_K_L": 55, "Q3_K_M": 53, "IQ3_M": 51, "Q3_K_S": 49,
    "IQ3_S": 48, "IQ3_XS": 46, "IQ3_XXS": 44,
    "Q2_K_XL": 40, "Q2_K": 38, "Q2_K_L": 38, "IQ2_M": 36, "IQ2_S": 34, "IQ2_XS": 32, "IQ2_XXS": 30,
    "IQ1_M": 22, "IQ1_S": 20,
}
# Approximate bits per weight, used only when file sizes are unavailable.
QUANT_BITS: dict[str, float] = {
    "F32": 32, "FP32": 32, "F16": 16, "FP16": 16, "BF16": 16,
    "Q8_K_XL": 8.6, "Q8_0": 8.5, "Q8_K": 8.5, "Q8_1": 9.0,
    "Q6_K_XL": 6.9, "Q6_K": 6.6, "Q6_K_L": 6.6,
    "Q5_K_XL": 5.9, "Q5_K_L": 5.8, "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q5_1": 6.0, "Q5_0": 5.5,
    "Q4_K_XL": 5.1, "Q4_K_L": 5.0, "Q4_K_M": 4.85, "MXFP4": 4.5, "MXFP4_MOE": 4.5,
    "Q4_K_S": 4.6, "IQ4_XS": 4.3, "IQ4_NL": 4.5, "IQ4_NL_XL": 4.6, "Q4_1": 5.0, "Q4_0": 4.6,
    "Q3_K_XL": 4.0, "Q3_K_L": 4.3, "Q3_K_M": 3.9, "IQ3_M": 3.7, "Q3_K_S": 3.5,
    "IQ3_S": 3.4, "IQ3_XS": 3.3, "IQ3_XXS": 3.1,
    "Q2_K_XL": 3.1, "Q2_K": 3.0, "Q2_K_L": 3.0, "IQ2_M": 2.7, "IQ2_S": 2.5, "IQ2_XS": 2.3, "IQ2_XXS": 2.1,
    "IQ1_M": 1.75, "IQ1_S": 1.6,
}
# Below this quality a quant is only chosen when nothing better fits.
LOW_QUALITY_FLOOR = 44  # IQ3_XXS and below

_QUANT_TOKENS = sorted(QUANT_QUALITY.keys(), key=len, reverse=True)
_QUANT_RE = re.compile(
    r"(?:^|[-._/])((?:UD|XL)[-_])?(" + "|".join(re.escape(t) for t in _QUANT_TOKENS) + r")(?=$|[-._/])",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})$", re.IGNORECASE)
_AUX_RE = re.compile(
    r"(^|/)(mmproj|mtp|dflash|dspark|draft|eagle|imatrix|lora|adapter|ngram)|mmproj|[-_.]lora[-_.]|imatrix|ngram",
    re.IGNORECASE,
)

EXCLUDED_PIPELINES = {
    "text-to-speech", "automatic-speech-recognition", "text-to-audio", "audio-to-audio",
    "audio-classification", "voice-activity-detection", "text-to-image", "image-to-image",
    "text-to-video", "image-to-video", "image-text-to-video", "video-classification",
    "feature-extraction", "sentence-similarity", "fill-mask", "token-classification",
    "image-classification", "object-detection", "depth-estimation", "image-segmentation",
    "translation", "summarization", "text-to-3d", "image-to-3d", "reinforcement-learning",
}
_EXCLUDED_NAME_RE = re.compile(
    r"tts|whisper|wav2vec|parakeet|transcri|speech|voice|audio|zonos|neutts|kokoro|"
    r"embed|encoder|rerank|stable-diffusion|sdxl|flux|image-2|diffusion|vae|musicgen|"
    r"ace-step|clip-|siglip",
    re.IGNORECASE,
)
CODING_WORDS = ("coder", "coding", "code", "devstral", "codestral")


class HFError(Exception):
    """Friendly Hugging Face access error."""


# ---------------------------------------------------------------- HTTP helpers
def _headers() -> dict[str, str]:
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token.strip()}"
    return h


CACHE_TTL_SEC = 30 * 60


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "local-ai-studio" / "hf"


def _cache_read(url: str) -> Any:
    try:
        f = _cache_dir() / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        if f.is_file() and time.time() - f.stat().st_mtime < CACHE_TTL_SEC:
            return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def _cache_write(url: str, data: Any) -> None:
    try:
        d = _cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        f = d / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(f)
    except Exception:
        pass


def http_get_json(url: str, timeout: float = HTTP_TIMEOUT, use_cache: bool = True) -> Any:
    if use_cache:
        cached = _cache_read(url)
        if cached is not None:
            return cached
    req = urllib.request.Request(url, headers=_headers())
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504):
                time.sleep(1.5)  # one short retry for transient limits
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            else:
                raise
        if use_cache:
            _cache_write(url, data)
        return data
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise HFError("Hugging Face rate limit reached (HTTP 429). Wait a minute and try again.") from e
        if e.code in (401, 403):
            raise HFError(f"Hugging Face refused the request (HTTP {e.code}); the repo may be gated.") from e
        if e.code == 404:
            raise HFError("Hugging Face returned HTTP 404 (not found).") from e
        raise HFError(f"Hugging Face returned HTTP {e.code}.") from e
    except (socket.timeout, TimeoutError) as e:
        raise HFError(f"Hugging Face request timed out after {timeout:g}s.") from e
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, (socket.timeout, TimeoutError)):
            raise HFError(f"Hugging Face request timed out after {timeout:g}s.") from e
        raise HFError(f"Could not reach Hugging Face ({reason}). Check your internet connection.") from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise HFError("Hugging Face returned an unreadable response.") from e


def list_models(
    query: str | None = None,
    sort: str | None = None,
    limit: int = 100,
    coding: bool = False,
    tag: str | None = None,
) -> list[dict[str, Any]]:
    params: list[tuple[str, str]] = [("filter", "gguf"), ("limit", str(limit))]
    if query:
        params.append(("search", query))
    if coding and not (query and "cod" in query.lower()):
        params.append(("search", ((query + " ") if query else "") + "coder"))
    if tag:
        params.append(("filter", tag))
    key = SORT_KEYS.get((sort or "").lower()) if sort else None
    if key:
        params.append(("sort", key))
        params.append(("direction", "-1"))
    for field in ("downloads", "likes", "trendingScore", "lastModified", "pipeline_tag", "tags", "gguf"):
        params.append(("expand[]", field))
    url = f"{HF_BASE}/api/models?{urllib.parse.urlencode(params)}"
    data = http_get_json(url)
    return data if isinstance(data, list) else []


def repo_files(repo: str) -> list[dict[str, Any]]:
    """File listing with sizes via the repo tree API (recursive)."""
    url = f"{HF_BASE}/api/models/{urllib.parse.quote(repo, safe='/')}/tree/main?recursive=true"
    data = http_get_json(url)
    return data if isinstance(data, list) else []


# ------------------------------------------------------------ quant / grouping
def parse_quant(path: str) -> str | None:
    """Return the quant label of a GGUF path (e.g. 'Q4_K_M', 'UD-IQ4_XS')."""
    name = path
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    name = _SHARD_RE.sub("", name)
    matches = list(_QUANT_RE.finditer(name))
    if not matches:
        # quants stored only as a folder name, e.g. 'Q8_0/model-00001-of-00002.gguf'
        return None
    m = matches[-1]
    base = m.group(2).upper()
    prefix = (m.group(1) or "").upper().rstrip("-_")
    return f"{prefix}-{base}" if prefix else base


def base_quant(quant: str | None) -> str:
    if not quant:
        return ""
    q = quant.upper()
    for p in ("UD-", "XL-"):
        if q.startswith(p):
            q = q[len(p):]
    return q


def quant_quality(quant: str | None) -> float:
    return QUANT_QUALITY.get(base_quant(quant), 0.0)


def is_auxiliary_file(path: str) -> bool:
    return bool(_AUX_RE.search(path))


def group_gguf_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group .gguf files into downloadable variants, summing split shards."""
    groups: dict[str, dict[str, Any]] = {}
    for f in files:
        path = str(f.get("path") or f.get("rfilename") or "")
        if not path.lower().endswith(".gguf") or is_auxiliary_file(path):
            continue
        fname = path.rsplit("/", 1)[-1].lower()
        if fname.startswith(("imatrix", "mtp-", "mtp_", "draft")):
            continue
        size = f.get("size")
        if size is None and isinstance(f.get("lfs"), dict):
            size = f["lfs"].get("size")
        stem = path[:-5]
        shard = _SHARD_RE.search(stem)
        key = _SHARD_RE.sub("", stem)
        g = groups.setdefault(key.lower(), {"key": key, "whole": [], "parts": {}})
        size_ok = isinstance(size, (int, float)) and size > 0
        if shard:
            g["parts"][int(shard.group(1))] = (path, int(size) if size_ok else None, int(shard.group(2)))
        else:
            g["whole"].append((path, int(size) if size_ok else None))
    out = []
    for g in groups.values():
        parts = g["parts"]
        if parts:
            total = max(v[2] for v in parts.values())
            files = [parts[i][0] for i in sorted(parts)]
            complete = len(parts) == total and all(i in parts for i in range(1, total + 1))
            known = complete and all(v[1] for v in parts.values())
            size_bytes = sum(v[1] or 0 for v in parts.values())
            shards = total
        else:
            # Prefer the root-level copy when a repo keeps duplicates in subfolders.
            whole = sorted(g["whole"], key=lambda w: (w[0].count("/"), w[0]))
            files = [whole[0][0]]
            known = bool(whole[0][1])
            size_bytes = whole[0][1] or 0
            shards = 1
        out.append({
            "key": g["key"],
            "files": files,
            "filename": files[0],
            "size_bytes": size_bytes,
            "size_known": known,
            "shards": shards,
            "quant": parse_quant(files[0]),
        })
    # Drop duplicate copies of the same quant kept in subfolders (e.g. recompute-*/).
    best: dict[str, dict[str, Any]] = {}
    extras: list[dict[str, Any]] = []
    for g in out:
        q = g["quant"]
        if not q:
            extras.append(g)
            continue
        cur = best.get(q)
        if cur is None or (g["filename"].count("/"), not g["size_known"]) < (cur["filename"].count("/"), not cur["size_known"]):
            best[q] = g
    # Unknown quant labels (e.g. custom SMX formats) are kept only if nothing else exists.
    return list(best.values()) or extras


def estimate_size_bytes(params: float | None, quant: str | None) -> int | None:
    bits = QUANT_BITS.get(base_quant(quant))
    if not params or not bits:
        return None
    # ~3% extra for tokenizer/metadata overhead
    return int(params * bits / 8 * 1.03)


def required_memory_gb(size_gb: float) -> float:
    return size_gb + max(OVERHEAD_BASE_GB, OVERHEAD_FRACTION * size_gb) + OVERHEAD_BASE_GB * 0.0 + 0.3


def classify_fit(size_gb: float, vram_gb: float, ram_gb: float) -> tuple[str, float]:
    need = required_memory_gb(size_gb)
    if vram_gb > 0 and need <= vram_gb:
        return FIT_VRAM, need
    usable_ram = max(0.0, ram_gb - OS_RAM_RESERVE_GB)
    # Partial offload stays usable while the file is at most ~2x VRAM (plus a little);
    # larger models technically load into RAM but crawl, so they count as TOO BIG.
    offload_cap = max(vram_gb * OFFLOAD_VRAM_FACTOR + 2.0, min(usable_ram, 8.0) if vram_gb <= 0 else 0.0)
    if need <= min(vram_gb + usable_ram * 0.9, offload_cap):
        return FIT_OFFLOAD, need
    return FIT_TOO_BIG, need


def pick_quant(
    variants: list[dict[str, Any]], vram_gb: float, ram_gb: float
) -> dict[str, Any] | None:
    """Best-quality variant that fits VRAM; else a balanced (~4-bit) quant for RAM+GPU; else the smallest."""
    usable = [v for v in variants if v.get("size_bytes") and v["size_bytes"] >= MIN_MODEL_BYTES]
    if not usable:
        return None
    for v in usable:
        v["size_gb"] = v["size_bytes"] / GB
        v["fit"], v["need_gb"] = classify_fit(v["size_gb"], vram_gb, ram_gb)

    def rank(v: dict[str, Any]) -> tuple:
        q = quant_quality(v.get("quant"))
        # prefer standard quants slightly over UD variants of equal quality, Q4_K_M over ties
        return (q, 0 if str(v.get("quant") or "").upper().startswith("UD-") else 1, -v["size_gb"])

    fits = [v for v in usable if v["fit"] == FIT_VRAM]
    good_fits = [v for v in fits if quant_quality(v.get("quant")) >= LOW_QUALITY_FLOOR]
    if good_fits:
        return max(good_fits, key=rank)
    # Nothing fits fully in VRAM: the model would be partly in RAM, so favour a
    # balanced ~4-bit quant (Q4_K_M first) over huge near-lossless files.
    partial = [v for v in usable if v["fit"] in (FIT_VRAM, FIT_OFFLOAD)]
    if partial:
        def balance(v: dict[str, Any]) -> tuple:
            q = quant_quality(v.get("quant"))
            in_band = LOW_QUALITY_FLOOR <= q <= QUANT_QUALITY["Q5_K_M"]
            return (in_band, -abs(q - QUANT_QUALITY["Q4_K_M"]), rank(v))
        best = max(partial, key=balance)
        if best["fit"] == FIT_OFFLOAD and quant_quality(best.get("quant")) < LOW_QUALITY_FLOOR:
            # Only ~2-bit quants could be offloaded: not a useful recommendation.
            known = [v for v in usable if v.get("quant")] or usable
            chosen = dict(min(known, key=lambda v: (abs(quant_quality(v.get("quant")) - QUANT_QUALITY["Q4_K_M"]), v["size_gb"])))
            chosen["fit"] = FIT_TOO_BIG
            return chosen
        return best
    # Nothing fits: show a balanced ~4-bit variant so sizes stay comparable.
    known = [v for v in usable if v.get("quant")] or usable
    return min(known, key=lambda v: (abs(quant_quality(v.get("quant")) - QUANT_QUALITY["Q4_K_M"]), v["size_gb"]))


# ------------------------------------------------------------- model filtering
def is_llm_candidate(m: dict[str, Any]) -> bool:
    repo = str(m.get("id") or "")
    pipe = m.get("pipeline_tag")
    if pipe in EXCLUDED_PIPELINES:
        return False
    if _EXCLUDED_NAME_RE.search(repo):
        return False
    if m.get("gated") not in (None, False):
        return False
    return True


def lms_hint(repo: str, quant: str | None = None, filename: str | None = None) -> str:
    """Exact-quant download command.

    LM Studio's 'lms get' treats the last path segment of a Hugging Face URL as a
    file-name preference (verified in the lms CLI source: tryParseHuggingFaceUrl ->
    fileNamePreference), so pointing at the exact .gguf file downloads that quant,
    including all of its shards.
    """
    if filename:
        name = str(filename).rsplit("/", 1)[-1]
        return f"lms get https://huggingface.co/{repo}/{name} --gguf"
    if quant and quant != "?":
        return f"lms get {repo}@{quant} --gguf"
    return f"lms get https://huggingface.co/{repo} --gguf"


def lms_args(repo: str, quant: str | None = None, filename: str | None = None) -> list[str]:
    """Arguments for subprocess: ['get', <target>, '--gguf']."""
    return lms_hint(repo, quant, filename).split()[1:]


def _params_from_gguf(m: dict[str, Any]) -> float | None:
    total = (m.get("gguf") or {}).get("total")
    # Some repos report bogus tiny values; ignore anything under 100M params.
    if isinstance(total, (int, float)) and total >= 100_000_000:
        return float(total)
    return None


def human_params(params: float | None, repo: str) -> str:
    if params:
        if params >= 1e9:
            return f"{params / 1e9:.1f}B".replace(".0B", "B")
        return f"{params / 1e6:.0f}M"
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", repo.split("/")[-1])
    return f"{m.group(1)}B" if m else "?"


def human_ctx(ctx: Any) -> str:
    if not isinstance(ctx, (int, float)) or ctx <= 0:
        return "?"
    if ctx >= 1024:
        k = ctx / 1024
        return f"{k:.0f}K" if abs(k - round(k)) < 0.01 else f"{k:.1f}K"
    return str(int(ctx))


def human_count(n: Any) -> str:
    if not isinstance(n, (int, float)):
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(int(n))


def build_result(
    m: dict[str, Any],
    files: list[dict[str, Any]] | None,
    vram_gb: float,
    ram_gb: float,
) -> dict[str, Any] | None:
    repo = str(m["id"])
    params = _params_from_gguf(m)
    variants = group_gguf_files(files or [])
    if params:
        # Some repos report metadata for a draft head instead of the model; if the
        # largest file is far bigger than BF16 for that count, trust the file size.
        biggest = max((v["size_bytes"] for v in variants if v["size_known"]), default=0)
        if biggest > params * 2.2:
            params = None
    exact = [v for v in variants if v["size_known"] and v["size_bytes"] > 0]
    size_source = "exact"
    if not exact:
        # Fall back to param-count estimate for common quants.
        size_source = "est"
        names = [v.get("quant") for v in variants if v.get("quant")] or [
            "Q4_K_M", "Q5_K_M", "Q3_K_M", "Q8_0", "IQ4_XS"
        ]
        exact = []
        for q in dict.fromkeys(names):
            est = estimate_size_bytes(params, q)
            if est:
                exact.append({"quant": q, "size_bytes": est, "files": [], "filename": None, "shards": 1})
        if not exact:
            return None
    if not variants and files is not None:
        return None  # repo has no usable (non-auxiliary) GGUF files
    chosen = pick_quant(exact, vram_gb, ram_gb)
    if chosen is None:
        return None
    gguf = m.get("gguf") or {}
    quant = chosen.get("quant") or "?"
    filename = chosen.get("filename")
    variant_rows = build_variants(exact, chosen, size_source)
    sizes = [v["size_gb"] for v in variant_rows]
    return {
        "repo": repo,
        "url": f"{HF_BASE}/{repo}",
        "downloads": m.get("downloads"),
        "likes": m.get("likes"),
        "trending_score": m.get("trendingScore"),
        "last_modified": m.get("lastModified"),
        "pipeline_tag": m.get("pipeline_tag"),
        "params": params,
        "params_label": human_params(params, repo),
        "context_length": gguf.get("context_length"),
        "architecture": gguf.get("architecture"),
        "best_quant": quant,
        "file": filename,
        "files": chosen.get("files", []),
        "shards": chosen.get("shards", 1),
        "size_gb": round(chosen["size_bytes"] / GB, 2),
        "size_source": size_source,
        "est_vram_gb": round(chosen["need_gb"], 2),
        "fit": chosen["fit"],
        "variants_available": sorted({v.get("quant") for v in variants if v.get("quant")}, key=quant_quality),
        "variants": variant_rows,
        "variant_count": len(variant_rows),
        "size_min_gb": round(min(sizes), 2) if sizes else None,
        "size_max_gb": round(max(sizes), 2) if sizes else None,
        "lms_command": lms_hint(repo, quant, filename),
    }


def build_variants(exact: list[dict[str, Any]], chosen: dict[str, Any], size_source: str) -> list[dict[str, Any]]:
    """All usable quants of a repo, best quality first, with the recommended one flagged."""
    out = []
    for v in exact:
        if not v.get("size_bytes") or v["size_bytes"] < MIN_MODEL_BYTES:
            continue
        size_gb = v["size_bytes"] / GB
        fit = v.get("fit")
        need = v.get("need_gb")
        if fit is None or need is None:
            fit, need = FIT_TOO_BIG, required_memory_gb(size_gb)
        out.append({
            "quant": v.get("quant") or "?",
            "file": v.get("filename"),
            "files": list(v.get("files") or []),
            "shards": int(v.get("shards") or 1),
            "size_gb": round(size_gb, 2),
            "size_source": size_source if v.get("size_known", True) else "est",
            "need_gb": round(need, 2),
            "fit": fit,
            "recommended": v is chosen or (
                v.get("quant") == chosen.get("quant") and v.get("filename") == chosen.get("filename")
            ),
        })
    out.sort(key=lambda v: (not v["recommended"], -quant_quality(v["quant"]), -v["size_gb"]))
    return out


def search_hf(
    query: str | None = None,
    sort: str | None = None,
    limit: int = 10,
    vram_gb: float = 0.0,
    ram_gb: float = 16.0,
    show_all: bool = False,
    coding: bool = False,
    tag: str | None = None,
    min_vram: float | None = None,
    fetch: int | None = None,
) -> dict[str, Any]:
    if sort is None:
        sort = "relevance" if query else "downloads"
    fetch = fetch or min(100, max(40, limit * 5))
    models = list_models(query=query, sort=sort, limit=fetch, coding=coding, tag=tag)
    candidates = [m for m in models if m.get("id") and is_llm_candidate(m)]
    if coding:
        candidates = [
            m for m in candidates
            if any(w in (str(m["id"]) + " " + " ".join(m.get("tags") or [])).lower() for w in CODING_WORDS)
        ] or candidates
    if sort == "relevance" and query:
        pass  # keep HF relevance order

    trees: dict[str, list[dict[str, Any]] | None] = {}
    if candidates:
        def _load(repo: str):
            try:
                return repo, repo_files(repo)
            except HFError:
                return repo, None
        with ThreadPoolExecutor(max_workers=12) as ex:
            for repo, files in ex.map(_load, [str(m["id"]) for m in candidates]):
                trees[repo] = files

    results = []
    for m in candidates:
        files = trees.get(str(m["id"]))
        if files is not None:
            ggufs = [f for f in files if str(f.get("path", "")).lower().endswith(".gguf")]
            if not ggufs:
                continue
        r = build_result(m, files, vram_gb, ram_gb)
        if r is None:
            continue
        if min_vram is not None and r["est_vram_gb"] < min_vram:
            continue
        results.append(r)

    fitting = [r for r in results if r["fit"] == FIT_VRAM]
    shown = results if show_all else [r for r in results if r["fit"] != FIT_TOO_BIG]
    hidden = len(results) - len(shown)
    return {
        "query": query,
        "mode": "search" if query else "top",
        "sort": sort,
        "hardware": {"vram_gb": vram_gb, "ram_gb": ram_gb},
        "candidates_checked": len(candidates),
        "matching": len(results),
        "fits_vram": len(fitting),
        "hidden_too_big": hidden,
        "results": shown[:limit],
    }


# ------------------------------------------------------------------- fallback
def catalog_fallback(catalog: dict[str, Any], vram_gb: float, ram_gb: float, show_all: bool, limit: int) -> list[dict[str, Any]]:
    out = []
    for key, m in (catalog.get("models") or {}).items():
        size = float(m.get("size_gb") or 0)
        fit, need = classify_fit(size, vram_gb, ram_gb)
        if fit == FIT_TOO_BIG and not show_all:
            continue
        repo = m.get("repo", "")
        out.append({
            "repo": repo,
            "url": f"{HF_BASE}/{repo}",
            "catalog_key": key,
            "name": m.get("name"),
            "downloads": None,
            "likes": None,
            "params_label": human_params(None, repo),
            "context_length": m.get("context_window"),
            "best_quant": m.get("quant"),
            "file": m.get("filename"),
            "size_gb": size,
            "size_source": "exact",
            "est_vram_gb": round(need, 2),
            "fit": fit,
            "lms_command": lms_hint(repo, m.get("quant"), m.get("filename")),
        })
    seen: set[tuple[str, Any]] = set()
    deduped = []
    for r in out:
        k = (r["repo"], r["file"])
        if k not in seen:
            seen.add(k)
            deduped.append(r)
    deduped.sort(key=lambda r: ({FIT_VRAM: 0, FIT_OFFLOAD: 1, FIT_TOO_BIG: 2}[r["fit"]], -r["size_gb"]))
    return deduped[:limit]


# -------------------------------------------------------------------- printing
def term_width(default: int = 100) -> int:
    try:
        w = shutil.get_terminal_size((default, 24)).columns
    except Exception:
        w = default
    return max(48, min(w, 160))


def _short(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(1, width - 1)] + "…"


def own_label(r: dict[str, Any]) -> str:
    return str(r.get("installed_status") or "")


def print_results(data: dict[str, Any], title: str | None = None, numbered: bool = True) -> None:
    width = term_width()
    hw = data.get("hardware", {})
    vram = hw.get("vram_gb") or 0
    ram = hw.get("ram_gb") or 0
    if title is None:
        if data.get("mode") == "search":
            title = f"Hugging Face search: \"{data.get('query')}\""
        else:
            title = "Top Hugging Face GGUF models"
    print(f"=== {title} ===")
    gpu_name = hw.get("gpu_name")
    hw_line = f"Hardware: {gpu_name + ' — ' if gpu_name else ''}{vram:g} GB VRAM, {ram:g} GB RAM"
    for line in textwrap.wrap(hw_line + f" | sorted by {data.get('sort', 'downloads')}", width):
        print(line)
    rows = data.get("results") or []
    if not rows:
        print()
        print("No matching GGUF models found for this hardware.")
        if data.get("hidden_too_big"):
            print(f"{data['hidden_too_big']} larger model(s) hidden; add --all to show them.")
        return
    print()
    wide = width >= 118
    any_owned = any(r.get("installed_status") for r in rows)
    own_w = max(16, max((len(str(r.get("installed_status") or "")) for r in rows), default=0)) if any_owned else 0
    repo_w = max(18, width - (74 if wide else 42) - (own_w + 1 if any_owned else 0))
    own_head = f" {'Yours':<{own_w}}" if any_owned else ""
    if wide:
        head = f"{'#':>2}  {'Model (Hugging Face repo)':<{repo_w}} {'Params':>6} {'Quant':<10} {'Size':>9} {'Ctx':>5} {'Fit':<9}{own_head} {'Downloads':>9} {'Likes':>6}"
    else:
        head = f"{'#':>2}  {'Model (Hugging Face repo)':<{repo_w}} {'Quant':<10} {'Size':>9} {'Fit':<9}{own_head}"
    print(head)
    print("-" * min(width, len(head)))

    def own_cell(row: dict[str, Any]) -> str:
        if not any_owned:
            return ""
        return " " + f"{_short(own_label(row), own_w):<{own_w}}"

    for i, r in enumerate(rows, 1):
        size = f"{r['size_gb']:.2f} GB" + ("~" if r.get("size_source") == "est" else "")
        num = f"{i:>2}" if numbered else "  "
        if wide:
            print(
                f"{num}  {_short(r['repo'], repo_w):<{repo_w}} {r.get('params_label', '?'):>6} "
                f"{_short(str(r.get('best_quant') or '?'), 10):<10} {size:>9} {human_ctx(r.get('context_length')):>5} "
                f"{r['fit']:<9}{own_cell(r)} {human_count(r.get('downloads')):>9} {human_count(r.get('likes')):>6}"
            )
        else:
            print(
                f"{num}  {_short(r['repo'], repo_w):<{repo_w}} {_short(str(r.get('best_quant') or '?'), 10):<10} "
                f"{size:>9} {r['fit']:<9}{own_cell(r)}"
            )
            extra = f"    params {r.get('params_label', '?')} | ctx {human_ctx(r.get('context_length'))} | downloads {human_count(r.get('downloads'))} | likes {human_count(r.get('likes'))}"
            print(extra)
        n_var = r.get("variant_count") or len(r.get("variants") or [])
        if n_var > 1:
            rng = ""
            if r.get("size_min_gb") is not None and r.get("size_max_gb") is not None:
                rng = f" ({r['size_min_gb']:.2f}-{r['size_max_gb']:.2f} GB)"
            print(f"    {n_var} quants available{rng}; open the model to pick a quant")
    print()
    if any_owned:
        print("Yours: INSTALLED = this quant is already on disk | LOADED = in memory now | HAVE <quant> = you have a different quant")
    legend = [
        "Fit: FITS VRAM = runs fully on the GPU | RAM+GPU = partial offload to system RAM | TOO BIG = won't fit",
        "Size = download size of the best-fitting quant (Size~ = estimated from parameter count); open a model to see every quant",
    ]
    for line in legend:
        for w in textwrap.wrap(line, width):
            print(w)
    if data.get("hidden_too_big"):
        for line in textwrap.wrap(f"{data['hidden_too_big']} model(s) too big for this hardware hidden (use --all to show).", width):
            print(line)
    if rows:
        print("Download example (pick the quant when asked):")
        cmd = rows[0]["lms_command"]
        if len(cmd) + 2 <= width:
            print("  " + cmd)
        else:
            print("  " + cmd)

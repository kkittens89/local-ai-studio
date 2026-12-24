#!/usr/bin/env python3
"""Read-only detection of locally downloaded / loaded LM Studio models and matching.

Matches Hugging Face repos and catalog entries against models on disk so the
Studio can label models the user already has (INSTALLED / LOADED / HAVE <quant>)
and avoid accidental re-downloads.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

HOME = Path.home()

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"[-._](?:UD[-_])?(IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|BF16|F16|F32|FP16|FP32|\d(?:\.\d+)?bit)"
    r"(?=$|[-._])",
    re.IGNORECASE,
)
_AUX_RE = re.compile(r"(^|/)(mmproj|mtp[-_]|dflash|dspark|draft|imatrix)|mmproj|[-_.]lora[-_.]", re.IGNORECASE)


def _lms_bin() -> str | None:
    found = shutil.which("lms")
    if found:
        return found
    cand = HOME / ".lmstudio/bin/lms"
    return str(cand) if cand.is_file() and os.access(cand, os.X_OK) else None


def model_dirs(extra: list[str] | None = None) -> list[Path]:
    dirs = [
        Path(os.environ.get("LMSTUDIO_MODELS_DIR", str(HOME / ".lmstudio/models"))).expanduser(),
        HOME / ".cache/lm-studio/models",
    ]
    for e in extra or []:
        if e:
            dirs.append(Path(e).expanduser())
    env_extra = os.environ.get("STUDIO_MODEL_DIRS")
    if env_extra:
        dirs += [Path(p).expanduser() for p in env_extra.split(os.pathsep) if p]
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key not in seen and d.is_dir():
            seen.add(key)
            out.append(d)
    return out


def parse_quant(name: str, lms_quant: str | None = None) -> str | None:
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    stem = _SHARD_RE.sub("", stem)
    matches = list(_QUANT_RE.finditer(stem))
    if matches:
        m = matches[-1]
        q = m.group(1).upper()
        full = m.group(0)
        if re.search(r"UD[-_]", full, re.IGNORECASE):
            q = "UD-" + q
        return q
    if lms_quant:
        return str(lms_quant).upper()
    return None


def base_quant(q: str | None) -> str:
    if not q:
        return ""
    q = q.upper()
    return q[3:] if q.startswith("UD-") else q


def normalize_base(name: str) -> str:
    """Normalize a repo or file name to a comparable model base name."""
    n = name.split("/")[-1].lower()
    if n.endswith(".gguf"):
        n = n[:-5]
    n = _SHARD_RE.sub("", n)
    m = list(_QUANT_RE.finditer(n))
    if m:
        n = n[: m[-1].start()]
    n = re.sub(r"[-._](gguf|i1)$", "", n)
    n = re.sub(r"[-._]gguf$", "", n)
    return re.sub(r"[^a-z0-9]", "", n)


def _lms_json(args: list[str]) -> list[dict[str, Any]]:
    lms = _lms_bin()
    if not lms:
        return []
    try:
        proc = subprocess.run([lms, *args, "--json"], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def scan_local_models(extra_dirs: list[str] | None = None) -> dict[str, Any]:
    """Return local GGUF models (read-only) with repo, quant, key, and loaded flag."""
    entries: dict[str, dict[str, Any]] = {}

    def add(repo: str | None, filename: str, path: str | None, key: str | None = None, lms_quant: str | None = None, source: str = "disk"):
        if _AUX_RE.search(filename):
            return
        fname = Path(filename).name
        repo_l = repo.lower() if repo else None
        ident = f"{repo_l or ''}|{_SHARD_RE.sub('', fname.lower()[:-5] if fname.lower().endswith('.gguf') else fname.lower())}"
        e = entries.get(ident)
        if e is None:
            e = {
                "repo": repo,
                "filename": fname,
                "path": path,
                "model_key": key,
                "quant": parse_quant(fname, lms_quant),
                "base": normalize_base(fname),
                "repo_base": normalize_base(repo) if repo else None,
                "loaded": False,
                "sources": [source],
            }
            entries[ident] = e
        else:
            if key and not e.get("model_key"):
                e["model_key"] = key
            if lms_quant and not e.get("quant"):
                e["quant"] = str(lms_quant).upper()
            if source not in e["sources"]:
                e["sources"].append(source)

    for d in model_dirs(extra_dirs):
        for root, _dirs, files in os.walk(d, followlinks=True):
            for fname in files:
                if not fname.lower().endswith(".gguf"):
                    continue
                full = Path(root) / fname
                rel = full.relative_to(d)
                parts = rel.parts
                repo = "/".join(parts[:2]) if len(parts) >= 3 else (parts[0] if len(parts) == 2 else None)
                add(repo, fname, str(full))

    for item in _lms_json(["ls"]):
        path = str(item.get("path") or item.get("indexedModelIdentifier") or "")
        if not path.lower().endswith(".gguf"):
            continue
        parts = Path(path).parts
        repo = "/".join(parts[:2]) if len(parts) >= 3 else None
        q = item.get("quantization")
        qname = q.get("name") if isinstance(q, dict) else (q if isinstance(q, str) else None)
        add(repo, Path(path).name, path, key=item.get("modelKey"), lms_quant=qname, source="lms ls")

    loaded_ids: list[dict[str, Any]] = []
    for item in _lms_json(["ps"]):
        path = str(item.get("path") or item.get("indexedModelIdentifier") or "")
        key = item.get("modelKey") or item.get("identifier")
        loaded_ids.append({"model_key": key, "path": path})
        parts = Path(path).parts
        repo = "/".join(parts[:2]) if len(parts) >= 3 else None
        if path.lower().endswith(".gguf"):
            add(repo, Path(path).name, path, key=key, source="lms ps")
        for e in entries.values():
            if (key and e.get("model_key") == key) or (
                path and e.get("filename", "").lower() == Path(path).name.lower()
                and (not repo or not e.get("repo") or e["repo"].lower() == repo.lower())
            ):
                e["loaded"] = True

    return {"models": list(entries.values()), "loaded": loaded_ids, "dirs": [str(d) for d in model_dirs(extra_dirs)]}


def match_model(
    local: dict[str, Any],
    repo: str | None,
    quant: str | None = None,
    filename: str | None = None,
    model_key: str | None = None,
) -> dict[str, Any]:
    """Match a target model against local models.

    installed_match: 'exact' (same repo/base and same quant or filename),
    'other-quant' (same model, different quant), or None.
    """
    models = local.get("models") or []
    repo_l = (repo or "").lower()
    target_bases = set()
    if repo:
        target_bases.add(normalize_base(repo))
    if filename:
        target_bases.add(normalize_base(filename))
    target_bases.discard("")
    fname_l = Path(filename).name.lower() if filename else None
    tq = base_quant(quant) if quant and quant != "?" else (base_quant(parse_quant(filename)) if filename else "")

    same: list[dict[str, Any]] = []
    for e in models:
        erepo = (e.get("repo") or "").lower()
        hit = False
        if repo_l and erepo and erepo == repo_l:
            hit = True
        elif fname_l and e.get("filename", "").lower() == fname_l:
            hit = True
        elif model_key and e.get("model_key") == model_key:
            hit = True
        else:
            ebases = {e.get("base") or "", e.get("repo_base") or ""}
            if target_bases & {b for b in ebases if b}:
                hit = True
        if hit:
            same.append(e)

    exact = []
    for e in same:
        eq = base_quant(e.get("quant"))
        if fname_l and _SHARD_RE.sub("", e.get("filename", "").lower()[:-5]) == _SHARD_RE.sub("", fname_l[:-5]):
            exact.append(e)
        elif tq and eq and tq == eq:
            exact.append(e)
    quants = sorted({e.get("quant") or "?" for e in same})
    loaded_exact = any(e.get("loaded") for e in exact)
    loaded_any = any(e.get("loaded") for e in same)
    if exact:
        status = "LOADED" if loaded_exact else "INSTALLED"
        kind = "exact"
    elif same:
        others = [q for q in quants if q != "?"]
        status = ("HAVE " + "/".join(others)) if others else "HAVE other quant"
        if loaded_any:
            status += " (loaded)"
        kind = "other-quant"
    else:
        status = ""
        kind = None
    return {
        "installed": bool(exact),
        "have_other_quant": bool(same and not exact),
        "loaded": bool(loaded_exact),
        "installed_status": status,
        "installed_badge": f"[{status}]" if status else "",
        "installed_quants": quants,
        "installed_match": kind,
        "installed_files": sorted({e.get("filename", "") for e in same}),
        "local_model_keys": sorted({e["model_key"] for e in same if e.get("model_key")}),
    }


def annotate(rows: list[dict[str, Any]], local: dict[str, Any]) -> None:
    for r in rows:
        info = match_model(local, r.get("repo"), r.get("best_quant") or r.get("quant"), r.get("file") or r.get("filename"))
        r.update(info)

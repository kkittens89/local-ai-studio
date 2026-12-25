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
                "display_name": None,
                "size_bytes": None,
                "kind": None,
                "params": None,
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
        fname = Path(path).name
        repo_l = repo.lower() if repo else ""
        ident = f"{repo_l}|{_SHARD_RE.sub('', fname.lower()[:-5] if fname.lower().endswith('.gguf') else fname.lower())}"
        e = entries.get(ident)
        if e is not None:
            e["display_name"] = item.get("displayName") or e.get("display_name")
            if item.get("sizeBytes"):
                e["size_bytes"] = int(item["sizeBytes"])
            e["kind"] = item.get("type") or e.get("kind")
            e["params"] = item.get("paramsString") or e.get("params")
            e["architecture"] = item.get("architecture") or e.get("architecture")
            e["indexed"] = item.get("indexedModelIdentifier") or path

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


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def model_aliases(e: dict[str, Any]) -> set[str]:
    """Comparable names for one local model: key, display name, path, file stem."""
    names: set[str] = set()
    for raw in (
        e.get("model_key"),
        e.get("display_name"),
        e.get("filename"),
        e.get("path"),
        e.get("indexed"),
        e.get("repo"),
    ):
        if not raw:
            continue
        text = str(raw)
        names.add(text.lower())
        names.add(_slug(text))
        stem = Path(text).name
        if stem.lower().endswith(".gguf"):
            stem = stem[:-5]
        names.add(stem.lower())
        names.add(_slug(stem))
        parts = Path(text).parts
        if len(parts) >= 2:
            names.add(parts[-2].lower())
            names.add(_slug(parts[-2]))
    names.discard("")
    return names


def resolve_local_model(query: str, local: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Find a local model for a user/agent model id.

    Matches exact modelKey, case-insensitive key, normalized slug, displayName,
    and path / indexedModelIdentifier / filename stem, including a publisher prefix.
    """
    if not query:
        return None
    local = local or scan_local_models()
    models = local.get("models") or []
    q = query.strip()
    ql = q.lower()
    qs = _slug(q)
    qstem = Path(q).name
    if qstem.lower().endswith(".gguf"):
        qstem = qstem[:-5]

    def key_of(e):
        return (e.get("model_key") or "")

    for e in models:
        if key_of(e) and key_of(e) == q:
            return e
    for e in models:
        if key_of(e) and key_of(e).lower() == ql:
            return e
    for e in models:
        if qs and qs in {_slug(key_of(e)), _slug(e.get("display_name") or "")}:
            return e
    for e in models:
        aliases = model_aliases(e)
        if ql in aliases or (qs and qs in aliases) or qstem.lower() in aliases or _slug(qstem) in aliases:
            return e
    arch_hits = [e for e in models if (e.get("architecture") or "").lower() == ql]
    if len(arch_hits) == 1:
        return arch_hits[0]
    # unique prefix, e.g. "devstral" -> devstral-small-2-24b-instruct-2512
    if len(qs) >= 4:
        pref = [e for e in models if _slug(e.get("model_key") or "").startswith(qs)]
        if len(pref) == 1:
            return pref[0]
    # publisher prefix or partial path: "publisher/model-key" or a longer file name
    hits = []
    for e in models:
        k = key_of(e).lower()
        if k and (ql.endswith("/" + k) or ql.endswith(k) or k in ql.split("/")):
            hits.append(e)
    if len(hits) == 1:
        return hits[0]
    return None


def local_llm_rows(local: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Deduplicated local models for pickers, LLMs first, embeddings last."""
    local = local or scan_local_models()
    rows = []
    seen = set()
    for e in local.get("models") or []:
        key = e.get("model_key") or e.get("filename")
        if not key or key in seen:
            continue
        seen.add(key)
        size = e.get("size_bytes")
        if not size and e.get("path"):
            try:
                size = Path(e["path"]).stat().st_size
            except OSError:
                size = None
        rows.append({
            "key": e.get("model_key") or Path(e.get("filename") or "").stem,
            "display_name": e.get("display_name") or e.get("model_key") or e.get("filename"),
            "quant": e.get("quant") or "?",
            "size_gb": (size / 1e9) if size else None,
            "loaded": bool(e.get("loaded")),
            "kind": e.get("kind") or ("embedding" if "embed" in str(key).lower() else "llm"),
            "params": e.get("params"),
            "architecture": e.get("architecture"),
            "path": e.get("path"),
            "filename": e.get("filename"),
            "repo": e.get("repo"),
        })
    rows.sort(key=lambda r: (r["kind"] == "embedding", not r["loaded"], r["key"].lower()))
    return rows


def format_model_row(r: dict[str, Any], users: list[str] | None = None) -> str:
    size = f"{r['size_gb']:.2f} GB" if r.get("size_gb") else "size ?"
    badge = "  LOADED" if r.get("loaded") else ""
    kind = "  [embedding]" if r.get("kind") == "embedding" else ""
    if str(r.get("architecture") or "").lower().startswith("strata"):
        kind += "  [Strata engine, not LM Studio]"
    params = f"  {r['params']}" if r.get("params") else ""
    used = f"  <- {', '.join(users)}" if users else ""
    return f"{r['key']}  {r.get('quant') or '?'}  {size}{params}{badge}{kind}{used}"

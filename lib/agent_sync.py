#!/usr/bin/env python3
"""Detect local coding agents and wire a local LM Studio model into them safely.

Auto-edits only well-known config formats (Hermes config.yaml model section,
pi models.json). Other agents get a ready-to-paste snippet. Every write is
preceded by a timestamped backup, previews the change, and asks for
confirmation unless --yes is given. Secrets are never printed.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"


def home() -> Path:
    return Path(os.environ.get("STUDIO_AGENT_HOME", str(Path.home()))).expanduser()


def _which(name: str) -> str | None:
    return shutil.which(name)


# ------------------------------------------------------------ config locations
def hermes_config() -> Path:
    return Path(os.environ.get("HERMES_CONFIG", str(home() / ".hermes/config.yaml"))).expanduser()


def pi_models_json() -> Path:
    return Path(os.environ.get("PI_MODELS_JSON", str(home() / ".pi/agent/models.json"))).expanduser()


def opencode_config() -> Path:
    return home() / ".config/opencode/opencode.json"


def aider_config() -> Path:
    return home() / ".aider.conf.yml"


def continue_config() -> Path | None:
    for c in (home() / ".continue/config.yaml", home() / ".continue/config.json"):
        if c.is_file():
            return c
    return None


def goose_config() -> Path:
    return home() / ".config/goose/config.yaml"


# --------------------------------------------------------------- Hermes (YAML)
def _yaml_model_section(lines: list[str]) -> tuple[int, int] | None:
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"^model:\s*(#.*)?$", ln):
            start = i
            break
        if re.match(r"^model:\s*\S", ln):
            return (i, i + 1)  # scalar form
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln.strip() and not ln.startswith((" ", "\t")) and not ln.lstrip().startswith("#"):
            end = j
            break
    return (start, end)


def hermes_current() -> dict[str, Any]:
    p = hermes_config()
    if not p.is_file():
        return {}
    lines = p.read_text(encoding="utf-8").splitlines()
    sec = _yaml_model_section(lines)
    out: dict[str, Any] = {}
    if not sec:
        return out
    s, e = sec
    if s + 1 == e and not lines[s].rstrip().endswith(":"):
        out["default"] = lines[s].split(":", 1)[1].strip().strip("'\"")
        return out
    for ln in lines[s + 1: e]:
        m = re.match(r"^\s+(default|provider|base_url|context_length):\s*(.*?)\s*(#.*)?$", ln)
        if m:
            out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def _yaml_scalar(v: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:@+-]+", v):
        return v
    return json.dumps(v)


def hermes_plan(model_id: str, base_url: str, ctx: int | None) -> dict[str, Any]:
    p = hermes_config()
    old = p.read_text(encoding="utf-8") if p.is_file() else ""
    lines = old.splitlines()
    sec = _yaml_model_section(lines)
    wanted = {"default": model_id, "provider": "lmstudio", "base_url": base_url}
    if ctx:
        wanted["context_length"] = str(int(ctx))
    if sec is None:
        new_lines = lines + ["", "model:"] + [f"  {k}: {_yaml_scalar(v)}" for k, v in wanted.items()]
    else:
        s, e = sec
        if s + 1 == e and not lines[s].rstrip().endswith(":"):
            block = ["model:"] + [f"  {k}: {_yaml_scalar(v)}" for k, v in wanted.items()]
            new_lines = lines[:s] + block + lines[e:]
        else:
            block = list(lines[s:e])
            indent = "  "
            for ln in block[1:]:
                m = re.match(r"^(\s+)\S", ln)
                if m:
                    indent = m.group(1)
                    break
            for k, v in wanted.items():
                pat = re.compile(rf"^(\s+){k}:\s*.*$")
                for idx in range(1, len(block)):
                    if pat.match(block[idx]):
                        comment = ""
                        cm = re.search(r"\s(#.*)$", block[idx])
                        if cm:
                            comment = "  " + cm.group(1)
                        block[idx] = f"{indent}{k}: {_yaml_scalar(v)}{comment}"
                        break
                else:
                    # insert after last non-empty line of the block
                    ins = len(block)
                    while ins > 1 and not block[ins - 1].strip():
                        ins -= 1
                    block.insert(ins, f"{indent}{k}: {_yaml_scalar(v)}")
            new_lines = lines[:s] + block + lines[e:]
    new = "\n".join(new_lines) + ("\n" if old.endswith("\n") or not old else "\n")
    return {"path": p, "old": old, "new": new, "changed": new != old}



# ------------------------------------------------- Hermes full settings editor
VALID_HERMES_APPROVAL_MODES = ("manual", "smart", "off")
VALID_HERMES_REASONING_EFFORTS = ("", "low", "medium", "high", "xhigh")
HERMES_LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"


def _yaml_section_bounds(lines: list[str], section: str) -> tuple[int, int] | None:
    pat = re.compile(rf"^{re.escape(section)}:\s*(#.*)?$")
    start = None
    for i, ln in enumerate(lines):
        if pat.match(ln):
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln.strip() and not ln.startswith((" ", "\t")) and not ln.lstrip().startswith("#"):
            end = j
            break
    return (start, end)


def _parse_yaml_string_list(lines: list[str], start: int, end: int, key: str) -> list[str]:
    pat = re.compile(rf"^(\s+){re.escape(key)}:\s*(.*?)(?:\s+#.*)?$")
    for i in range(start + 1, end):
        m = pat.match(lines[i])
        if not m:
            continue
        indent = m.group(1)
        val = m.group(2).strip()
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            if not inner:
                return []
            return [x.strip().strip("'\"") for x in inner.split(",") if x.strip().strip("'\"")]
        if val == "":
            items: list[str] = []
            j = i + 1
            while j < end:
                ln = lines[j]
                if not ln.strip() or ln.lstrip().startswith("#"):
                    j += 1
                    continue
                im = re.match(r"^(\s+)-\s+(.*?)(?:\s+#.*)?$", ln)
                if im and len(im.group(1)) >= len(indent):
                    items.append(im.group(2).strip().strip("'\""))
                    j += 1
                    continue
                break
            return items
        return [val.strip("'\"")]
    return []


def hermes_settings_read(path: Path | None = None) -> dict[str, Any]:
    """Read verified Hermes Agent v1.1.x settings from ~/.hermes/config.yaml."""
    p = path or hermes_config()
    out: dict[str, Any] = {
        "path": str(p),
        "exists": p.is_file(),
        "model_default": "",
        "model_provider": "",
        "model_base_url": "",
        "model_context_length": None,
        "agent_reasoning_effort": "",
        "agent_disabled_toolsets": [],
        "approvals_mode": "smart",
        "approvals_mode_explicit": False,
        "terminal_backend": "local",
        "terminal_docker_network": True,
    }
    if not p.is_file():
        return out
    lines = p.read_text(encoding="utf-8").splitlines()

    msec = _yaml_model_section(lines)
    if msec:
        s, e = msec
        if s + 1 == e and not lines[s].rstrip().endswith(":"):
            out["model_default"] = lines[s].split(":", 1)[1].strip().strip("'\"")
        else:
            for ln in lines[s + 1: e]:
                m = re.match(r"^\s+(default|provider|base_url|context_length):\s*(.*?)\s*(#.*)?$", ln)
                if not m:
                    continue
                k, v = m.group(1), m.group(2).strip().strip("'\"")
                if k == "context_length":
                    try:
                        out["model_context_length"] = int(v) if v else None
                    except ValueError:
                        out["model_context_length"] = None
                else:
                    out[f"model_{k}"] = v

    asec = _yaml_section_bounds(lines, "agent")
    if asec:
        s, e = asec
        for ln in lines[s + 1: e]:
            m = re.match(r"^\s+reasoning_effort:\s*(.*?)\s*(#.*)?$", ln)
            if m:
                val = m.group(1).strip().strip("'\"")
                out["agent_reasoning_effort"] = "" if val.lower() in ("null", "none", "~") else val
        out["agent_disabled_toolsets"] = _parse_yaml_string_list(lines, s, e, "disabled_toolsets")

    apsec = _yaml_section_bounds(lines, "approvals")
    if apsec:
        s, e = apsec
        for ln in lines[s + 1: e]:
            m = re.match(r"^\s+mode:\s*(.*?)\s*(#.*)?$", ln)
            if m:
                val = m.group(1).strip().strip("'\"")
                if val:
                    out["approvals_mode"] = val
                    out["approvals_mode_explicit"] = True

    tsec = _yaml_section_bounds(lines, "terminal")
    if tsec:
        s, e = tsec
        for ln in lines[s + 1: e]:
            m = re.match(r"^\s+(backend|docker_network):\s*(.*?)\s*(#.*)?$", ln)
            if not m:
                continue
            k, v = m.group(1), m.group(2).strip().strip("'\"")
            if k == "backend" and v:
                out["terminal_backend"] = v
            elif k == "docker_network":
                out["terminal_docker_network"] = v.lower() not in ("false", "0", "no")

    return out


def _set_section_scalar(lines: list[str], section: str, key: str, value: str | None) -> list[str]:
    """Update or insert key: value inside top-level section preserving comments & other keys."""
    sec = _yaml_section_bounds(lines, section)
    if sec is None:
        if value is None:
            return lines
        extra = ([""] if lines and lines[-1].strip() else []) + [f"{section}:", f"  {key}: {value}"]
        return lines + extra
    s, e = sec
    block = list(lines[s:e])
    indent = "  "
    for ln in block[1:]:
        m = re.match(r"^(\s+)\S", ln)
        if m:
            indent = m.group(1)
            break
    pat = re.compile(rf"^(\s+){re.escape(key)}:\s*.*$")
    for idx in range(1, len(block)):
        if pat.match(block[idx]):
            if value is None:
                block.pop(idx)
            else:
                cm = re.search(r"\s(#.*)$", block[idx])
                comment = ("  " + cm.group(1)) if cm else ""
                block[idx] = f"{indent}{key}: {value}{comment}"
            return lines[:s] + block + lines[e:]
    if value is not None:
        ins = len(block)
        while ins > 1 and not block[ins - 1].strip():
            ins -= 1
        block.insert(ins, f"{indent}{key}: {value}")
    return lines[:s] + block + lines[e:]


def _set_section_list(lines: list[str], section: str, key: str, items: list[str]) -> list[str]:
    """Update or insert a YAML string list inside top-level section preserving comments."""
    rendered = "[]" if not items else "[" + ", ".join(_yaml_scalar(x) for x in items) + "]"
    sec = _yaml_section_bounds(lines, section)
    if sec is None:
        extra = ([""] if lines and lines[-1].strip() else []) + [f"{section}:", f"  {key}: {rendered}"]
        return lines + extra
    s, e = sec
    block = list(lines[s:e])
    indent = "  "
    for ln in block[1:]:
        m = re.match(r"^(\s+)\S", ln)
        if m:
            indent = m.group(1)
            break
    pat = re.compile(rf"^(\s+){re.escape(key)}:\s*(.*)$")
    for idx in range(1, len(block)):
        m = pat.match(block[idx])
        if not m:
            continue
        key_indent = m.group(1)
        cm = re.search(r"\s(#.*)$", block[idx])
        comment = ("  " + cm.group(1)) if cm else ""
        end_idx = idx + 1
        while end_idx < len(block):
            ln = block[end_idx]
            if not ln.strip():
                break
            im = re.match(r"^(\s+)-\s+", ln)
            if im and len(im.group(1)) >= len(key_indent):
                end_idx += 1
                continue
            break
        block[idx:end_idx] = [f"{indent}{key}: {rendered}{comment}"]
        return lines[:s] + block + lines[e:]
    ins = len(block)
    while ins > 1 and not block[ins - 1].strip():
        ins -= 1
    block.insert(ins, f"{indent}{key}: {rendered}")
    return lines[:s] + block + lines[e:]


def hermes_settings_plan(updates: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Plan comment-preserving YAML updates to ~/.hermes/config.yaml without touching secrets."""
    p = path or hermes_config()
    old = p.read_text(encoding="utf-8") if p.is_file() else ""
    lines = old.splitlines()

    if any(k in updates for k in ("model_default", "model_provider", "model_base_url", "model_context_length")):
        msec = _yaml_model_section(lines)
        if msec and msec[0] + 1 == msec[1] and not lines[msec[0]].rstrip().endswith(":"):
            existing_default = lines[msec[0]].split(":", 1)[1].strip().strip("'\"")
            lines = lines[:msec[0]] + ["model:", f"  default: {_yaml_scalar(existing_default)}"] + lines[msec[1]:]

    if "model_default" in updates and updates["model_default"]:
        lines = _set_section_scalar(lines, "model", "default", _yaml_scalar(str(updates["model_default"])))
    if "model_provider" in updates and updates["model_provider"]:
        lines = _set_section_scalar(lines, "model", "provider", _yaml_scalar(str(updates["model_provider"])))
    if "model_base_url" in updates and updates["model_base_url"]:
        lines = _set_section_scalar(lines, "model", "base_url", _yaml_scalar(str(updates["model_base_url"])))
    if "model_context_length" in updates:
        ctx = updates["model_context_length"]
        lines = _set_section_scalar(lines, "model", "context_length", str(int(ctx)) if ctx else None)

    if "agent_reasoning_effort" in updates:
        eff = str(updates["agent_reasoning_effort"] or "").strip()
        lines = _set_section_scalar(lines, "agent", "reasoning_effort", _yaml_scalar(eff) if eff else "''")
    if "agent_disabled_toolsets" in updates:
        tlist = [str(x).strip() for x in (updates["agent_disabled_toolsets"] or []) if str(x).strip()]
        lines = _set_section_list(lines, "agent", "disabled_toolsets", tlist)

    if "approvals_mode" in updates:
        mode = str(updates["approvals_mode"] or "").strip()
        if mode not in VALID_HERMES_APPROVAL_MODES:
            raise ValueError(f"Invalid approvals.mode {mode!r}; expected one of {VALID_HERMES_APPROVAL_MODES}")
        lines = _set_section_scalar(lines, "approvals", "mode", _yaml_scalar(mode))

    new = "\n".join(lines) + "\n"
    changed = new != old
    return {
        "path": p,
        "old": old,
        "new": new,
        "changed": changed,
        "diff": _diff(p, old, new, redact=True) if changed else "",
    }


def hermes_settings_apply(plan: dict[str, Any]) -> Path | None:
    """Back up config.yaml with timestamp and write planned changes atomically."""
    p: Path = plan["path"]
    if not plan.get("changed"):
        return None
    bak = _backup(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp-studio")
    tmp.write_text(plan["new"], encoding="utf-8")
    if p.exists():
        shutil.copymode(p, tmp)
    tmp.replace(p)
    return bak


def qwen4_hermes_preset(current: dict[str, Any], use_llama_server: bool = True, ctx: int = 65536) -> dict[str, Any]:
    """Return the Qwen 4 + Hermes video preset updates preserving existing disabled toolsets."""
    disabled = list(current.get("agent_disabled_toolsets") or [])
    if "code_execution" not in disabled:
        disabled.append("code_execution")
    updates: dict[str, Any] = {
        "model_context_length": int(ctx),
        "agent_reasoning_effort": "high",
        "agent_disabled_toolsets": disabled,
        "approvals_mode": "manual",
    }
    if use_llama_server:
        updates["model_provider"] = "custom"
        updates["model_base_url"] = HERMES_LLAMA_SERVER_URL
    else:
        updates["model_provider"] = "lmstudio"
        updates["model_base_url"] = DEFAULT_BASE_URL
    return updates


# --------------------------------------------------------------------- pi JSON
def pi_current() -> dict[str, Any]:
    p = pi_models_json()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"error": "unreadable"}
    prov = (data.get("providers") or {}).get("lmstudio") or {}
    return {
        "base_url": prov.get("baseUrl"),
        "models": [m.get("id") for m in prov.get("models") or [] if isinstance(m, dict)],
    }


def pi_plan(model_id: str, base_url: str, ctx: int | None, name: str | None = None) -> dict[str, Any]:
    p = pi_models_json()
    old = p.read_text(encoding="utf-8") if p.is_file() else ""
    try:
        data = json.loads(old) if old.strip() else {}
    except Exception as e:
        raise SystemExit(f"pi models.json is not valid JSON ({e}); not touching it.")
    providers = data.setdefault("providers", {})
    prov = providers.setdefault("lmstudio", {
        "baseUrl": base_url, "api": "openai-completions", "apiKey": "lm-studio", "models": [],
    })
    models = prov.setdefault("models", [])
    existing = next((m for m in models if isinstance(m, dict) and m.get("id") == model_id), None)
    if existing is None:
        entry: dict[str, Any] = {
            "id": model_id,
            "name": name or model_id,
            "reasoning": False,
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": int(ctx or 32768),
            "maxTokens": 8192,
        }
        models.append(entry)
    elif ctx:
        existing["contextWindow"] = int(ctx)
    new = json.dumps(data, indent=2) + "\n"
    # keep formatting-only differences from counting as changes
    try:
        changed = json.loads(old) != data if old.strip() else True
    except Exception:
        changed = True
    if not changed:
        new = old
    return {"path": p, "old": old, "new": new, "changed": changed}


# ------------------------------------------------------------------- detection
def detect_agents() -> list[dict[str, Any]]:
    h = home()
    agents: list[dict[str, Any]] = []

    hp = hermes_config()
    if _which("hermes") or hp.is_file() or (h / ".hermes").is_dir():
        cur = hermes_current()
        agents.append({
            "id": "hermes", "name": "Hermes", "installed": bool(_which("hermes") or hp.is_file()),
            "config": str(hp), "config_exists": hp.is_file(),
            "current_model": cur.get("default"), "provider": cur.get("provider"),
            "base_url": cur.get("base_url"), "mode": "auto",
        })
    pp = pi_models_json()
    if _which("pi") or pp.is_file() or (h / ".pi").is_dir():
        cur = pi_current()
        agents.append({
            "id": "pi", "name": "pi", "installed": bool(_which("pi") or pp.is_file()),
            "config": str(pp), "config_exists": pp.is_file(),
            "current_model": ", ".join(cur.get("models") or []) or None, "provider": "lmstudio",
            "base_url": cur.get("base_url"), "mode": "auto",
        })
    oc = opencode_config()
    if _which("opencode") or oc.is_file():
        agents.append({"id": "opencode", "name": "OpenCode", "installed": True, "config": str(oc),
                       "config_exists": oc.is_file(), "current_model": None, "mode": "snippet"})
    ad = aider_config()
    if _which("aider") or ad.is_file():
        agents.append({"id": "aider", "name": "Aider", "installed": True, "config": str(ad),
                       "config_exists": ad.is_file(), "current_model": None, "mode": "snippet"})
    cc = continue_config()
    if cc or (h / ".continue").is_dir():
        agents.append({"id": "continue", "name": "Continue", "installed": True, "config": str(cc or h / ".continue"),
                       "config_exists": bool(cc), "current_model": None, "mode": "snippet"})
    gc = goose_config()
    if _which("goose") or gc.is_file():
        agents.append({"id": "goose", "name": "Goose", "installed": True, "config": str(gc),
                       "config_exists": gc.is_file(), "current_model": None, "mode": "snippet"})
    if _which("claude") or (h / ".claude").is_dir():
        agents.append({"id": "claude", "name": "Claude Code", "installed": True, "config": str(h / ".claude/settings.json"),
                       "config_exists": (h / ".claude/settings.json").is_file(), "current_model": None, "mode": "snippet"})
    agents.append({"id": "openai", "name": "Any OpenAI-compatible client (Open WebUI, Cline/Roo, scripts)",
                   "installed": True, "config": None, "config_exists": False, "current_model": None, "mode": "snippet"})
    return agents


def snippet(agent: str, model_id: str, base_url: str, ctx: int | None) -> str:
    if agent == "opencode":
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {"lmstudio": {"npm": "@ai-sdk/openai-compatible", "name": "LM Studio (local)",
                                      "options": {"baseURL": base_url}, "models": {model_id: {"name": model_id}}}},
            "model": f"lmstudio/{model_id}",
        }
        return "Add to ~/.config/opencode/opencode.json:\n" + json.dumps(cfg, indent=2)
    if agent == "aider":
        return ("Add to ~/.aider.conf.yml:\n"
                f"model: openai/{model_id}\nopenai-api-base: {base_url}\nopenai-api-key: lm-studio")
    if agent == "continue":
        return ("Add to ~/.continue/config.yaml:\n"
                "models:\n"
                f"  - name: {model_id} (LM Studio)\n    provider: openai\n    model: {model_id}\n"
                f"    apiBase: {base_url}\n    apiKey: lm-studio")
    if agent == "goose":
        return ("Set in ~/.config/goose/config.yaml:\n"
                f"GOOSE_PROVIDER: openai\nGOOSE_MODEL: {model_id}\nOPENAI_HOST: {base_url.rsplit('/v1', 1)[0]}\nOPENAI_API_KEY: lm-studio")
    if agent == "claude":
        return ("Claude Code talks the Anthropic API, so it cannot use LM Studio directly without a\n"
                "translating router (for example LiteLLM or claude-code-router). Pointing\n"
                "ANTHROPIC_BASE_URL at LM Studio is not supported. Use pi or Hermes for local models.")
    return ("Any OpenAI-compatible client:\n"
            f"  OPENAI_BASE_URL={base_url}\n  OPENAI_API_BASE={base_url}\n  OPENAI_API_KEY=lm-studio\n  OPENAI_MODEL={model_id}\n"
            "  Cline/Roo (VS Code): API Provider = OpenAI Compatible, Base URL as above, Model ID as above.")


def _disp(path) -> str:
    try:
        return "~/" + str(Path(path).relative_to(home()))
    except Exception:
        return str(path)


def _backup(path: Path) -> Path | None:
    if not path.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(path.name + f".bak-{stamp}")
    shutil.copy2(path, bak)
    return bak


_SECRET_LINE_RE = re.compile(r"(?i)^(\s*[+-]?\s*(?:[A-Za-z0-9_.-]*(?:api_key|token|secret|password|bearer|auth)[A-Za-z0-9_.-]*)\s*:\s*)(.+)$")


def redact_secrets(text: str) -> str:
    out = []
    for ln in text.splitlines():
        m = _SECRET_LINE_RE.match(ln)
        if m and m.group(2).strip() and not m.group(2).strip().startswith("#"):
            out.append(m.group(1) + "<REDACTED>")
        else:
            out.append(ln)
    return "\n".join(out)


def _diff(path: Path, old: str, new: str, redact: bool = True) -> str:
    o = redact_secrets(old) if redact else old
    n = redact_secrets(new) if redact else new
    lines = list(difflib.unified_diff(o.splitlines(), n.splitlines(), f"{path.name} (before)", f"{path.name} (after)", lineterm="", n=1))
    return "\n".join(lines)


def wire(
    model_id: str,
    agents: list[str],
    base_url: str = DEFAULT_BASE_URL,
    ctx: int | None = None,
    dry_run: bool = False,
    yes: bool = False,
    name: str | None = None,
    interactive: bool | None = None,
) -> int:
    detected = {a["id"]: a for a in detect_agents()}
    if agents == ["all"]:
        targets = [a for a in detected if a in ("hermes", "pi")]
        targets += [a for a in detected if a not in ("hermes", "pi")]
    else:
        targets = agents
    rc = 0
    for aid in targets:
        if aid not in detected and aid not in ("opencode", "aider", "continue", "goose", "claude", "openai"):
            print(f"Unknown agent '{aid}'.")
            rc = 1
            continue
        print(f"\n=== {aid} ===")
        if aid in ("hermes", "pi"):
            plan = hermes_plan(model_id, base_url, ctx) if aid == "hermes" else pi_plan(model_id, base_url, ctx, name)
            path: Path = plan["path"]
            if not plan["changed"]:
                print(f"Already configured for '{model_id}'. Nothing to change.")
                continue
            print(_diff(path, plan["old"], plan["new"]))
            if dry_run:
                print(f"(dry-run) Would back up and update {_disp(path)}")
                continue
            if not yes:
                if interactive is False or not sys.stdin.isatty():
                    print("Not writing (no confirmation). Re-run with --yes to apply.")
                    continue
                try:
                    ans = input(f"Apply this change to {_disp(path)}? [y/N]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    ans = ""
                if ans not in ("y", "yes"):
                    print("Skipped.")
                    continue
            bak = _backup(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp-studio")
            tmp.write_text(plan["new"], encoding="utf-8")
            if path.exists():
                shutil.copymode(path, tmp)
            tmp.replace(path)
            print(f"Updated {_disp(path)}" + (f" (backup: {bak.name})" if bak else ""))
        else:
            print(snippet(aid, model_id, base_url, ctx))
    return rc


def print_agents(as_json: bool = False) -> None:
    agents = detect_agents()
    if as_json:
        print(json.dumps({"agents": agents}, indent=2))
        return
    print("=== Local coding agents ===")
    for a in agents:
        cfg = a.get("config") or "-"
        try:
            cfg = str(Path(cfg).relative_to(home())).join(["~/", ""]) if cfg != "-" else "-"
        except Exception:
            pass
        mode = "auto-wire" if a["mode"] == "auto" else "snippet"
        cur = a.get("current_model") or "-"
        print(f"  {a['id']:<9} {a['name']:<28} {mode:<9} current: {cur}")
        if cfg != "-":
            print(f"            config: {cfg}")
    print("\nWire a model:  studio agents use <model-id> --agent hermes,pi [--dry-run] [--yes]")

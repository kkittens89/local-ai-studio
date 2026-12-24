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


def _diff(path: Path, old: str, new: str, redact: bool = True) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"{path.name} (before)", f"{path.name} (after)", lineterm="", n=1))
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

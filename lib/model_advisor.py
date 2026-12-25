#!/usr/bin/env python3
"""Hardware-aware local LLM advisor, downloader, and LM Studio + pi router."""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import io
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_search  # noqa: E402  (Hugging Face Hub browser, same folder)
import installed_models  # noqa: E402
import tui  # noqa: E402
import agent_sync  # noqa: E402

HOME = Path.home()
SHARE_DIR = HOME / ".local/share/local-ai-studio"
STATE_DIR = HOME / ".local/state/local-ai-studio"


def get_lmstudio_models_dir() -> Path:
    return Path(os.environ.get("LMSTUDIO_MODELS_DIR", str(HOME / ".lmstudio/models"))).expanduser()


def get_pi_models_json() -> Path:
    return Path(os.environ.get("PI_MODELS_JSON", str(HOME / ".pi/agent/models.json"))).expanduser()


def get_pi_settings_json() -> Path:
    env = os.environ.get("PI_SETTINGS_JSON")
    if env:
        return Path(env).expanduser()
    return get_pi_models_json().parent / "settings.json"


def get_lmstudio_model_config_dir() -> Path:
    """LM Studio per-model default load settings (one JSON per GGUF, keyed by <repo>/<file>.gguf)."""
    return Path(
        os.environ.get(
            "LMSTUDIO_MODEL_CONFIG_DIR",
            str(HOME / ".lmstudio/.internal/user-concrete-model-default-config"),
        )
    ).expanduser()


def get_routing_config_path() -> Path:
    return Path(
        os.environ.get("STUDIO_ROUTING_CONFIG", str(HOME / ".config/local-ai-studio/models.json"))
    ).expanduser()


def get_prev_model_state_path() -> Path:
    return Path(
        os.environ.get("STUDIO_STATE_DIR", str(STATE_DIR))
    ).expanduser() / "previous_llm.json"


def get_lmstudio_base_url() -> str:
    raw = os.environ.get("STUDIO_LLM_URL", "http://127.0.0.1:1234/v1/models").rstrip("/")
    if raw.endswith("/models"):
        return raw[: -len("/models")]
    if raw.endswith("/v1"):
        return raw
    return f"{raw}/v1"


def find_catalog_path() -> Path:
    env = os.environ.get("STUDIO_MODELS_CATALOG")
    if env:
        return Path(env).expanduser()
    here = Path(__file__).resolve().parent
    for cand in (
        here / "data" / "models_catalog.json",
        here.parent / "data" / "models_catalog.json",
        SHARE_DIR / "data" / "models_catalog.json",
    ):
        if cand.is_file():
            return cand
    return SHARE_DIR / "data" / "models_catalog.json"


def load_catalog() -> dict[str, Any]:
    path = find_catalog_path()
    if not path.is_file():
        raise FileNotFoundError(f"Model catalog not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def find_lms_bin() -> str | None:
    found = shutil.which("lms")
    if found:
        return found
    cand = HOME / ".lmstudio/bin/lms"
    return str(cand) if cand.is_file() and os.access(cand, os.X_OK) else None


def _detect_gpu() -> dict[str, Any]:
    # 1. NVIDIA via nvidia-smi
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            gpus = []
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    name = parts[0]
                    total_mib = float(parts[1])
                    free_mib = float(parts[2])
                    gpus.append(
                        {
                            "name": name,
                            "vram_gb": round(total_mib / 1024.0, 1),
                            "vram_free_gb": round(free_mib / 1024.0, 1),
                        }
                    )
            if gpus:
                primary = max(gpus, key=lambda g: g["vram_gb"])
                total_vram = round(sum(g["vram_gb"] for g in gpus), 1)
                return {
                    "vendor": "nvidia",
                    "name": primary["name"],
                    "vram_gb": primary["vram_gb"],
                    "vram_free_gb": primary["vram_free_gb"],
                    "gpu_count": len(gpus),
                    "total_vram_gb": total_vram,
                    "unified_memory": False,
                }
        except Exception:
            pass

    # 2. AMD via rocm-smi or Linux sysfs
    if shutil.which("rocm-smi"):
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showmeminfo", "vram", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            data = json.loads(out)
            best_total = 0.0
            best_free = 0.0
            for card_info in data.values():
                if not isinstance(card_info, dict):
                    continue
                total_b = float(card_info.get("VRAM Total Memory (B)", 0) or 0)
                used_b = float(card_info.get("VRAM Total Used Memory (B)", 0) or 0)
                if total_b > best_total:
                    best_total = total_b
                    best_free = max(0.0, total_b - used_b)
            if best_total > 0:
                return {
                    "vendor": "amd",
                    "name": "AMD ROCm GPU",
                    "vram_gb": round(best_total / (1024**3), 1),
                    "vram_free_gb": round(best_free / (1024**3), 1),
                    "gpu_count": 1,
                    "total_vram_gb": round(best_total / (1024**3), 1),
                    "unified_memory": False,
                }
        except Exception:
            pass

    drm_cards = sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"))
    for total_file in drm_cards:
        try:
            total_b = int(total_file.read_text().strip())
            if total_b > 0:
                used_file = total_file.with_name("mem_info_vram_used")
                used_b = int(used_file.read_text().strip()) if used_file.exists() else 0
                return {
                    "vendor": "amd",
                    "name": "AMD GPU (sysfs)",
                    "vram_gb": round(total_b / (1024**3), 1),
                    "vram_free_gb": round(max(0, total_b - used_b) / (1024**3), 1),
                    "gpu_count": 1,
                    "total_vram_gb": round(total_b / (1024**3), 1),
                    "unified_memory": False,
                }
        except Exception:
            continue

    # 3. macOS Apple Silicon unified memory
    if platform.system() == "Darwin":
        try:
            mem_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip())
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
            ).strip()
            usable_gb = round((mem_b / (1024**3)) * 0.75, 1)
            return {
                "vendor": "apple",
                "name": chip or "Apple Silicon (Unified Memory)",
                "vram_gb": usable_gb,
                "vram_free_gb": None,
                "gpu_count": 1,
                "total_vram_gb": usable_gb,
                "unified_memory": True,
            }
        except Exception:
            pass

    return {
        "vendor": "cpu",
        "name": "CPU only (no discrete GPU detected)",
        "vram_gb": 0.0,
        "vram_free_gb": 0.0,
        "gpu_count": 0,
        "total_vram_gb": 0.0,
        "unified_memory": False,
    }


def _detect_ram() -> dict[str, float]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        total_kb = 0
        avail_kb = 0
        for line in meminfo.read_text(errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        if total_kb > 0:
            return {
                "total_gb": round(total_kb / (1024**2), 1),
                "available_gb": round(avail_kb / (1024**2), 1),
            }
    if platform.system() == "Darwin":
        try:
            mem_b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip())
            return {"total_gb": round(mem_b / (1024**3), 1), "available_gb": round((mem_b / (1024**3)) * 0.5, 1)}
        except Exception:
            pass
    return {"total_gb": 0.0, "available_gb": 0.0}


def _detect_storage_drives() -> list[dict[str, Any]]:
    drives: list[dict[str, Any]] = []
    seen_devs: set[str] = set()
    skip_prefixes = ("/boot", "/efi", "/snap", "/run/user", "/var/lib/docker", "/proc", "/sys", "/dev")
    home_str = str(HOME.resolve())

    try:
        out = subprocess.check_output(
            [
                "df",
                "-PB1",
                "-x", "tmpfs",
                "-x", "devtmpfs",
                "-x", "squashfs",
                "-x", "overlay",
                "-x", "proc",
                "-x", "sysfs",
                "-x", "cgroup2",
                "-x", "efivarfs",
                "-x", "tracefs",
                "-x", "debugfs",
                "-x", "fuse.portal",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        lines = out.splitlines()[1:]
        for line in lines:
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            dev, size_s, _used_s, avail_s, _pct, mount = parts
            if not dev.startswith("/"):
                continue
            if any(mount == p or mount.startswith(p + "/") for p in skip_prefixes):
                continue
            if dev in seen_devs:
                continue
            if not os.path.isdir(mount) or not os.access(mount, os.W_OK):
                if mount == "/" and os.access(home_str, os.W_OK):
                    pass
                else:
                    continue
            seen_devs.add(dev)
            total_gb = round(int(size_s) / 1e9, 1)
            free_gb = round(int(avail_s) / 1e9, 1)
            is_home = home_str == mount or home_str.startswith((mount.rstrip("/") + "/"))
            is_external = any(mount.startswith(p) for p in ("/run/media/", "/media/", "/mnt/", "/Volumes/"))
            drives.append(
                {
                    "device": dev,
                    "mount": mount,
                    "total_gb": total_gb,
                    "free_gb": free_gb,
                    "is_home": is_home,
                    "is_external": is_external,
                }
            )
    except Exception:
        pass

    if not drives:
        try:
            usage = shutil.disk_usage(HOME)
            drives.append(
                {
                    "device": "home",
                    "mount": str(HOME),
                    "total_gb": round(usage.total / 1e9, 1),
                    "free_gb": round(usage.free / 1e9, 1),
                    "is_home": True,
                    "is_external": False,
                }
            )
        except Exception:
            pass

    drives.sort(key=lambda d: (d["free_gb"], d["is_external"]), reverse=True)
    return drives


def suggest_storage_dir(drives: list[dict[str, Any]]) -> str:
    home_free = 0.0
    for d in drives:
        if d["is_home"]:
            home_free = max(home_free, d["free_gb"])
    for d in drives:
        if not d["is_home"] and d["free_gb"] >= 50.0 and d["free_gb"] > home_free:
            return str(Path(d["mount"]) / "AI" / "lmstudio-models")
    return str(get_lmstudio_models_dir())


def detect_hardware(
    vram_override_gb: float | None = None,
    ram_override_gb: float | None = None,
) -> dict[str, Any]:
    gpu = _detect_gpu()
    ram = _detect_ram()
    drives = _detect_storage_drives()

    if vram_override_gb is not None:
        gpu = dict(gpu)
        gpu["vram_gb"] = float(vram_override_gb)
        gpu["total_vram_gb"] = float(vram_override_gb)
        gpu["name"] = f"Override ({vram_override_gb:g} GB VRAM)"
        gpu["override"] = True
    if ram_override_gb is not None:
        ram = dict(ram)
        ram["total_gb"] = float(ram_override_gb)
        ram["override"] = True

    return {
        "os": platform.system(),
        "cpu_cores": os.cpu_count() or 1,
        "gpu": gpu,
        "ram": ram,
        "storage_drives": drives,
        "suggested_storage_dir": suggest_storage_dir(drives),
    }


def select_tier(hw: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    vram = float(hw["gpu"].get("vram_gb") or 0.0)
    tiers = sorted(catalog["tiers"], key=lambda t: t["min_vram_gb"])
    chosen = tiers[0]
    for tier in tiers:
        if vram >= tier["min_vram_gb"]:
            chosen = tier
    return chosen


def detect_installed_models() -> dict[str, Any]:
    """Read-only scan of local GGUF files in LMSTUDIO_MODELS_DIR and lms ls --json."""
    lms_dir = get_lmstudio_models_dir()
    gguf_files: set[str] = set()
    gguf_paths: dict[str, str] = {}
    if lms_dir.is_dir():
        for root, _dirs, files in os.walk(lms_dir, followlinks=True):
            for fname in files:
                if fname.lower().endswith(".gguf"):
                    gguf_files.add(fname)
                    gguf_paths[fname] = str(Path(root) / fname)

    lms_keys: set[str] = set()
    lms_bin = find_lms_bin()
    if lms_bin:
        try:
            proc = subprocess.run([lms_bin, "ls", "--json"], capture_output=True, text=True, timeout=8)
            if proc.returncode == 0 and proc.stdout.strip():
                for item in json.loads(proc.stdout):
                    for k in ("modelKey", "path", "identifier"):
                        val = item.get(k)
                        if val:
                            lms_keys.add(str(val))
                            lms_keys.add(Path(str(val)).name)
        except Exception:
            pass

    return {
        "lmstudio_models_dir": str(lms_dir),
        "gguf_files": gguf_files,
        "gguf_paths": gguf_paths,
        "lms_keys": lms_keys,
    }


def is_model_installed(model: dict[str, Any], installed: dict[str, Any]) -> bool:
    fname = model["filename"]
    if fname in installed["gguf_files"]:
        return True
    if fname in installed["lms_keys"] or model["id"] in installed["lms_keys"]:
        return True
    return False


_LOCAL_CACHE: dict[str, Any] = {}


def _local_models_cached(hw: dict[str, Any] | None = None, refresh: bool = False) -> dict[str, Any]:
    if refresh or "data" not in _LOCAL_CACHE:
        extra = []
        if hw and hw.get("suggested_storage_dir"):
            extra.append(hw["suggested_storage_dir"])
        _LOCAL_CACHE["data"] = installed_models.scan_local_models(extra)
    return _LOCAL_CACHE["data"]


def build_recommendation(
    vram_override_gb: float | None = None,
    ram_override_gb: float | None = None,
) -> dict[str, Any]:
    catalog = load_catalog()
    hw = detect_hardware(vram_override_gb=vram_override_gb, ram_override_gb=ram_override_gb)
    tier = select_tier(hw, catalog)
    installed = detect_installed_models()

    role_recs: dict[str, dict[str, Any]] = {}
    total_download_gb = 0.0
    missing_download_gb = 0.0
    seen_files: set[str] = set()

    for role, model_key in tier["roles"].items():
        m = dict(catalog["models"][model_key])
        m["catalog_key"] = model_key
        m["role"] = role
        m["role_description"] = catalog["roles"].get(role, "")
        m["installed"] = is_model_installed(m, installed)
        try:
            info = installed_models.match_model(_local_models_cached(hw), m.get("repo"), m.get("quant"), m.get("filename"), m.get("id"))
            m.update({k: info[k] for k in ("loaded", "installed_status", "installed_quants", "installed_match")})
            if info["installed"]:
                m["installed"] = True
        except Exception:
            pass
        if m["installed"] and m["filename"] in installed["gguf_paths"]:
            m["installed_path"] = installed["gguf_paths"][m["filename"]]
        role_recs[role] = m
        if m["filename"] not in seen_files:
            seen_files.add(m["filename"])
            total_download_gb += float(m["size_gb"])
            if not m["installed"]:
                missing_download_gb += float(m["size_gb"])

    vram_gb = float(hw["gpu"].get("vram_gb") or 0.0)
    cpu_note = None
    if vram_gb <= 0.0:
        cpu_note = (
            "No discrete GPU detected; showing compact 8 GB-tier models suitable for CPU/RAM offload. "
            "Pass --vram-gb N to preview recommendations for a specific GPU."
        )

    return {
        "hardware": hw,
        "tier": {
            "id": tier["id"],
            "label": tier["label"],
            "summary": tier["summary"],
            "media": tier["media"],
        },
        "cpu_note": cpu_note,
        "recommendations": role_recs,
        "total_size_gb": round(total_download_gb, 2),
        "missing_download_gb": round(missing_download_gb, 2),
    }


def _print_recommendation(rec: dict[str, Any]) -> None:
    hw = rec["hardware"]
    gpu = hw["gpu"]
    ram = hw["ram"]
    tier = rec["tier"]

    print("=== Local AI Studio — Hardware & Model Recommendations ===")
    vram_str = f"{gpu['vram_gb']} GB VRAM" if gpu["vram_gb"] > 0 else "CPU only"
    if gpu.get("vram_free_gb") is not None and gpu["vram_gb"] > 0 and not gpu.get("override"):
        vram_str += f" ({gpu['vram_free_gb']} GB free)"
    print(f"GPU:      {gpu['name']} — {vram_str}")
    print(f"RAM:      {ram['total_gb']} GB total ({ram['available_gb']} GB available) | CPU: {hw['cpu_cores']} cores")

    drives = hw["storage_drives"][:3]
    if drives:
        drive_parts = [f"{d['mount']} ({d['free_gb']} GB free)" for d in drives]
        print(f"Storage:  {', '.join(drive_parts)}")
    print(f"Suggested model folder: {hw['suggested_storage_dir']}")
    print(free_disk_text(Path(hw["suggested_storage_dir"])))
    print()
    print(f"Matched Tier: {tier['label']}")
    print(f"  {tier['summary']}")
    if rec.get("cpu_note"):
        print(f"  Note: {rec['cpu_note']}")
    print()
    print("Recommended Coding LLMs:")
    for role, m in rec["recommendations"].items():
        size_txt = f"{float(m['size_gb']):.2f} GB"
        left = "0 GB left to download" if m["installed"] else f"{size_txt} left to download"
        status = f"size {size_txt} | " + (("INSTALLED" if m["installed"] else "not downloaded") + f" | {left}")
        if m.get("installed_status"):
            status = f"size {size_txt} | {m['installed_status']} | {left}"
        think = f"thinking={m['default_thinking']}"
        print(f"  [{role:<5}] {m['name']}  ({status})")
        print(
            f"          id: {m['id']} | ctx: {m['context_window']} | maxTokens: {m['max_tokens']} | {think}"
        )
        print(f"          {m['notes']}")
    print()
    print("Image & Video Generation Fit:")
    print(f"  Images (Z-Image-Turbo): {tier['media']['image']}")
    print(f"  Video  (Wan 2.2 14B):   {tier['media']['video']}")
    print()
    print(
        f"Total set size: {rec['total_size_gb']:.2f} GB "
        f"({rec['missing_download_gb']:.2f} GB not yet downloaded)"
    )
    print("Next step: choose Download in 5. Recommend & set up models, or preview the setup plan.")


def cmd_models_recommend(args: argparse.Namespace) -> None:
    rec = build_recommendation(vram_override_gb=args.vram_gb, ram_override_gb=args.ram_gb)
    if args.json:
        print(json.dumps(rec, indent=2))
        return
    _print_recommendation(rec)
    print()
    print("More models from Hugging Face (filtered for this hardware):")
    print("  studio models hf                 Top GGUF models on Hugging Face that fit this PC")
    print('  studio models search "qwen coder"  Search Hugging Face GGUF models by keyword')
    if (
        sys.stdin.isatty()
        and sys.stdout.isatty()
        and not getattr(args, "no_prompt", False)
        and not os.environ.get("STUDIO_NO_PROMPT")
    ):
        _recommend_hf_prompt(args)


def _tui_ok() -> bool:
    return tui.interactive_enabled() and not os.environ.get("STUDIO_NO_PROMPT")


def _recommend_hf_prompt(args: argparse.Namespace) -> None:
    while True:
        if tui.interactive_enabled():
            action, idx = tui.choose(
                ["[h] Top Hugging Face models for my hardware", "[s] Search Hugging Face", "[b] Done"],
                title="Hugging Face",
                keys={"h": "hf", "s": "search"},
            )
            if action in ("back", "quit") or (action == "select" and idx == 2):
                return
            if action == "hf" or (action == "select" and idx == 0):
                _hf_browser(None, args)
            elif action == "search" or (action == "select" and idx == 1):
                query = tui.ask("Search Hugging Face for: ")
                if query and query.strip():
                    _hf_browser(query.strip(), args)
            continue
        try:
            choice = input("\nHugging Face: [h] top models for my hardware  [s] search  [Enter] done: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if choice in ("", "q", "b", "back", "done"):
            return
        if choice.startswith("h"):
            _hf_browser(None, args)
        elif choice.startswith("s"):
            query = tui.ask("Search Hugging Face for: ")
            if query and query.strip():
                _hf_browser(query.strip(), args)
        else:
            print("Please type h, s, or press Enter.")


def _hf_namespace(args: argparse.Namespace, query: str | None) -> argparse.Namespace:
    return argparse.Namespace(
        query=query,
        limit=10,
        sort=None,
        vram_gb=getattr(args, "vram_gb", None),
        ram_gb=getattr(args, "ram_gb", None),
        all=False,
        json=False,
        coding=False,
        tag=None,
        min_vram=None,
    )


def _hf_hardware(args: argparse.Namespace) -> tuple[dict[str, Any], float, float]:
    hw = detect_hardware(vram_override_gb=args.vram_gb, ram_override_gb=args.ram_gb)
    vram = float(hw["gpu"].get("vram_gb") or 0.0)
    ram = float(hw["ram"].get("total_gb") or 0.0)
    return hw, vram, ram


def _hf_fetch(args: argparse.Namespace, query: str | None, show_all: bool, limit: int) -> dict[str, Any]:
    hw, vram, ram = _hf_hardware(args)
    sort = getattr(args, "sort", None)
    error = None
    try:
        data = hf_search.search_hf(
            query=query,
            sort=sort.lower() if sort else None,
            limit=limit,
            vram_gb=vram,
            ram_gb=ram,
            show_all=show_all,
            coding=bool(getattr(args, "coding", False)),
            tag=getattr(args, "tag", None),
            min_vram=getattr(args, "min_vram", None),
        )
    except hf_search.HFError as e:
        error = str(e)
        data = {
            "query": query,
            "mode": "search" if query else "top",
            "sort": sort or ("relevance" if query else "downloads"),
            "hardware": {"vram_gb": vram, "ram_gb": ram},
            "hidden_too_big": 0,
            "fallback": "local-catalog",
            "error": error,
            "results": hf_search.catalog_fallback(load_catalog(), vram, ram, show_all, limit),
        }
    data["hardware"]["gpu_name"] = None if (hw["gpu"].get("override") or args.vram_gb is not None) else hw["gpu"].get("name")
    local = _local_models_cached(hw, refresh=True)
    installed_models.annotate(data.get("results") or [], local)
    for r in data.get("results") or []:
        annotate_variants(r, local)
    data["error"] = error
    return data


def annotate_variants(r: dict[str, Any], local: dict[str, Any]) -> None:
    """Per-quant INSTALLED / LOADED badges for every variant of a result row."""
    for v in r.get("variants") or []:
        try:
            info = installed_models.match_model(local, r.get("repo"), v.get("quant"), v.get("file"))
        except Exception:
            continue
        exact = info.get("installed_match") == "exact"
        v["installed"] = bool(exact)
        v["loaded"] = bool(exact and info.get("loaded"))
        v["installed_status"] = ("LOADED" if v["loaded"] else "INSTALLED") if exact else ""


def model_storage_dir() -> Path:
    """Folder LM Studio downloads GGUF models into."""
    try:
        d = get_lmstudio_models_dir()
        if d:
            return Path(d)
    except Exception:
        pass
    return HOME / ".lmstudio/models"


def free_disk_text(path: Path | None = None) -> str:
    path = Path(path) if path else model_storage_dir()
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return f"Free disk: unknown on {display_path(path)}"
    return f"Free disk: {free / 1e9:.1f} GB on {display_path(path)}"


def display_path(path: Path) -> str:
    s = str(path)
    home = str(HOME)
    return "~" + s[len(home):] if s == home or s.startswith(home + "/") else s


def variant_label(v: dict[str, Any]) -> str:
    src_kind = v.get("size_source")
    size = f"{v['size_gb']:.2f} GB" + ("~" if src_kind == "est" else ("+" if src_kind == "partial" else ""))
    shards = int(v.get("shards") or 1)
    present = int(v.get("shards_present") or shards)
    if v.get("incomplete_shards"):
        files = f" (shard {present}/{shards} only)"
    elif shards > 1:
        files = f" ({shards} files)"
    else:
        files = ""
    name = v.get("quant") or "?"
    if name == "?" and v.get("file"):
        name = f"? {Path(str(v['file'])).name}"
    sub = v.get("subfolder") or ""
    if sub and sub.lower() != name.lower():
        name = f"{name} [{sub}]"
    tags = []
    if v.get("matched_include"):
        tags.append("MATCH")
    if v.get("recommended"):
        tags.append("RECOMMENDED")
    if v.get("strata_only"):
        tags.append("[Strata engine, not LM Studio]")
    else:
        tags.append(v.get("fit") or "")
    if v.get("installed_status"):
        tags.append(v["installed_status"])
    return f"{name:<16} {size:>9}{files}  needs ~{v.get('need_gb', 0):.1f} GB  " + "  ".join(t for t in tags if t)


def _run_hf(args: argparse.Namespace, interactive: bool = False) -> None:
    query = getattr(args, "query", None)
    if isinstance(query, list):
        query = " ".join(query).strip()
    query = query or None
    if query and hf_search.parse_hf_input(query):
        cmd_models_paste(args, raw=query)
        return
    limit = max(1, int(args.limit or 10))
    sort = args.sort
    if sort and sort.lower() not in hf_search.SORT_KEYS:
        raise SystemExit(f"Unknown --sort '{sort}'. Use: downloads, trending, likes, modified, relevance")
    data = _hf_fetch(args, query, bool(args.all), limit)
    error = data.get("error")

    if args.json:
        print(json.dumps(data, indent=2))
        return
    wants_ui = (interactive or (sys.stdin.isatty() and sys.stdout.isatty())) and _tui_ok()
    if wants_ui and not error:
        _hf_browser(query, args, initial=data)
        return
    if error:
        print(f"Hugging Face unavailable: {error}")
        print("Showing the curated Local AI Studio catalog instead (filtered for this hardware):")
        print()
        hf_search.print_results(data, title="Curated catalog models (offline fallback)")
        if wants_ui or (interactive and sys.stdin.isatty()):
            _hf_pick_prompt(data)
        return
    hf_search.print_results(data)
    if interactive or (
        sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get("STUDIO_NO_PROMPT")
    ):
        _hf_pick_prompt(data)


def _row_label(i: int, r: dict[str, Any]) -> str:
    size = f"{r['size_gb']:.2f} GB" + ("~" if r.get("size_source") == "est" else ("+" if r.get("size_source") == "partial" else ""))
    own = f"  {r['installed_badge']}" if r.get("installed_status") else ""
    n = r.get("variant_count") or 0
    extra = f"  {n} quants" if n > 1 else ""
    fit_txt = "Strata engine, not LM Studio" if r.get("strata_only") else r["fit"]
    return f"{r['repo']}  [{r.get('best_quant') or '?'}, {size}, {fit_txt}]{extra}{own}"


def _hf_detail_lines(r: dict[str, Any]) -> list[str]:
    lines = [r["repo"], f"  URL:        {r['url']}"]
    lines.append(
        f"  Best quant: {r.get('best_quant') or '?'} | size {r['size_gb']:.2f} GB"
        f"{' (estimated)' if r.get('size_source') == 'est' else ''} | needs ~{r['est_vram_gb']:.1f} GB | {r['fit']}"
    )
    if r.get("file"):
        shard = f" ({r['shards']} shards)" if (r.get("shards") or 1) > 1 else ""
        lines.append(f"  File:       {r['file']}{shard}")
    if r.get("variants_available"):
        lines.append(f"  Quants:     {', '.join(r['variants_available'])}")
    lines.append(f"  Params:     {r.get('params_label', '?')} | context {hf_search.human_ctx(r.get('context_length'))}")
    if r.get("installed_status"):
        lines.append(f"  On disk:    {r['installed_status']}  ({', '.join(r.get('installed_files') or [])})")
        if r.get("local_model_keys"):
            lines.append(f"  LM Studio:  {', '.join(r['local_model_keys'])}")
    else:
        lines.append("  On disk:    not downloaded")
    lines.append(f"  Download:   {r['lms_command']}")
    return lines


def _lms_key_for(r: dict[str, Any]) -> str | None:
    keys = r.get("local_model_keys") or []
    return keys[0] if keys else None


def _load_local_model(r: dict[str, Any]) -> None:
    key = _lms_key_for(r)
    lms = find_lms_bin()
    if not key or not lms:
        tui.page(["Could not find this model in LM Studio's model list."], title="Load model")
        return
    if not tui.confirm(f"Load '{key}' in LM Studio now?", default=False):
        return
    rc = lms_progress([lms, "load", key, "--gpu", "max", "--yes"], f"Loading {key}", success=f"✓ Loaded {key} in {{elapsed}}s")
    if rc != 0:
        show_load_failure(key)
        return
    tui.ask("Press Enter to continue...")


def wire_model_interactive(model_id: str, ctx: int | None = None) -> None:
    agents = [a for a in agent_sync.detect_agents()]
    labels = []
    for a in agents:
        cur = f" (current: {a['current_model']})" if a.get("current_model") else ""
        mode = "auto-wire" if a["mode"] == "auto" else "snippet"
        labels.append(f"{a['id']:<9} {a['name']} [{mode}]{cur}")
    labels.append("all auto-wire agents (hermes + pi)")
    action, idx = tui.choose(labels, title=f"Wire '{model_id}' into which agent?", hints="[j/k] move  [Enter] select  [b/Esc] back")
    if action != "select":
        return
    targets = ["all"] if idx == len(agents) else [agents[idx]["id"]]
    import io
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buf
        agent_sync.wire(model_id, targets, ctx=ctx, dry_run=True)
    finally:
        sys.stdout = old_stdout
    preview = buf.getvalue().splitlines()
    auto = [t for t in targets if t in ("all", "hermes", "pi")]
    keys_map = {"y": "apply"} if auto else {}
    hints = "[j/k] scroll  [b/Esc] back" + ("  [y] apply these changes" if auto else "")
    act = tui.page(preview + ["", "(preview only - nothing written yet)"] if auto else preview,
                   title=f"Wire '{model_id}' - preview", hints=hints, keys=keys_map)
    if act == "apply":
        buf = io.StringIO()
        try:
            sys.stdout = buf
            agent_sync.wire(model_id, targets, ctx=ctx, dry_run=False, yes=True)
        finally:
            sys.stdout = old_stdout
        tui.page(buf.getvalue().splitlines(), title=f"Wire '{model_id}' - done")


def _variant_command(r: dict[str, Any], v: dict[str, Any] | None) -> str:
    rev = r.get("revision")
    if v is None:
        return r["lms_command"]
    return hf_search.lms_hint(r["repo"], v.get("quant"), v.get("file"), revision=rev)


def _llama_server_lines(r: dict[str, Any], v: dict[str, Any] | None = None) -> list[str]:
    hw = detect_hardware()
    vram_gb = float((hw.get("gpu") or {}).get("vram_gb") or 16.0)
    fname = (v or {}).get("file") or r.get("file") or "<model.gguf>"
    size_gb = float((v or {}).get("size_gb") or r.get("size_gb") or 0.0)
    local_guess = f"~/.lmstudio/models/{r['repo']}/{fname}"
    cmd64 = hf_search.llama_server_command(local_guess, vram_gb=vram_gb, ctx=65536, model_size_gb=size_gb)
    ls_bin = shutil.which("llama-server")
    lines = [
        f"Model:        {r['repo']} ({(v or {}).get('quant') or r.get('best_quant') or '?'})",
        f"llama-server: {ls_bin if ls_bin else 'NOT installed (install llama.cpp b13171+ for Qwen 4)'}",
        f"GPU budget:   {vram_gb:g} GB VRAM (model ~{size_gb:.2f} GB)",
        "",
        "Ready-to-run llama-server command (64K ctx, Jinja tool calling, KV q8_0):",
        f"  {cmd64}",
        "",
        "Then point Hermes at http://127.0.0.1:8080/v1 via Menu 6 -> [e] Hermes settings.",
    ]
    if (v or r).get("incomplete_shards"):
        lines += [
            "",
            "NOTE: This repo only hosts shard 1 of a split GGUF.",
            "Download the matching upstream shard 2 / PLE table into the same folder before running.",
        ]
    return lines


def _download_variant(r: dict[str, Any], v: dict[str, Any] | None) -> str:
    """Confirm (with size + free disk) and download one quant. Returns 'done' or 'cancel'."""
    if (v or {}).get("strata_only") or r.get("strata_only"):
        tui.page([
            f"{r['repo']} is a Strata-engine model (strata-ple), NOT an LM Studio / llama.cpp chat model.",
            "LM Studio's llama.cpp runtime will reject it with: unknown model architecture: 'strata-ple'.",
            "",
            "Pick a standard GGUF repo instead (e.g. Unbound-GGUF, Heretic-v3-GGUF, or GSQ-RCO-GGUF).",
        ], title="Strata-only model")
        return "cancel"
    lms = find_lms_bin()
    hf_cli = shutil.which("hf") or shutil.which("huggingface-cli")
    rev = r.get("revision")
    cmd = _variant_command(r, v)
    quant = (v or {}).get("quant") or r.get("best_quant") or "?"
    size = (v or {}).get("size_gb", r.get("size_gb", 0.0))
    est = "~" if (v or r).get("size_source") == "est" else ("+" if (v or r).get("size_source") == "partial" else "")
    shards = int((v or {}).get("shards") or r.get("shards") or 1)
    files = f" ({shards} files)" if shards > 1 else ""
    extra_warn = ""
    if (v or r).get("incomplete_shards"):
        present = int((v or r).get("shards_present") or 1)
        extra_warn = f" [NOTE: repo only has shard {present}/{shards}; upstream shard 2 also required]"
    if not lms and not hf_cli:
        tui.page(["Neither LM Studio CLI ('lms') nor 'hf' CLI was found.", f"Download manually: {cmd}"], title="Download")
        return "cancel"
    msg = f"Download {r['repo']} [{quant}] - {size:.2f} GB{est}{files}? {free_disk_text()}{extra_warn}"
    owned = bool((v or r).get("installed"))
    if owned:
        msg = f"{r['repo']} [{quant}] is already installed. Download another copy anyway? {size:.2f} GB{files}. {free_disk_text()}"
    elif v is None and r.get("have_other_quant") or (v is not None and r.get("installed_status") and not owned):
        msg = (f"You already have this model ({r.get('installed_status')}). "
               f"Download {r['repo']} [{quant}] - {size:.2f} GB{est}{files} anyway? {free_disk_text()}")
    if not tui.confirm(msg, default=False):
        return "cancel"
    if hf_cli and rev and (shards > 1 or (v or {}).get("subfolder")):
        sub = (v or {}).get("subfolder") or ""
        pattern = f"{sub}/*.gguf" if sub else str((v or {}).get("file") or "*.gguf")
        dest_dir = str(model_storage_dir() / r["repo"])
        dl_cmd = [hf_cli, "download", r["repo"], "--revision", rev, "--include", pattern, "--local-dir", dest_dir]
    else:
        dl_cmd = [lms, *hf_search.lms_args(r["repo"], quant, (v or {}).get("file") or r.get("file"), revision=rev)]
    lms_progress(dl_cmd,
                 f"Downloading {r['repo']} [{quant}]",
                 success=f"✓ Downloaded {r['repo']} [{quant}] in {{elapsed}}s")
    _LOCAL_CACHE.pop("data", None)
    if shards > 1 or (v or r).get("fit") == hf_search.FIT_OFFLOAD:
        print()
        for ln in _llama_server_lines(r, v):
            print("  " + ln)
    tui.ask("Press Enter to continue...")
    return "done"


def _hf_detail(r: dict[str, Any]) -> str:
    """Model detail + quant picker. Returns 'back' or 'quit'."""
    variants = list(r.get("variants") or [])
    start = int(r.get("preselect_index") or 0)
    if start < 0 or start >= len(variants):
        start = 0
    while True:
        hw_note = free_disk_text()
        rev_note = f"  Revision: {r['revision']}" if r.get("revision") else None
        header = [
            r["repo"],
            f"  URL: {r['url']}",
            *([rev_note] if rev_note else []),
            f"  Params: {r.get('params_label', '?')} | context {hf_search.human_ctx(r.get('context_length'))}",
            f"  {hw_note}",
        ]
        if r.get("strata_only"):
            header.append("  WARNING: Strata-engine model (strata-ple) - NOT supported by LM Studio / llama.cpp.")
        if r.get("incomplete_shards"):
            header.append("  NOTE: This repo hosts shard 1 only; upstream shard 2 / PLE table is also required.")
        if r.get("installed_status"):
            header.append(f"  On disk: {r['installed_status']}  ({', '.join(r.get('installed_files') or [])})")
            if r.get("local_model_keys"):
                header.append(f"  LM Studio: {', '.join(r['local_model_keys'])}")
        else:
            header.append("  On disk: not downloaded")
        if r.get("installed"):
            header.append("  You already have this model on disk - no need to download it again.")
        elif r.get("have_other_quant"):
            header.append(f"  You already have this model in another quant ({', '.join(r.get('installed_quants') or [])}).")
        items: list[str] = []
        actions: list[tuple[str, Any]] = []
        for v in variants:
            items.append(variant_label(v))
            actions.append(("variant", v))
        if not variants:
            size = f"{r['size_gb']:.2f} GB" + ("~" if r.get("size_source") == "est" else "")
            items.append(f"Download {r.get('best_quant') or '?'}  {size}  needs ~{r.get('est_vram_gb', 0):.1f} GB  {r['fit']}")
            actions.append(("variant", None))
        if r.get("installed_status") and _lms_key_for(r):
            items.append(f"[u] Load {_lms_key_for(r)} in LM Studio")
            actions.append(("load", None))
        items.append("[l] Show llama-server command (for Hermes / RAM offload)")
        actions.append(("llama", None))
        items.append("[w] Wire this model into agents (Hermes, pi, ...)")
        actions.append(("wire", None))
        items.append("[b] Back to results")
        actions.append(("back", None))
        if variants:
            rec = next((v for v in variants if v.get("matched_include")), None) or next((v for v in variants if v.get("recommended")), variants[0])
            header.append(
                f"  {len(variants)} quantized version(s). Highlighted: {rec['quant']} - download {rec['size_gb']:.2f} GB"
                + (f" ({rec['shards']} files)" if (rec.get("shards") or 1) > 1 else "")
            )
        header.append("  Pick a quant and press Enter to download it (asks for confirmation first).")
        hints = "[↑/↓ j/k] move  [Enter] download / choose  [l] llama-server  [u] load  [w] wire  [b/Esc] back  [q] quit"
        action, idx = tui.choose(items, title="Model details - choose a quant", header=header, hints=hints,
                                 keys={"u": "load", "w": "wire", "l": "llama"}, start=start)
        if action == "quit":
            return "quit"
        if action == "back":
            return "back"
        if action == "select":
            start = idx
            kind, v = actions[idx]
        else:
            kind, v = action, None
        if kind == "back":
            return "back"
        if kind == "load":
            _load_local_model(r)
        elif kind == "llama":
            chosen_v = variants[start] if 0 <= start < len(variants) else (variants[0] if variants else None)
            tui.page(_llama_server_lines(r, chosen_v), title="llama-server command")
        elif kind == "wire":
            key = _lms_key_for(r)
            if not key:
                tui.page(["This model is not in LM Studio yet.",
                          "Download it first, then wire it into your agents.",
                          "", f"  {r['lms_command']}"], title="Wire into agents")
                continue
            wire_model_interactive(key, None)
        elif kind == "variant":
            _download_variant(r, v)


def _paste_hf_repo_interactive(args: argparse.Namespace, prefill: str | None = None) -> str:
    """Prompt for an HF repo, URL, or hf download command and open every GGUF variant directly."""
    raw = prefill
    if not raw:
        raw = tui.ask("Paste HF repo, URL, or hf download command: ")
    if not raw or not raw.strip():
        return "back"
    spec = hf_search.parse_hf_input(raw)
    if not spec:
        tui.page([
            f"Could not recognize a Hugging Face repo in: {raw.strip()}",
            "",
            "Accepted formats:",
            "  owner/repo",
            "  https://huggingface.co/owner/repo",
            "  https://huggingface.co/owner/repo/tree/v1.4",
            '  hf download owner/repo --revision v1.4 --include "IQ4_XS/*.gguf"',
        ], title="Paste Hugging Face model")
        return "back"
    hw, vram, ram = _hf_hardware(args)
    try:
        r = hf_search.inspect_repo(spec, vram_gb=vram, ram_gb=ram)
    except hf_search.HFError as e:
        tui.page([f"Could not load {spec['repo']}: {e}"], title="Paste Hugging Face model")
        return "back"
    annotate_variants(r, _local_models_cached(hw))
    return _hf_detail(r)


def cmd_models_paste(args: argparse.Namespace, raw: str | None = None) -> None:
    text = raw if raw is not None else " ".join(getattr(args, "spec", []) or []).strip()
    if not text:
        if _tui_ok():
            _paste_hf_repo_interactive(args)
            return
        raise SystemExit("Usage: studio models paste <owner/repo | https://huggingface.co/... | 'hf download ...'>")
    spec = hf_search.parse_hf_input(text)
    if not spec:
        raise SystemExit(f"Could not parse Hugging Face repo/URL/command: {text}")
    hw, vram, ram = _hf_hardware(args)
    try:
        r = hf_search.inspect_repo(spec, vram_gb=vram, ram_gb=ram)
    except hf_search.HFError as e:
        raise SystemExit(f"Hugging Face error: {e}") from e
    annotate_variants(r, _local_models_cached(hw))
    if getattr(args, "json", False):
        print(json.dumps({"hardware": {"vram_gb": vram, "ram_gb": ram, "gpu_name": (hw.get("gpu") or {}).get("name")}, "model": r}, indent=2))
        return
    if _tui_ok() and not os.environ.get("STUDIO_NO_PROMPT"):
        _hf_detail(r)
        return
    print(f"=== {r['repo']}" + (f" (revision: {r['revision']})" if r.get("revision") else "") + " ===")
    print(f"Hardware: {vram:g} GB VRAM, {ram:g} GB RAM | {free_disk_text()}")
    print(f"URL:      {r['url']}")
    if r.get("strata_only"):
        print("WARNING:  Strata-engine model (strata-ple) - NOT supported by LM Studio / llama.cpp.")
    if r.get("incomplete_shards"):
        print("NOTE:     Repo hosts shard 1 only; upstream shard 2 / PLE table is also required.")
    print(f"Variants: {len(r.get('variants') or [])} GGUF variant(s) (nothing hidden)")
    print()
    for i, v in enumerate(r.get("variants") or [], 1):
        print(f"  {i:>2}. {variant_label(v)}")
    print()
    print("Download example:")
    print("  " + r["lms_command"])


def _hf_browser(query: str | None, args: argparse.Namespace, initial: dict[str, Any] | None = None) -> None:
    show_all = bool(getattr(args, "all", False))
    installed_only = False
    data = initial
    limit = max(10, int(getattr(args, "limit", 10) or 10), 30)
    while True:
        if data is None:
            data = _hf_fetch(args, query, show_all, limit)
        rows = list(data.get("results") or [])
        if installed_only:
            rows = [r for r in rows if r.get("installed_status")]
        hw = data.get("hardware", {})
        title = f'Hugging Face search: "{query}"' if query else "Top Hugging Face GGUF models"
        if data.get("error"):
            title = "Curated catalog models (Hugging Face unavailable)"
        header = [
            f"Hardware: {hw.get('vram_gb', 0):g} GB VRAM, {hw.get('ram_gb', 0):g} GB RAM"
            + ("  | showing ALL (including too big)" if show_all else "")
            + ("  | only models you already have" if installed_only else ""),
        ]
        if data.get("error"):
            header.append(f"Hugging Face unavailable: {data['error']}")
        if data.get("hidden_too_big") and not show_all:
            header.append(f"{data['hidden_too_big']} model(s) too big for this hardware hidden ([a] shows them)")
        header.append("Yours: [INSTALLED] on disk  [LOADED] in memory  [HAVE <quant>] different quant on disk")
        keys = {"/": "search", "s": "search", "p": "paste", "h": "top", "a": "all", "i": "mine", "r": "refresh"}
        if not rows:
            # Empty state: explain why, and offer real recovery actions (never a fake model row).
            hidden = int(data.get("hidden_too_big") or 0)
            vram = float(hw.get("vram_gb", 0) or 0)
            what = f'"{query}"' if query else "the top Hugging Face list"
            if hidden > 0 and not show_all:
                reason = (f"No models matched within your {vram:g} GB VRAM budget - "
                          f"{hidden} larger model(s) matched {what} and are hidden.")
            elif installed_only:
                reason = f"No downloaded models matched {what}."
            elif query:
                reason = f'No GGUF models matched "{query}" on Hugging Face.'
            else:
                reason = "No GGUF models were found on Hugging Face for this hardware."
            items = []
            acts = []
            if hidden > 0 and not show_all:
                items.append("[a] Show all sizes (include too-big)")
                acts.append("all")
            if installed_only:
                items.append("[i] Show all models (not just downloaded)")
                acts.append("mine")
            items += ["[p] Paste HF repo / URL / hf download command", "[s] Search again", "[h] Browse top Hugging Face models for my hardware", "[b] Back"]
            acts += ["paste", "search", "top", "back"]
            header = header + ["", reason, ""]
            hints = "[↑/↓ j/k] move  [Enter] choose  [p] paste repo  [/] search  [a] all  [b/Esc] back  [q] quit"
            action, idx = tui.choose(items, title=title, header=header, hints=hints, keys=keys)
            if action == "select":
                action = acts[idx]
            if action in ("back", "quit"):
                return
            if action == "paste":
                if _paste_hf_repo_interactive(args) == "quit":
                    return
                continue
            if action == "search":
                q = tui.ask("Search HF (or paste owner/repo, URL, or hf download): ")
                if q and q.strip():
                    if hf_search.parse_hf_input(q.strip()):
                        if _paste_hf_repo_interactive(args, prefill=q.strip()) == "quit":
                            return
                    else:
                        query = q.strip()
                        data = None
                continue
            if action == "top":
                query = None
                installed_only = False
                data = None
                continue
            if action == "all":
                show_all = True
                data = None
                continue
            if action == "mine":
                installed_only = False
                continue
            if action == "refresh":
                data = None
            continue
        items = [_row_label(i, r) for i, r in enumerate(rows, 1)]
        hints = "[↑/↓ j/k] move  [Enter] details  [p] paste repo/URL  [/] search  [h] top  [a] all  [i] mine  [b/Esc] back  [q] quit"
        action, idx = tui.choose(
            items, title=title, header=header, hints=hints,
            keys=keys,
        )
        if action in ("back", "quit"):
            return
        if action == "select":
            if rows:
                if _hf_detail(rows[idx]) == "quit":
                    return
            continue
        if action == "paste":
            if _paste_hf_repo_interactive(args) == "quit":
                return
            continue
        if action == "search":
            q = tui.ask("Search HF (or paste owner/repo, URL, or hf download): ")
            if q and q.strip():
                if hf_search.parse_hf_input(q.strip()):
                    if _paste_hf_repo_interactive(args, prefill=q.strip()) == "quit":
                        return
                else:
                    query = q.strip()
                    data = None
            continue
        if action == "top":
            query = None
            data = None
            continue
        if action == "all":
            show_all = not show_all
            data = None
            continue
        if action == "mine":
            installed_only = not installed_only
            continue
        if action == "refresh":
            data = None
            continue


def _hf_pick_prompt(data: dict[str, Any]) -> None:
    rows = data.get("results") or []
    if not rows:
        return
    while True:
        try:
            choice = input("\nEnter a # for details + download command, or press Enter to go back: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not choice:
            return
        if not choice.isdigit() or not (1 <= int(choice) <= len(rows)):
            print(f"Please enter a number from 1 to {len(rows)}.")
            continue
        r = rows[int(choice) - 1]
        print()
        print("\n".join(_hf_detail_lines(r)))
        if r.get("installed"):
            print("  You already have this model on disk - no need to download it again.")
            continue
        lms = find_lms_bin()
        if not lms:
            continue
        try:
            ans = "y" if tui.confirm("  Download it now with LM Studio?", default=False) else "n"
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if ans in ("y", "yes"):
            lms_progress([lms, "get", r["url"], "--gguf"], f"Downloading {r['repo']}", success=f"✓ Downloaded {r['repo']} in {{elapsed}}s")


def cmd_models_hf(args: argparse.Namespace) -> None:
    _run_hf(args)


def cmd_models_search(args: argparse.Namespace) -> None:
    _run_hf(args)


def _verify_gguf_header(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"GGUF"


def _download_gguf(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _verify_gguf_header(dest):
        print(f"Already downloaded & verified: {dest}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("curl is required for resumable model downloads.")
    print(f"Downloading {dest.name} -> {dest}")
    rc = lms_progress([curl_bin, "-fSL", "-C", "-", "-o", str(part), url], f"Downloading {dest.name}", success=f"✓ Downloaded {dest.name} in {{elapsed}}s")
    if rc != 0:
        raise RuntimeError(f"Download failed for {dest.name} (exit {rc})")
    if not _verify_gguf_header(part):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file failed GGUF magic header verification: {dest.name}")
    part.replace(dest)
    print(f"Verified GGUF: {dest} ({dest.stat().st_size / 1e9:.2f} GB)")


# ---------------------------------------------------------------------------
# LM Studio per-model defaults: Flash Attention + quantized KV cache
# ---------------------------------------------------------------------------

KV_CACHE_TYPES = ("f16", "f32", "q8_0", "q4_0")


def _lmstudio_load_fields(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Load-config fields for a catalog model, in LM Studio's stored format.

    Catalog keys (both optional): "flash_attention": true/false, "kv_cache": "q8_0".
    Returns [] when the catalog entry opts into neither.
    """
    fields: list[dict[str, Any]] = []
    if model.get("flash_attention"):
        fields.append({"key": "llm.load.flashAttention", "value": "on"})
    kv = str(model.get("kv_cache") or "").strip().lower()
    if kv and kv in KV_CACHE_TYPES and kv not in ("f16", "f32"):
        fields.append({"key": "llm.load.llama.kCacheQuantizationType", "value": {"checked": True, "value": kv}})
        fields.append({"key": "llm.load.llama.vCacheQuantizationType", "value": {"checked": True, "value": kv}})
    if model.get("flash_attention"):
        # Quantized V cache requires Flash Attention in llama.cpp.
        fields.append({"key": "llm.load.llama.flashAttention", "value": True})
    return fields


def _merge_lmstudio_model_config(
    existing: dict[str, Any], fields: list[dict[str, Any]]
) -> dict[str, Any]:
    """Overlay load fields onto an existing per-model config, preserving every other key."""
    cfg = json.loads(json.dumps(existing)) if isinstance(existing, dict) and existing else {}
    cfg.setdefault("preset", "")
    op = cfg.setdefault("operation", {})
    if isinstance(op, dict):
        op.setdefault("fields", [])
    load = cfg.setdefault("load", {})
    if not isinstance(load, dict):
        load = {}
        cfg["load"] = load
    cur = load.get("fields")
    if not isinstance(cur, list):
        cur = []
    by_key = {f.get("key"): i for i, f in enumerate(cur) if isinstance(f, dict)}
    for f in fields:
        if f["key"] in by_key:
            cur[by_key[f["key"]]] = json.loads(json.dumps(f))
        else:
            by_key[f["key"]] = len(cur)
            cur.append(json.loads(json.dumps(f)))
    load["fields"] = cur
    return cfg


def _plan_lmstudio_model_configs(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = get_lmstudio_model_config_dir()
    plan: list[dict[str, Any]] = []
    for m in models:
        fields = _lmstudio_load_fields(m)
        if not fields:
            continue
        path = base / m["repo"] / f"{m['filename']}.json"
        existing: dict[str, Any] = {}
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        merged = _merge_lmstudio_model_config(existing, fields)
        plan.append(
            {
                "model": m,
                "path": path,
                "existed": path.is_file(),
                "merged": merged,
                "changed": merged != existing,
                "summary": ", ".join(
                    f"{f['key'].split('llm.load.', 1)[-1]}="
                    + (f["value"]["value"] if isinstance(f["value"], dict) else str(f["value"]).lower())
                    for f in fields
                ),
            }
        )
    return plan


# ---------------------------------------------------------------------------
# pi auto-compaction settings
# ---------------------------------------------------------------------------

PI_COMPACTION_RESERVE = 8192
PI_COMPACTION_KEEP_RECENT = 4000


def _compaction_values_for_window(window: int) -> tuple[int, int]:
    """(reserveTokens, keepRecentTokens) sized so compaction fires well before the window fills.

    pi auto-compacts at contextWindow - reserveTokens, and can only summarize history older
    than keepRecentTokens. With pi's default keepRecentTokens (20000) a <=16K-20K window has
    nothing it may summarize, so compaction is skipped and replies get squeezed to 1 token.
    """
    window = int(window or 0)
    if window <= 0:
        return PI_COMPACTION_RESERVE, PI_COMPACTION_KEEP_RECENT
    reserve = min(PI_COMPACTION_RESERVE, max(2048, window // 2))
    keep = min(PI_COMPACTION_KEEP_RECENT, max(1024, window // 4))
    return reserve, keep


def _pi_provider_windows(pi_models: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    providers = pi_models.get("providers", {}) if isinstance(pi_models, dict) else {}
    lm = providers.get("lmstudio", {}) if isinstance(providers, dict) else {}
    for entry in lm.get("models", []) if isinstance(lm, dict) else []:
        if isinstance(entry, dict) and entry.get("id") and entry.get("contextWindow"):
            try:
                out[str(entry["id"])] = int(entry["contextWindow"])
            except Exception:
                pass
    return out


def _build_pi_settings_merged(
    existing: dict[str, Any],
    selected_models: list[dict[str, Any]],
    merged_pi_models: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    merged = json.loads(json.dumps(existing)) if isinstance(existing, dict) and existing else {}
    comp = merged.setdefault("compaction", {})
    if not isinstance(comp, dict):
        comp = {}
        merged["compaction"] = comp

    windows = _pi_provider_windows(merged_pi_models)
    for m in selected_models:
        windows[m["id"]] = int(m["context_window"])

    all_windows = list(windows.values()) or [0]
    smallest = min(all_windows)
    reserve, keep = _compaction_values_for_window(smallest)

    changes: list[str] = []
    if len(set(all_windows)) > 1:
        # Mixed window sizes: global values sized for the smallest window would make large
        # windows compact far too early, so keep/raise global values and tune each model.
        g_reserve = max(int(comp.get("reserveTokens") or 0), PI_COMPACTION_RESERVE)
        g_keep = max(int(comp.get("keepRecentTokens") or 0), PI_COMPACTION_KEEP_RECENT)
    else:
        g_reserve, g_keep = reserve, keep
    for key, val in (("enabled", True), ("reserveTokens", g_reserve), ("keepRecentTokens", g_keep)):
        if comp.get(key) != val:
            changes.append(f"compaction.{key}: {comp.get(key, '<unset>')} -> {val}")
        comp[key] = val

    overrides = comp.get("modelOverrides")
    if len(set(all_windows)) > 1 or isinstance(overrides, dict):
        if not isinstance(overrides, dict):
            overrides = {}
            comp["modelOverrides"] = overrides
        for mid, window in sorted(windows.items()):
            r, k = _compaction_values_for_window(window)
            okey = f"lmstudio/{mid}"
            cur = overrides.get(okey) if isinstance(overrides.get(okey), dict) else {}
            new = dict(cur)
            new["reserveTokens"] = r
            new["keepRecentTokens"] = k
            if new != cur or okey not in overrides:
                changes.append(
                    f"compaction.modelOverrides[{okey}] (window {window}): reserveTokens={r}, keepRecentTokens={k}"
                )
            overrides[okey] = new
    if not changes:
        changes.append("already up to date")
    return merged, changes


def _symlink_into_lmstudio(repo_storage_dir: Path, lms_models_dir: Path, repo: str) -> str:
    target_link = lms_models_dir / repo
    if target_link.exists() and repo_storage_dir.resolve() == target_link.resolve():
        return f"same-dir ({target_link})"
    target_link.parent.mkdir(parents=True, exist_ok=True)
    if target_link.is_symlink():
        if target_link.resolve() == repo_storage_dir.resolve():
            return f"unchanged symlink ({target_link} -> {repo_storage_dir})"
        target_link.unlink()
    elif target_link.exists():
        return f"kept existing directory ({target_link})"
    target_link.symlink_to(repo_storage_dir)
    return f"linked ({target_link} -> {repo_storage_dir})"


def _build_pi_models_merged(
    existing: dict[str, Any], selected_models: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[str]]:
    merged = json.loads(json.dumps(existing)) if existing else {}
    providers = merged.setdefault("providers", {})
    lm = providers.setdefault("lmstudio", {})
    lm.setdefault("baseUrl", get_lmstudio_base_url())
    lm.setdefault("api", "openai-completions")
    lm.setdefault("apiKey", "lm-studio")
    models_list: list[dict[str, Any]] = lm.setdefault("models", [])

    by_id = {m.get("id"): idx for idx, m in enumerate(models_list) if isinstance(m, dict) and m.get("id")}
    changes: list[str] = []
    seen_ids: set[str] = set()

    for m in selected_models:
        mid = m["id"]
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        entry = {
            "id": mid,
            "name": m["name"],
            "reasoning": bool(m["reasoning"]),
            "input": ["text"],
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": int(m["context_window"]),
            "maxTokens": int(m["max_tokens"]),
        }
        if mid in by_id:
            models_list[by_id[mid]] = entry
            changes.append(
                f"update {mid} (ctx={entry['contextWindow']}, maxTokens={entry['maxTokens']}, reasoning={entry['reasoning']})"
            )
        else:
            models_list.append(entry)
            changes.append(
                f"add    {mid} (ctx={entry['contextWindow']}, maxTokens={entry['maxTokens']}, reasoning={entry['reasoning']})"
            )

    return merged, changes


def _build_routing_config(
    existing: dict[str, Any],
    tier_id: str,
    storage_dir: Path,
    selected_by_role: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(existing)) if existing else {}
    cfg["version"] = 1
    cfg["tier"] = tier_id
    cfg["storage_dir"] = str(storage_dir)
    cfg["updated_at"] = datetime.now().isoformat(timespec="seconds")
    roles = cfg.setdefault("roles", {})
    for role, m in selected_by_role.items():
        roles[role] = {
            "model_id": m["id"],
            "lms_key": f"{m['repo']}/{m['filename']}",
            "name": m["name"],
            "repo": m["repo"],
            "filename": m["filename"],
            "context_length": int(m["context_window"]),
            "max_tokens": int(m["max_tokens"]),
            "reasoning": bool(m["reasoning"]),
            "default_thinking": m["default_thinking"],
            "path": str(storage_dir / m["repo"] / m["filename"]),
        }
    return cfg


def _pick_storage_dir_interactive(hw: dict[str, Any]) -> Path:
    suggested = hw["suggested_storage_dir"]
    if not sys.stdin.isatty():
        return Path(suggested).expanduser()

    options = [suggested]
    for d in hw["storage_drives"]:
        cand = str(Path(d["mount"]) / "AI" / "lmstudio-models") if not d["is_home"] else str(get_lmstudio_models_dir())
        if cand not in options:
            options.append(cand)

    if tui.interactive_enabled():
        action, idx = tui.choose(options + ["Custom path...", "[b] Back"], title="Choose storage folder for GGUF models")
        if action != "select" or idx == len(options) + 1:
            return Path(suggested).expanduser()
        if idx < len(options):
            return Path(options[idx]).expanduser()
        picked = tui.ask("Model folder: ") or ""
        return Path(picked.strip() or suggested).expanduser()

    if shutil.which("gum"):
        try:
            picked = subprocess.check_output(
                ["gum", "choose", "--header", "Choose storage folder for GGUF models:", *options, "Custom path..."],
                text=True,
            ).strip()
            if picked == "Custom path...":
                picked = subprocess.check_output(
                    ["gum", "input", "--placeholder", suggested, "--prompt", "Model folder: "],
                    text=True,
                ).strip()
            if picked:
                return Path(picked).expanduser()
        except Exception:
            pass

    print("Available storage targets:")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    ans = input(f"Choose target [1] or enter path (default: {suggested}): ").strip()
    if not ans:
        return Path(suggested).expanduser()
    if ans.isdigit() and 1 <= int(ans) <= len(options):
        return Path(options[int(ans) - 1]).expanduser()
    return Path(ans).expanduser()


def cmd_models_setup(args: argparse.Namespace) -> None:
    rec = build_recommendation(vram_override_gb=args.vram_gb, ram_override_gb=args.ram_gb)
    hw = rec["hardware"]
    role_recs = rec["recommendations"]

    if args.role == "all":
        selected_by_role = dict(role_recs)
    else:
        if args.role not in role_recs:
            available = ", ".join(role_recs.keys())
            raise SystemExit(f"Role '{args.role}' is not defined for tier {rec['tier']['id']}. Available: {available}")
        selected_by_role = {args.role: role_recs[args.role]}

    if args.dir:
        storage_dir = Path(args.dir).expanduser()
    elif args.yes or args.dry_run:
        storage_dir = Path(hw["suggested_storage_dir"]).expanduser()
    else:
        storage_dir = _pick_storage_dir_interactive(hw)

    lms_models_dir = get_lmstudio_models_dir()
    pi_models_path = get_pi_models_json()
    routing_path = get_routing_config_path()

    check_path = storage_dir
    while not check_path.exists() and check_path != check_path.parent:
        check_path = check_path.parent
    free_gb = round(shutil.disk_usage(check_path).free / 1e9, 2) if check_path.exists() else 0.0

    unique_models: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    needed_gb = 0.0
    for m in selected_by_role.values():
        if m["filename"] not in seen_files:
            seen_files.add(m["filename"])
            unique_models.append(m)
            dest = storage_dir / m["repo"] / m["filename"]
            if not _verify_gguf_header(dest):
                needed_gb += float(m["size_gb"])

    existing_pi: dict[str, Any] = {}
    if pi_models_path.is_file():
        try:
            existing_pi = json.loads(pi_models_path.read_text(encoding="utf-8"))
        except Exception:
            existing_pi = {}
    merged_pi, pi_changes = _build_pi_models_merged(existing_pi, unique_models)

    existing_routing: dict[str, Any] = {}
    if routing_path.is_file():
        try:
            existing_routing = json.loads(routing_path.read_text(encoding="utf-8"))
        except Exception:
            existing_routing = {}
    new_routing = _build_routing_config(existing_routing, rec["tier"]["id"], storage_dir, selected_by_role)

    lms_cfg_plan = _plan_lmstudio_model_configs(unique_models)

    pi_settings_path = get_pi_settings_json()
    existing_settings: dict[str, Any] = {}
    if pi_settings_path.is_file():
        try:
            existing_settings = json.loads(pi_settings_path.read_text(encoding="utf-8"))
        except Exception:
            existing_settings = {}
    merged_settings, settings_changes = _build_pi_settings_merged(existing_settings, unique_models, merged_pi)

    print(f"=== Local AI Studio — Model Setup {'(DRY RUN)' if args.dry_run else ''} ===")
    print(f"Tier:              {rec['tier']['label']}")
    print(f"Storage folder:    {storage_dir} ({free_gb:.1f} GB free, {needed_gb:.2f} GB needed)")
    print(f"LM Studio dir:     {lms_models_dir}")
    print(f"pi models.json:    {pi_models_path}")
    print(f"Routing config:    {routing_path}")
    print(f"pi settings.json:  {pi_settings_path}")
    print(f"LM Studio defaults: {get_lmstudio_model_config_dir()}")
    print()

    print("1. Downloads:")
    for m in unique_models:
        dest = storage_dir / m["repo"] / m["filename"]
        status = "already present" if _verify_gguf_header(dest) else f"download {m['size_gb']:.2f} GB"
        print(f"   - {m['name']} ({status})")
        print(f"     URL:  {m['url']}")
        print(f"     Dest: {dest}")

    print("\n2. LM Studio symlinks:")
    seen_repos: set[str] = set()
    for m in unique_models:
        if m["repo"] in seen_repos:
            continue
        seen_repos.add(m["repo"])
        src_repo = storage_dir / m["repo"]
        dst_link = lms_models_dir / m["repo"]
        print(f"   - {dst_link} -> {src_repo}")

    print("\n3. pi models.json merge (preserves existing providers & unrelated models):")
    for ch in pi_changes:
        print(f"   - {ch}")

    print("\n4. Role routing config:")
    for role, info in new_routing["roles"].items():
        if role in selected_by_role:
            print(
                f"   - {role:<5} -> {info['model_id']} "
                f"(ctx={info['context_length']}, maxTokens={info['max_tokens']}, thinking={info['default_thinking']})"
            )

    print("\n5. LM Studio per-model load defaults (Flash Attention + quantized KV cache; other keys preserved):")
    if lms_cfg_plan:
        for item in lms_cfg_plan:
            state = "unchanged" if not item["changed"] else ("update" if item["existed"] else "create")
            print(f"   - {state:<9} {item['path']}")
            print(f"     {item['summary']}")
    else:
        print("   - (no selected model requests Flash Attention or a quantized KV cache)")

    print("\n6. pi settings.json compaction (preserves unrelated settings):")
    for ch in settings_changes:
        print(f"   - {ch}")

    if free_gb < needed_gb + 2.0:
        msg = f"Warning: low disk space at {storage_dir} ({free_gb:.1f} GB free vs {needed_gb:.2f} GB needed)."
        print(f"\n{msg}", file=sys.stderr)
        if not args.dry_run and free_gb < needed_gb:
            raise SystemExit("Aborting: insufficient free disk space.")

    if args.dry_run:
        print("\nDry run complete — no files were downloaded or modified.")
        return

    if not args.yes and sys.stdin.isatty():
        confirm = "y" if tui.confirm("Proceed with download and integration?", default=False) else "n"
        if confirm not in ("y", "yes"):
            print("Cancelled.")
            return

    for m in unique_models:
        dest = storage_dir / m["repo"] / m["filename"]
        _download_gguf(m["url"], dest)

    seen_repos.clear()
    for m in unique_models:
        if m["repo"] in seen_repos:
            continue
        seen_repos.add(m["repo"])
        res = _symlink_into_lmstudio(storage_dir / m["repo"], lms_models_dir, m["repo"])
        print(f"LM Studio link: {res}")

    pi_models_path.parent.mkdir(parents=True, exist_ok=True)
    if pi_models_path.is_file():
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        bak = pi_models_path.with_name(f"{pi_models_path.name}.bak-{ts}")
        shutil.copy2(pi_models_path, bak)
        print(f"Backed up {pi_models_path} -> {bak}")
    pi_models_path.write_text(json.dumps(merged_pi, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {pi_models_path}")

    routing_path.parent.mkdir(parents=True, exist_ok=True)
    routing_path.write_text(json.dumps(new_routing, indent=2) + "\n", encoding="utf-8")
    print(f"Saved routing config: {routing_path}")
    for item in lms_cfg_plan:
        if not item["changed"]:
            continue
        item["path"].parent.mkdir(parents=True, exist_ok=True)
        item["path"].write_text(json.dumps(item["merged"], indent=2) + "\n", encoding="utf-8")
        print(f"{'Updated' if item['existed'] else 'Created'} LM Studio model defaults: {item['path']}")

    if merged_settings != existing_settings or not pi_settings_path.is_file():
        pi_settings_path.parent.mkdir(parents=True, exist_ok=True)
        if pi_settings_path.is_file():
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            bak = pi_settings_path.with_name(f"{pi_settings_path.name}.bak-{ts}")
            shutil.copy2(pi_settings_path, bak)
            print(f"Backed up {pi_settings_path} -> {bak}")
        pi_settings_path.write_text(json.dumps(merged_settings, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {pi_settings_path}")
    else:
        print(f"pi compaction settings already up to date: {pi_settings_path}")
    print("\nSetup complete. Open 6. Switch coding model to load and wire a model.")


def _load_routing_config() -> dict[str, Any]:
    path = get_routing_config_path()
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _get_loaded_lms_models() -> list[dict[str, Any]]:
    lms_bin = find_lms_bin()
    if lms_bin:
        try:
            proc = subprocess.run([lms_bin, "ps", "--json"], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and proc.stdout.strip():
                items = json.loads(proc.stdout)
                if isinstance(items, list):
                    return [m for m in items if m.get("type", "llm") == "llm"]
        except Exception:
            pass
    try:
        url = f"{get_lmstudio_base_url()}/models"
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [{"identifier": m.get("id", ""), "modelKey": m.get("id", "")} for m in data.get("data", [])]
    except Exception:
        return []


def _classify_task_role(task: str, available_roles: dict[str, Any]) -> str:
    text = task.lower()
    agent_kw = ("godot", "refactor", "build", "game", "agent", "multi-file", "scaffold", "architecture", "scene", "project")
    fast_kw = ("quick", "fast", "chat", "design", "brainstorm", "idea", "ideas", "summary", "short", "rename")
    heavy_kw = ("heavy", "deep", "audit", "complex", "security", "math")

    if any(k in text for k in heavy_kw) and "heavy" in available_roles:
        return "heavy"
    if any(k in text for k in agent_kw) and "agent" in available_roles:
        return "agent"
    if any(k in text for k in fast_kw) and "fast" in available_roles:
        return "fast"
    if "code" in available_roles:
        return "code"
    return next(iter(available_roles.keys()), "agent")


def _resolve_target_model(target: str, routing: dict[str, Any]) -> dict[str, Any]:
    roles = routing.get("roles", {})
    if target in roles:
        info = dict(roles[target])
        info["role"] = target
        return info
    for role, info in roles.items():
        if info.get("model_id") == target or info.get("lms_key") == target:
            out = dict(info)
            out["role"] = role
            return out
    hit = installed_models.resolve_local_model(target)
    if hit and hit.get("model_key"):
        key = hit["model_key"]
        return {
            "role": "custom",
            "model_id": key,
            "lms_key": key,
            "name": hit.get("display_name") or key,
            "context_length": int(os.environ.get("STUDIO_LLM_CTX", "32768")),
            "default_thinking": os.environ.get("STUDIO_PI_THINKING", "low"),
            "reasoning": True,
        }
    if target.lower() in ("agent", "code", "fast", "heavy"):
        try:
            rec = build_recommendation()
            info = (rec.get("recommendations") or {}).get(target.lower())
        except Exception:
            info = None
        if info:
            cand = info.get("id")
            hit2 = installed_models.resolve_local_model(cand) if cand else None
            if hit2 and hit2.get("model_key"):
                key = hit2["model_key"]
                return {
                    "role": target.lower(),
                    "model_id": key,
                    "lms_key": key,
                    "name": info.get("name") or key,
                    "context_length": info.get("context_window") or int(os.environ.get("STUDIO_LLM_CTX", "32768")),
                    "default_thinking": info.get("default_thinking") or "low",
                    "reasoning": True,
                }
        return {
            "role": target.lower(),
            "model_id": target,
            "lms_key": target,
            "name": target,
            "unresolved_role": True,
            "context_length": int(os.environ.get("STUDIO_LLM_CTX", "32768")),
            "default_thinking": "low",
            "reasoning": True,
        }
    return {
        "role": "custom",
        "model_id": target,
        "lms_key": target,
        "name": target,
        "context_length": int(os.environ.get("STUDIO_LLM_CTX", "32768")),
        "default_thinking": os.environ.get("STUDIO_PI_THINKING", "low"),
        "reasoning": True,
    }


def _llm_parallel() -> str:
    """Concurrent prediction slots for lms load. Default 1 keeps KV-cache VRAM small on constrained GPUs."""
    return (os.environ.get("STUDIO_LLM_PARALLEL", "1") or "1").strip()


def _free_comfy_vram_for_llm() -> None:
    """Ask a running ComfyUI to unload its models and free VRAM before LM Studio loads an LLM.

    Silently does nothing when ComfyUI is not running or not reachable.
    """
    comfy_url = (
        os.environ.get("COMFY_URL") or os.environ.get("STUDIO_COMFY_URL") or "http://127.0.0.1:8188"
    ).rstrip("/")
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{comfy_url}/free",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                print("Freed ComfyUI VRAM before switching the LM Studio model.")
    except Exception:
        pass


def _switch_to_model(target_info: dict[str, Any], dry_run: bool = False) -> None:
    loaded = _get_loaded_lms_models()
    want_id = target_info["model_id"]
    want_key = target_info.get("lms_key") or want_id
    ctx = str(target_info.get("context_length") or 32768)
    parallel = _llm_parallel()

    reload_reason = ""
    for m in loaded:
        cur_id = str(m.get("identifier") or "")
        cur_key = str(m.get("modelKey") or "")
        if want_id and (want_id == cur_id or want_id in cur_key or want_key == cur_key):
            loaded_ctx = m.get("contextLength")
            try:
                loaded_ctx_int = int(loaded_ctx) if loaded_ctx is not None else None
            except (TypeError, ValueError):
                loaded_ctx_int = None
            if loaded_ctx_int is None or loaded_ctx_int == int(ctx):
                print(f"Already loaded in LM Studio: {cur_id or cur_key} (ctx {loaded_ctx_int or '?'})")
                return
            reload_reason = (
                f"{cur_id or cur_key} is loaded with context {loaded_ctx_int}, "
                f"but {ctx} was requested; reloading"
            )
            print(reload_reason + (" (dry-run)" if dry_run else "") + ".")
            break

    missing = bool(target_info.get("unresolved_role")) or (
        installed_models.resolve_local_model(want_key) is None
        and installed_models.resolve_local_model(want_id) is None
    )
    if missing:
        _missing_model_recovery(target_info, dry_run=dry_run)
        return

    hit = installed_models.resolve_local_model(want_key) or installed_models.resolve_local_model(want_id)
    if hit and hit.get("model_key"):
        want_key = hit["model_key"]

    if dry_run:
        verb = "reload" if reload_reason else "load"
        print(f"[dry-run] Would {verb} {want_key} (id={want_id}, --gpu max --context-length {ctx} --parallel {parallel})")
        return

    lms_bin = find_lms_bin()
    if not lms_bin:
        raise SystemExit("LM Studio CLI ('lms') not found. Install LM Studio or add ~/.lmstudio/bin to PATH.")

    _free_comfy_vram_for_llm()

    prev_saved = False
    if loaded:
        state_path = get_prev_model_state_path()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        prev_entries = []
        for m in loaded:
            key = m.get("modelKey") or m.get("identifier")
            if key:
                prev_entries.append(
                    {
                        "key": key,
                        "identifier": m.get("identifier") or key,
                        "context_length": int(m.get("contextLength") or os.environ.get("STUDIO_LLM_CTX", "32768")),
                    }
                )
        if prev_entries:
            state_path.write_text(json.dumps(prev_entries, indent=2) + "\n", encoding="utf-8")
            prev_saved = True
        lms_progress([lms_bin, "unload", "--all"], "Unloading current model", success="✓ Unloaded current model")

    cmd = [lms_bin, "load", want_key, "--gpu", "max", "--context-length", ctx, "--parallel", parallel, "--yes"]
    if want_id and want_id != want_key:
        cmd.extend(["--identifier", want_id])
    label = f"Loading {target_info.get('name', want_id)}"
    rc = lms_progress(cmd, label, success=f"✓ Loaded {want_key} in {{elapsed}}s")
    if rc != 0 and want_key != want_id:
        rc = lms_progress(
            [lms_bin, "load", want_id, "--gpu", "max", "--context-length", ctx, "--parallel", parallel, "--yes"],
            f"Loading {want_id}",
            success=f"✓ Loaded {want_id} in {{elapsed}}s",
        )
    if rc != 0:
        if prev_saved:
            state_path = get_prev_model_state_path()
            try:
                prev = json.loads(state_path.read_text(encoding="utf-8"))
            except Exception:
                prev = []
            for item in prev:
                key = item.get("key")
                if not key:
                    continue
                ctx_prev = str(item.get("context_length") or os.environ.get("STUDIO_LLM_CTX", "32768"))
                print(f"Load failed. Restoring previously loaded model {key}...")
                lms_progress(
                    [lms_bin, "load", key, "--context-length", ctx_prev, "--yes"],
                    f"Restoring {key}",
                    success=f"✓ Loaded {key} in {{elapsed}}s",
                )
        show_load_failure(want_key)
        raise SystemExit(f"Failed to load model {want_key}.")

    print(f"Active model: {want_id} (ctx {ctx})")
    if prev_saved:
        print("Another model was previously loaded. Use Restore previous model on the switch screen to bring it back.")



_LAST_LMS_LINES: list[str] = []


def lms_progress(cmd: list[str], label: str, success: str | None = None) -> int:
    """Run an lms command with the shared single-line progress display."""
    global _LAST_LMS_LINES
    rc, lines = tui.run_with_progress(cmd, label, success=success)
    _LAST_LMS_LINES = list(lines)
    if rc != 0 and "load" in cmd and "--gpu" in cmd:
        blob = "\n".join(lines).lower()
        memory = any(w in blob for w in ("out of memory", "not enough memory", "insufficient memory", "failed to allocate", "unable to allocate", "cuda error", "cuda0"))
        if memory:
            retry = []
            skip = False
            for i, part in enumerate(cmd):
                if skip:
                    skip = False
                    continue
                if part == "--gpu":
                    skip = True
                    continue
                retry.append(part)
            print("Retrying with LM Studio's automatic GPU offload instead of full GPU offload...")
            rc, lines = tui.run_with_progress(retry, label, success=success)
            _LAST_LMS_LINES = list(lines)
    return rc


def show_load_failure(key: str) -> None:
    lines = tui.summarize_failure(_LAST_LMS_LINES)
    note = tui.failure_explanation(_LAST_LMS_LINES)
    body = [f"Could not load {key}.", ""] + lines
    if note:
        body += ["", note]
    body += ["", "The model that was already loaded was left as it was, unless this load unloaded it first."]
    try:
        interactive = tui.interactive_enabled()
    except Exception:
        interactive = False
    if not interactive:
        for ln in body:
            print(ln)
        return
    tui.page(body, title="Load failed")
    rows = [r for r in installed_models.local_llm_rows() if r["key"] != key and not str(r.get("architecture") or "").lower().startswith("strata")]
    if not rows:
        return
    items = [installed_models.format_model_row(r) for r in rows]
    items.append("[b] Back")
    action, idx = tui.choose(
        items,
        title="Pick another installed model",
        header=[f"{key} could not be loaded in LM Studio.", "Choose a supported installed model:"],
    )
    if action == "select" and 0 <= idx < len(rows):
        _model_actions(rows[idx])


def _agent_users(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Detected agents plus, for each local model key, the agents configured to use it."""
    agents = agent_sync.detect_agents()
    local = installed_models.scan_local_models()
    users: dict[str, list[str]] = {}
    for a in agents:
        cur = a.get("current_model") or ""
        parts = [x.strip() for x in cur.split(",") if x.strip()]
        matched = []
        missing = []
        for part in parts:
            hit = installed_models.resolve_local_model(part, local)
            if hit and hit.get("model_key"):
                matched.append(hit["model_key"])
                users.setdefault(hit["model_key"], [])
                if a["name"] not in users[hit["model_key"]]:
                    users[hit["model_key"]].append(a["name"])
            else:
                missing.append(part)
        a["_matched"] = matched
        a["_missing"] = missing
    return agents, users


def _loaded_header(rows: list[dict[str, Any]]) -> str:
    loaded = [r for r in rows if r.get("loaded")]
    if not loaded:
        return "Loaded: (none)"
    bits = []
    for r in loaded:
        size = f", {r['size_gb']:.2f} GB" if r.get("size_gb") else ""
        bits.append(f"{r['key']} ({r.get('quant') or '?'}{size})")
    return "Loaded: " + "; ".join(bits)


def _agent_table(agents: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[str]:
    loaded_keys = {r["key"] for r in rows if r.get("loaded")}
    lines = ["Agents"]
    for a in agents:
        mode = "auto-wire" if a.get("mode") == "auto" else "snippet"
        cur = a.get("current_model") or "-"
        flag = ""
        if a.get("_missing"):
            flag = "  ! not found locally"
        elif a.get("_matched") and not any(k in loaded_keys for k in a["_matched"]):
            flag = "  ! not loaded"
        archs = {r["key"]: str(r.get("architecture") or "") for r in rows}
        if any(archs.get(k, "").lower().startswith("strata") for k in a.get("_matched") or []):
            flag += "  ! needs Strata engine"
        lines.append(f"  {a['id']:<9} {a['name']:<22} {mode:<9} {cur}{flag}")
    return lines


def _pick_local_model(title: str, note: str | None = None) -> dict[str, Any] | None:
    rows = installed_models.local_llm_rows()
    if not rows:
        return None
    agents, users = _agent_users(rows)
    items = [installed_models.format_model_row(r, users.get(r["key"])) for r in rows]
    items.append("[b] Back")
    header = [_loaded_header(rows)]
    if note:
        header.append(note)
    action, idx = tui.choose(items, title=title, header=header,
                             hints="[↑/↓] move  [Enter] select  [b/Esc] back")
    if action != "select" or idx >= len(rows):
        return None
    return rows[idx]


def _show_model_details(row: dict[str, Any], users: list[str]) -> None:
    size = f"{row['size_gb']:.2f} GB" if row.get("size_gb") else "?"
    lines = [
        f"Model:   {row['key']}",
        f"Name:    {row.get('display_name') or row['key']}",
        f"Quant:   {row.get('quant') or '?'}",
        f"Size:    {size}",
        f"Params:  {row.get('params') or '?'}",
        f"Kind:    {row.get('kind') or 'llm'}",
        f"Loaded:  {'yes' if row.get('loaded') else 'no'}",
        f"Agents:  {', '.join(users) if users else '-'}",
        f"File:    {row.get('path') or row.get('filename') or '-'}",
        "",
        "Copyable command:",
        f"  lms load {row['key']} --gpu max --yes",
    ]
    tui.page(lines, title=f"Model details - {row['key']}")


def _load_key(key: str, reload: bool = False) -> None:
    lms = find_lms_bin()
    if not lms:
        tui.page(["LM Studio CLI ('lms') was not found.", "Install LM Studio, then open this screen again."], title="Load model")
        return
    verb = "Reload" if reload else "Load"
    if not tui.confirm(f"{verb} '{key}' in LM Studio?", default=True):
        return
    if reload:
        lms_progress([lms, "unload", key], f"Unloading {key}", success=f"✓ Unloaded {key}")
    _free_comfy_vram_for_llm()
    rc = lms_progress(
        [lms, "load", key, "--gpu", "max", "--yes"],
        f"Loading {key}",
        success=f"✓ Loaded {key} in {{elapsed}}s",
    )
    if rc != 0:
        show_load_failure(key)
        return
    tui.ask("Press Enter to continue...")


def _unload_key(key: str) -> None:
    lms = find_lms_bin()
    if not lms:
        tui.page(["LM Studio CLI ('lms') was not found."], title="Unload model")
        return
    if not tui.confirm(f"Unload '{key}' from LM Studio?", default=False):
        return
    lms_progress([lms, "unload", key], f"Unloading {key}", success=f"✓ Unloaded {key} in {{elapsed}}s")
    tui.ask("Press Enter to continue...")


def _wire_chosen_model(row: dict[str, Any], load_first: bool = False) -> None:
    if load_first and not row.get("loaded"):
        _load_key(row["key"])
    wire_model_interactive(row["key"])


def _model_actions(row: dict[str, Any]) -> None:
    while True:
        rows = installed_models.local_llm_rows()
        fresh = next((r for r in rows if r["key"] == row["key"]), row)
        row = fresh
        _agents, users = _agent_users(rows)
        if row.get("loaded"):
            load_label = f"Reload {row['key']} in LM Studio"
        else:
            load_label = f"Load {row['key']} in LM Studio"
        items = [load_label]
        if row.get("loaded"):
            items.append(f"Unload {row['key']}")
        items += [
            "Load + wire into agent(s)",
            "Wire into agent(s) only",
            "Show model details",
            "[b] Back",
        ]
        header = [
            installed_models.format_model_row(row, users.get(row["key"])),
            _loaded_header(rows),
        ]
        action, idx = tui.choose(items, title=f"Model: {row['key']}", header=header)
        if action != "select" or items[idx].startswith("[b]"):
            return
        choice = items[idx]
        if choice.startswith("Load + wire"):
            _wire_chosen_model(row, load_first=True)
        elif choice.startswith("Wire"):
            _wire_chosen_model(row, load_first=False)
        elif choice.startswith("Show"):
            _show_model_details(row, users.get(row["key"]) or [])
        elif choice.startswith("Unload"):
            _unload_key(row["key"])
        elif choice.startswith("Reload") or choice.startswith("Load "):
            _load_key(row["key"], reload=choice.startswith("Reload"))


def _wire_agent_first() -> None:
    agents, _users = _agent_users(installed_models.local_llm_rows())
    labels = []
    for a in agents:
        cur = f"  (current: {a['current_model']})" if a.get("current_model") else ""
        mode = "auto-wire" if a.get("mode") == "auto" else "snippet"
        labels.append(f"{a['name']} [{mode}]{cur}")
    labels.append("[b] Back")
    action, idx = tui.choose(labels, title="Wire a model into which agent?")
    if action != "select" or idx >= len(agents):
        return
    agent = agents[idx]
    note = None
    if agent.get("_missing"):
        old = ", ".join(agent["_missing"])
        note = f"{agent['name']} is currently set to \"{old}\", which was not found in LM Studio. Pick an installed model below:"
    elif agent.get("current_model"):
        note = f"{agent['name']} is currently set to \"{agent['current_model']}\". Pick the model to wire:"
    else:
        note = f"Pick the model to wire into {agent['name']}:"
    row = _pick_local_model(f"Models for {agent['name']}", note)
    if not row:
        rows = installed_models.local_llm_rows()
        if not rows:
            _empty_models_state()
        return
    if not row.get("loaded") and row.get("kind") != "embedding":
        if tui.confirm(f"'{row['key']}' is installed but not loaded. Load it in LM Studio first?", default=False):
            _load_key(row["key"])
    # Preview/apply for this one agent, reusing the existing preview flow by targeting it.
    _wire_one_agent(row["key"], agent["id"])


def _wire_one_agent(model_id: str, agent_id: str) -> None:
    import io
    buf = io.StringIO()
    old = sys.stdout
    try:
        sys.stdout = buf
        agent_sync.wire(model_id, [agent_id], dry_run=True)
    finally:
        sys.stdout = old
    preview = buf.getvalue().splitlines()
    auto = agent_id in ("hermes", "pi")
    keys_map = {"y": "apply"} if auto else {}
    hints = "[j/k] scroll  [b/Esc] back" + ("  [y] apply these changes" if auto else "")
    body = preview + (["", "(preview only - nothing written yet)"] if auto else [])
    act = tui.page(body, title=f"Wire '{model_id}' into {agent_id}", hints=hints, keys=keys_map)
    if act == "apply":
        buf = io.StringIO()
        try:
            sys.stdout = buf
            agent_sync.wire(model_id, [agent_id], dry_run=False, yes=True)
        finally:
            sys.stdout = old
        tui.page(buf.getvalue().splitlines(), title=f"Wire '{model_id}' - done")


def _empty_models_state() -> str:
    items = [
        "Browse top Hugging Face models",
        "Search Hugging Face",
        "[b] Back",
    ]
    action, idx = tui.choose(
        items,
        title="No local models",
        header=["No models are installed in LM Studio yet.", "Download one here, then come back to load and wire it."],
    )
    if action != "select" or idx == 2:
        return "back"
    return "hf" if idx == 0 else "search"


def _hf_from_switcher(kind: str) -> None:
    ns = argparse.Namespace(
        limit=10, sort=None, vram_gb=None, ram_gb=None, all=False, coding=False,
        tag=None, min_vram=None, json=False, query=None,
    )
    if kind == "hf":
        _hf_browser(None, ns)
        return
    q = tui.ask("Search Hugging Face GGUF models: ")
    if q and q.strip():
        _hf_browser(q.strip(), ns)



def _missing_model_recovery(target_info: dict[str, Any], dry_run: bool = False) -> None:
    """A role or model id did not match anything installed. Never hand the raw name to lms."""
    name = target_info.get("name") or target_info.get("model_id")
    rows = installed_models.local_llm_rows()
    if target_info.get("unresolved_role"):
        msg = f"Role '{name}' is not set up yet, and no installed model matches it."
    else:
        msg = f"'{name}' was not found in LM Studio."
    if dry_run:
        print(f"[dry-run] {msg}")
        if rows:
            print("Installed models:")
            for r in rows:
                print("  " + installed_models.format_model_row(r))
        return
    interactive = False
    try:
        interactive = tui.interactive_enabled()
    except Exception:
        interactive = False
    if interactive:
        if not rows:
            kind = _empty_models_state()
            if kind != "back":
                _hf_from_switcher(kind)
            return
        row = _pick_local_model("Pick an installed model", msg + " Pick an installed model below:")
        if row:
            _model_actions(row)
        return
    print(msg)
    if rows:
        print("Installed models:")
        for r in rows:
            print("  " + installed_models.format_model_row(r))
    else:
        print("No local models are installed.")


def _hermes_summary_lines(st: dict[str, Any], pending: dict[str, Any] | None = None) -> list[str]:
    eff = dict(st)
    if pending:
        eff.update(pending)
    ls_bin = shutil.which("llama-server")
    ctx_val = eff.get("model_context_length")
    ctx_str = str(ctx_val) if ctx_val else "(unset / server default)"
    reas = eff.get("agent_reasoning_effort") or "(default)"
    disabled = list(eff.get("agent_disabled_toolsets") or [])
    code_off = "code_execution" in disabled
    ap_mode = eff.get("approvals_mode") or "smart"
    if not st.get("approvals_mode_explicit") and (not pending or "approvals_mode" not in pending):
        ap_mode += " (default)"
    docker_net = "disabled (--network=none)" if not st.get("terminal_docker_network", True) else "enabled"
    lines = [
        f"Config:           {display_path(Path(st['path']))}",
        f"Model:            {eff.get('model_default') or '(none)'}",
        f"Endpoint:         {eff.get('model_base_url') or '(unset)'}  (provider: {eff.get('model_provider') or 'auto'})",
        f"Context length:   {ctx_str}",
        f"Reasoning effort: {reas}",
        f"code_execution:   {'DISABLED' if code_off else 'enabled'}  (disabled_toolsets: {disabled or '[]'})",
        f"approvals.mode:   {ap_mode}",
        f"Guardrails:       terminal.backend={st.get('terminal_backend', 'local')}, docker_network={docker_net}",
        f"llama-server:     {ls_bin if ls_bin else 'NOT installed (install llama.cpp b13171+ to run on :8080)'}",
    ]
    if pending:
        lines.append(f"Unsaved changes:  {len(pending)} field(s) staged - choose [s] Review diff & Save")
    return lines


def print_hermes_settings(as_json: bool = False) -> None:
    st = agent_sync.hermes_settings_read()
    st["llama_server_path"] = shutil.which("llama-server")
    if as_json:
        print(json.dumps(st, indent=2))
        return
    print("=== Hermes Agent settings ===")
    for ln in _hermes_summary_lines(st):
        print("  " + ln)


def run_hermes_settings_editor(config_path: Path | None = None) -> None:
    """In-app arrow-key editor for ~/.hermes/config.yaml with masked diff + timestamped backup."""
    pending: dict[str, Any] = {}
    start = 0
    while True:
        st = agent_sync.hermes_settings_read(config_path)
        eff = {**st, **pending}
        disabled = list(eff.get("agent_disabled_toolsets") or [])
        code_off = "code_execution" in disabled
        header = _hermes_summary_lines(st, pending if pending else None)
        items = [
            f"Endpoint & provider       ({eff.get('model_base_url') or 'unset'} | {eff.get('model_provider') or 'auto'})",
            f"Context length            ({eff.get('model_context_length') or 'unset'})",
            f"Reasoning effort          ({eff.get('agent_reasoning_effort') or 'default'})",
            f"Toggle code_execution     (currently {'DISABLED' if code_off else 'enabled'})",
            f"approvals.mode            ({eff.get('approvals_mode') or 'smart'})",
            "[q4] Apply Qwen 4 + Hermes Video Preset (64K/128K, high, no code_exec, manual)",
            "[l]  Show ready-to-run llama-server command",
            "[s]  Review diff & Save" + (f" ({len(pending)} staged)" if pending else ""),
            "[b]  Back",
        ]
        hints = "[↑/↓] move  [Enter] edit  [s] review & save  [l] llama-server cmd  [b/Esc] back"
        action, idx = tui.choose(items, title="Hermes Agent settings", header=header, hints=hints,
                                 keys={"s": "save", "l": "llama"}, start=start)
        if action in ("back", "quit"):
            if pending and not tui.confirm("Discard unsaved Hermes setting changes?", default=False):
                continue
            return
        if action == "save":
            idx = 7
        elif action == "llama":
            idx = 6
        else:
            start = idx

        if idx == 0:
            ep_items = [
                f"LM Studio     ({agent_sync.DEFAULT_BASE_URL}, provider: lmstudio)",
                f"llama-server  ({agent_sync.HERMES_LLAMA_SERVER_URL}, provider: custom)",
                "Custom OpenAI-compatible URL...",
                "[b] Cancel",
            ]
            a2, i2 = tui.choose(ep_items, title="Hermes endpoint")
            if a2 == "select":
                if i2 == 0:
                    pending["model_provider"] = "lmstudio"
                    pending["model_base_url"] = agent_sync.DEFAULT_BASE_URL
                elif i2 == 1:
                    pending["model_provider"] = "custom"
                    pending["model_base_url"] = agent_sync.HERMES_LLAMA_SERVER_URL
                elif i2 == 2:
                    u = tui.ask("Custom base_url (e.g. http://127.0.0.1:8080/v1): ")
                    if u and u.strip():
                        pending["model_provider"] = "custom"
                        pending["model_base_url"] = u.strip()
        elif idx == 1:
            ctx_items = ["8192", "32768", "65536 (64K - recommended minimum for Qwen 4)", "131072 (128K)", "Custom...", "Clear (use server default)", "[b] Cancel"]
            a2, i2 = tui.choose(ctx_items, title="Hermes model.context_length")
            if a2 == "select":
                if i2 in (0, 1, 2, 3):
                    pending["model_context_length"] = [8192, 32768, 65536, 131072][i2]
                elif i2 == 4:
                    c = tui.ask("Context length (tokens, e.g. 65536): ")
                    if c and c.strip().isdigit() and int(c.strip()) > 0:
                        pending["model_context_length"] = int(c.strip())
                elif i2 == 5:
                    pending["model_context_length"] = None
        elif idx == 2:
            r_items = ["low", "medium", "high (recommended for Qwen 4)", "xhigh", "default (clear)", "[b] Cancel"]
            a2, i2 = tui.choose(r_items, title="Hermes agent.reasoning_effort")
            if a2 == "select" and i2 < 5:
                pending["agent_reasoning_effort"] = ["low", "medium", "high", "xhigh", ""][i2]
        elif idx == 3:
            new_dis = list(disabled)
            if code_off:
                new_dis = [x for x in new_dis if x != "code_execution"]
            else:
                new_dis.append("code_execution")
            pending["agent_disabled_toolsets"] = new_dis
        elif idx == 4:
            m_items = [
                "manual (recommended guardrail - asks you before commands)",
                "smart  (Hermes default - model self-approves safe commands)",
                "off    (bypass approvals - NOT recommended for uncensored models)",
                "[b] Cancel",
            ]
            a2, i2 = tui.choose(m_items, title="Hermes approvals.mode")
            if a2 == "select" and i2 < 3:
                pending["approvals_mode"] = ["manual", "smart", "off"][i2]
        elif idx == 5:
            p_items = [
                "64K context + llama-server (http://127.0.0.1:8080/v1, provider: custom)",
                "128K context + llama-server (http://127.0.0.1:8080/v1, provider: custom)",
                "64K context + keep LM Studio (http://127.0.0.1:1234/v1, provider: lmstudio)",
                "[b] Cancel",
            ]
            a2, i2 = tui.choose(p_items, title="Apply Qwen 4 + Hermes Video Preset",
                                header=["Stages: context >= 64K, reasoning_effort=high, disable code_execution, approvals.mode=manual."])
            if a2 == "select" and i2 < 3:
                use_ls = i2 in (0, 1)
                ctx_v = 131072 if i2 == 1 else 65536
                pending.update(agent_sync.qwen4_hermes_preset(eff, use_llama_server=use_ls, ctx=ctx_v))
        elif idx == 6:
            hw = detect_hardware()
            vram_gb = float((hw.get("gpu") or {}).get("vram_gb") or 16.0)
            model_name = eff.get("model_default") or "<model.gguf>"
            ctx_v = int(eff.get("model_context_length") or 65536)
            cmd = hf_search.llama_server_command(f"~/.lmstudio/models/{model_name}.gguf", vram_gb=vram_gb, ctx=ctx_v, model_size_gb=15.5)
            ls_bin = shutil.which("llama-server")
            tui.page([
                f"llama-server: {ls_bin if ls_bin else 'NOT installed (needs llama.cpp b13171+ for Qwen 4)'}",
                f"Hardware:     {vram_gb:g} GB VRAM",
                "",
                "Command (64K+ ctx, --jinja, flash attention, KV q8_0):",
                f"  {cmd}",
                "",
                "Notes from video:",
                "  - Replace -m path with your exact shard 1 .gguf path.",
                "  - On 16 GB NVIDIA, keep per_layer_token_embd=CPU + expert offload in RAM.",
                "  - Pair with approvals.mode: manual and Docker backend (docker_network: false) for guardrails.",
            ], title="llama-server command for Hermes")
        elif idx == 7:
            plan = agent_sync.hermes_settings_plan(pending, path=config_path)
            if not plan["changed"]:
                tui.page(["No changes to write to ~/.hermes/config.yaml."], title="Hermes settings")
                pending.clear()
                continue
            diff_lines = ["Preview changes to " + display_path(plan["path"]) + " (secrets masked):", ""] + plan["diff"].splitlines()
            tui.page(diff_lines, title="Confirm Hermes config diff")
            if tui.confirm(f"Write these changes to {display_path(plan['path'])} (timestamped backup created first)?", default=False):
                bak = agent_sync.hermes_settings_apply(plan)
                pending.clear()
                tui.page([
                    f"Updated {display_path(plan['path'])}.",
                    f"Backup saved: {bak.name}" if bak else "Created new config file.",
                ], title="Hermes settings saved")
        elif idx == 8:
            if pending and not tui.confirm("Discard unsaved Hermes setting changes?", default=False):
                continue
            return


def run_model_switcher() -> None:
    """Arrow-key Model Switcher & Agent Hub."""
    start = 0
    while True:
        rows = installed_models.local_llm_rows()
        if not rows:
            kind = _empty_models_state()
            if kind == "back":
                return
            _hf_from_switcher(kind)
            continue
        agents, users = _agent_users(rows)
        header = [_loaded_header(rows), ""] + _agent_table(agents, rows) + ["", "Local models"]
        items = [installed_models.format_model_row(r, users.get(r["key"])) for r in rows]
        items += [
            "[e] Hermes settings (endpoint, context, reasoning, tools, approvals)",
            "[w] Wire a model into agents",
            "[p] Paste Hugging Face repo / URL / hf download command",
            "[h] Browse / download more models (HF)",
            "[b] Back",
        ]
        action, idx = tui.choose(
            items,
            title="Switch coding model",
            header=header,
            hints="[↑/↓] move  [Enter] model actions  [e] Hermes  [w] wire  [p] paste HF  [h] HF  [b/Esc] back",
            keys={"e": "hermes", "w": "wire", "p": "paste", "h": "hf"},
            start=start,
        )
        if action in ("back", "quit"):
            return
        if action == "hermes" or (action == "select" and items[idx].startswith("[e]")):
            run_hermes_settings_editor()
            continue
        if action == "wire" or (action == "select" and items[idx].startswith("[w]")):
            _wire_agent_first()
            continue
        if action == "paste" or (action == "select" and items[idx].startswith("[p]")):
            _paste_hf_repo_interactive(argparse.Namespace(vram_gb=None, ram_gb=None, json=False))
            continue
        if action == "hf" or (action == "select" and items[idx].startswith("[h]")):
            _hf_from_switcher("hf")
            continue
        if action == "select":
            if idx >= len(rows):
                if items[idx].startswith("[b]"):
                    return
                continue
            start = idx
            _model_actions(rows[idx])


def cmd_model(args: argparse.Namespace) -> None:
    action = args.action
    routing = _load_routing_config()

    if action == "list":
        print("=== Configured Role Routing ===")
        roles = routing.get("roles", {})
        if roles:
            for role, info in roles.items():
                print(
                    f"  [{role:<5}] {info['model_id']} "
                    f"(ctx={info['context_length']}, maxTokens={info['max_tokens']}, thinking={info['default_thinking']})"
                )
        else:
            print("  (not configured yet — open 5. Recommend & set up models to choose roles)")

        print("\n=== Currently Loaded (LM Studio) ===")
        loaded = _get_loaded_lms_models()
        if loaded:
            for m in loaded:
                print(f"  * {m.get('identifier') or m.get('modelKey')} (ctx={m.get('contextLength', '?')})")
        else:
            print("  (none loaded or LM Studio not running)")

        print("\n=== Installed in LM Studio ===")
        rows = installed_models.local_llm_rows()
        if not rows:
            print("  (no local models found)")
        else:
            _agents, users = _agent_users(rows)
            for r in rows:
                print("  " + installed_models.format_model_row(r, users.get(r["key"])))
        return

    if action == "current":
        loaded = _get_loaded_lms_models()
        if args.json:
            print(json.dumps(loaded, indent=2))
        elif loaded:
            for m in loaded:
                print(f"{m.get('identifier') or m.get('modelKey')} (ctx={m.get('contextLength', '?')})")
        else:
            print("No LLM currently loaded in LM Studio.")
        return

    if action == "use":
        if not args.target:
            raise SystemExit("Usage: studio model use <role-or-model-id>")
        target_info = _resolve_target_model(args.target, routing)
        _switch_to_model(target_info, dry_run=args.dry_run)
        return

    if action == "auto":
        task = " ".join(args.task or []).strip() or "general coding"
        roles = routing.get("roles", {})
        if not roles:
            rec = build_recommendation()
            roles = {
                r: {
                    "model_id": m["id"],
                    "lms_key": f"{m['repo']}/{m['filename']}",
                    "name": m["name"],
                    "context_length": m["context_window"],
                    "default_thinking": m["default_thinking"],
                }
                for r, m in rec["recommendations"].items()
            }
        chosen_role = _classify_task_role(task, roles)
        target_info = dict(roles[chosen_role])
        target_info["role"] = chosen_role
        print(f"Auto-selected role '{chosen_role}' -> {target_info['model_id']} (for task: {task})")
        _switch_to_model(target_info, dry_run=args.dry_run)
        return

    if action == "restore":
        state_path = get_prev_model_state_path()
        if not state_path.is_file():
            print("No previous model state saved.")
            return
        prev = json.loads(state_path.read_text(encoding="utf-8"))
        if not prev:
            print("Previous model state is empty.")
            return
        lms_bin = find_lms_bin()
        if not lms_bin:
            raise SystemExit("LM Studio CLI ('lms') not found.")
        if args.dry_run:
            print(f"[dry-run] Would restore: {prev}")
            return
        _free_comfy_vram_for_llm()
        lms_progress([lms_bin, "unload", "--all"], "Unloading current model", success="✓ Unloaded current model")
        for item in prev:
            key = item["key"]
            ctx = str(item.get("context_length") or os.environ.get("STUDIO_LLM_CTX", "32768"))
            parallel = str(item.get("parallel") or _llm_parallel())
            lms_progress(
                [lms_bin, "load", key, "--context-length", ctx, "--parallel", parallel, "--yes"],
                f"Restoring {key}",
                success=f"✓ Loaded {key} in {{elapsed}}s",
            )
        state_path.unlink(missing_ok=True)
        print("Restored previous LM Studio model.")
        return


def cmd_helper(args: argparse.Namespace) -> None:
    if args.helper_cmd == "header":
        gpu = _detect_gpu()
        if gpu["vram_gb"] > 0:
            short_name = re.sub(r"^NVIDIA GeForce ", "", gpu["name"])
            print(f"{short_name}, {gpu['vram_gb']:g}GB VRAM")
        else:
            print("CPU Mode")
    elif args.helper_cmd == "resolve-game":
        routing = _load_routing_config()
        roles = routing.get("roles", {})
        spec = args.spec or "auto"
        if spec == "keep":
            loaded = _get_loaded_lms_models()
            cur_id = (loaded[0].get("identifier") or loaded[0].get("modelKey")) if loaded else ""
            out = {"mode": "keep", "model_id": cur_id, "thinking": os.environ.get("STUDIO_PI_THINKING", "low")}
        elif spec == "auto":
            role = "agent" if "agent" in roles else (next(iter(roles.keys()), ""))
            if role:
                info = roles[role]
                out = {
                    "mode": "switch",
                    "role": role,
                    "model_id": info["model_id"],
                    "lms_key": info.get("lms_key", info["model_id"]),
                    "context_length": info.get("context_length", 32768),
                    "thinking": info.get("default_thinking", "low"),
                }
            else:
                out = {"mode": "keep", "model_id": "", "thinking": os.environ.get("STUDIO_PI_THINKING", "low")}
        else:
            info = _resolve_target_model(spec, routing)
            out = {
                "mode": "switch",
                "role": info.get("role", "custom"),
                "model_id": info["model_id"],
                "lms_key": info.get("lms_key", info["model_id"]),
                "context_length": info.get("context_length", 32768),
                "thinking": info.get("default_thinking", "low"),
            }
        print(json.dumps(out))
    elif args.helper_cmd == "game-choices":
        routing = _load_routing_config()
        roles = routing.get("roles", {})
        for role, info in roles.items():
            print(f"{role} — {info['model_id']} (thinking={info.get('default_thinking', 'low')})")


def register_subcommands(sub: argparse._SubParsersAction) -> None:
    pm = sub.add_parser("models", help="Hardware-aware LLM recommendations and setup")
    msub = pm.add_subparsers(dest="models_cmd", required=True)

    pr = msub.add_parser("recommend", help="Detect hardware and recommend local LLMs")
    pr.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    pr.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM (GB)")
    pr.add_argument("--ram-gb", type=float, default=None, help="Override detected system RAM (GB)")
    pr.add_argument("--no-prompt", action="store_true", help="Do not offer the interactive Hugging Face browser")
    pr.set_defaults(func=cmd_models_recommend)

    def _add_hf_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--limit", type=int, default=10, help="Number of models to show (default 10)")
        p.add_argument(
            "--sort",
            default=None,
            choices=["downloads", "trending", "likes", "modified", "lastModified", "relevance"],
            help="Sort order (default: downloads for top models, relevance for search)",
        )
        p.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM (GB)")
        p.add_argument("--ram-gb", type=float, default=None, help="Override detected system RAM (GB)")
        p.add_argument("--all", action="store_true", help="Also show models too big for this hardware")
        p.add_argument("--coding", action="store_true", help="Prefer coding models")
        p.add_argument("--tag", default=None, help="Extra Hugging Face tag filter (e.g. qwen, llama)")
        p.add_argument("--min-vram", type=float, default=None, help="Hide models needing less than this many GB")
        p.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    phf = msub.add_parser("hf", help="Browse top Hugging Face GGUF models filtered for this hardware")
    _add_hf_options(phf)
    phf.set_defaults(func=cmd_models_hf, query=None)

    for name in ("search", "find"):
        psr = msub.add_parser(name, help="Search Hugging Face GGUF models by keyword (or paste repo/URL/hf download)")
        psr.add_argument("query", nargs="+", help="Search words, owner/repo, HF URL, or hf download command")
        _add_hf_options(psr)
        psr.set_defaults(func=cmd_models_search)

    ppaste = msub.add_parser("paste", help="Inspect/download an exact HF repo, URL, or hf download command (no size hiding)")
    ppaste.add_argument("spec", nargs="*", help="owner/repo, https://huggingface.co/..., or hf download command")
    ppaste.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM (GB)")
    ppaste.add_argument("--ram-gb", type=float, default=None, help="Override detected system RAM (GB)")
    ppaste.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    ppaste.set_defaults(func=cmd_models_paste)

    ps = msub.add_parser("setup", help="Download recommended GGUF(s) and wire into LM Studio + pi")
    ps.add_argument("--role", default="all", choices=["all", "agent", "code", "fast", "heavy"])
    ps.add_argument("--dir", default=None, help="Target storage directory for downloaded GGUF files")
    ps.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM (GB)")
    ps.add_argument("--ram-gb", type=float, default=None, help="Override detected system RAM (GB)")
    ps.add_argument("--dry-run", action="store_true", help="Print full plan without downloading or writing files")
    ps.add_argument("--yes", "-y", action="store_true", help="Skip interactive confirmation prompts")
    ps.set_defaults(func=cmd_models_setup)

    palias = sub.add_parser("recommend", help="Alias for 'studio models recommend'")
    palias.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    palias.add_argument("--vram-gb", type=float, default=None, help="Override detected GPU VRAM (GB)")
    palias.add_argument("--ram-gb", type=float, default=None, help="Override detected system RAM (GB)")
    palias.add_argument("--no-prompt", action="store_true", help="Do not offer the interactive Hugging Face browser")
    palias.set_defaults(func=cmd_models_recommend)

    phf2 = sub.add_parser("hf", help="Alias for 'studio models hf'")
    _add_hf_options(phf2)
    phf2.set_defaults(func=cmd_models_hf, query=None)

    pmod = sub.add_parser("model", help="List, inspect, switch, auto-route, or restore LM Studio models")
    pmod.add_argument("action", nargs="?", default="list", choices=["list", "current", "use", "auto", "restore", "wire", "switcher"])
    pmod.add_argument("target", nargs="?", default=None, help="Role or model ID (for 'use') or task description (for 'auto')")
    pmod.add_argument("extra", nargs="*", help="Additional task words (for 'auto')")
    pmod.add_argument("--json", action="store_true", help="JSON output (for 'current')")
    pmod.add_argument("--dry-run", action="store_true", help="Preview model switch without calling lms")

    pmod.add_argument("--agent", default="all", help="For 'wire': all, hermes, pi, or comma list")
    pmod.add_argument("--base-url", default=agent_sync.DEFAULT_BASE_URL, help="For 'wire': OpenAI-compatible base URL")
    pmod.add_argument("--ctx", type=int, default=None, help="For 'wire': context length to configure")
    pmod.add_argument("--yes", "-y", action="store_true", help="For 'wire': apply without asking")

    def _dispatch_model(a: argparse.Namespace) -> None:
        if a.action == "switcher":
            run_model_switcher()
            return
        if a.action == "wire":
            if not a.target:
                raise SystemExit("Usage: studio model wire <model-id> [--agent hermes,pi] [--dry-run] [--yes]")
            targets = [x.strip() for x in a.agent.split(",") if x.strip()]
            raise SystemExit(agent_sync.wire(a.target, targets, base_url=a.base_url, ctx=a.ctx, dry_run=a.dry_run, yes=a.yes))
        if a.action == "auto":
            a.task = ([a.target] if a.target else []) + list(a.extra or [])
        cmd_model(a)

    pmod.set_defaults(func=_dispatch_model)

    pa = sub.add_parser("agents", help="List local coding agents and wire a model into them")
    asub = pa.add_subparsers(dest="agents_cmd", required=True)
    al = asub.add_parser("list", help="List detected agents and their current model")
    al.add_argument("--json", action="store_true")
    al.set_defaults(func=lambda a: agent_sync.print_agents(a.json))
    au = asub.add_parser("use", help="Wire a model into agents (preview + confirm, with backups)")
    au.add_argument("model", help="LM Studio model id, e.g. qwen3-14b")
    au.add_argument("--agent", default="all", help="all, hermes, pi, or comma list (opencode, aider, continue, goose, claude, openai show snippets)")
    au.add_argument("--base-url", default=agent_sync.DEFAULT_BASE_URL)
    au.add_argument("--ctx", type=int, default=None, help="Context length to configure")
    au.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    au.add_argument("--yes", "-y", action="store_true", help="Apply without asking")

    def _agents_use(a: argparse.Namespace) -> None:
        targets = [x.strip() for x in a.agent.split(",") if x.strip()]
        raise SystemExit(agent_sync.wire(a.model, targets, base_url=a.base_url, ctx=a.ctx, dry_run=a.dry_run, yes=a.yes))

    au.set_defaults(func=_agents_use)

    ah = asub.add_parser("hermes", help="View or edit Hermes Agent settings (context, reasoning, tools, approvals)")
    ah.add_argument("--json", action="store_true", help="Output current Hermes settings as JSON")
    ah.add_argument("--edit", action="store_true", help="Launch interactive Hermes settings editor")

    def _agents_hermes(a: argparse.Namespace) -> None:
        if a.edit and _tui_ok():
            run_hermes_settings_editor()
        else:
            print_hermes_settings(as_json=a.json)

    ah.set_defaults(func=_agents_hermes)

    ph = sub.add_parser("_helper", help=argparse.SUPPRESS)
    ph.add_argument("helper_cmd", choices=["header", "resolve-game", "game-choices"])
    ph.add_argument("--spec", default="auto")
    ph.set_defaults(func=cmd_helper)


def main() -> None:
    ap = argparse.ArgumentParser(prog="model_advisor.py", description="Local AI Studio Model Advisor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    register_subcommands(sub)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

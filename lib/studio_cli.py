#!/usr/bin/env python3
"""Local AI Studio CLI engine (ComfyUI + Z-Image-Turbo + Wan 2.2 I2V + Game Asset Tools)."""
import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import model_advisor
import studio_3d

HOME = Path.home()
STUDIO_DIR = HOME / "AI-Studio"
SHARE_DIR = HOME / ".local/share/local-ai-studio"
STATE_DIR = HOME / ".local/state/local-ai-studio"

def find_comfy_dir() -> Path:
    """Locate ComfyUI: $COMFYUI_DIR, else ~/ComfyUI, else /run/media/$USER/*/AI/ComfyUI."""
    env = os.environ.get("COMFYUI_DIR")
    if env:
        return Path(env).expanduser()
    home_comfy = HOME / "ComfyUI"
    if home_comfy.is_dir():
        return home_comfy
    user = os.environ.get("USER") or HOME.name
    for base in (Path("/run/media") / user, Path("/media") / user):
        if base.is_dir():
            for cand in sorted(base.glob("*/AI/ComfyUI")):
                if cand.is_dir():
                    return cand
    return home_comfy


COMFY_DIR = find_comfy_dir()
COMFY_START = Path(os.environ.get("COMFYUI_START", str(COMFY_DIR / "start-comfyui.sh"))).expanduser()
COMFY_URL = os.environ.get("STUDIO_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
LM_STUDIO_URL = os.environ.get("STUDIO_LLM_URL", "http://127.0.0.1:1234/v1/models")
PID_FILE = STATE_DIR / "comfyui.pid"
LOG_FILE = STATE_DIR / "comfyui.log"
ASSET_TOOLS = SHARE_DIR / "asset_tools.py"
DEFAULT_LLM_ID = os.environ.get("STUDIO_LLM_ID", os.environ.get("LLM_MODEL_ID", ""))
DEFAULT_LLM_CTX = os.environ.get("STUDIO_LLM_CTX", "65536")

STYLE_PRESETS = {
    "pixel": {
        "suffix": ", crisp 16-bit pixel art game sprite, clean pixel edges, retro RPG style, centered, plain solid white background",
        "pixelize": 8,
        "colors": 32,
        "nearest": True,
    },
    "sprite": {
        "suffix": ", clean 2D game character sprite, crisp outlines, vibrant colors, centered, isolated on a plain solid white background",
        "pixelize": None,
        "colors": None,
        "nearest": False,
    },
    "tile": {
        "suffix": ", seamless top-down 2D game texture tile, flat orthographic view, crisp detail, even lighting, no border",
        "pixelize": None,
        "colors": None,
        "nearest": False,
    },
    "icon": {
        "suffix": ", single stylized 2D RPG game item icon, crisp silhouette, centered, isolated on a plain solid white background",
        "pixelize": None,
        "colors": None,
        "nearest": False,
    },
    "concept": {
        "suffix": ", detailed game concept art illustration, rich lighting, painterly composition",
        "pixelize": None,
        "colors": None,
        "nearest": False,
    },
}


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].strip("-")) or "output"


def parse_size(s: str) -> tuple[int, int]:
    parts = s.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size {s!r}, expected WxH")
    w, h = int(parts[0]), int(parts[1])
    w = max(64, (w // 16) * 16)
    h = max(64, (h // 16) * 16)
    return w, h


def _require_requests():
    if requests is None:
        raise RuntimeError("Python 'requests' package is required for ComfyUI commands.")


def comfy_alive(timeout: float = 1.5) -> bool:
    if requests is None:
        return False
    try:
        r = requests.get(f"{COMFY_URL}/system_stats", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def ensure_comfy(quiet: bool = False) -> None:
    _require_requests()
    if comfy_alive():
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not COMFY_START.exists():
        raise RuntimeError(
            f"ComfyUI start script not found: {COMFY_START}. "
            "Set COMFYUI_DIR to your ComfyUI folder (or COMFYUI_START to its start script)."
        )
    if not quiet:
        print("Starting ComfyUI in the background...", file=sys.stderr)
    with open(LOG_FILE, "ab") as lf:
        proc = subprocess.Popen(
            [str(COMFY_START)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid))
    for i in range(90):
        if comfy_alive(timeout=1.0):
            if not quiet:
                print(f"ComfyUI ready ({i + 1}s).", file=sys.stderr)
            return
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early (code {proc.returncode}). Check {LOG_FILE}")
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for ComfyUI on {COMFY_URL}. Check {LOG_FILE}")


def free_comfy(quiet: bool = False) -> None:
    if not comfy_alive():
        if not quiet:
            print("ComfyUI is not running.", file=sys.stderr)
        return
    try:
        r = requests.post(
            f"{COMFY_URL}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=10,
        )
        r.raise_for_status()
        if not quiet:
            print("Freed ComfyUI VRAM and unloaded models.", file=sys.stderr)
    except Exception as e:
        print(f"Warning: could not call /free: {e}", file=sys.stderr)


def stop_comfy(quiet: bool = False) -> None:
    if comfy_alive():
        free_comfy(quiet=quiet)
    stopped = False
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            stopped = True
        except Exception:
            try:
                pid = int(PID_FILE.read_text().strip())
                os.kill(pid, signal.SIGTERM)
                stopped = True
            except Exception:
                pass
        PID_FILE.unlink(missing_ok=True)
    if comfy_alive():
        subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
        stopped = True
    for _ in range(15):
        if not comfy_alive(timeout=0.5):
            break
        time.sleep(0.5)
    if not quiet:
        print("ComfyUI stopped." if stopped else "ComfyUI was not running.", file=sys.stderr)


def queue_and_wait(workflow: dict, quiet: bool = False, timeout_s: int = 900) -> dict:
    r = requests.post(f"{COMFY_URL}/prompt", json={"prompt": workflow}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected prompt ({r.status_code}): {r.text[:600]}")
    prompt_id = r.json()["prompt_id"]
    if not quiet:
        print(f"Queued job {prompt_id}...", file=sys.stderr)
    t0 = time.time()
    last_dot = t0
    while time.time() - t0 < timeout_s:
        hr = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=15)
        if hr.status_code == 200:
            hist = hr.json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    msgs = status.get("messages", [])
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(msgs)[:800]}")
                outputs = entry.get("outputs", {})
                if outputs or status.get("completed"):
                    return entry
        if not quiet and time.time() - last_dot >= 5:
            elapsed = int(time.time() - t0)
            print(f"  working... ({elapsed}s)", file=sys.stderr)
            last_dot = time.time()
        time.sleep(1.0)
    raise TimeoutError(f"Job {prompt_id} timed out after {timeout_s}s")


def download_first_output(entry: dict, dest_path: Path, prefer_keys=("videos", "gifs", "images")) -> Path:
    outputs = entry.get("outputs", {})
    chosen = None
    for key in prefer_keys:
        for _nid, node_out in outputs.items():
            items = node_out.get(key)
            if items:
                chosen = items[0]
                break
        if chosen:
            break
    if not chosen:
        raise RuntimeError(f"No output media found in ComfyUI result: {json.dumps(outputs)[:600]}")

    filename = chosen["filename"]
    subfolder = chosen.get("subfolder", "")
    ftype = chosen.get("type", "output")
    ext = Path(filename).suffix or dest_path.suffix or ".png"
    if not dest_path.suffix:
        dest_path = dest_path.with_suffix(ext)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    params = {"filename": filename, "subfolder": subfolder, "type": ftype}
    r = requests.get(f"{COMFY_URL}/view", params=params, timeout=60)
    r.raise_for_status()
    dest_path.write_bytes(r.content)
    return dest_path


def lm_studio_models() -> list[str]:
    if requests is not None:
        try:
            r = requests.get(LM_STUDIO_URL, timeout=2)
            if r.status_code == 200:
                return [m.get("id", "") for m in r.json().get("data", [])]
        except Exception:
            pass
    return [m.get("identifier") or m.get("modelKey", "") for m in model_advisor._get_loaded_lms_models() if m]


def cmd_image(args):
    ensure_comfy(quiet=args.quiet)
    w, h = parse_size(args.size)
    seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
    wf = json.loads((SHARE_DIR / "workflows/z_image_turbo_api.json").read_text())
    wf["5"]["inputs"]["text"] = args.prompt
    wf["7"]["inputs"]["width"] = w
    wf["7"]["inputs"]["height"] = h
    wf["8"]["inputs"]["seed"] = seed
    wf["8"]["inputs"]["steps"] = args.steps

    t0 = time.time()
    entry = queue_and_wait(wf, quiet=args.quiet)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = Path(args.out).expanduser() if args.out else (STUDIO_DIR / "images" / f"{ts}-{slugify(args.prompt)}.png")
    saved = download_first_output(entry, dest, prefer_keys=("images",))
    elapsed = round(time.time() - t0, 1)

    if args.json:
        print(json.dumps({"path": str(saved), "width": w, "height": h, "seed": seed, "seconds": elapsed}))
    elif args.quiet:
        print(str(saved))
    else:
        print(f"Saved image: {saved} ({w}x{h}, seed {seed}, {elapsed}s)")


def cmd_asset(args):
    ensure_comfy(quiet=args.quiet)
    preset = STYLE_PRESETS[args.style]
    full_prompt = args.prompt
    if not args.raw_prompt:
        full_prompt = f"{args.prompt}{preset['suffix']}"

    seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
    wf = json.loads((SHARE_DIR / "workflows/z_image_turbo_api.json").read_text())
    wf["5"]["inputs"]["text"] = full_prompt
    wf["7"]["inputs"]["width"] = 1024
    wf["7"]["inputs"]["height"] = 1024
    wf["8"]["inputs"]["seed"] = seed
    wf["8"]["inputs"]["steps"] = args.steps

    t0 = time.time()
    entry = queue_and_wait(wf, quiet=args.quiet)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    tmp_raw = STATE_DIR / f"raw-{ts}-{seed}.png"
    download_first_output(entry, tmp_raw, prefer_keys=("images",))

    dest = Path(args.out).expanduser() if args.out else (STUDIO_DIR / "assets" / f"{ts}-{args.style}-{slugify(args.prompt)}.png")
    proc_cmd = [sys.executable, str(ASSET_TOOLS), "process", str(tmp_raw), str(dest)]
    if args.remove_bg:
        proc_cmd.append("--remove-bg")
    if args.trim or args.remove_bg:
        proc_cmd.append("--trim")
    pixelize = args.pixelize if args.pixelize is not None else preset["pixelize"]
    if pixelize:
        proc_cmd.extend(["--pixelize", str(pixelize)])
    if args.size:
        proc_cmd.extend(["--size", args.size])
    colors = args.colors if args.colors is not None else preset["colors"]
    if colors:
        proc_cmd.extend(["--colors", str(colors)])
    if preset["nearest"]:
        proc_cmd.append("--nearest")

    subprocess.run(proc_cmd, check=True, stdout=subprocess.DEVNULL if args.quiet or args.json else None)
    tmp_raw.unlink(missing_ok=True)
    elapsed = round(time.time() - t0, 1)

    if args.json:
        print(json.dumps({"path": str(dest), "style": args.style, "size": args.size, "remove_bg": args.remove_bg, "seed": seed, "seconds": elapsed}))
    elif args.quiet:
        print(str(dest))
    else:
        print(f"Saved asset: {dest} (style={args.style}, size={args.size or '1024x1024'}, seed {seed}, {elapsed}s)")


def cmd_video(args):
    img_path = Path(args.image).expanduser().resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    ensure_comfy(quiet=args.quiet)
    w, h = parse_size(args.size)
    seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
    frames = max(17, ((args.frames - 1) // 4) * 4 + 1)

    lms_bin = shutil.which("lms") or str(HOME / ".lmstudio/bin/lms")
    unloaded_llm = False
    reload_models: list[tuple[str, str]] = []
    if args.unload_llm and Path(lms_bin).exists():
        if not args.quiet:
            print("Temporarily unloading LM Studio model to free VRAM for video...", file=sys.stderr)
        if DEFAULT_LLM_ID:
            reload_models = [(DEFAULT_LLM_ID, DEFAULT_LLM_CTX)]
        else:
            # Remember which LLM(s) are loaded so the same ones can be reloaded afterwards
            try:
                ps = subprocess.run([lms_bin, "ps", "--json"], capture_output=True, text=True, timeout=15)
                for m in json.loads(ps.stdout or "[]"):
                    if m.get("type", "llm") == "llm":
                        key = m.get("identifier") or m.get("modelKey")
                        if key:
                            reload_models.append((key, str(m.get("contextLength") or DEFAULT_LLM_CTX)))
            except Exception:
                pass
        subprocess.run([lms_bin, "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        unloaded_llm = True
        time.sleep(2)

    try:
        with open(img_path, "rb") as f:
            ur = requests.post(
                f"{COMFY_URL}/upload/image",
                files={"image": (img_path.name, f, "image/png")},
                data={"overwrite": "true"},
                timeout=30,
            )
        ur.raise_for_status()
        uploaded_name = ur.json()["name"]

        wf = json.loads((SHARE_DIR / "workflows/wan22_i2v_fast_api.json").read_text())
        wf["9"]["inputs"]["image"] = uploaded_name
        wf["10"]["inputs"]["text"] = args.prompt
        wf["12"]["inputs"]["width"] = w
        wf["12"]["inputs"]["height"] = h
        wf["12"]["inputs"]["length"] = frames
        wf["13"]["inputs"]["noise_seed"] = seed
        wf["16"]["inputs"]["fps"] = args.fps

        t0 = time.time()
        entry = queue_and_wait(wf, quiet=args.quiet, timeout_s=1200)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = Path(args.out).expanduser() if args.out else (STUDIO_DIR / "videos" / f"{ts}-{slugify(args.prompt)}.mp4")
        saved = download_first_output(entry, dest, prefer_keys=("videos", "gifs", "images"))
        elapsed = round(time.time() - t0, 1)
    finally:
        if unloaded_llm:
            free_comfy(quiet=args.quiet)
            time.sleep(2)
            for key, ctx in reload_models:
                if not args.quiet:
                    print(f"Reloading LM Studio model ({key}, ctx {ctx})...", file=sys.stderr)
                try:
                    import tui as _tui
                    _tui.run_with_progress(
                        [lms_bin, "load", key, "--context-length", ctx, "--yes"],
                        f"Reloading {key}",
                        success=f"✓ Loaded {key} in {{elapsed}}s",
                    )
                except Exception:
                    subprocess.run(
                        [lms_bin, "load", key, "--context-length", ctx, "--yes"],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

    if args.json:
        print(json.dumps({"path": str(saved), "width": w, "height": h, "frames": frames, "fps": args.fps, "seed": seed, "seconds": elapsed}))
    elif args.quiet:
        print(str(saved))
    else:
        print(f"Saved video: {saved} ({w}x{h}, {frames}f @ {args.fps}fps, seed {seed}, {elapsed}s)")


def cmd_status(_args):
    print("=== Local AI Studio Status ===")
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"GPU:        {gpu}")
    except Exception:
        print("GPU:        nvidia-smi unavailable")

    models = lm_studio_models()
    if models:
        print(f"LM Studio:  RUNNING on :1234 ({', '.join(models)})")
    else:
        print("LM Studio:  NOT RESPONDING on :1234")

    if comfy_alive():
        print(f"ComfyUI:    RUNNING on {COMFY_URL}")
    else:
        print("ComfyUI:    STOPPED (auto-starts when you generate)")

    godot = shutil.which("godot") or str(HOME / ".local/bin/godot")
    if Path(godot).exists():
        try:
            gver = subprocess.check_output([godot, "--version"], text=True).strip()
            print(f"Godot:      {gver}")
        except Exception:
            print(f"Godot:      installed at {godot}")
    else:
        print("Godot:      not installed")

    imgs = len(list((STUDIO_DIR / "images").glob("*"))) if (STUDIO_DIR / "images").exists() else 0
    vids = len(list((STUDIO_DIR / "videos").glob("*"))) if (STUDIO_DIR / "videos").exists() else 0
    asts = len(list((STUDIO_DIR / "assets").glob("*"))) if (STUDIO_DIR / "assets").exists() else 0
    m3d = len(list((STUDIO_DIR / "3d").glob("*"))) if (STUDIO_DIR / "3d").exists() else 0
    print(f"Outputs:    ~/AI-Studio/ ({imgs} images, {asts} assets, {vids} videos, {m3d} 3d)")
    routing = model_advisor._load_routing_config().get("roles", {})
    if routing:
        summary = ", ".join(f"{r}={info['model_id']}" for r, info in routing.items())
        print(f"Routing:    {summary}")
    else:
        print("Routing:    not configured (set roles in 5. Recommend & set up models)")


def cmd_comfy(args):
    act = args.action
    if act == "start":
        ensure_comfy(quiet=False)
    elif act == "stop":
        stop_comfy(quiet=False)
    elif act == "status":
        print(f"ComfyUI is {'RUNNING' if comfy_alive() else 'STOPPED'} ({COMFY_URL})")
    elif act == "open":
        ensure_comfy(quiet=False)
        subprocess.Popen(["xdg-open", COMFY_URL], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Opened {COMFY_URL}")
    elif act == "logs":
        if LOG_FILE.exists():
            lines = LOG_FILE.read_text(errors="replace").splitlines()[-60:]
            print("\n".join(lines))
        else:
            print(f"No log file yet at {LOG_FILE}")


def main():
    # Generation subcommands take hermes-3d-print options (e.g. --input, --name). Python 3.14 argparse
    # rejects those before a REMAINDER positional can collect them, so forward them directly.
    if sys.argv[1:3] == ["3d", "print"] and len(sys.argv) > 3 and sys.argv[3] in ("from-svg", "from-image", "relief", "from-prompt"):
        import studio_print
        raise SystemExit(studio_print.forward(sys.argv[3], sys.argv[4:]))
    ap = argparse.ArgumentParser(prog="studio", description="Local AI Studio CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("image", help="Generate an image with Z-Image-Turbo")
    pi.add_argument("prompt")
    pi.add_argument("--size", default="1024x1024")
    pi.add_argument("--steps", type=int, default=8)
    pi.add_argument("--seed", type=int)
    pi.add_argument("--out")
    pi.add_argument("--quiet", action="store_true")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(func=cmd_image)

    pa = sub.add_parser("asset", help="Generate and post-process a game art asset")
    pa.add_argument("prompt")
    pa.add_argument("--style", choices=list(STYLE_PRESETS.keys()), default="sprite")
    pa.add_argument("--size", default="256x256")
    pa.add_argument("--pixelize", type=int)
    pa.add_argument("--colors", type=int)
    pa.add_argument("--remove-bg", action="store_true")
    pa.add_argument("--trim", action="store_true")
    pa.add_argument("--raw-prompt", action="store_true")
    pa.add_argument("--steps", type=int, default=8)
    pa.add_argument("--seed", type=int)
    pa.add_argument("--out")
    pa.add_argument("--quiet", action="store_true")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_asset)

    pv = sub.add_parser("video", help="Animate an image into video with Wan 2.2 14B (4-step fast)")
    pv.add_argument("image")
    pv.add_argument("prompt")
    pv.add_argument("--frames", type=int, default=49)
    pv.add_argument("--size", default="832x480")
    pv.add_argument("--fps", type=int, default=16)
    pv.add_argument("--seed", type=int)
    pv.add_argument("--unload-llm", action="store_true", help="Temporarily unload LM Studio during render, then reload it")
    pv.add_argument("--out")
    pv.add_argument("--quiet", action="store_true")
    pv.add_argument("--json", action="store_true")
    pv.set_defaults(func=cmd_video)

    pc = sub.add_parser("comfy", help="Control ComfyUI")
    pc.add_argument("action", nargs="?", default="open", choices=["open", "start", "stop", "status", "logs"])
    pc.set_defaults(func=cmd_comfy)

    ps = sub.add_parser("status", help="Show GPU, LM Studio, ComfyUI, Godot, and output status")
    ps.set_defaults(func=cmd_status)

    pf = sub.add_parser("free", help="Free ComfyUI VRAM without stopping it")
    pf.set_defaults(func=lambda _a: free_comfy(quiet=False))

    pst = sub.add_parser("stop", help="Free VRAM and stop ComfyUI")
    pst.set_defaults(func=lambda _a: stop_comfy(quiet=False))

    model_advisor.register_subcommands(sub)
    studio_3d.register_subcommands(sub, sys.modules[__name__])

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

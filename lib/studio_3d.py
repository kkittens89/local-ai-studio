#!/usr/bin/env python3
"""3D printables workflow for Local AI Studio (Hunyuan3D 2.1, TRELLIS.2, OpenSCAD, mesh repair, slicer handoff)."""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib import request as urllib_request

HOME = Path.home()
STUDIO_DIR = HOME / "AI-Studio"
OUT_3D_DIR = STUDIO_DIR / "3d"
SHARE_DIR = HOME / ".local/share/local-ai-studio"

SLICER_CANDIDATES = ("elegoo-slicer", "orca-slicer", "prusa-slicer", "bambu-studio", "cura")

TEXT_TO_3D_SUFFIX = (
    ", single centered 3D printable object, clean solid silhouette, three-quarter front view, "
    "even studio lighting, isolated on a plain solid white background, no text, no floor shadow"
)

CAD_SYSTEM_PROMPT = """You are an expert OpenSCAD mechanical designer for FDM 3D printing.
Write clean, parametric, watertight OpenSCAD (.scad) code in millimeters.
Rules:
- Put all key dimensions as named parameters at the top of the file (in mm).
- Set $fn = 64; for smooth curves and holes.
- Ensure all parts are strictly solid/manifold (use small 0.01-0.2 mm overlaps on boolean unions/differences so there are no zero-thickness coplanar faces).
- Orient the part flat on the print bed with min Z = 0.0 so it prints cleanly without unnecessary supports.
- Keep walls >= 2.0 mm thick unless the user specifies otherwise, and fit within 256x256x256 mm.
- Return ONLY the OpenSCAD code inside a single ```openscad ... ``` block with no extra commentary."""


def _slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (s[:max_len].strip("-")) or "model"


def _find_3d_python() -> str:
    env = os.environ.get("STUDIO_3D_PYTHON")
    if env and Path(env).expanduser().is_file():
        return str(Path(env).expanduser())
    venv_py = HOME / ".local/share/studio-3d-venv/bin/python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _find_mesh_tools() -> Path:
    here = Path(__file__).resolve().parent / "mesh_tools.py"
    if here.is_file():
        return here
    return SHARE_DIR / "mesh_tools.py"


def _find_workflow(name: str) -> Path:
    for cand in (
        SHARE_DIR / "workflows" / name,
        Path(__file__).resolve().parent.parent / "workflows" / name,
        STUDIO_DIR / "workflows" / name,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Workflow not found: {name}")


def _find_openscad() -> str | None:
    env = os.environ.get("STUDIO_OPENSCAD")
    if env and Path(env).expanduser().is_file():
        return str(Path(env).expanduser())
    found = shutil.which("openscad")
    if found:
        return found
    local = HOME / ".local/bin/openscad"
    if local.is_file():
        return str(local)
    return None


def _find_slicer(explicit: str | None = None) -> str | None:
    if explicit:
        p = shutil.which(explicit) or (str(Path(explicit).expanduser()) if Path(explicit).expanduser().is_file() else None)
        return p
    env = os.environ.get("STUDIO_SLICER")
    if env:
        p = shutil.which(env) or (str(Path(env).expanduser()) if Path(env).expanduser().is_file() else None)
        if p:
            return p
    for name in SLICER_CANDIDATES:
        found = shutil.which(name)
        if found:
            return found
        local = HOME / ".local/bin" / name
        if local.is_file():
            return str(local)
    return None


def _launch_slicer(mesh_path: Path, explicit: str | None = None, dry_run: bool = False) -> str:
    slicer = _find_slicer(explicit)
    if not slicer:
        raise RuntimeError(
            "No slicer found (checked $STUDIO_SLICER, elegoo-slicer, orca-slicer, prusa-slicer, bambu-studio, cura)."
        )
    cmd = [slicer, str(mesh_path.resolve())]
    if dry_run:
        return " ".join(cmd)
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return " ".join(cmd)


def _run_mesh_tools(sub_args: list[str], capture_json: bool = False) -> dict | str:
    py = _find_3d_python()
    script = _find_mesh_tools()
    if not script.is_file():
        raise FileNotFoundError(f"mesh_tools.py not found at {script}")
    cmd = [py, str(script)] + sub_args
    if capture_json and "--json" not in cmd:
        cmd.append("--json")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"mesh_tools failed ({proc.returncode}): {msg}")
    if capture_json:
        return json.loads(proc.stdout)
    return proc.stdout


def _extract_scad_code(text: str) -> str:
    m = re.search(r"```(?:openscad|scad)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def _lm_studio_base_url(cli_mod) -> str:
    url = getattr(cli_mod, "LM_STUDIO_URL", "http://127.0.0.1:1234/v1/models")
    if url.endswith("/models"):
        return url[:-len("/models")]
    return url.rstrip("/")


def _generate_scad_via_llm(prompt: str, cli_mod, model_id: str | None = None) -> tuple[str, str]:
    base = _lm_studio_base_url(cli_mod)
    chosen = model_id
    if not chosen:
        loaded = cli_mod.lm_studio_models()
        if loaded:
            chosen = loaded[0]
        else:
            raise RuntimeError(
                "No model loaded in LM Studio on :1234. Load a coding model from 6. Switch coding model "
                "or pass '--scad file.scad' to compile an existing OpenSCAD file offline."
            )

    payload = {
        "model": chosen,
        "temperature": 0.2,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": CAD_SYSTEM_PROMPT},
            {"role": "user", "content": f"Design a 3D-printable OpenSCAD model for: {prompt}"},
        ],
    }
    req = urllib_request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return _extract_scad_code(content), chosen


def _compile_openscad(scad_path: Path, stl_path: Path) -> str:
    oscad = _find_openscad()
    if not oscad:
        raise RuntimeError(
            "OpenSCAD not found. Install OpenSCAD (e.g. AppImage in ~/Applications/OpenSCAD/ + ~/.local/bin/openscad) "
            "or set STUDIO_OPENSCAD."
        )
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [oscad, "--backend=manifold", "-o", str(stl_path), str(scad_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and "backend" in (proc.stderr or "").lower():
        cmd = [oscad, "-o", str(stl_path), str(scad_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not stl_path.is_file() or stl_path.stat().st_size == 0:
        raise RuntimeError(f"OpenSCAD render failed: {(proc.stderr or proc.stdout).strip()[:800]}")
    return oscad


def _upload_image_to_comfy(cli_mod, image_path: Path) -> str:
    import requests
    with open(image_path, "rb") as f:
        r = requests.post(
            f"{cli_mod.COMFY_URL}/upload/image",
            files={"image": (image_path.name, f, "image/png")},
            data={"overwrite": "true"},
            timeout=60,
        )
    r.raise_for_status()
    data = r.json()
    sub = data.get("subfolder", "")
    return f"{sub}/{data['name']}" if sub else data["name"]


def _download_3d_output(cli_mod, entry: dict, dest_path: Path) -> Path:
    import requests
    outputs = entry.get("outputs", {})
    chosen = None
    for key in ("3d", "models", "meshes", "glb", "files"):
        for _nid, node_out in outputs.items():
            items = node_out.get(key)
            if items and isinstance(items, list) and isinstance(items[0], dict) and "filename" in items[0]:
                chosen = items[0]
                break
        if chosen:
            break
    if not chosen:
        for _nid, node_out in outputs.items():
            if not isinstance(node_out, dict):
                continue
            for _k, items in node_out.items():
                if isinstance(items, list) and items and isinstance(items[0], dict) and "filename" in items[0]:
                    if Path(items[0]["filename"]).suffix.lower() in (".glb", ".gltf", ".stl", ".obj", ".ply", ".3mf"):
                        chosen = items[0]
                        break
            if chosen:
                break
    if not chosen:
        raise RuntimeError(f"No 3D mesh output found in ComfyUI result: {json.dumps(outputs)[:600]}")

    filename = chosen["filename"]
    subfolder = chosen.get("subfolder", "")
    ftype = chosen.get("type", "output")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(
        f"{cli_mod.COMFY_URL}/view",
        params={"filename": filename, "subfolder": subfolder, "type": ftype},
        timeout=120,
    )
    r.raise_for_status()
    dest_path.write_bytes(r.content)
    return dest_path


def _check_engine_models(comfy_dir: Path, engine: str) -> list[str]:
    models_dir = comfy_dir / "models"
    if engine == "hunyuan":
        req = [models_dir / "checkpoints/hunyuan_3d_v2.1.safetensors"]
    else:
        req = [
            models_dir / "diffusion_models/trellis_2_int8_convrot.safetensors",
            models_dir / "vae/trellis_2_shape_vae_bf16.safetensors",
            models_dir / "clip_vision/dino_v3_L_naf_fp32.safetensors",
            models_dir / "background_removal/birefnet.safetensors",
        ]
    return [str(p) for p in req if not p.is_file()]


def _run_image_to_3d(cli_mod, image_path: Path, run_dir: Path, args) -> dict:
    engine = args.engine
    missing = _check_engine_models(cli_mod.COMFY_DIR, engine)
    if missing:
        raise RuntimeError(
            f"Missing {engine} model file(s) in {cli_mod.COMFY_DIR / 'models'}:\n  " + "\n  ".join(missing)
        )

    cli_mod.ensure_comfy(quiet=args.quiet)
    uploaded = _upload_image_to_comfy(cli_mod, image_path)
    seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)

    if engine == "hunyuan":
        wf = json.loads(_find_workflow("hunyuan3d_21_shape_api.json").read_text())
        wf["2"]["inputs"]["image"] = uploaded
        wf["7"]["inputs"]["seed"] = seed
        if args.steps:
            wf["7"]["inputs"]["steps"] = args.steps
    else:
        wf = json.loads(_find_workflow("trellis2_shape_api.json").read_text())
        wf["1"]["inputs"]["image"] = uploaded
        wf["13"]["inputs"]["seed"] = seed
        wf["18"]["inputs"]["seed"] = seed + 1
        wf["20"]["inputs"]["seed"] = seed + 2
        if args.steps:
            wf["18"]["inputs"]["steps"] = args.steps

    t0 = time.time()
    entry = cli_mod.queue_and_wait(wf, quiet=args.quiet, timeout_s=1200)
    raw_glb = _download_3d_output(cli_mod, entry, run_dir / "model.glb")
    elapsed = round(time.time() - t0, 1)

    out_stl = Path(args.out).expanduser().resolve() if args.out else (run_dir / "model.stl")
    repair_args = [
        "repair",
        str(raw_glb),
        "--out",
        str(out_stl),
        "--repair-mode",
        args.repair_mode,
        "--printer",
        args.printer,
    ]
    if args.height_mm is not None:
        repair_args += ["--height-mm", str(args.height_mm)]
    if args.max_mm is not None:
        repair_args += ["--max-mm", str(args.max_mm)]
    rep = _run_mesh_tools(repair_args, capture_json=True)
    rep["engine"] = engine
    rep["seed"] = seed
    rep["seconds"] = elapsed
    rep["raw_glb"] = str(raw_glb)
    rep["source_image"] = str(image_path)

    if args.open:
        rep["slicer_cmd"] = _launch_slicer(out_stl)
    return rep


def _print_repair_summary(rep: dict) -> None:
    a = rep["after"]
    b = rep["before"]
    pc = rep["printer_check"]
    ext = a["extents_mm"]
    print(f"Saved STL:  {rep['output']}")
    if rep.get("raw_glb"):
        print(f"Raw GLB:    {rep['raw_glb']} ({rep.get('engine')}, seed {rep.get('seed')}, {rep.get('seconds')}s)")
    print(f"Repair:     {rep['repair_method']} | watertight {'YES' if b['watertight'] else 'NO'} -> {'YES' if a['watertight'] else 'NO'} ({a['faces']:,} faces)")
    print(f"Size (mm):  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  (min_z={a['bounds_min'][2]:.2f})")
    print(f"Printer:    {pc['printer']} ({pc['build_volume_mm'][0]:g}x{pc['build_volume_mm'][1]:g}x{pc['build_volume_mm'][2]:g} mm) -> {'FITS' if pc['fits'] else 'TOO LARGE'}")
    for w in pc["warnings"]:
        print(f"WARNING:    {w}")
    if rep.get("slicer_cmd"):
        print(f"Opened in:  {rep['slicer_cmd']}")


def register_subcommands(sub, cli_mod) -> None:
    import studio_print
    p3d = sub.add_parser("3d", help="3D printables workflow (Hunyuan3D 2.1, TRELLIS.2, OpenSCAD, mesh repair, slicer)")
    sub3d = p3d.add_subparsers(dest="sub3d", required=True)

    # studio 3d image
    p_img = sub3d.add_parser("image", help="Turn an image into a repaired, printable STL")
    p_img.add_argument("image", help="Input front image path")
    p_img.add_argument("--back", help="Optional back view image path (uses local Hunyuan3D-2mv)")
    p_img.add_argument("--left", help="Optional left view image path (uses local Hunyuan3D-2mv)")
    p_img.add_argument("--right", help="Optional right view image path (uses local Hunyuan3D-2mv)")
    p_img.add_argument("--no-bg-remove", action="store_true", help="Skip automatic background removal (hunyuan-mv)")
    p_img.add_argument("--engine", choices=["hunyuan-mv", "hunyuan", "trellis2"], default="hunyuan-mv")
    p_img.add_argument("--height-mm", type=float, help="Target height in mm (default: auto 80 mm for unit GLBs)")
    p_img.add_argument("--max-mm", type=float, help="Target max bounding-box dimension in mm")
    p_img.add_argument("--repair-mode", choices=["auto", "fill", "voxel"], default="auto")
    p_img.add_argument("--printer", default="cc2", choices=["cc2", "centauri-carbon-2", "generic-220", "generic-256", "generic-300"])
    p_img.add_argument("--steps", type=int, help="Override diffusion steps")
    p_img.add_argument("--seed", type=int)
    p_img.add_argument("--out", help="Output .stl or .3mf path")
    p_img.add_argument("--open", action="store_true", help="Open finished STL in slicer")
    p_img.add_argument("--quiet", action="store_true")
    p_img.add_argument("--json", action="store_true")

    def _cmd_image(args):
        src = Path(args.image).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Image not found: {src}")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = OUT_3D_DIR / f"{ts}-{_slugify(src.stem)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        use_mv = (args.engine == "hunyuan-mv") or bool(args.back or args.left or args.right)
        if use_mv:
            tool = HOME / ".local/bin/hermes-image-to-3d"
            if not tool.is_file():
                raise RuntimeError(f"hermes-image-to-3d not found at {tool}")
            out_stl = Path(args.out).expanduser().resolve() if args.out else (run_dir / "model.stl")
            cmd = [str(tool), str(src), "--out", str(out_stl), "--out-glb", str(run_dir / "raw_model.glb"), "--json"]
            if args.back:
                cmd += ["--back", str(Path(args.back).expanduser().resolve())]
            if args.left:
                cmd += ["--left", str(Path(args.left).expanduser().resolve())]
            if args.right:
                cmd += ["--right", str(Path(args.right).expanduser().resolve())]
            if args.height_mm is not None:
                cmd += ["--height", str(args.height_mm)]
            if args.max_mm is not None:
                cmd += ["--max-mm", str(args.max_mm)]
            if args.steps:
                cmd += ["--steps", str(args.steps)]
            if args.seed is not None:
                cmd += ["--seed", str(args.seed)]
            if args.no_bg_remove:
                cmd.append("--no-bg-remove")
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError((proc.stderr or proc.stdout or "hermes-image-to-3d failed").strip())
            mv = json.loads(proc.stdout)
            if args.open:
                mv["slicer_cmd"] = _launch_slicer(out_stl)
            if args.json:
                print(json.dumps(mv, indent=2))
            elif args.quiet:
                print(mv["out_stl"])
            else:
                ext = mv["extents_mm"]
                print(f"Saved STL:  {mv['out_stl']}")
                print(f"Raw GLB:    {mv.get('out_glb')} ({mv['model']}, {mv['gen_seconds']}s, {mv['peak_vram_mb']} MiB VRAM)")
                print(f"Views:      {', '.join(mv['views'].keys())}")
                print(f"Repair:     {mv['repair_method']} | watertight {'YES' if mv['watertight'] else 'NO'} ({mv['faces']:,} faces)")
                print(f"Size (mm):  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  (min_z={mv['bounds_min'][2]:.2f})")
                if mv.get("slicer_cmd"):
                    print(f"Opened in:  {mv['slicer_cmd']}")
            return
        rep = _run_image_to_3d(cli_mod, src, run_dir, args)
        if args.json:
            print(json.dumps(rep, indent=2))
        elif args.quiet:
            print(rep["output"])
        else:
            _print_repair_summary(rep)

    p_img.set_defaults(func=_cmd_image)

    # studio 3d text
    p_txt = sub3d.add_parser("text", help="Text -> Z-Image-Turbo concept -> 3D mesh -> repaired STL")
    p_txt.add_argument("prompt", help="Object description")
    p_txt.add_argument("--engine", choices=["hunyuan", "trellis2"], default="hunyuan")
    p_txt.add_argument("--height-mm", type=float, help="Target height in mm (default: auto 80 mm)")
    p_txt.add_argument("--max-mm", type=float, help="Target max bounding-box dimension in mm")
    p_txt.add_argument("--repair-mode", choices=["auto", "fill", "voxel"], default="auto")
    p_txt.add_argument("--printer", default="cc2", choices=["cc2", "centauri-carbon-2", "generic-220", "generic-256", "generic-300"])
    p_txt.add_argument("--raw-prompt", action="store_true", help="Do not add centered white-background 3D prompt helper")
    p_txt.add_argument("--steps", type=int, help="Override 3D diffusion steps")
    p_txt.add_argument("--seed", type=int)
    p_txt.add_argument("--out", help="Output .stl or .3mf path")
    p_txt.add_argument("--open", action="store_true", help="Open finished STL in slicer")
    p_txt.add_argument("--quiet", action="store_true")
    p_txt.add_argument("--json", action="store_true")

    def _cmd_text(args):
        cli_mod.ensure_comfy(quiet=args.quiet)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = OUT_3D_DIR / f"{ts}-{_slugify(args.prompt)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        full_prompt = args.prompt if args.raw_prompt else f"{args.prompt}{TEXT_TO_3D_SUFFIX}"
        seed = args.seed if args.seed is not None else random.randint(1, 2**31 - 1)
        wf_img = json.loads(_find_workflow("z_image_turbo_api.json").read_text())
        wf_img["5"]["inputs"]["text"] = full_prompt
        wf_img["7"]["inputs"]["width"] = 1024
        wf_img["7"]["inputs"]["height"] = 1024
        wf_img["8"]["inputs"]["seed"] = seed
        wf_img["8"]["inputs"]["steps"] = 8
        if not args.quiet:
            print("Step 1/2: Generating concept image with Z-Image-Turbo...", file=sys.stderr)
        img_entry = cli_mod.queue_and_wait(wf_img, quiet=args.quiet)
        concept_png = cli_mod.download_first_output(img_entry, run_dir / "concept.png", prefer_keys=("images",))
        if not args.quiet:
            print(f"Step 2/2: Generating 3D mesh with {args.engine}...", file=sys.stderr)
        rep = _run_image_to_3d(cli_mod, concept_png, run_dir, args)
        rep["concept_image"] = str(concept_png)
        if args.json:
            print(json.dumps(rep, indent=2))
        elif args.quiet:
            print(rep["output"])
        else:
            print(f"Concept:    {concept_png}")
            _print_repair_summary(rep)

    p_txt.set_defaults(func=_cmd_text)

    # studio 3d cad
    p_cad = sub3d.add_parser("cad", help="Parametric functional parts via OpenSCAD (offline --scad or LLM prompt)")
    p_cad.add_argument("prompt", nargs="?", help="Functional part description with mm dimensions (uses LM Studio)")
    p_cad.add_argument("--scad", help="Compile an existing .scad file offline (no LLM needed)")
    p_cad.add_argument("--model", help="Override LM Studio model ID")
    p_cad.add_argument("--height-mm", type=float, help="Optional post-render target height in mm")
    p_cad.add_argument("--max-mm", type=float, help="Optional post-render max dimension in mm")
    p_cad.add_argument("--printer", default="cc2", choices=["cc2", "centauri-carbon-2", "generic-220", "generic-256", "generic-300"])
    p_cad.add_argument("--out", help="Output .stl path")
    p_cad.add_argument("--open", action="store_true", help="Open finished STL in slicer")
    p_cad.add_argument("--quiet", action="store_true")
    p_cad.add_argument("--json", action="store_true")

    def _cmd_cad(args):
        if not args.scad and not args.prompt:
            raise SystemExit("Provide either a prompt or --scad <file.scad>.")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug_src = Path(args.scad).stem if args.scad else args.prompt
        if args.out:
            stl_path = Path(args.out).expanduser().resolve()
            run_dir = stl_path.parent
            scad_path = stl_path.with_suffix(".scad")
        else:
            run_dir = OUT_3D_DIR / f"{ts}-{_slugify(slug_src)}"
            stl_path = run_dir / "part.stl"
            scad_path = run_dir / "part.scad"
        run_dir.mkdir(parents=True, exist_ok=True)

        used_model = None
        if args.scad:
            src_scad = Path(args.scad).expanduser().resolve()
            if not src_scad.is_file():
                raise FileNotFoundError(f"SCAD file not found: {src_scad}")
            if src_scad != scad_path:
                shutil.copy2(src_scad, scad_path)
        else:
            if not args.quiet:
                print("Generating parametric OpenSCAD with LM Studio...", file=sys.stderr)
            code, used_model = _generate_scad_via_llm(args.prompt, cli_mod, model_id=args.model)
            scad_path.write_text(code, encoding="utf-8")

        t0 = time.time()
        _compile_openscad(scad_path, stl_path)
        elapsed = round(time.time() - t0, 1)

        if args.height_mm is not None or args.max_mm is not None:
            r_args = ["repair", str(stl_path), "--out", str(stl_path), "--no-y-up", "--printer", args.printer]
            if args.height_mm is not None:
                r_args += ["--height-mm", str(args.height_mm)]
            if args.max_mm is not None:
                r_args += ["--max-mm", str(args.max_mm)]
            rep = _run_mesh_tools(r_args, capture_json=True)
            stats = rep["after"]
            pc = rep["printer_check"]
        else:
            insp = _run_mesh_tools(["inspect", str(stl_path), "--printer", args.printer], capture_json=True)
            stats = insp["stats"]
            pc = insp["printer_check"]

        result = {
            "scad": str(scad_path),
            "stl": str(stl_path),
            "model": used_model,
            "seconds": elapsed,
            "stats": stats,
            "printer_check": pc,
        }
        if args.open:
            result["slicer_cmd"] = _launch_slicer(stl_path)

        if args.json:
            print(json.dumps(result, indent=2))
        elif args.quiet:
            print(str(stl_path))
        else:
            ext = stats["extents_mm"]
            print(f"SCAD file:  {scad_path}" + (f" (model: {used_model})" if used_model else ""))
            print(f"Saved STL:  {stl_path} ({elapsed}s)")
            print(f"Watertight: {'YES' if stats['watertight'] else 'NO'} ({stats['vertices']:,} verts, {stats['faces']:,} faces)")
            print(f"Size (mm):  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  (min_z={stats['bounds_min'][2]:.2f})")
            print(f"Printer:    {pc['printer']} ({pc['build_volume_mm'][0]:g}x{pc['build_volume_mm'][1]:g}x{pc['build_volume_mm'][2]:g} mm) -> {'FITS' if pc['fits'] else 'TOO LARGE'}")
            for w in pc["warnings"]:
                print(f"WARNING:    {w}")
            if result.get("slicer_cmd"):
                print(f"Opened in:  {result['slicer_cmd']}")

    p_cad.set_defaults(func=_cmd_cad)

    # studio 3d repair
    p_rep = sub3d.add_parser("repair", help="Repair, orient, scale, and check a .glb/.obj/.stl/.3mf for FDM printing")
    p_rep.add_argument("input", help="Input 3D mesh file")
    p_rep.add_argument("--out", "-o", help="Output .stl or .3mf path")
    p_rep.add_argument("--height-mm", type=float)
    p_rep.add_argument("--max-mm", type=float)
    p_rep.add_argument("--scale", type=float)
    p_rep.add_argument("--repair-mode", choices=["auto", "fill", "voxel"], default="auto")
    p_rep.add_argument("--voxel-res", type=int, default=192)
    p_rep.add_argument("--keep-all", action="store_true")
    p_rep.add_argument("--no-drop-to-bed", action="store_true")
    p_rep.add_argument("--y-up", action="store_true")
    p_rep.add_argument("--no-y-up", action="store_true")
    p_rep.add_argument("--printer", default="cc2", choices=["cc2", "centauri-carbon-2", "generic-220", "generic-256", "generic-300"])
    p_rep.add_argument("--open", action="store_true", help="Open repaired STL in slicer")
    p_rep.add_argument("--json", action="store_true")

    def _cmd_repair(args):
        src = Path(args.input).expanduser().resolve()
        out = Path(args.out).expanduser().resolve() if args.out else (OUT_3D_DIR / f"{src.stem}-repaired.stl")
        r_args = [
            "repair", str(src), "--out", str(out),
            "--repair-mode", args.repair_mode,
            "--voxel-res", str(args.voxel_res),
            "--printer", args.printer,
        ]
        if args.height_mm is not None:
            r_args += ["--height-mm", str(args.height_mm)]
        if args.max_mm is not None:
            r_args += ["--max-mm", str(args.max_mm)]
        if args.scale is not None:
            r_args += ["--scale", str(args.scale)]
        if args.keep_all:
            r_args.append("--keep-all")
        if args.no_drop_to_bed:
            r_args.append("--no-drop-to-bed")
        if args.y_up:
            r_args.append("--y-up")
        if args.no_y_up:
            r_args.append("--no-y-up")
        rep = _run_mesh_tools(r_args, capture_json=True)
        if args.open:
            rep["slicer_cmd"] = _launch_slicer(out)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            _print_repair_summary(rep)

    p_rep.set_defaults(func=_cmd_repair)

    # studio 3d slice
    p_sl = sub3d.add_parser("slice", help="Open an STL or 3MF file in your slicer (ElegooSlicer / OrcaSlicer)")
    p_sl.add_argument("file", help="Path to .stl or .3mf file")
    p_sl.add_argument("--slicer", help="Explicit slicer executable name or path")
    p_sl.add_argument("--dry-run", action="store_true", help="Print the slicer command without launching")

    def _cmd_slice(args):
        target = Path(args.file).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"3D file not found: {target}")
        cmd_str = _launch_slicer(target, explicit=args.slicer, dry_run=args.dry_run)
        if args.dry_run:
            print(f"[dry-run] {cmd_str}")
        else:
            print(f"Opened in slicer: {cmd_str}")

    p_sl.set_defaults(func=_cmd_slice)

    # studio 3d status
    p_st = sub3d.add_parser("status", help="Check 3D models, OpenSCAD, mesh repair venv, slicer, and storage")

    def _cmd_status(_args):
        print("=== Local AI Studio 3D Status ===")
        comfy_dir = cli_mod.COMFY_DIR
        models_dir = comfy_dir / "models"

        mv_py = HOME / ".local/share/image-to-3d/.venv/bin/python"
        mv_run = HOME / ".local/share/image-to-3d/run_hunyuan3d.py"
        if mv_py.is_file() and mv_run.is_file():
            print(f"Hunyuan3D-2mv:  READY (single + multi-view, GPU-safe VRAM handoff) [{mv_py}]")
        else:
            print("Hunyuan3D-2mv:  MISSING (~/.local/share/image-to-3d)")
        hy_p = models_dir / "checkpoints/hunyuan_3d_v2.1.safetensors"
        if hy_p.is_file():
            print(f"Hunyuan3D 2.1:  READY ({hy_p.stat().st_size / 1e9:.2f} GB) [{hy_p}]")
        else:
            print(f"Hunyuan3D 2.1:  MISSING ({hy_p})")

        tr_files = [
            models_dir / "diffusion_models/trellis_2_int8_convrot.safetensors",
            models_dir / "vae/trellis_2_shape_vae_bf16.safetensors",
            models_dir / "clip_vision/dino_v3_L_naf_fp32.safetensors",
            models_dir / "background_removal/birefnet.safetensors",
        ]
        tr_ok = [p for p in tr_files if p.is_file()]
        if len(tr_ok) == len(tr_files):
            tot = sum(p.stat().st_size for p in tr_ok) / 1e9
            print(f"TRELLIS.2:      READY ({len(tr_ok)}/{len(tr_files)} files, {tot:.2f} GB)")
        else:
            print(f"TRELLIS.2:      PARTIAL/MISSING ({len(tr_ok)}/{len(tr_files)} files)")

        oscad = _find_openscad()
        if oscad:
            try:
                ver = subprocess.check_output([oscad, "--version"], stderr=subprocess.STDOUT, text=True).strip()
            except Exception:
                ver = oscad
            print(f"OpenSCAD:       READY ({ver}) [{oscad}]")
        else:
            print("OpenSCAD:       NOT INSTALLED")

        py3d = _find_3d_python()
        try:
            chk = subprocess.check_output(
                [py3d, "-c", "import trimesh, manifold3d; print(f'trimesh {trimesh.__version__}, manifold3d OK')"],
                stderr=subprocess.STDOUT,
                text=True,
            ).strip()
            print(f"Mesh venv:      READY ({chk}) [{py3d}]")
        except Exception:
            print(f"Mesh venv:      MISSING trimesh/manifold3d ({py3d})")

        slicer = _find_slicer()
        print(f"Slicer:         {'READY [' + slicer + ']' if slicer else 'NOT FOUND'}")
        print("Printer:        Elegoo Centauri Carbon 2 (256 x 256 x 256 mm)")

        if comfy_dir.exists():
            usage = shutil.disk_usage(comfy_dir)
            print(f"Storage free:   {usage.free / (1024**3):.1f} GiB on {comfy_dir}")
        count_3d = len(list(OUT_3D_DIR.iterdir())) if OUT_3D_DIR.is_dir() else 0
        print(f"Outputs:        ~/AI-Studio/3d/ ({count_3d} item(s))")

    p_st.set_defaults(func=_cmd_status)
    studio_print.register_subcommands(sub3d)

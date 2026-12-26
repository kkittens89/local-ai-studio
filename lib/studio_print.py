#!/usr/bin/env python3
"""3D Print view for Local AI Studio: Canvas slots, shared print jobs, slicing, preview, approved printing.

Backed by ~/.local/bin/hermes-3d-print. Jobs are shared with Hermes in ~/3d-prints/<slug>/.
Nothing here starts a print unless the user explicitly confirms "Approve & Print".
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HOME = Path.home()
JOBS_ROOT = Path(os.environ.get("HERMES_3D_JOBS", str(HOME / "3d-prints")))
TOOL = os.environ.get("HERMES_3D_PRINT", str(HOME / ".local/bin/hermes-3d-print"))


def _tool() -> str:
    if Path(TOOL).exists():
        return TOOL
    found = shutil.which("hermes-3d-print")
    if not found:
        raise SystemExit("hermes-3d-print is not installed (~/.local/bin/hermes-3d-print).")
    return found


def _run(args: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run([_tool(), *args], text=True, capture_output=capture)


def slots(as_json: bool = False) -> int:
    data = _run(["slots", "--json"], capture=True)
    if data.returncode != 0:
        sys.stderr.write(data.stderr)
        return data.returncode
    info = json.loads(data.stdout)
    if as_json:
        print(json.dumps(info, indent=2))
        return 0
    print("Canvas slots (Elegoo Centauri Carbon 2):")
    for s in info["slots"]:
        warn = ""
        if not s["loaded"]:
            warn = "  [EMPTY]"
        elif s["type"] != "PLA":
            warn = f"  [WARNING: {s['type']} - not for PLA jobs]"
        swatch = s["color_hex"] or ""
        print(f"  [#{s['position']}] {swatch:8} Position {s['position']} (tray {s['tray_id']}): "
              f"{s['material']} - {s['color_name']} ({s['min_nozzle_temp']}-{s['max_nozzle_temp']} C){warn}")
    return 0


def list_jobs(as_json: bool = False) -> list[dict]:
    jobs = []
    roots = [JOBS_ROOT]
    for root in roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            mp = d / "manifest.json"
            if mp.exists():
                try:
                    m = json.loads(mp.read_text())
                except Exception:
                    continue
                jobs.append({"dir": d, "manifest": m})
    if as_json:
        print(json.dumps([{
            "job": str(j["dir"]), "name": j["manifest"].get("name"),
            "dimensions_mm": j["manifest"].get("dimensions_mm"), "layers": j["manifest"].get("layers"),
            "estimated_time": j["manifest"].get("estimated_time"),
            "mapping": j["manifest"].get("mapping"), "slot_map": j["manifest"].get("slot_map"),
            "preview": str(j["dir"] / "preview.png"), "started_at": j["manifest"].get("started_at"),
        } for j in jobs], indent=2))
    return jobs


def show_job(job: Path) -> int:
    mp = job / "manifest.json"
    if not mp.exists():
        print(f"No manifest.json in {job}")
        return 2
    m = json.loads(mp.read_text())
    print(f"Job:        {m.get('name')}  ({job})")
    print(f"3D Viewer:  https://dh-originpc-eon17x.tail9fed2d.ts.net/3d/view/{job.name}")
    print(f"Dimensions: {' x '.join(str(v) for v in m.get('dimensions_mm') or [])} mm")
    print(f"Layers:     {m.get('layers')}    Estimated time: {m.get('estimated_time')}    Filament: {m.get('filament_used_g')} g")
    print("Colors:")
    for x in m.get("mapping") or []:
        print(f"  T{x['t']} -> Position {x['position']} (tray {x['tray_id']}): {x.get('color_name')} {x.get('material')}")
    print(f"slot_map:   {json.dumps(m.get('slot_map'))}")
    print(f"Preview:    {job / 'preview.png'}")
    if m.get("started_at"):
        print(f"Started:    {m['started_at']}")
    _show_image(job / "preview.png")
    return 0


def _show_image(path: Path) -> None:
    if not path.exists() or not sys.stdout.isatty():
        return
    if os.environ.get("KITTY_WINDOW_ID") and shutil.which("kitten"):
        subprocess.run(["kitten", "icat", "--clear", str(path)])
    elif shutil.which("chafa"):
        subprocess.run(["chafa", "--size", "80x30", str(path)])


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:40] or datetime.now().strftime("job-%H%M%S")


def request(prompt: str) -> Path:
    """Save a design prompt so Hermes can pick it up and build the model."""
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    slug = _slug(prompt)
    d = JOBS_ROOT / slug
    n = 2
    while d.exists():
        d = JOBS_ROOT / f"{slug}-{n}"
        n += 1
    d.mkdir(parents=True)
    (d / "request.json").write_text(json.dumps({
        "prompt": prompt, "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "waiting-for-hermes",
        "handoff": "Ask Hermes: design and print this (3d-print-pipeline skill).",
    }, indent=2))
    return d


def slice_job(parts: list[str], name: str, material: str) -> int:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    out = JOBS_ROOT / _slug(name)
    return _run(["slice", "--parts", *parts, "--out-dir", str(out), "--name", _slug(name), "--material", material]).returncode


def print_job(job: Path, approved: bool, dry_run: bool) -> int:
    args = ["print", "--job", str(job)]
    if approved:
        args.append("--approved")
    if dry_run:
        args.append("--dry-run")
    return _run(args).returncode


def forward(subcmd: str, rest: list[str]) -> int:
    """Pass generation commands straight to hermes-3d-print (from-svg / from-image / relief / from-prompt).

    These only generate STLs, slice and write preview.png. They never print.
    """
    return _run([subcmd, *rest]).returncode


def open_slicer(job: Path) -> int:
    return _run(["open-slicer", "--job", str(job)]).returncode


# ---------------------------------------------------------------- interactive view
def _ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def _confirm(question: str) -> bool:
    return _ask(question + " [y/N]: ").lower() in ("y", "yes")


def _job_menu(job: Path) -> None:
    while True:
        print()
        show_job(job)
        print("\n  1) Re-slice with different Canvas positions")
        print("  2) Open in Elegoo Slicer")
        print("  3) Dry-run print check (no upload, no start)")
        print("  4) Approve & Print")
        print("  5) Back")
        c = _ask("Choose: ")
        if c == "1":
            m = json.loads((job / "manifest.json").read_text())
            parts = []
            slots(False)
            for p in m.get("parts", []):
                pos = _ask(f"Canvas position for {Path(p['file']).name} (now {p['position']}): ") or str(p["position"])
                parts.append(f"{p['file']}:{pos}")
            rc = _run(["slice", "--parts", *parts, "--out-dir", str(job), "--name", m.get("name") or job.name,
                       "--material", m.get("material", "PLA")]).returncode
            print("Re-sliced." if rc == 0 else "Slice refused or failed (see message above).")
        elif c == "2":
            open_slicer(job)
        elif c == "3":
            print_job(job, approved=True, dry_run=True)
        elif c == "4":
            if _confirm("Approve this preview and START the print on the Centauri Carbon 2?"):
                print_job(job, approved=True, dry_run=False)
            else:
                print("Not printed.")
        else:
            return


def interactive() -> int:
    while True:
        print("\n=== 3D Print (Centauri Carbon 2 + Canvas) ===")
        slots(False)
        jobs = list_jobs()
        print("\nJobs in ~/3d-prints:")
        for i, j in enumerate(jobs, 1):
            m = j["manifest"]
            print(f"  {i}) {m.get('name')}  {' x '.join(str(v) for v in m.get('dimensions_mm') or [])} mm  "
                  f"layers {m.get('layers')}  {m.get('estimated_time')}")
        if not jobs:
            print("  (none yet)")
        print("\n  i) Sculpt 3D from Image(s) (1-4 views: front + optional back/left/right, local Hunyuan3D-2mv)")
        print("  g) Generate from Prompt (local Qwen 4 designs the STL, then slice + preview)")
        print("  v) Generate from SVG / Image (flat 2D logo relief magnet, coaster, keychain, badge, plaque)")
        print("  p) Save a design prompt for Hermes")
        print("  s) Slice STL parts with Canvas positions")
        print("  r) Refresh slots")
        print("  b) Back")
        c = _ask("Open job # or choose: ").lower()
        if c.isdigit() and 1 <= int(c) <= len(jobs):
            _job_menu(jobs[int(c) - 1]["dir"])
        elif c == "g":
            prompt = _ask("Describe the object (e.g. 40x20x15mm cable clip with a 6mm channel): ")
            if prompt:
                name = _ask("Job name (blank = from description): ")
                colors = _ask("Colors (blank = black, e.g. black,white): ")
                eng = _ask("Engine [local/claude] (blank = local Qwen 4): ").lower()
                args = ["from-prompt", prompt]
                if name:
                    args += ["--name", name]
                if colors:
                    args += ["--colors", colors]
                if eng in ("local", "claude"):
                    args += ["--engine", eng]
                rc = _run(args).returncode
                print("Generated, sliced and previewed. Nothing was printed; approve only after reviewing the preview."
                      if rc == 0 else "Generation or slicing did not finish (see message above).")
        elif c == "i":
            front = _ask("Front image path (.png/.jpg/.webp): ")
            if front:
                front = str(Path(front).expanduser())
                back = _ask("Back image path (optional, blank to skip): ")
                left = _ask("Left image path (optional, blank to skip): ")
                right = _ask("Right image path (optional, blank to skip): ")
                name = _ask("Job name (blank = file name): ")
                height = _ask("Target height mm (blank = 80): ") or "80"
                color = _ask("Filament color (blank = white): ")
                quality = _ask("Quality [fast/standard/high] (blank = standard): ") or "standard"
                args = ["from-image", front, "--height", height, "--quality", quality]
                if back:
                    args += ["--back", str(Path(back).expanduser())]
                if left:
                    args += ["--left", str(Path(left).expanduser())]
                if right:
                    args += ["--right", str(Path(right).expanduser())]
                if name:
                    args += ["--name", name]
                if color:
                    args += ["--color", color]
                rc = _run(args).returncode
                print("Sculpted, sliced and previewed. Nothing was printed; approve only after reviewing the preview."
                      if rc == 0 else "Sculpting or slicing did not finish (see message above).")
        elif c == "v":
            src = _ask("SVG or image file (.svg/.png/.jpg/.webp): ")
            if src:
                src = str(Path(src).expanduser())
                name = _ask("Job name (blank = file name): ")
                preset = _ask("Preset [magnet/coaster/keychain/badge/plaque] (blank = magnet): ").lower() or "magnet"
                colors = _ask("Colors base,emblem (blank = black,white): ")
                args = ["from-svg" if src.lower().endswith(".svg") else "relief", "--input", src, "--preset", preset]
                if name:
                    args += ["--name", name]
                if colors:
                    args += ["--colors", colors]
                rc = _run(args).returncode
                print("Generated, sliced and previewed. Nothing was printed; approve only after reviewing the preview."
                      if rc == 0 else "Generation or slicing did not finish (see message above).")
        elif c == "p":
            prompt = _ask("Describe the object: ")
            if prompt:
                d = request(prompt)
                print(f"Saved request: {d / 'request.json'}")
                print(f"Ask Hermes: \"Design and print this: {prompt}\" (job folder {d.name}).")
        elif c == "s":
            raw = _ask("Parts as file.stl:POSITION, separated by spaces: ")
            name = _ask("Job name: ") or "print-job"
            if raw:
                slice_job(raw.split(), name, "PLA")
        elif c == "r":
            continue
        else:
            return 0


def register_subcommands(sub3d) -> None:
    p = sub3d.add_parser("print", help="3D Print view: Canvas slots, shared jobs, slice, preview, approved print")
    sp = p.add_subparsers(dest="print_cmd")
    sp.add_parser("menu", help="Interactive 3D Print view")
    s = sp.add_parser("slots", help="Show live Canvas slots (read-only)")
    s.add_argument("--json", action="store_true")
    j = sp.add_parser("jobs", help="List shared print jobs in ~/3d-prints")
    j.add_argument("--json", action="store_true")
    sh = sp.add_parser("show", help="Show a job summary and preview")
    sh.add_argument("job")
    rq = sp.add_parser("request", help="Save a design prompt for Hermes")
    rq.add_argument("prompt")
    sl = sp.add_parser("slice", help="Slice STL parts mapped to Canvas positions 1-4")
    sl.add_argument("--parts", nargs="+", required=True)
    sl.add_argument("--name", required=True)
    sl.add_argument("--material", default="PLA", choices=["PLA", "PETG"])
    o = sp.add_parser("open", help="Open a job in Elegoo Slicer")
    o.add_argument("job")
    pr = sp.add_parser("approve", help="Approve & Print a job (requires --approved)")
    pr.add_argument("job")
    pr.add_argument("--approved", action="store_true")
    pr.add_argument("--dry-run", action="store_true")
    for alias, hlp in (("from-image", "1-4 image(s) (front + optional --back/--left/--right) -> 3D STL via local Hunyuan3D-2mv, slice + preview"),
                       ("sculpt", "Alias of from-image (local Hunyuan3D-2mv 3D mesh from 1-4 images)"),
                       ("from-svg", "SVG logo -> flat relief STLs (magnet/coaster/keychain/badge/plaque), slice + preview"),
                       ("relief", "SVG or image -> flat relief STLs, slice + preview"),
                       ("from-prompt", "Text prompt -> STL via local Qwen 4 (or --engine claude), slice + preview")):
        g = sp.add_parser(alias, help=hlp + "; never prints. Options are passed to hermes-3d-print (add --help)",
                          add_help=False)
        g.add_argument("rest", nargs=argparse.REMAINDER)

    def _dispatch(args):
        rc = _dispatch_inner(args)
        if rc:
            raise SystemExit(rc)
        return rc

    def _dispatch_inner(args):
        cmd = args.print_cmd or "menu"
        if cmd == "menu":
            return interactive()
        if cmd == "slots":
            return slots(args.json)
        if cmd == "jobs":
            list_jobs(args.json)
            if not args.json:
                for jb in list_jobs():
                    m = jb["manifest"]
                    print(f"{m.get('name')}  {jb['dir']}  layers {m.get('layers')}  {m.get('estimated_time')}")
            return 0
        if cmd == "show":
            return show_job(Path(args.job).expanduser())
        if cmd == "request":
            print(request(args.prompt) / "request.json")
            return 0
        if cmd == "slice":
            return slice_job(args.parts, args.name, args.material)
        if cmd == "open":
            return open_slicer(Path(args.job).expanduser())
        if cmd in ("from-svg", "from-image", "sculpt", "relief", "from-prompt"):
            return forward(cmd, list(getattr(args, "rest", []) or []))
        if cmd == "approve":
            return print_job(Path(args.job).expanduser(), args.approved, args.dry_run)
        return 1

    p.set_defaults(func=_dispatch)


if __name__ == "__main__":
    sys.exit(interactive())

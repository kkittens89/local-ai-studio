#!/usr/bin/env python3
"""3D mesh repair, print-prep, and build-volume checker for FDM 3D printing."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

PRINTER_PROFILES = {
    "cc2": {"name": "Elegoo Centauri Carbon 2", "volume_mm": (256.0, 256.0, 256.0)},
    "centauri-carbon-2": {"name": "Elegoo Centauri Carbon 2", "volume_mm": (256.0, 256.0, 256.0)},
    "generic-220": {"name": "Generic 220mm FDM", "volume_mm": (220.0, 220.0, 250.0)},
    "generic-256": {"name": "Generic 256mm CoreXY", "volume_mm": (256.0, 256.0, 256.0)},
    "generic-300": {"name": "Generic 300mm FDM", "volume_mm": (300.0, 300.0, 300.0)},
}


def load_as_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        return loaded.copy()
    if isinstance(loaded, trimesh.Scene):
        geoms = []
        for g in loaded.dump():
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                geoms.append(g)
        if not geoms:
            raise ValueError(f"No triangle mesh geometry found in {path}")
        if len(geoms) == 1:
            return geoms[0].copy()
        return trimesh.util.concatenate(geoms)
    raise ValueError(f"Unsupported 3D object type in {path}: {type(loaded).__name__}")


def mesh_stats(mesh: trimesh.Trimesh) -> dict:
    ext = [round(float(v), 2) for v in mesh.extents] if len(mesh.vertices) else [0.0, 0.0, 0.0]
    bmin = [round(float(v), 3) for v in mesh.bounds[0]] if len(mesh.vertices) else [0.0, 0.0, 0.0]
    bmax = [round(float(v), 3) for v in mesh.bounds[1]] if len(mesh.vertices) else [0.0, 0.0, 0.0]
    try:
        comps = len(mesh.split(only_watertight=False))
    except Exception:
        comps = 1
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "volume_mm3": round(float(abs(mesh.volume)), 2) if mesh.is_watertight else None,
        "extents_mm": ext,
        "bounds_min": bmin,
        "bounds_max": bmax,
        "components": int(comps),
    }


def clean_mesh(mesh: trimesh.Trimesh, keep_all: bool = False) -> tuple[trimesh.Trimesh, int]:
    mesh = mesh.copy()
    mesh.merge_vertices()
    if len(mesh.faces) > 0:
        mesh.update_faces(mesh.unique_faces())
        mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()

    dropped = 0
    if not keep_all and len(mesh.faces) > 0:
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            parts.sort(key=lambda m: float(m.area), reverse=True)
            mesh = parts[0]
            dropped = len(parts) - 1

    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_inversion(mesh)
    return mesh, dropped


def voxel_remesh(mesh: trimesh.Trimesh, resolution: int = 192) -> trimesh.Trimesh:
    max_ext = float(np.max(mesh.extents))
    if max_ext <= 0:
        return mesh
    pitch = max_ext / float(max(32, resolution))
    vox = mesh.voxelized(pitch=pitch)
    vox = vox.fill()
    remeshed = vox.marching_cubes
    # marching_cubes returns grid-index coordinates; map back to mesh space
    remeshed.apply_transform(vox.transform)
    remeshed.merge_vertices()
    trimesh.repair.fix_normals(remeshed)
    trimesh.repair.fix_winding(remeshed)
    trimesh.repair.fix_inversion(remeshed)
    return remeshed


def repair_geometry(mesh: trimesh.Trimesh, mode: str = "auto", voxel_res: int = 192) -> tuple[trimesh.Trimesh, str]:
    if mode == "voxel":
        return voxel_remesh(mesh, resolution=voxel_res), "voxel"

    mesh = mesh.copy()
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
        mesh.merge_vertices()
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fix_winding(mesh)
        trimesh.repair.fix_inversion(mesh)
        if mesh.is_watertight:
            return mesh, "fill_holes"

    if mode == "fill":
        return mesh, "fill_holes"

    # auto mode: if still non-watertight, try voxel solid remesh
    if not mesh.is_watertight:
        try:
            remeshed = voxel_remesh(mesh, resolution=voxel_res)
            if remeshed.is_watertight and len(remeshed.faces) > 0:
                return remeshed, f"voxel_remesh({voxel_res})"
        except Exception:
            pass
    return mesh, "already_watertight" if mesh.is_watertight else "partial_repair"


def orient_and_scale(
    mesh: trimesh.Trimesh,
    src_ext: str,
    y_up: bool | None = None,
    drop_to_bed: bool = True,
    height_mm: float | None = None,
    max_mm: float | None = None,
    scale: float | None = None,
    default_height_mm: float = 80.0,
) -> tuple[trimesh.Trimesh, list[str]]:
    mesh = mesh.copy()
    notes: list[str] = []

    if y_up is None:
        y_up = src_ext.lower() in (".glb", ".gltf")
    if y_up:
        rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
        mesh.apply_transform(rot)
        notes.append("rotated +90° X (Y-up -> Z-up)")

    ext = mesh.extents
    factor = None
    if scale is not None:
        factor = float(scale)
        notes.append(f"scaled x{factor:.4g}")
    elif height_mm is not None and ext[2] > 0:
        factor = float(height_mm) / float(ext[2])
        notes.append(f"scaled height to {height_mm:g} mm")
    elif max_mm is not None and float(np.max(ext)) > 0:
        factor = float(max_mm) / float(np.max(ext))
        notes.append(f"scaled max dimension to {max_mm:g} mm")
    elif src_ext.lower() in (".glb", ".gltf") and float(np.max(ext)) < 10.0 and ext[2] > 0:
        factor = float(default_height_mm) / float(ext[2])
        notes.append(f"auto-scaled unit GLB to {default_height_mm:g} mm tall")

    if factor is not None and factor > 0:
        mesh.apply_scale(factor)

    if drop_to_bed and len(mesh.vertices) > 0:
        bmin, bmax = mesh.bounds
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        mesh.apply_translation([-cx, -cy, -bmin[2]])
        notes.append("centered X/Y and dropped min_z to 0.0 mm")

    return mesh, notes


def check_build_volume(mesh: trimesh.Trimesh, printer_key: str = "cc2") -> dict:
    profile = PRINTER_PROFILES.get(printer_key, PRINTER_PROFILES["cc2"])
    vol = profile["volume_mm"]
    ext = [round(float(v), 2) for v in mesh.extents] if len(mesh.vertices) else [0.0, 0.0, 0.0]
    fits = all(ext[i] <= vol[i] + 1e-6 for i in range(3))
    warnings = []
    if not fits:
        warnings.append(
            f"Exceeds {profile['name']} build volume ({vol[0]:g}x{vol[1]:g}x{vol[2]:g} mm): "
            f"model is {ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm"
        )
    if any(0 < d < 5.0 for d in ext):
        warnings.append(
            f"Thin/tiny dimension detected ({ext[0]:.1f}x{ext[1]:.1f}x{ext[2]:.1f} mm) — check wall thickness before printing"
        )
    if not mesh.is_watertight:
        warnings.append("Mesh is NOT watertight — try '--repair-mode voxel' or repair in slicer before printing")
    return {
        "printer": profile["name"],
        "printer_key": printer_key,
        "build_volume_mm": list(vol),
        "fits": fits,
        "warnings": warnings,
    }


def run_repair(args) -> dict:
    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input 3D file not found: {src}")
    out = Path(args.out).expanduser().resolve() if args.out else src.with_name(f"{src.stem}-repaired.stl")
    out.parent.mkdir(parents=True, exist_ok=True)

    mesh = load_as_mesh(src)
    before = mesh_stats(mesh)

    mesh, dropped_components = clean_mesh(mesh, keep_all=args.keep_all)
    mesh, repair_method = repair_geometry(mesh, mode=args.repair_mode, voxel_res=args.voxel_res)

    y_up = True if args.y_up else (False if args.no_y_up else None)
    mesh, orient_notes = orient_and_scale(
        mesh,
        src_ext=src.suffix,
        y_up=y_up,
        drop_to_bed=not args.no_drop_to_bed,
        height_mm=args.height_mm,
        max_mm=args.max_mm,
        scale=args.scale,
        default_height_mm=args.default_height_mm,
    )

    mesh.export(str(out))
    after = mesh_stats(mesh)
    fit = check_build_volume(mesh, printer_key=args.printer)

    return {
        "input": str(src),
        "output": str(out),
        "repair_method": repair_method,
        "dropped_components": dropped_components,
        "notes": orient_notes,
        "before": before,
        "after": after,
        "printer_check": fit,
    }


def run_inspect(args) -> dict:
    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input 3D file not found: {src}")
    mesh = load_as_mesh(src)
    stats = mesh_stats(mesh)
    fit = check_build_volume(mesh, printer_key=args.printer)
    return {
        "input": str(src),
        "stats": stats,
        "printer_check": fit,
    }


def print_report(rep: dict, is_inspect: bool = False) -> None:
    if is_inspect:
        st = rep["stats"]
        pc = rep["printer_check"]
        ext = st["extents_mm"]
        print(f"File:       {rep['input']}")
        print(f"Geometry:   {st['vertices']:,} verts, {st['faces']:,} faces, {st['components']} component(s)")
        print(f"Watertight: {'YES' if st['watertight'] else 'NO'}")
        print(f"Size (mm):  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  (min_z={st['bounds_min'][2]:.2f})")
        print(f"Printer:    {pc['printer']} ({pc['build_volume_mm'][0]:g}x{pc['build_volume_mm'][1]:g}x{pc['build_volume_mm'][2]:g} mm) -> {'FITS' if pc['fits'] else 'TOO LARGE'}")
        for w in pc["warnings"]:
            print(f"WARNING:    {w}")
        return

    b = rep["before"]
    a = rep["after"]
    pc = rep["printer_check"]
    ext = a["extents_mm"]
    print(f"Saved:      {rep['output']}")
    print(f"Repair:     {rep['repair_method']}" + (f" (dropped {rep['dropped_components']} floating part(s))" if rep["dropped_components"] else ""))
    if rep["notes"]:
        print(f"Transform:  {'; '.join(rep['notes'])}")
    print(f"Watertight: {'YES' if b['watertight'] else 'NO'} -> {'YES' if a['watertight'] else 'NO'} ({a['vertices']:,} verts, {a['faces']:,} faces)")
    print(f"Size (mm):  {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm  (min_z={a['bounds_min'][2]:.2f})")
    print(f"Printer:    {pc['printer']} ({pc['build_volume_mm'][0]:g}x{pc['build_volume_mm'][1]:g}x{pc['build_volume_mm'][2]:g} mm) -> {'FITS' if pc['fits'] else 'TOO LARGE'}")
    for w in pc["warnings"]:
        print(f"WARNING:    {w}")


def main():
    ap = argparse.ArgumentParser(prog="mesh_tools.py", description="3D mesh repair & FDM print-prep tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("repair", help="Convert, repair, orient, scale, and check a 3D mesh for FDM printing")
    pr.add_argument("input", help="Input mesh (.glb, .gltf, .obj, .ply, .stl, .3mf)")
    pr.add_argument("--out", "-o", help="Output path (.stl or .3mf)")
    pr.add_argument("--height-mm", type=float, help="Target Z height in millimeters")
    pr.add_argument("--max-mm", type=float, help="Target maximum bounding-box dimension in millimeters")
    pr.add_argument("--scale", type=float, help="Explicit uniform scale factor")
    pr.add_argument("--default-height-mm", type=float, default=80.0, help="Auto-scale target for unit-sized GLB meshes")
    pr.add_argument("--repair-mode", choices=["auto", "fill", "voxel"], default="auto")
    pr.add_argument("--voxel-res", type=int, default=192, help="Voxel remesh resolution along longest axis")
    pr.add_argument("--keep-all", action="store_true", help="Keep all disconnected components instead of largest only")
    pr.add_argument("--no-drop-to-bed", action="store_true", help="Do not center X/Y or shift min_z to 0.0")
    pr.add_argument("--y-up", action="store_true", help="Force Y-up to Z-up rotation")
    pr.add_argument("--no-y-up", action="store_true", help="Disable automatic Y-up to Z-up rotation for GLB/GLTF")
    pr.add_argument("--printer", choices=list(PRINTER_PROFILES.keys()), default="cc2")
    pr.add_argument("--json", action="store_true")

    pi = sub.add_parser("inspect", help="Inspect mesh dimensions, watertightness, and printer build volume fit")
    pi.add_argument("input")
    pi.add_argument("--printer", choices=list(PRINTER_PROFILES.keys()), default="cc2")
    pi.add_argument("--json", action="store_true")

    args = ap.parse_args()
    if args.cmd == "repair":
        rep = run_repair(args)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print_report(rep, is_inspect=False)
    elif args.cmd == "inspect":
        rep = run_inspect(args)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print_report(rep, is_inspect=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Game asset post-processing helpers for Local AI Studio."""
import argparse
import math
import os
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


def parse_size(s: str) -> tuple[int, int]:
    parts = s.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size '{s}', expected WxH (e.g. 256x256)")
    return int(parts[0]), int(parts[1])


def remove_solid_bg(img: Image.Image, tolerance: float = 40.0) -> Image.Image:
    """Flood-fill background removal from all 4 borders based on corner color."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w, _ = arr.shape

    # Sample the 4 corners and pick median RGB as background reference
    corners = np.array([
        arr[0, 0, :3],
        arr[0, w - 1, :3],
        arr[h - 1, 0, :3],
        arr[h - 1, w - 1, :3],
    ])
    bg = np.median(corners, axis=0)

    dist = np.linalg.norm(arr[:, :, :3] - bg, axis=2)
    visited = np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)
    q = deque()

    def try_seed(y: int, x: int):
        if not visited[y, x] and dist[y, x] <= tolerance:
            visited[y, x] = True
            q.append((y, x))

    for x in range(w):
        try_seed(0, x)
        try_seed(h - 1, x)
    for y in range(h):
        try_seed(y, 0)
        try_seed(y, w - 1)

    while q:
        y, x = q.popleft()
        mask[y, x] = True
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                if dist[ny, nx] <= tolerance:
                    visited[ny, nx] = True
                    q.append((ny, nx))

    out = np.array(rgba, dtype=np.uint8)
    out[mask, 3] = 0

    # Soften 1-pixel fringe adjacent to removed background
    soft_tol = tolerance * 1.45
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    adj = (
        padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    ) & (~mask)
    fringe = adj & (dist <= soft_tol)
    if np.any(fringe):
        alpha_scale = np.clip((dist[fringe] - tolerance) / max(soft_tol - tolerance, 1.0), 0.0, 1.0)
        out[fringe, 3] = (out[fringe, 3].astype(np.float32) * alpha_scale).astype(np.uint8)

    return Image.fromarray(out, "RGBA")


def trim_alpha(img: Image.Image, pad: int = 2) -> Image.Image:
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if not bbox:
        return rgba
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(rgba.width, bbox[2] + pad)
    y1 = min(rgba.height, bbox[3] + pad)
    return rgba.crop((x0, y0, x1, y1))


def quantize_colors(img: Image.Image, colors: int) -> Image.Image:
    rgba = img.convert("RGBA")
    alpha = rgba.getchannel("A")
    rgb = rgba.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGBA")
    rgb.putalpha(alpha)
    return rgb


def cmd_process(args):
    img = Image.open(args.input).convert("RGBA")
    if args.remove_bg:
        img = remove_solid_bg(img, tolerance=args.bg_tolerance)
    if args.trim:
        img = trim_alpha(img)
    if args.pixelize:
        n = args.pixelize
        small_w = max(1, img.width // n)
        small_h = max(1, img.height // n)
        img = img.resize((small_w, small_h), Image.Resampling.NEAREST)
        if not args.size:
            img = img.resize((small_w * n, small_h * n), Image.Resampling.NEAREST)
    if args.size:
        w, h = parse_size(args.size)
        resample = Image.Resampling.NEAREST if args.nearest or args.pixelize else Image.Resampling.LANCZOS
        img = img.resize((w, h), resample)
    if args.colors:
        img = quantize_colors(img, args.colors)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    img.save(args.output, "PNG")
    print(f"Saved {args.output} ({img.width}x{img.height}, {img.mode})")


def cmd_pack(args):
    paths = []
    for item in args.inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.png")))
        else:
            paths.append(p)
    if not paths:
        raise SystemExit("No PNG files found to pack.")
    imgs = [Image.open(p).convert("RGBA") for p in paths]
    tw = max(i.width for i in imgs)
    th = max(i.height for i in imgs)
    cols = args.cols or math.ceil(math.sqrt(len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    pad = args.padding
    sheet = Image.new("RGBA", (cols * (tw + pad) - pad, rows * (th + pad) - pad), (0, 0, 0, 0))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        x = c * (tw + pad) + (tw - im.width) // 2
        y = r * (th + pad) + (th - im.height) // 2
        sheet.paste(im, (x, y), im)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, "PNG")
    print(f"Packed {len(imgs)} sprites into {args.out} ({sheet.width}x{sheet.height}, {cols}x{rows}, tile {tw}x{th})")


def cmd_slice(args):
    sheet = Image.open(args.sheet).convert("RGBA")
    tw, th = parse_size(args.tile)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = sheet.width // tw
    rows = sheet.height // th
    count = 0
    for r in range(rows):
        for c in range(cols):
            tile = sheet.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th))
            if args.skip_empty and tile.getbbox() is None:
                continue
            out_path = out_dir / f"tile_{count:03d}.png"
            tile.save(out_path, "PNG")
            count += 1
    print(f"Sliced {count} tiles ({tw}x{th}) into {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Local AI Studio game asset tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="Post-process an image into a game asset")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--size", help="Resize to WxH")
    p.add_argument("--pixelize", type=int, help="Downscale factor for crisp pixel art (e.g. 8 or 16)")
    p.add_argument("--colors", type=int, help="Reduce palette to N colors (e.g. 16, 32, 64)")
    p.add_argument("--remove-bg", action="store_true", help="Remove solid background using corner flood-fill")
    p.add_argument("--bg-tolerance", type=float, default=40.0, help="RGB distance tolerance for --remove-bg")
    p.add_argument("--trim", action="store_true", help="Trim transparent border")
    p.add_argument("--nearest", action="store_true", help="Use nearest-neighbor resize")
    p.set_defaults(func=cmd_process)

    pk = sub.add_parser("pack", help="Pack PNG sprites into a uniform sprite sheet")
    pk.add_argument("inputs", nargs="+")
    pk.add_argument("--out", required=True)
    pk.add_argument("--cols", type=int)
    pk.add_argument("--padding", type=int, default=0)
    pk.set_defaults(func=cmd_pack)

    sl = sub.add_parser("slice", help="Slice a sprite sheet into individual PNG tiles")
    sl.add_argument("sheet")
    sl.add_argument("--tile", required=True, help="Tile size WxH")
    sl.add_argument("--out-dir", required=True)
    sl.add_argument("--skip-empty", action="store_true")
    sl.set_defaults(func=cmd_slice)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

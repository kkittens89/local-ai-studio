# Local AI Studio — Quick Guide

Everything runs locally on your RTX 3080 (16 GB VRAM). ComfyUI starts automatically when needed, and LM Studio stays running for your coding agents.

## How to Open It
- **App Launcher:** Search **Local AI Studio** (or **Godot Engine 4.8**)
- **Terminal:** Type `studio` for the interactive menu

## The 5 Commands Worth Remembering
```bash
studio                                                  # Interactive menu
studio image "cozy tavern, candlelight" --size 1280x720 # Make an image (~5-10s)
studio asset "iron sword" --style icon --remove-bg      # Make a transparent game asset
studio video IMAGE.png "flickering firelight"           # Animate an image into MP4
studio free                                             # Free GPU VRAM when done
```

## Where Your Files Go
- Images: `~/AI-Studio/images/`
- Game assets: `~/AI-Studio/assets/`
- Videos: `~/AI-Studio/videos/`
- Games: `~/Games/<name>/` (Godot 4.8) or `~/Games/vibes/<name>/` (Web / Game Vibes)
- ComfyUI editor: `studio comfy open` -> `http://127.0.0.1:8188`

## Image -> Video Flow
1. Make a picture: `studio image "misty pine forest at dawn" --size 1280x720`
2. Animate it: `studio video ~/AI-Studio/images/<file>.png "gentle morning fog drifting" --frames 49`
   *(Tip: add `--unload-llm` for heavier 81-frame clips; LM Studio automatically reloads when the render finishes.)*

## Making Games with AI (`pi` or `hermes`)
Run `studio game my-rpg` (or open `pi` / `hermes` in any game folder) and ask:
> *"Build a 2D dungeon crawler in Godot and use `studio asset` to generate the hero, enemies, floor tiles, and item icons."*

Both `pi` and `hermes` already have the `local-ai-studio` and `omarchy-make-game` skills installed.

## Quick Troubleshooting
- Check GPU / VRAM / services: `studio status`
- GPU feels warm or VRAM is full: `studio stop` (stops ComfyUI, leaves LM Studio untouched)
- View ComfyUI logs: `studio comfy logs`

# Local AI Studio — Quick Guide

Everything runs locally on your GPU. ComfyUI starts automatically when needed, and LM Studio serves hardware-matched coding LLMs for your coding agents (`pi` / `hermes`).

## How to Open It
- **App Launcher:** Search **Local AI Studio** (or **Godot Engine 4.8**)
- **Terminal:** Type `studio` for the interactive menu

## The Commands Worth Remembering
```bash
studio                                                  # Interactive menu
studio models recommend                                 # Recommend coding LLMs for your GPU & drives
studio models setup --role all --dry-run                # Preview download + LM Studio/pi integration
studio model use agent                                  # Switch LM Studio to the 'agent' role model
studio model restore                                    # Put back whatever LLM was loaded before
studio image "cozy tavern, candlelight" --size 1280x720 # Make an image (~5-10s)
studio asset "iron sword" --style icon --remove-bg      # Make a transparent game asset
studio video IMAGE.png "flickering firelight"           # Animate an image into MP4
studio free                                             # Free GPU VRAM when done
```

## Hardware-Matched Coding Models
Run `studio models recommend` to detect your GPU VRAM, system RAM, and storage drives, and see the best coding models for your machine (`agent`, `code`, `fast`, and `heavy` roles).

Run `studio models setup --role all` when you are ready to download them onto a secondary storage drive, symlink them into LM Studio, and wire them into `~/.pi/agent/models.json` with `maxTokens: 16384` (preventing reasoning models from truncating mid-thought).

`studio model use`, `studio model auto`, and `studio model restore` load models with `--parallel 1` (override with `STUDIO_LLM_PARALLEL`) and first ask a running ComfyUI to free its VRAM, so the LLM gets the whole GPU. On 16 GB GPUs, Devstral Small 2 24B (Q3_K_M) uses a 16K context window, which fits safely; 24K+ can run out of memory.

## Where Your Files Go
- Images: `~/AI-Studio/images/`
- Game assets: `~/AI-Studio/assets/`
- Videos: `~/AI-Studio/videos/`
- Games: `~/Games/<name>/` (Godot 4.8) or `~/Games/vibes/<name>/` (Web / Game Vibes)
- Model routing config: `~/.config/local-ai-studio/models.json`
- ComfyUI editor: `studio comfy open` -> `http://127.0.0.1:8188`

## Image -> Video Flow
1. Make a picture: `studio image "misty pine forest at dawn" --size 1280x720`
2. Animate it: `studio video ~/AI-Studio/images/<file>.png "gentle morning fog drifting" --frames 49`
   *(Tip: add `--unload-llm` for heavier 81-frame clips; LM Studio automatically reloads when the render finishes.)*

## Making Games with AI (`pi` or `hermes`)
Run `studio game my-rpg` (or `studio game my-rpg --model agent --thinking off`) and ask:
> *"Build a 2D dungeon crawler in Godot and use `studio asset` to generate the hero, enemies, floor tiles, and item icons."*

`studio game` automatically defaults `pi` to `--thinking low` for reasoning models (and `--thinking off` for non-reasoning models) so it writes files right away instead of spending minutes overthinking.

## Quick Troubleshooting
- Check GPU / VRAM / services / routing: `studio status`
- Check or restore LM Studio's active model: `studio model current` / `studio model restore`
- GPU feels warm or VRAM is full: `studio stop` (stops ComfyUI, leaves LM Studio untouched)
- View ComfyUI logs: `studio comfy logs`

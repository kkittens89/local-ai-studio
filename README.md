# Local AI Studio

A small, easy-to-remember toolkit for running **local AI image, video, and game-asset generation** on Linux, wired into game development with **Godot 4** and AI coding agents (**pi** / **hermes**).

Everything is driven by one command: **`studio`** (or the **Local AI Studio** app-menu entry, which opens an interactive menu).

## Features

- **Images** – fast text-to-image with Z-Image-Turbo through the ComfyUI API.
- **Game assets** – sprites, pixel art, icons, tiles, and concept art, with optional background removal, trimming, pixelizing, and palette reduction.
- **Sprite-sheet tools** – `asset_tools.py` can post-process images, pack sprites into sheets, and slice sheets into tiles.
- **Video** – image-to-video with Wan 2.2 14B (4-step LightX2V fast LoRAs).
- **Games** – `studio game <name>` scaffolds a Godot 4 project (or a Web / Game Vibes folder) and can launch `pi` or `hermes` in it.
- **Hands-off ComfyUI** – starts ComfyUI on demand, stops it, and frees VRAM with simple commands.
- **Agent skills** – installs a `local-ai-studio` skill for `pi` and `hermes` so they can generate art while building games.

## Requirements

- Linux with an NVIDIA GPU (developed on an RTX 3080 Laptop, 16 GB VRAM) and current NVIDIA drivers
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with a Python environment that has `requests`, `Pillow`, and `numpy` (the installer looks for `~/.local/share/comfyui-venv`)
- `bash`, `python3`; `gum` for the interactive menu (optional, falls back to help text); `xdg-utils` to open the browser or output folder
- [Godot 4.8](https://godotengine.org/) at `~/.local/bin/godot` (optional, for game projects)
- [LM Studio](https://lmstudio.ai/) CLI `lms` (optional, only used by `studio video --unload-llm` and `studio status`)
- The `foot` terminal for the desktop launcher (edit `desktop/local-ai-studio.desktop` to use another terminal)

### Models

Place these in your ComfyUI `models/` folders:

| Purpose | Files | Source |
| --- | --- | --- |
| Images / assets (diffusion model) | `diffusion_models/z_image_turbo_int8_convrot.safetensors` | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) |
| Images / assets (text encoder) | `text_encoders/qwen_3_4b_fp8_mixed.safetensors` | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) |
| Images / assets (VAE) | `vae/ae.safetensors` | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo) |
| Video (diffusion models) | `diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors`, `diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) |
| Video (4-step fast LoRAs) | `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors`, `loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) |
| Video (text encoder / VAE) | `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `vae/wan_2.1_vae.safetensors` | [Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) |

ComfyUI must be startable by a script at `<ComfyUI folder>/start-comfyui.sh` (or point `COMFYUI_START` at your own start script).

## Quick install

```bash
git clone https://github.com/kkittens89/local-ai-studio.git
cd local-ai-studio
./install.sh
```

`install.sh` needs no `sudo`, is safe to re-run, and installs:

| From repo | Installed to |
| --- | --- |
| `bin/studio` | `~/.local/bin/studio` |
| `lib/studio_cli.py`, `lib/asset_tools.py`, `workflows/*.json` | `~/.local/share/local-ai-studio/` |
| `desktop/*.desktop` | `~/.local/share/applications/` |
| `docs/guide.md` | `~/Documents/Local AI Studio Guide.md` |
| `skills/local-ai-studio/SKILL.md` | `~/.pi/agent/skills/` and `~/.hermes/skills/` (only if those folders exist) |
| – | creates `~/AI-Studio/{images,assets,videos,workflows}` and `~/Games` |

### Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `COMFYUI_DIR` | `~/ComfyUI` if it exists, otherwise the first `/run/media/$USER/*/AI/ComfyUI` (or `/media/$USER/*/AI/ComfyUI`) found | Your ComfyUI folder |
| `COMFYUI_START` | `$COMFYUI_DIR/start-comfyui.sh` | Script used to launch ComfyUI |
| `STUDIO_COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI API address |
| `STUDIO_LLM_URL` | `http://127.0.0.1:1234/v1/models` | LM Studio models endpoint (for `studio status`) |
| `STUDIO_LLM_ID` (or `LLM_MODEL_ID`) | unset: reloads whichever LLM(s) were loaded before the render | LM Studio model to reload after `studio video --unload-llm` |
| `STUDIO_LLM_CTX` | `65536` | Context length used when reloading that model |

## Usage

```bash
studio                                                  # Interactive menu
studio image "cozy medieval tavern, warm candlelight" --size 1280x720
studio asset "iron knight sword" --style icon --size 256x256 --remove-bg
studio video ~/AI-Studio/images/tavern.png "gentle flickering candlelight" --frames 49
studio game my-rpg                                      # Scaffold a game project
studio comfy open|start|stop|status|logs
studio godot                                            # Launch Godot 4.8
studio status                                           # GPU VRAM, LM Studio, ComfyUI, Godot
studio free                                             # Unload ComfyUI models from VRAM
studio stop                                             # Stop ComfyUI and free VRAM
studio guide                                            # Show the quick guide
```

Add `--out PATH` to choose the output file, `--seed N` for reproducibility, `--quiet` to print only the saved path, or `--json` for metadata.

Asset styles: `icon`, `sprite`, `pixel`, `tile`, `concept`.

Sprite-sheet helpers:

```bash
~/.local/share/local-ai-studio/asset_tools.py process in.png out.png --remove-bg --trim --size 128x128 --colors 32
~/.local/share/local-ai-studio/asset_tools.py pack ./frames/ --out ./assets/sheet.png --cols 4
~/.local/share/local-ai-studio/asset_tools.py slice ./assets/sheet.png --tile 64x64 --out-dir ./sliced/
```

### VRAM note

Z-Image-Turbo fits alongside a loaded local LLM. For heavier video clips (for example 81 frames or 832x480), add `--unload-llm`: the LM Studio model is unloaded before rendering and reloaded automatically afterwards (the same model(s) that were loaded before, or `STUDIO_LLM_ID` if set).

## Output folders

```
~/AI-Studio/
├── images/      studio image
├── assets/      studio asset
├── videos/      studio video
└── workflows/   copies of the ComfyUI API workflows
~/Games/<name>/          Godot 4 projects (studio game)
~/Games/vibes/<name>/    Web / Game Vibes projects
```

Logs and the ComfyUI PID live in `~/.local/state/local-ai-studio/`.

## pi / hermes integration

After installing, `pi` and `hermes` have the `local-ai-studio` skill. Open either agent in a game folder and ask, for example:

> Build a 2D dungeon crawler in Godot and use `studio asset` to generate the hero, enemies, floor tiles, and item icons.

## Repository layout

```
bin/studio                      launcher + interactive menu
lib/studio_cli.py               CLI engine (ComfyUI API, image/asset/video commands)
lib/asset_tools.py              background removal, pixelize, palette, pack, slice
workflows/                      ComfyUI API workflows (Z-Image-Turbo, Wan 2.2 I2V fast)
desktop/                        app-menu launchers
skills/local-ai-studio/SKILL.md agent skill for pi / hermes
docs/guide.md                   quick guide
install.sh                      installer
```

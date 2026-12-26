# Local AI Studio

A small, easy-to-remember toolkit for running **local AI image, video, game-asset generation, and hardware-matched coding LLMs** on Linux, wired into game development with **Godot 4**, **LM Studio**, and AI coding agents (**pi** / **hermes**).

Everything is driven by one command: **`studio`** (or the **Local AI Studio** app-menu entry, which opens an interactive menu).

## Features

- **Hardware-aware LLM advisor** – detects your GPU VRAM (NVIDIA / AMD / Apple Silicon / CPU), system RAM, CPU cores, and mounted storage drives, then recommends GGUF coding models matched to your hardware tier (`<=8 GB`, `12 GB`, `16 GB`, `24 GB`, `48 GB+`).
- **One-command LM Studio + `pi` integration** – `studio models setup` downloads verified GGUFs onto your largest storage drive (keeping `/home` lean), symlinks them into LM Studio, merges them into `~/.pi/agent/models.json` with VRAM-safe `contextWindow`/`maxTokens` values, enables Flash Attention and a `q8_0` KV cache in LM Studio's per-model load defaults, tunes `pi`'s auto-compaction in `~/.pi/agent/settings.json`, and writes role-based routing (`agent`, `code`, `fast`, `heavy`).
- **Smart model switching & restore** – `studio model use <role>` and `studio model auto "<task>"` load the right model with `--gpu max`, `--parallel 1`, and safe context length (reloading it when it is already loaded at a different context length), and `studio model restore` puts back whatever model was loaded beforehand.
- **Images** – fast text-to-image with Z-Image-Turbo through the ComfyUI API.
- **Game assets** – sprites, pixel art, icons, tiles, and concept art, with optional background removal, trimming, pixelizing, and palette reduction.
- **Sprite-sheet tools** – `asset_tools.py` can post-process images, pack sprites into sheets, and slice sheets into tiles.
- **Video** – image-to-video with Wan 2.2 14B (4-step LightX2V fast LoRAs).
- **Games** – `studio game <name>` scaffolds a Godot 4 project (or a Web / Game Vibes folder), lets you pick or auto-route the coding model, and launches `pi` (with safe `--thinking` defaults) or `hermes`.
- **Hands-off ComfyUI** – starts ComfyUI on demand, stops it, and frees VRAM with simple commands.
- **Agent skills** – installs a `local-ai-studio` skill for `pi` and `hermes` so they can generate art and manage local models while building games.

## Requirements

- Linux with an NVIDIA or AMD GPU (developed on a 16 GB VRAM laptop GPU; `studio models recommend` also supports CPU-only and macOS unified memory detection)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with a Python environment that has `requests`, `Pillow`, and `numpy` (the installer looks for `~/.local/share/comfyui-venv`)
- `bash`, `python3`, `curl`; `gum` for the interactive menu (optional, falls back to help text); `xdg-utils` to open the browser or output folder
- [LM Studio](https://lmstudio.ai/) CLI `lms` (used by `studio model`, `studio models setup`, `studio video --unload-llm`, and `studio status`)
- [Godot 4.8](https://godotengine.org/) at `~/.local/bin/godot` (optional, for game projects)
- The `foot` terminal for the desktop launcher (edit `desktop/local-ai-studio.desktop` to use another terminal)

### ComfyUI Media Models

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

`install.sh` needs no `sudo`, is safe to re-run, does **not** force large model downloads during install, and installs:

| From repo | Installed to |
| --- | --- |
| `bin/studio` | `~/.local/bin/studio` |
| `lib/studio_cli.py`, `lib/model_advisor.py`, `lib/hf_search.py`, `lib/asset_tools.py` | `~/.local/share/local-ai-studio/` |
| `data/models_catalog.json`, `workflows/*.json` | `~/.local/share/local-ai-studio/{data,workflows}/` |
| `desktop/*.desktop` | `~/.local/share/applications/` |
| `docs/guide.md` | `~/Documents/Local AI Studio Guide.md` |
| `skills/local-ai-studio/SKILL.md` | `~/.pi/agent/skills/` and `~/.hermes/skills/` (only if those folders exist) |
| – | creates `~/AI-Studio/{images,assets,videos,workflows}` and `~/Games` |

## Hardware-aware coding models

After installing, inspect what fits your PC:

```bash
studio models recommend                 # Detect GPU/RAM/drives and show matched tier
studio models recommend --vram-gb 24    # Preview recommendations for another GPU
studio models recommend --json          # Machine-readable JSON output
```

### Browse Hugging Face models for your hardware

`studio models recommend` ends with pointers to the Hugging Face browser. From a terminal you can also type `h` (top models) or `s` (search) right there, and the interactive menu's **Recommend & set up models** screen offers **[h] Top Hugging Face models for my hardware** and **[s] Search Hugging Face models**.

```bash
studio models hf                          # Top GGUF models on Hugging Face, filtered for your GPU/RAM
studio models hf --sort trending          # Sort by trending (also: downloads, likes, modified)
studio models hf --coding --limit 8       # Prefer coding models
studio models hf --vram-gb 8 --json       # Preview for another GPU, machine-readable
studio models search "qwen coder"         # Keyword search (relevance order by default)
studio models search devstral --all       # Include models too big for this PC (labeled TOO BIG)
```

The browser uses the public Hugging Face Hub API (no token needed; `HF_TOKEN` is used if set and never printed) and caches responses for 30 minutes under `~/.cache/local-ai-studio/hf/`. It keeps text-generation GGUF repos, reads each repo's file list to get real `.gguf` sizes (split shards like `-00001-of-00002.gguf` are summed; `mmproj`, MTP draft heads, LoRAs, and imatrix files are ignored), and picks the best-quality quant that fits your VRAM, or a balanced ~4-bit quant when the model only runs with RAM offload. Each result shows the chosen quant, file size, context length, downloads, likes, and a fit label:

- `FITS VRAM` - file size plus about 1.5 GB or more of compute/KV overhead fits in VRAM
- `RAM+GPU` - needs partial offload to system RAM (file up to about 2x VRAM)
- `TOO BIG` - hidden unless you pass `--all`

Sizes marked `~` are estimated from the parameter count when Hugging Face does not list complete file sizes. In a terminal, enter a result number to see details and the `lms get https://huggingface.co/<repo> --gguf` command; a download only starts after you confirm. If Hugging Face is unreachable, rate-limited, or times out, the command prints a short message and falls back to the curated catalog.

**Already downloaded models are labeled.** Results are compared (read-only) with the models LM Studio knows about (`lms ls --json`, `lms ps --json`) and the GGUF files in your LM Studio model folders. A **Yours** column shows `INSTALLED` when that quant is already on disk, `LOADED` when it is in memory right now, and `HAVE <quant>` when you have the same model in a different quant. The same labels appear in `studio models recommend`, and `--json` output adds `installed`, `loaded`, `installed_status`, `installed_quants`, and `installed_match`. Opening a model you already have warns you and offers **[u] load it in LM Studio** or **[w] wire into agents** instead of a download; downloading again is only possible with the explicit **[x] download anyway** option, which still asks for confirmation.

### Scrolling and keyboard shortcuts

Every interactive screen (main menu with the projects panel, projects list, recommendations, Hugging Face browser, model details, agent wiring, 3D menus, status, and the guide) is scrollable and works in short terminal windows:

| Keys | Action |
| --- | --- |
| `Up` / `k` | scroll up (in the main menu, letters are typed, so use the arrow keys) |
| `Down` / `j` | scroll down |
| `PgUp` / `u` / `Ctrl-U` | page up |
| `PgDn` / `d` / `Ctrl-D` / `Space` | page down |
| `Home` / `g` / `End` / `G` | jump to top / bottom |
| `b` / `Esc` / `Left` | back |
| `?` | shortcut help |
| `q` | quit |

In the Hugging Face browser: `Enter` opens details, `/` or `s` searches, `h` shows top models, `a` toggles models that are too big, `i` shows only models you already have, and `r` refreshes. The main menu keeps its typed shortcuts (`1`-`12`, `3d`, `R`, `r1`, `o1`, `p`, `q`). When output is piped or not a terminal, pages print plainly with no escape codes. Set `STUDIO_NO_TUI=1` to turn the scrollable screens off.

### Choosing a quant, arrow-key menus, and empty searches

Opening a Hugging Face model shows **every usable quantized version** in that repo (sidecars such as `mmproj`, MTP/draft heads, and LoRAs are skipped; split shards are summed and marked like `54.66 GB (2 files)`). The auto-picked quant is listed first and marked `RECOMMENDED`; the others follow from highest to lowest quality. Each line shows the exact download size in GB (`~` only when estimated), the memory needed including overhead, a fit tag (`FITS VRAM`, `RAM+GPU`, `TOO BIG`), and `INSTALLED` or `LOADED` when that exact quant is already on disk or in memory. Move with `Up`/`Down` (or `j`/`k`) and press `Enter` to download the highlighted quant. The confirmation repeats the size and the free disk space, for example `Download <repo> [Q4_K_S] - 13.55 GB? Free disk: 178.8 GB on ~/.lmstudio/models [y/N]`, and nothing downloads unless you answer yes. The download runs `lms get https://huggingface.co/<repo>/<file>.gguf --gguf`, which tells LM Studio to fetch that exact file. `--json` output includes a `variants` list with `quant`, `size_gb`, `size_source`, `shards`, `fit`, `need_gb`, `recommended`, `installed`, and `loaded`, plus `variant_count`, `size_min_gb`, and `size_max_gb`.

The main menu and every chooser (model setup actions, 3D workflow, switch model, aspect/style/size pickers, projects list, agent wiring) show a highlighted selection that moves with `Up`/`Down`; `Enter` activates it. On the main menu the side-panel projects are part of the same selection (Enter resumes that project), and typed shortcuts (`1`-`12`, `3d`, `R`, `r1`, `o1`, `p`, `q`) still work. The projects list lets you pick a project and then resume or open it.

When a search finds nothing, the screen explains why (for example `No models matched within your 16 GB VRAM budget - 3 larger model(s) matched "..." and are hidden.`, `No downloaded models matched "..."`, or `No GGUF models matched "..." on Hugging Face.`) and offers arrow-key actions: `[a]` show all sizes, `[i]` show all models (not just downloaded), `[s]` search again, `[h]` browse top models, and `[b]` back.

Sizes are shown everywhere: the results table always keeps its `Size` column and notes how many quants a repo has, the model detail header shows free disk space and the recommended download size, and `studio models recommend` shows each model's size and how much is left to download.

### Wire a model into Hermes, pi, and other agents

```bash
studio agents list                                   # Detected agents, config file, current model, auto-wire or snippet
studio agents list --json
studio agents use qwen3-14b --agent hermes,pi --dry-run   # Preview changes, write nothing
studio agents use qwen3-14b --agent hermes --ctx 32768   # Preview, then ask before writing
```

`studio agents list` looks for Hermes, pi, OpenCode, Aider, Continue, Goose, and Claude Code by their command or config folder, and always offers a generic OpenAI-compatible snippet. Hermes (`~/.hermes/config.yaml`, `model.default` / `model.provider` / `model.base_url`) and pi (`~/.pi/agent/models.json`) can be wired automatically. Only the model keys are changed: comments, other settings, and secrets such as bot tokens are kept and never printed. Before writing, the command shows the exact diff, makes a timestamped backup (`<file>.bak-YYYYMMDD-HHMMSS`), and asks for confirmation unless you pass `--yes`; `--dry-run` never writes. Other agents get a ready-to-paste snippet (for example `OPENAI_BASE_URL=http://127.0.0.1:1234/v1` and `OPENAI_MODEL=<id>`) instead of an automatic edit. In the model detail screen, **[w] wire into agents** lets you pick one agent or all auto-wire agents and shows the same preview.

Preview and run the automatic LM Studio + `pi` setup:

```bash
studio models setup --role all --dry-run                   # Preview URLs, paths, symlinks, JSON diff
studio models setup --role all                             # Interactive drive picker + download + wire up
studio models setup --role agent --dir /mnt/data/models -y # Non-interactive single-role install
```

Switch models by role or task:

```bash
studio model list                                  # Configured roles, active LLM, and installed models
studio model current                               # Currently loaded LM Studio model
studio model use agent                             # Load the 'agent' role model (--gpu max --parallel 1, safe ctx)
studio model auto "godot rpg combat refactor"      # Auto-pick role for a task and load it
studio model restore                               # Reload whichever model was active beforehand
```

### Preventing reasoning-model truncation (`maxTokens: 16384` + `--thinking low`)

Reasoning models (like Qwen3 and gpt-oss) spend output tokens on internal thinking before making tool calls. If `pi`'s `models.json` caps `maxTokens` at `4096` and runs with high/medium thinking, a turn can burn all 4,096 tokens thinking and fail with `"Response was truncated before completion"` before writing a single file.

Local AI Studio prevents this automatically:
- `studio models setup` writes VRAM-safe `contextWindow` values and catalog `maxTokens` values (`8192` for the 16 GB tier models, `16384` elsewhere) into `~/.pi/agent/models.json` (backing up your existing file and preserving all other providers/models).
- `studio game` launches `pi` with `--thinking low` for reasoning models and `--thinking off` for non-reasoning models (override anytime with `--thinking <level>` or `STUDIO_PI_THINKING`).

### VRAM-safe model loading (`--parallel 1` + ComfyUI cleanup)

- `studio model use`, `studio model auto`, and `studio model restore` pass `--parallel 1` to `lms load` so LM Studio does not fall back to its default of 4 parallel slots, which multiplies KV-cache VRAM on smaller GPUs. Override with `STUDIO_LLM_PARALLEL`.
- Before unloading or loading an LLM, the same commands ask a running ComfyUI to unload its models via `POST /free`. ComfyUI can quietly hold several GB of VRAM in the background. If ComfyUI is not running, this is skipped silently. `--dry-run` never calls ComfyUI or `lms`.
- If the requested model is already loaded but at a different context length (for example an older, smaller window), `studio model use`/`auto` reload it at the configured context instead of leaving the old one in place. `--dry-run` reports the reload without touching LM Studio.

### Longer context on 16 GB GPUs (Flash Attention + `q8_0` KV cache)

A `q8_0` KV cache roughly halves KV-cache VRAM compared with the default `f16` cache, and quantized V caches need Flash Attention. `studio models setup` writes LM Studio per-model default load configs under `~/.lmstudio/.internal/user-concrete-model-default-config/<repo>/<file>.gguf.json` for catalog models that declare `flash_attention` and `kv_cache` (currently the 16 GB tier), preserving any other keys already in those files. `--dry-run` shows which files would be created or updated. Override the folder with `LMSTUDIO_MODEL_CONFIG_DIR`. The new defaults apply the next time each model is loaded.

Verified on a 16 GB laptop GPU with Flash Attention, `q8_0` KV cache, and `--parallel 1`:

| Role | Model | Context window | Speed | Free VRAM after loading |
| --- | --- | --- | --- | --- |
| `agent` | Devstral Small 2 24B Instruct (Q3_K_M) | `32768` | ~18 tok/s on long prompts, ~20-31 tok/s on short ones | ~0.7-0.9 GB |
| `code` | Qwen3 14B (Q4_K_M) | `49152` | ~28 tok/s | ~1.8 GB |
| `fast` | gpt-oss 20B (MXFP4) | `65536` | ~87 tok/s | ~2.3 GB |

Without a quantized KV cache, Devstral Small 2 24B (Q3_K_M) only fits a 16K context on 16 GB GPUs, and 24K+ can run out of memory allocating compute buffers. With `q8_0`, 36K-40K left too little headroom and 49K ran out of KV-cache memory, so 32K is the safe ceiling.

### `pi` auto-compaction and context errors

`pi` reserves `reserveTokens` (default `16384`, tuned down to `8192` by `studio models setup`) of the context window for output and auto-compacts when the conversation passes `contextWindow - reserveTokens`. It only summarizes history older than `keepRecentTokens` (default `20000`). On a small window such as 16K, that default is larger than the whole window, so compaction never runs and `pi` can shrink the reply budget until the request fails (for example `max_completion_tokens: 1`).

`studio models setup` merges this into `~/.pi/agent/settings.json` (backing it up first and preserving unrelated settings; path override `PI_SETTINGS_JSON`):

```json
"compaction": {
  "enabled": true,
  "reserveTokens": 8192,
  "keepRecentTokens": 4000
}
```

These values are used when every `lmstudio` model in `~/.pi/agent/models.json` has a window of at least 32K, or all windows are equal. Smaller windows scale down (`reserveTokens` = half the window, `keepRecentTokens` = a quarter, never above `8192`/`4000`). When the configured models have different window sizes, the global values stay at `8192`/`4000` and each model gets its own entry under `compaction.modelOverrides` keyed `lmstudio/<model-id>`, sized for that model's window.

### `pi` role-alternation errors (Jinja template 500)

Some chat templates, such as Devstral's, require conversation roles to strictly alternate between `user` and `assistant` (apart from tool calls and results). If a request fails, `pi` can drop the empty assistant reply, and sending another prompt (or typing `--continue` into the chat) stacks `user` messages, so every retry fails with `Jinja Exception: ... conversation roles must alternate user and assistant roles`. If this happens:

- Do not send more messages on top of the error. Quit `pi` first.
- Resume the session with the flag, not a chat message: `pi -c` (same as `pi --continue`), optionally with `--model <provider>/<model-id>`.
- If the error persists, the saved session history still has stacked or missing turns and needs repair (restore the missing assistant turn or trim back to the last good assistant turn) before resuming.

### Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `COMFYUI_DIR` | `~/ComfyUI` if it exists, otherwise the first `/run/media/$USER/*/AI/ComfyUI` (or `/media/$USER/*/AI/ComfyUI`) found | Your ComfyUI folder |
| `COMFYUI_START` | `$COMFYUI_DIR/start-comfyui.sh` | Script used to launch ComfyUI |
| `STUDIO_COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI API address |
| `STUDIO_LLM_URL` | `http://127.0.0.1:1234/v1/models` | LM Studio models endpoint (for `studio status` and `studio model`) |
| `STUDIO_LLM_ID` (or `LLM_MODEL_ID`) | unset: reloads whichever LLM(s) were loaded before the render | LM Studio model to reload after `studio video --unload-llm` |
| `STUDIO_LLM_CTX` | `65536` | Fallback context length when reloading an LLM |
| `STUDIO_LLM_PARALLEL` | `1` | `--parallel` value passed to `lms load` when switching or restoring models |
| `COMFY_URL` | `STUDIO_COMFY_URL`, else `http://127.0.0.1:8188` | ComfyUI API address used to free ComfyUI VRAM before switching LLMs |
| `LMSTUDIO_MODELS_DIR` | `~/.lmstudio/models` | LM Studio models folder where downloaded repos are symlinked |
| `PI_MODELS_JSON` | `~/.pi/agent/models.json` | `pi` models configuration updated by `studio models setup` |
| `PI_SETTINGS_JSON` | `settings.json` next to `PI_MODELS_JSON` | `pi` settings file whose `compaction` block `studio models setup` tunes |
| `LMSTUDIO_MODEL_CONFIG_DIR` | `~/.lmstudio/.internal/user-concrete-model-default-config` | LM Studio per-model default load configs written by `studio models setup` |
| `STUDIO_ROUTING_CONFIG` | `~/.config/local-ai-studio/models.json` | Role-to-model routing file written by `studio models setup` |
| `STUDIO_PI_MODEL` | unset (interactive picker or `auto`) | Default `--model` for `studio game` (`auto`, `agent`, `code`, `fast`, `heavy`, `keep`, or model ID) |
| `STUDIO_PI_THINKING` | model default (`low` for reasoning, `off` for non-reasoning) | Default `--thinking` level for `pi` in `studio game` |

## Usage

```bash
studio                                                  # Interactive menu
studio models recommend                                 # Hardware-matched coding LLM recommendations
studio models setup --role all --dry-run                # Preview model download & integration plan
studio model use agent                                  # Switch LM Studio to the 'agent' role model
studio game my-rpg --model agent                        # Scaffold a game project + launch pi
studio image "cozy medieval tavern, warm candlelight" --size 1280x720
studio asset "iron knight sword" --style icon --size 256x256 --remove-bg
studio video ~/AI-Studio/images/tavern.png "gentle flickering candlelight" --frames 49
studio comfy open|start|stop|status|logs
studio godot                                            # Launch Godot 4.8
studio status                                           # GPU VRAM, LM Studio, ComfyUI, Godot, routing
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

Z-Image-Turbo fits alongside a loaded local LLM on 16 GB+ GPUs. For heavier video clips (for example 81 frames or 832x480), add `--unload-llm`: the LM Studio model is unloaded before rendering and reloaded automatically afterwards (the same model(s) that were loaded before, or `STUDIO_LLM_ID` if set).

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

Logs, the ComfyUI PID, and previous-LLM restore state live in `~/.local/state/local-ai-studio/`. Role routing config lives in `~/.config/local-ai-studio/models.json`.

## pi / hermes integration

After installing, `pi` and `hermes` have the `local-ai-studio` skill. Open either agent in a game folder and ask, for example:

> Build a 2D dungeon crawler in Godot and use `studio asset` to generate the hero, enemies, floor tiles, and item icons.

## Repository layout

```
bin/studio                      launcher + interactive menu + studio game router
lib/studio_cli.py               CLI engine (ComfyUI API, image/asset/video commands)
lib/model_advisor.py            hardware detection, VRAM-tiered advisor, downloader & LM Studio/pi router
lib/asset_tools.py              background removal, pixelize, palette, pack, slice
data/models_catalog.json        curated VRAM-tiered GGUF model catalog
workflows/                      ComfyUI API workflows (Z-Image-Turbo, Wan 2.2 I2V fast)
desktop/                        app-menu launchers
skills/local-ai-studio/SKILL.md agent skill for pi / hermes
docs/guide.md                   quick guide
pi-extensions/                  pi extensions: step-progress (checklist bar), godot-guard (Godot 4.8 guards), lmstudio-sanitize (LM Studio Jinja fixes)
data/godot-AGENTS.md             Godot 4.8 rules copied into new Godot projects as AGENTS.md
install.sh                      installer
```

## 3D Printables (`studio 3d`)

Generate watertight, slicer-ready `.stl` (and `.3mf`) files locally on 16 GB+ GPUs and send them straight to your slicer (ElegooSlicer, OrcaSlicer, PrusaSlicer, etc.).

- **Organic models, figurines & props (`text` / `image`):**
  - **Hunyuan3D 2.1 (shape-only, default):** fast (~1.5 min), single ~7.4 GB checkpoint (`hunyuan_3d_v2.1.safetensors` in `ComfyUI/models/checkpoints/`), fits comfortably in ~10 GB VRAM.
  - **TRELLIS.2 (INT8 shape-only, `--engine trellis2`):** sharper hard-surface detail via BiRefNet + DINOv3 + TRELLIS.2 INT8 (~8.0 GB across 4 non-gated Comfy-Org weights).
- **Functional parts with exact millimeter dimensions (`cad`):**
  - **OpenSCAD (Manifold backend):** generates parametric `.scad` code via your loaded LM Studio coding model (or compiles any existing `.scad` file offline with `--scad`) and saves both `.scad` and `.stl` together so dimensions are easy to tweak.
- **Automatic FDM print-prep (`lib/mesh_tools.py`):**
  - Converts `.glb`/`.obj`/`.ply`/`.stl`/`.3mf` -> `.stl`, merges vertices, removes floating debris, fills holes (with automatic solid voxel-remesh fallback if needed), rotates Y-up glTF meshes to Z-up, centers X/Y with `min_z = 0.0`, scales to your target millimeters, and checks build volume (default `--printer cc2`: **Elegoo Centauri Carbon 2 — 256 x 256 x 256 mm**).
  - *Multi-color tip:* For multi-material printers (such as Elegoo CANVAS), color-paint the clean `.stl` directly inside your slicer rather than relying on AI-baked textures.

```bash
studio 3d status
studio 3d text "cute low-poly dragon figurine" --height-mm 80 --open
studio 3d image ./concept.png --engine trellis2 --height-mm 100 --open
studio 3d cad "60x40x30mm cable organizer box with 2.5mm walls and 10mm cable slot" --open
studio 3d cad --scad ./bracket.scad --out ./bracket.stl
studio 3d repair ./raw.glb --height-mm 90 --repair-mode auto --open
studio 3d slice ./model.stl
```

Outputs are saved under `~/AI-Studio/3d/` (concept image / `.glb` / `.scad` / repaired `.stl` kept together per run).

### 3D Print: generate, slice, preview (`studio 3d print`)

`studio 3d print` is the Canvas-aware print view backed by `~/.local/bin/hermes-3d-print`. Jobs are shared with Hermes in `~/3d-prints/<name>/`. Generation and slicing never start a print; printing still requires `approve --approved` after you review the preview.

- **From an SVG or image (logos, badges, magnets, coasters, keychains, plaques):**
  ```bash
  studio 3d print from-svg --input logo.svg --name my-logo-magnet            # preset magnet: 52 mm, 4 mm base, 46 mm disc, 1 mm raised emblem, 2 magnet pockets
  studio 3d print from-image --input logo.png --name my-coaster --preset coaster
  studio 3d print from-svg --help                                           # all options: --preset, --diameter, --width, --height, --base-mm, --relief-mm, --disc-mm, --colors, --invert, --emblem, --magnet-pockets, --hole, --positions, --no-slice
  ```
  SVGs are rendered with a real SVG renderer (fill rules respected). Foreground/background is auto-detected, and monochrome circular badge logos whose artwork is cut out of the disc (like the Steam logo) become a raised emblem instead of holes. Output is a two-tone `black_base.stl` + `white_emblem.stl` (change with `--colors`), checked watertight, then sliced with the 4-view `preview.png`.
- **From a text prompt:**
  ```bash
  studio 3d print from-prompt "a small 40x20x15mm cable clip with a 6mm channel" --name cable-clip
  studio 3d print from-prompt "two-color name plate" --name name-plate --colors black,white --verify-vision
  ```
  Local Qwen 4 (`http://127.0.0.1:8080/v1`) writes `generate.py`, runs it, validates the STLs (watertight, volume, Z=0, bed size) and retries up to 2 times with the error fed back. `--engine claude` uses the Claude Code CLI with `ANTHROPIC_API_KEY`/`ANTHROPIC_TOKEN` unset.
- The interactive view (`studio 3d print menu`, or the 3D Print entry in the `studio` menu) has **Generate from Prompt** and **Generate from SVG / Image**.

## Projects & Resume (`studio projects` / `studio resume`)

Never lose your place in a `pi` coding session. Local AI Studio finds your projects automatically (`~/Games/*`, any folder that has saved `pi` sessions, plus folders added with `studio project add`) and shows whether each one is running or saved.

```bash
studio projects                 # list projects: engine, status, sessions, last active, model
studio projects --json          # same list as JSON
studio resume                   # resume the most recently active project
studio resume chess-rpg         # resume a project by name (or by its number in the list)
studio resume chess-rpg --dry-run   # show what would happen without launching anything
studio resume chess-rpg --no-tmux   # run pi directly in this window instead of tmux
studio project open chess-rpg   # open in the Godot editor (Godot projects) or the file manager
studio project add ~/Projects/my-tool   # track a project outside ~/Games
```

Status values: `LIVE (tmux)` = `pi` is running in a persistent `studio-<name>` tmux session and can be reattached, even mid-turn; `LIVE (window)` = `pi` is running in an ordinary terminal window (resume warns instead of starting a second `pi` on the same session; `--force` overrides); `SAVED` = saved `pi` session(s) exist, resumed with `pi -c` using the session's last model and thinking level; `IDLE` = no session yet.

When `tmux` is installed, resumed projects (and `pi` launched by `studio game`) run inside a tmux session named `studio-<name>`, so closing the terminal window keeps `pi` working; reopen it with `studio resume <name>` or `studio` -> `R`. Detach without stopping with `Ctrl+B`, then `D`. Without `tmux`, `pi` runs directly in the window and closing it stops the current turn, but `pi -c` still restores the chat history. `studio game` accepts `--no-tmux` to skip tmux.

The interactive `studio` menu shows a **CURRENT PROJECTS** side panel on the right when the terminal is at least 92 columns wide (stacked below the menu on narrower terminals). Shortcuts: `R` resume the latest project, `r1` / `r2` ... resume project #N, `o1` / `o2` ... open project #N, `p` full projects list, `q` quit. Menu entries are chosen by typing their number (for example `3`, `3D`, `10`).

## pi Step Progress Bar (`plan` tool + `/plan`)

The `pi` extension in `pi-extensions/step-progress/` (installed to `~/.pi/agent/extensions/step-progress/` by `install.sh` when `pi` is present) gives `pi` one small `plan` tool so you can see how far a task is and roughly how long is left:

- Before multi-step work, `pi` calls `plan` with `{"action":"set","steps":["...","..."]}`, then `{"action":"start","step":N}` / `{"action":"done","step":N}` as it goes (`add` appends a step, `skip`, `show`, `clear` also work). The checklist rule is added through the tool's own prompt guidelines, so no `AGENTS.md` edit is needed.
- A live bar sits below the editor, for example:
  - `[░░░░░░░░░░] 0/6 steps · step 1: Inspect project · elapsed 5s · estimating...`
  - `[█████░░░░░] 3/6 steps · step 4: Add input map · elapsed 3m 00s · ~3m 00s left`
  - `[██████████] 6/6 done · 4m 12s`
  - The rough ETA uses the average working time per finished step and is always prefixed with `~`. Idle pauses are not counted; while `pi` waits for you the bar shows `paused`.
- `/plan` shows the checklist, `/plan clear` removes it, `/plan done N`, `/plan start N`, `/plan skip N` adjust it, and `/plan hide` / `/plan bar` hide or show the bar.
- The checklist is saved in the `pi` session (so `pi -c` / `studio resume` restores it) and mirrored to `~/.local/share/local-ai-studio/plans/<hash>.json`, never inside the project folder. `studio projects` then adds a `PROGRESS` column and the **CURRENT PROJECTS** panel shows e.g. `4/6 ~2m` next to the project.
- It loads the next time `pi` starts or is resumed; an already running `pi` keeps its current extensions until restarted.

## Godot 4.8 Guardrails (`godot-guard` + project `AGENTS.md`)

The `pi` extension in `pi-extensions/godot-guard/` (installed to `~/.pi/agent/extensions/godot-guard/` by `install.sh` when `pi` is present) stops two Godot mistakes coding models keep repeating:

- **Hanging editor launches:** before a `bash` command runs, it blocks `godot --editor` / `godot -e` unless the command also has `--quit` or `--quit-after` (a bare editor opens a window and the bash tool waits for it to close). It also blocks `godot -s scene.tscn` / `--script scene.tscn`, because `--script` expects a `.gd` script. The model gets a message telling it to use `timeout 15 godot --headless --path . --quit-after 5` (or `timeout 30 godot --headless --path . --import` for assets) instead. Headless checks, `--version`, `--help`, `--import`, `--check-only`, and exports are allowed, and mentions inside `grep`, `echo`, or comments are ignored.
- **Broken scene files:** after `write` or `edit` on a `.tscn`/`.tres` file (and after a `bash` command that names one), it checks that the first line is `[gd_scene ... format=3]` / `[gd_resource ... format=3]` and that no `ExtResource("res://...")` / `SubResource("res://...")` raw paths are used. Problems are appended to the tool result with the line number and the fix, so the model repairs the file right away. Files are only read, never changed.

`studio game <name>` also copies `data/godot-AGENTS.md` (installed to `~/.local/share/local-ai-studio/godot-AGENTS.md`) into new and existing Godot projects as `AGENTS.md`, which `pi` reads automatically. An existing `AGENTS.md` is never overwritten.

Both extensions load the next time `pi` starts or is resumed.

## LM Studio Request Sanitizer (`lmstudio-sanitize`)

The `pi` extension in `pi-extensions/lmstudio-sanitize/` (installed to `~/.pi/agent/extensions/lmstudio-sanitize/` by `install.sh` when `pi` is present) permanently fixes the LM Studio error `Engine protocol predict request returned 500 ... After the optional system message, conversation roles must alternate user and assistant roles except for tool calls and results.`

That error happens when the conversation `pi` sends to LM Studio is out of the order the local model's Jinja chat template expects. The most common case: you stop a turn while the model is writing a tool call, then type something like `continue with step 7`. `pi` leaves the aborted assistant turn out of the next request, so a `tool` result is followed directly by your `user` message, and Devstral's template rejects it every time (and on every retry).

Right before each request to LM Studio (`before_provider_request`), the extension rewrites a copy of the outgoing `messages` so the template accepts it:

- keeps at most one leading `system` message (extra leading `system`/`developer` messages are merged into it);
- drops empty `system`/`developer` messages in the middle of the chat and turns non-empty ones into `user` messages;
- drops empty `assistant` turns (failed or empty replies);
- removes assistant `tool_calls` that never got a tool result, and drops tool results that have no matching call;
- merges back-to-back `user` messages, and back-to-back plain `assistant` messages;
- puts a short assistant `(interrupted)` message between a `tool` result and a following `user` message;
- puts a short user `(resumed)` message first if the chat would start with an `assistant` message after the system prompt.

If a request is already valid, it is sent unchanged, so LM Studio's prompt cache still works. Other providers (Anthropic, OpenAI, and so on) are never touched, nothing is printed in the `pi` screen, and session `.jsonl` files are never modified. Unit tests: `node pi-extensions/lmstudio-sanitize/tests/sanitize.test.mjs`. The extension loads the next time `pi` starts, or right away after `/reload`.

### Switch coding model and clean progress

Menu item **6. Switch coding model** opens an in-app Model Switcher and Agent Hub. It shows the model currently loaded in LM Studio, every detected agent (Hermes, pi, OpenCode, Claude Code, and generic OpenAI-compatible clients) with the model that agent is set to use, and an arrow-key list of local models with quant, size, a LOADED badge, and which agents use each model.

Enter on a model offers Load, Reload, or Unload, Load + wire into agents, Wire only, and model details. **[w]** picks an agent first, then an installed model. If an agent's configured name does not match a local model, the picker says so and lists installed models. The app does not ask you to leave and run a command.

If a role such as `agent` is not configured, `studio model use agent` resolves it to an installed recommendation when one matches. Otherwise it lists installed models instead of passing the role name to LM Studio.

Model loads, unloads, and downloads use one rewritten progress line, for example `Loading devstral-small-2-24b-instruct-2512... [████████░░░░░░░░] 52%  (3.1s)`, and finish with `✓ Loaded <model> in X.Xs`. When output is not a terminal, only the start and the final result are printed.

## Coding with Claude Pro, Godot Game Dev, and Hermes Repair Bot

Real coding (games, apps, scripts) in Studio runs on the **Claude Pro subscription** through the Claude Code CLI, never on local Qwen. `ANTHROPIC_API_KEY` and `ANTHROPIC_TOKEN` are always unset before Claude starts, so nothing is billed to a paid API. Local models stay available for quick local chat, vision, and Hermes routing.

```bash
studio code "explain how the save system works" --cwd ~/Games/chess-rpg   # read-only plan (default)
studio code "add a pause menu" --cwd ~/Games/chess-rpg --edit             # Claude Pro may edit files
studio code "..." --dry-run                                               # show the resolved Claude command only

studio godot                                                              # launch the Godot 4.8 editor (unchanged)
studio godot check ~/Games/chess-rpg                                      # read-only: project.godot, res:// refs, headless --check-only
studio godot dev ~/Games/chess-rpg "fix enemy movement" [--max-iters 3]   # Claude Pro edit -> Godot check -> auto-fix loop
studio godot dev ~/Games/chess-rpg "fix enemy movement" --dry-run         # show the plan and run the check only

studio repair                                                             # Hermes Repair Bot live status (default --status)
studio repair --check-now                                                 # run one repair check pass now
studio repair --log [N]                                                   # last N entries of the vault repair log (default 15)
```

- `studio code` calls `hermes-delegate agent coder` (Claude Pro) and falls back to the `claude` CLI.
- `studio godot check` wraps `~/.local/bin/hermes-godot-check`; `studio godot dev` wraps `~/.local/bin/hermes-godot-dev`.
- `studio repair` wraps `~/.local/bin/hermes-repair-bot`; the log is `~/Documents/Shared-Vault/Ops/Repair-Log.md`.
- Interactive menu: **C. Code (Claude Pro)**, **G. Godot Game Dev (Claude Pro + Check)** (pick a project, check, run or dry-run a verified dev task), and **H. Hermes Repair Bot** (status, check now, repair log). You can also type `c`, `g`, or `h`. Menu item 6 is now **Switch local model (chat / vision / local agents)**, and `studio game` offers **Claude Pro coder** first when it asks which agent to launch.
- 3D Print `from-prompt` still defaults to local Qwen 4 for simple CAD scripts; add `--engine claude` for complex parts so Claude Pro writes `generate.py`.

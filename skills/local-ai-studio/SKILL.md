---
name: local-ai-studio
description: Use the local AI Studio CLI (`studio`) to generate images (Z-Image-Turbo), game assets (sprites, pixel art, icons, tiles, concept art with transparent backgrounds), short videos (Wan 2.2 I2V), and manage hardware-matched local coding LLMs in LM Studio + pi.
---

# Local AI Studio (`studio`)

Use `studio` whenever the user wants generated art, sprites, pixel art, textures, icons, concept art, short animated video clips, Godot 4 game scaffolding, or hardware-matched local LLM routing.

## Important Rules
- Save generated assets directly into the current project's `assets/` folder using `--out ./assets/<name>.png` and `--quiet` so stdout only prints the final file path.
- For sprites, characters, enemies, items, and icons, pass `--remove-bg` so they have transparent backgrounds ready for Godot or HTML5 Canvas.
- For pixel art, use `--style pixel --remove-bg --size 64x64` (or `128x128`).
- After generating a batch of assets, run `studio free` so VRAM stays clean.
- When switching LM Studio models with `studio model use` or `studio model auto`, remind the user they can run `studio model restore` to reload whatever model was active beforehand.

## Commands

### 1. Generate Images / Backgrounds / Concept Art
```bash
studio image "cozy medieval tavern interior, warm candlelight" --size 1280x720 --out ./assets/bg_tavern.png --quiet
```

Sizes: 1024x1024, 1280x720, 720x1280 (any WxH multiple of 16). --quiet prints only the saved path; --json prints metadata JSON.

### 2. Generate Game Assets (Sprites, Pixel Art, Icons, Tiles)
```bash
studio asset "medieval iron sword" --style icon --size 256x256 --remove-bg --out ./assets/sword.png --quiet
studio asset "slime monster idle pose" --style pixel --size 64x64 --remove-bg --out ./assets/slime.png --quiet
studio asset "mossy dungeon stone floor" --style tile --size 256x256 --out ./assets/floor_tile.png --quiet
```
Styles: icon, sprite, pixel, tile, concept.

### 3. Post-Process / Pack / Slice Sprite Sheets
```bash
~/.local/share/local-ai-studio/asset_tools.py process in.png out.png --remove-bg --trim --size 128x128 --colors 32
~/.local/share/local-ai-studio/asset_tools.py pack ./frames/ --out ./assets/sheet.png --cols 4
~/.local/share/local-ai-studio/asset_tools.py slice ./assets/sheet.png --tile 64x64 --out-dir ./sliced/
```

### 4. Generate Short Cutscene / Intro Video (Image -> Video)
```bash
studio video ./assets/title.png "slow cinematic camera push, drifting embers" --frames 49 --size 640x368 --out ./assets/intro.mp4 --quiet
```
If VRAM is tight on heavy video clips, pass --unload-llm (it automatically reloads LM Studio afterward).

### 5. Hardware-Aware Coding LLMs (LM Studio + pi)
```bash
studio models recommend                               # Detect GPU/RAM/drives & suggest models
studio models hf [--sort downloads|trending|likes]    # Top Hugging Face GGUF models filtered for this PC
studio models search "<query>" [--limit N] [--all]    # Search Hugging Face GGUF models filtered for this PC
studio agents list [--json]                           # Detected coding agents (Hermes, pi, ...) and their model
studio agents use <model> --agent hermes,pi [--dry-run] # Wire a model into agents (preview, backup, confirm)

studio models setup --role all --dry-run              # Preview download, symlinks, and pi models.json merge
studio model list                                     # Show role routing, active model, and installed models
studio model use agent                                # Switch LM Studio to the 'agent' role model
studio model auto "godot rpg combat refactor"         # Auto-select role and switch
studio model restore                                  # Restore previously loaded model
```

Models you already have are labeled `INSTALLED`, `LOADED`, or `HAVE <quant>` (a different quant on disk), so you do not download them twice. Every interactive screen scrolls: arrows or `j`/`k` scroll, `PgUp`/`PgDn` page, `g`/`G` jump to top/end, `b`/`Esc` goes back, `?` shows help, and `q` quits. In the Hugging Face browser, `/` searches, `a` shows too-big models, and `i` shows only models you have.

To use a downloaded model in your agents: `studio agents list` shows detected agents (Hermes, pi, OpenCode, Claude Code, ...), and `studio agents use <model> --agent hermes,pi --dry-run` previews the change. Without `--dry-run` it shows the diff, backs up each config file with a timestamp, and asks before writing; only the model settings change and secrets are never printed. Agents that are not edited automatically get a ready-to-paste snippet. The model detail screen offers the same with **[w] wire into agents**.

Opening a Hugging Face model shows **every usable quantized version** in that repo (sidecars such as `mmproj`, MTP/draft heads, and LoRAs are skipped; split shards are summed and marked like `54.66 GB (2 files)`). The auto-picked quant is listed first and marked `RECOMMENDED`; the others follow from highest to lowest quality. Each line shows the exact download size in GB (`~` only when estimated), the memory needed including overhead, a fit tag (`FITS VRAM`, `RAM+GPU`, `TOO BIG`), and `INSTALLED` or `LOADED` when that exact quant is already on disk or in memory. Move with `Up`/`Down` (or `j`/`k`) and press `Enter` to download the highlighted quant. The confirmation repeats the size and the free disk space, for example `Download <repo> [Q4_K_S] - 13.55 GB? Free disk: 178.8 GB on ~/.lmstudio/models [y/N]`, and nothing downloads unless you answer yes. The download runs `lms get https://huggingface.co/<repo>/<file>.gguf --gguf`, which tells LM Studio to fetch that exact file. `--json` output includes a `variants` list with `quant`, `size_gb`, `size_source`, `shards`, `fit`, `need_gb`, `recommended`, `installed`, and `loaded`, plus `variant_count`, `size_min_gb`, and `size_max_gb`.
The main menu and every chooser (model setup actions, 3D workflow, switch model, aspect/style/size pickers, projects list, agent wiring) show a highlighted selection that moves with `Up`/`Down`; `Enter` activates it. On the main menu the side-panel projects are part of the same selection (Enter resumes that project), and typed shortcuts (`1`-`12`, `3d`, `R`, `r1`, `o1`, `p`, `q`) still work. The projects list lets you pick a project and then resume or open it.
When a search finds nothing, the screen explains why (for example `No models matched within your 16 GB VRAM budget - 3 larger model(s) matched "..." and are hidden.`, `No downloaded models matched "..."`, or `No GGUF models matched "..." on Hugging Face.`) and offers arrow-key actions: `[a]` show all sizes, `[i]` show all models (not just downloaded), `[s]` search again, `[h]` browse top models, and `[b]` back.
Sizes are shown everywhere: the results table always keeps its `Size` column and notes how many quants a repo has, the model detail header shows free disk space and the recommended download size, and `studio models recommend` shows each model's size and how much is left to download.
`studio models setup` configures catalog `maxTokens` (`8192` for 16 GB tier models, `16384` elsewhere) and VRAM-safe `contextWindow` in `~/.pi/agent/models.json`, writes LM Studio per-model defaults enabling Flash Attention + `q8_0` KV cache for models that declare them, and sets `pi` auto-compaction in `~/.pi/agent/settings.json` (`enabled: true`, `reserveTokens: 8192`, `keepRecentTokens: 4000`, scaled down for windows under 32K, with per-model `compaction.modelOverrides` when windows differ), and `studio game` defaults `pi` to `--thinking low` (reasoning models) or `--thinking off` (non-reasoning models).
`studio model use/auto/restore` load with `lms load --gpu max --parallel 1` (override with `STUDIO_LLM_PARALLEL`) and first free VRAM from a running ComfyUI via `POST /free` (skipped silently if ComfyUI is not running). If the requested model is already loaded at a different context length, it is reloaded at the configured context. On 16 GB GPUs with Flash Attention + `q8_0` KV cache, Devstral Small 2 24B (Q3_K_M) uses 32K context, Qwen3 14B (Q4_K_M) 48K, and gpt-oss 20B (MXFP4) 64K.

pi troubleshooting: if `pi` reports a context error or `max_completion_tokens: 1`, check that compaction is enabled and `keepRecentTokens` is below the context window, then restart `pi`. If it reports `Jinja Exception: ... roles must alternate user and assistant roles`, do not send more prompts; quit `pi`, resume with `pi -c` (never type `--continue` as a chat message), and repair the session history if the error persists.

### 6. Game Engines Available
- Godot 4.8: `godot` (~/.local/bin/godot). Scaffold with `studio game <name> [--model agent|code|fast|keep] [--thinking low|off]` into ~/Games/<name>.
- Web / Game Vibes: Follow `omarchy-make-game` in ~/Games/vibes/<name>/ and save generated PNGs into ~/Games/vibes/<name>/assets/.

### 7. Status & Cleanup
```bash
studio status   # GPU VRAM, LM Studio, ComfyUI, Godot, model routing
studio free     # Unload ComfyUI models from VRAM
studio stop     # Stop ComfyUI completely
```

### 8. 3D Printables (Hunyuan3D 2.1, TRELLIS.2, OpenSCAD, STL Repair)
```bash
studio 3d status
studio 3d text "cute dragon figurine" --engine hunyuan --height-mm 80 --open
studio 3d image ./ref.png --engine trellis2 --height-mm 100 --open
studio 3d cad "60x40x25mm desk cable clip with 2.5mm walls" --open
studio 3d cad --scad ./part.scad --out ./part.stl
studio 3d repair ./model.glb --height-mm 80 --repair-mode auto --printer cc2 --open
studio 3d slice ./model.stl [--dry-run]
```
- Use `text`/`image` (`hunyuan` fast ~1.5 min default, or `trellis2` sharper detail) for organic/decorative prints; use `cad` (OpenSCAD + Manifold) for dimensional functional parts.
- Default build-volume check is `--printer cc2` (Elegoo Centauri Carbon 2: `256 x 256 x 256 mm`). Outputs live in `~/AI-Studio/3d/`.
- For multi-color (CANVAS) prints, color-paint the repaired `.stl` in ElegooSlicer rather than baking AI textures.

### 9. Projects & Resume (continue a pi session where it left off)
```bash
studio projects [--json]         # auto-discovered projects with status LIVE (tmux) / LIVE (window) / SAVED / IDLE
studio resume [name|number] [--dry-run] [--no-tmux] [--force]   # continue the latest (or named) project
studio project open <name|number>
studio project add <path>
```
- Resumed projects and `studio game` launches run `pi` inside a persistent tmux session `studio-<name>` when tmux is installed, so closing the terminal does not stop `pi`. Tell the user to reopen with `studio` -> `R` or `studio resume <name>`.
- If a project is `LIVE (window)`, do not start another `pi` for it; point the user to the existing window. Never kill or restart a user's running `pi` process.
- The interactive `studio` menu shows a CURRENT PROJECTS side panel (>= 92 columns) with shortcuts `R`, `rN`, `oN`, `p`.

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

## Coding: use Claude Pro, not local Qwen

Real coding (games, apps, scripts) goes through Claude Pro (subscription, $0 extra API; API key env vars unset):

```bash
studio code "<task>" --cwd <dir> [--edit]          # default read-only plan
studio godot check <project-dir>                    # read-only Godot 4.8 check
studio godot dev <project-dir> "<task>" [--max-iters 3] [--dry-run]
studio repair [--status|--check-now] [--log [N]]    # Hermes Repair Bot
```

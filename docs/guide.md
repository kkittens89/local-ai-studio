# Local AI Studio — Quick Guide

Everything runs locally on your GPU. ComfyUI starts automatically when needed, and LM Studio serves hardware-matched coding LLMs for your coding agents (`pi` / `hermes`).

## How to Open It
- **App Launcher:** Search **Local AI Studio** (or **Godot Engine 4.8**)
- **Terminal:** Type `studio` for the interactive menu

## The Commands Worth Remembering
```bash
studio                                                  # Interactive menu
studio models recommend                                 # Recommend coding LLMs for your GPU & drives
studio models hf                                        # Top Hugging Face GGUF models that fit this PC
studio models search "qwen coder"                       # Search Hugging Face GGUF models for this PC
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

To explore beyond the curated list, run `studio models hf` for the most-downloaded Hugging Face GGUF models that fit your hardware, or `studio models search <words>` to search by keyword. Results show the best quant for your GPU, its size, and a fit label (`FITS VRAM`, `RAM+GPU`, or `TOO BIG` with `--all`). Add `--sort trending`, `--limit N`, `--coding`, `--vram-gb N`, or `--json` as needed. The same browser is available from the menu under **Recommend & set up models** (`[h]` / `[s]`). Picking a model shows its `lms get` command and asks before downloading.

Models you already have are labeled `INSTALLED`, `LOADED`, or `HAVE <quant>` (a different quant on disk), so you do not download them twice. Every interactive screen scrolls: arrows or `j`/`k` scroll, `PgUp`/`PgDn` page, `g`/`G` jump to top/end, `b`/`Esc` goes back, `?` shows help, and `q` quits. In the Hugging Face browser, `/` searches, `a` shows too-big models, and `i` shows only models you have.

To use a downloaded model in your agents: `studio agents list` shows detected agents (Hermes, pi, OpenCode, Claude Code, ...), and `studio agents use <model> --agent hermes,pi --dry-run` previews the change. Without `--dry-run` it shows the diff, backs up each config file with a timestamp, and asks before writing; only the model settings change and secrets are never printed. Agents that are not edited automatically get a ready-to-paste snippet. The model detail screen offers the same with **[w] wire into agents**.

Opening a Hugging Face model shows **every usable quantized version** in that repo (sidecars such as `mmproj`, MTP/draft heads, and LoRAs are skipped; split shards are summed and marked like `54.66 GB (2 files)`). The auto-picked quant is listed first and marked `RECOMMENDED`; the others follow from highest to lowest quality. Each line shows the exact download size in GB (`~` only when estimated), the memory needed including overhead, a fit tag (`FITS VRAM`, `RAM+GPU`, `TOO BIG`), and `INSTALLED` or `LOADED` when that exact quant is already on disk or in memory. Move with `Up`/`Down` (or `j`/`k`) and press `Enter` to download the highlighted quant. The confirmation repeats the size and the free disk space, for example `Download <repo> [Q4_K_S] - 13.55 GB? Free disk: 178.8 GB on ~/.lmstudio/models [y/N]`, and nothing downloads unless you answer yes. The download runs `lms get https://huggingface.co/<repo>/<file>.gguf --gguf`, which tells LM Studio to fetch that exact file. `--json` output includes a `variants` list with `quant`, `size_gb`, `size_source`, `shards`, `fit`, `need_gb`, `recommended`, `installed`, and `loaded`, plus `variant_count`, `size_min_gb`, and `size_max_gb`.
The main menu and every chooser (model setup actions, 3D workflow, switch model, aspect/style/size pickers, projects list, agent wiring) show a highlighted selection that moves with `Up`/`Down`; `Enter` activates it. On the main menu the side-panel projects are part of the same selection (Enter resumes that project), and typed shortcuts (`1`-`12`, `3d`, `R`, `r1`, `o1`, `p`, `q`) still work. The projects list lets you pick a project and then resume or open it.
When a search finds nothing, the screen explains why (for example `No models matched within your 16 GB VRAM budget - 3 larger model(s) matched "..." and are hidden.`, `No downloaded models matched "..."`, or `No GGUF models matched "..." on Hugging Face.`) and offers arrow-key actions: `[a]` show all sizes, `[i]` show all models (not just downloaded), `[s]` search again, `[h]` browse top models, and `[b]` back.
Sizes are shown everywhere: the results table always keeps its `Size` column and notes how many quants a repo has, the model detail header shows free disk space and the recommended download size, and `studio models recommend` shows each model's size and how much is left to download.

Run `studio models setup --role all` when you are ready to download them onto a secondary storage drive, symlink them into LM Studio, and wire them into `~/.pi/agent/models.json` with VRAM-safe `contextWindow`/`maxTokens` values (preventing reasoning models from truncating mid-thought). It also enables Flash Attention + `q8_0` KV cache defaults in LM Studio for models that support longer context that way, and tunes `pi`'s auto-compaction in `~/.pi/agent/settings.json` (`compaction.keepRecentTokens: 4000`, `reserveTokens: 8192`), so `pi` compacts instead of failing with context errors. Use `--dry-run` to preview every file it would change.

`studio model use`, `studio model auto`, and `studio model restore` load models with `--parallel 1` (override with `STUDIO_LLM_PARALLEL`) and first ask a running ComfyUI to free its VRAM, so the LLM gets the whole GPU. If the model is already loaded at a different context length, it is reloaded at the configured one.

On 16 GB GPUs with Flash Attention and a `q8_0` KV cache: Devstral Small 2 24B (Q3_K_M) uses a 32K context (~18-31 tok/s), Qwen3 14B (Q4_K_M) 48K (~28 tok/s), and gpt-oss 20B (MXFP4) 64K (~87 tok/s). Without the `q8_0` KV cache, Devstral only fits 16K safely.

## pi Context Errors
- Context error / `max_completion_tokens: 1`: make sure `~/.pi/agent/settings.json` has `compaction` enabled with `keepRecentTokens` well below the model's context window (re-run `studio models setup --role all`), then restart `pi`.
- `Jinja Exception: ... roles must alternate user and assistant roles`: don't type more prompts after the error. Quit `pi`, resume with `pi -c` (`--continue` is a flag, not a chat message), and if it still fails the session history needs the missing assistant turn restored.

## Where Your Files Go
- Images: `~/AI-Studio/images/`
- Game assets: `~/AI-Studio/assets/`
- Videos: `~/AI-Studio/videos/`
- 3D printables: `~/AI-Studio/3d/`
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

## 3D Printables (`studio 3d`)
- **Figurines & decorative prints:** `studio 3d text "owl figurine" --height-mm 80 --open` (uses Z-Image-Turbo + Hunyuan3D 2.1 by default, or add `--engine trellis2` for sharper mechanical edges).
- **Functional parts with real mm dimensions:** `studio 3d cad "50x30x20mm wall hook with two 4mm screw holes" --open` (saves both `.scad` and `.stl` so you can tweak dimensions; use `--scad file.scad` to compile offline).
- **Repair & scale any mesh:** `studio 3d repair model.glb --height-mm 90 --open` (fixes holes, drops flat onto `z = 0`, checks **Elegoo Centauri Carbon 2** `256 x 256 x 256 mm` build volume, and opens in ElegooSlicer).
- **Multi-color tip:** For Elegoo CANVAS multi-color prints, paint zones directly on the repaired `.stl` inside ElegooSlicer.
- Check installed 3D models & tools: `studio 3d status`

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

## Continue Where You Left Off (Projects & Resume)
Open **Local AI Studio** and the menu shows a **CURRENT PROJECTS** side panel listing your game projects with their status:
- **LIVE tmux**: `pi` is still running in the background; resume jumps right back in, even mid-turn.
- **LIVE win**: `pi` is open in another terminal window. Switch to that window; resume won't start a second copy.
- **SAVED**: a saved `pi` chat exists and will be continued (`pi -c`) with the same model and thinking level.
- **IDLE**: no `pi` session yet.

Shortcuts in the menu: **`R`** resume the latest project, **`r1`** / **`r2`** resume project #1 / #2, **`o1`** open project #1 in Godot or its folder, **`p`** full list. Type a menu number (like `3` or `3D`) and press Enter to pick a menu entry.

```bash
studio projects                 # see all projects and their status
studio resume                   # continue the most recent project
studio resume chess-rpg         # continue a specific project
```

Projects resumed this way (and `pi` started with `studio game`) run inside **tmux**, so you can close the window and `pi` keeps working. Reopen Local AI Studio and press `R`, or run `studio resume <name>`. To step away without stopping `pi`, press `Ctrl+B`, then `D`.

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

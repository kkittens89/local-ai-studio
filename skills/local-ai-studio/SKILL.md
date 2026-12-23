---
name: local-ai-studio
description: >
  Generate local AI images, game art assets (sprites, pixel art, icons, tilesets, concept art),
  and short videos on this Omarchy laptop using the studio CLI (ComfyUI + Z-Image-Turbo + Wan 2.2),
  and wire them into Godot 4.8 (~/Games/<name>) or Game Vibes (~/Games/vibes/<name>) games.
---

# Local AI Studio Skill

This setup has a unified local media and game-dev tool at ~/.local/bin/studio (ComfyUI auto-starts on 127.0.0.1:8188 on demand; all outputs default to ~/AI-Studio/).

## Rules
- Never stop or break LM Studio on port 1234 — other machines depend on it 24/7.
- Generate images/assets without unloading LM Studio (Z-Image-Turbo fits alongside it).
- After generating a batch of assets, run `studio free` so VRAM stays clean.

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

### 5. Game Engines Available
- Godot 4.8: `godot` (~/.local/bin/godot). Scaffold with `studio game <name>` into ~/Games/<name>.
- Web / Game Vibes: Follow `omarchy-make-game` in ~/Games/vibes/<name>/ and save generated PNGs into ~/Games/vibes/<name>/assets/.

### 6. Status & Cleanup
```bash
studio status   # GPU VRAM, LM Studio, ComfyUI, Godot
studio free     # Unload ComfyUI models from VRAM
studio stop     # Stop ComfyUI completely
```

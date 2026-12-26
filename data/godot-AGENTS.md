# Godot 4.8 project rules (added by Local AI Studio)

## Scene (.tscn) and resource (.tres) file format
- Every `.tscn` file must start with a header line: `[gd_scene format=3]` (keep `load_steps`/`uid` if present).
- Every `.tres` file must start with: `[gd_resource type="..." format=3]`.
- External files are declared once near the top, then referenced by id:
  ```
  [gd_scene load_steps=2 format=3]

  [ext_resource type="Script" path="res://scripts/player.gd" id="1_player"]

  [node name="Player" type="CharacterBody2D"]
  script = ExtResource("1_player")
  ```
- Never put a raw path inside `ExtResource("...")` or `SubResource("...")`, e.g. never `ExtResource("res://scripts/player.gd")`.
- When editing an existing scene, keep its header and `[ext_resource]` lines; only change what the task needs. Never rewrite scene headers.

## Testing the project from bash
- Never run bare `godot --editor` or `godot -e` from bash: it opens the editor window and the command hangs until that window is closed.
- Never run `godot -s scene.tscn` or `godot --script scene.tscn`: `--script` expects a `.gd` script, not a `.tscn` scene.
- Always check the project headless (it exits by itself and prints errors):
  - `timeout 15 godot --headless --path . --quit-after 5`
  - after adding/changing assets: `timeout 30 godot --headless --path . --import`
  - one script: `timeout 15 godot --headless --path . --check-only --script scripts/player.gd`
- If an error mentions a `.tscn`/`.tres` file, fix that file and re-run the headless check before moving on.

## Agentic Verification, Handoff & Adversarial Review Loop
- **Plan & Milestone 1 first:** Confirm exact goals, LEAVE OUT items, and measurable success criteria (e.g. target FPS, exact physics/camera behavior) before coding. Prove the core vertical slice works first.
- **Maintain `HANDOFF.md` on multi-step campaigns:** Keep a concise `HANDOFF.md` in the project root recording what is accomplished, what remains, key decisions and why, and unresolved issues so fresh sessions start clean without context bloat.
- **Visual & runtime self-check (not just headless pass):** Headless checks and passing tests are not enough. Launch the scene, inspect runtime logs, and capture short screenshot sequences (e.g. ~1 second burst) to catch lighting bugs, Z-fighting, flicker, or unnatural animation.
- **Adversarial review loop (max 3 rounds):** Have a separate `reviewer` agent inspect the original requirements + actual implementation/screenshots (not a summary) to find flaws. Loop build -> review -> fix up to **3 rounds max**; if a verified major issue still remains or progress stalls, STOP and report honestly to Fujiwara.

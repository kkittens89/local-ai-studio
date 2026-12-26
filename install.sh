#!/usr/bin/env bash
# Local AI Studio installer (no sudo). Safe to re-run.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
SHARE_DIR="$HOME/.local/share/local-ai-studio"
APPS_DIR="$HOME/.local/share/applications"
VENV_PY="$HOME/.local/share/comfyui-venv/bin/python"
GUIDE_DST="$HOME/Documents/Local AI Studio Guide.md"

echo "Installing Local AI Studio into $HOME ..."

mkdir -p "$BIN_DIR" "$SHARE_DIR/workflows" "$SHARE_DIR/data" "$APPS_DIR" \
  "$HOME/AI-Studio/images" "$HOME/AI-Studio/assets" "$HOME/AI-Studio/videos" "$HOME/AI-Studio/3d" "$HOME/AI-Studio/workflows" \
  "$HOME/Documents" "$HOME/Games"

# Launcher
install -m 755 "$SRC/bin/studio" "$BIN_DIR/studio"

# Python helpers & model catalog
install -m 755 "$SRC/lib/studio_cli.py" "$SHARE_DIR/studio_cli.py"
install -m 755 "$SRC/lib/model_advisor.py" "$SHARE_DIR/model_advisor.py"
install -m 755 "$SRC/lib/hf_search.py" "$SHARE_DIR/hf_search.py"
install -m 755 "$SRC/lib/installed_models.py" "$SHARE_DIR/installed_models.py"
install -m 755 "$SRC/lib/tui.py" "$SHARE_DIR/tui.py"
install -m 755 "$SRC/lib/agent_sync.py" "$SHARE_DIR/agent_sync.py"
install -m 755 "$SRC/lib/asset_tools.py" "$SHARE_DIR/asset_tools.py"
install -m 755 "$SRC/lib/studio_3d.py" "$SHARE_DIR/studio_3d.py"
install -m 755 "$SRC/lib/studio_print.py" "$SHARE_DIR/studio_print.py"
install -m 755 "$SRC/lib/studio_dev.py" "$SHARE_DIR/studio_dev.py"
install -m 755 "$SRC/lib/studio_prompt.py" "$SHARE_DIR/studio_prompt.py"
install -m 755 "$SRC/lib/project_manager.py" "$SHARE_DIR/project_manager.py"
install -m 755 "$SRC/lib/mesh_tools.py" "$SHARE_DIR/mesh_tools.py"
install -m 644 "$SRC/data/models_catalog.json" "$SHARE_DIR/data/models_catalog.json"
install -m 644 "$SRC/workflows/"*.json "$SHARE_DIR/workflows/"
install -m 644 "$SRC/workflows/"*.json "$HOME/AI-Studio/workflows/"

# Use the ComfyUI Python environment (has requests / Pillow / numpy) when present
if [ -x "$VENV_PY" ]; then
  PY="$VENV_PY"
else
  PY="/usr/bin/env python3"
  echo "Note: $VENV_PY not found; using system python3 (needs: requests, Pillow, numpy for ComfyUI commands)."
fi
for f in "$SHARE_DIR/studio_cli.py" "$SHARE_DIR/model_advisor.py" "$SHARE_DIR/asset_tools.py" "$SHARE_DIR/studio_3d.py"; do
  sed -i "1s|^#!.*|#!$PY|" "$f"
done

# Desktop launchers (expand @HOME@)
for d in local-ai-studio.desktop godot.desktop; do
  sed "s|@HOME@|$HOME|g" "$SRC/desktop/$d" > "$APPS_DIR/$d"
  chmod 644 "$APPS_DIR/$d"
done
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true

# Quick guide
install -m 644 "$SRC/docs/guide.md" "$GUIDE_DST"

# Optional: pi step-progress extension (checklist progress bar + /plan), only if pi is installed
if command -v pi >/dev/null 2>&1 && [ -f "$SRC/pi-extensions/step-progress/index.ts" ]; then
  mkdir -p "$HOME/.pi/agent/extensions/step-progress" "$SHARE_DIR/plans"
  install -m 644 "$SRC/pi-extensions/step-progress/index.ts" "$HOME/.pi/agent/extensions/step-progress/index.ts"
  echo "Installed pi extension: $HOME/.pi/agent/extensions/step-progress/index.ts (loads on the next pi start/resume)"
fi

# Optional: pi godot-guard extension (blocks bare `godot --editor`, flags broken .tscn/.tres files)
if command -v pi >/dev/null 2>&1 && [ -f "$SRC/pi-extensions/godot-guard/index.ts" ]; then
  mkdir -p "$HOME/.pi/agent/extensions/godot-guard"
  install -m 644 "$SRC/pi-extensions/godot-guard/index.ts" "$HOME/.pi/agent/extensions/godot-guard/index.ts"
  echo "Installed pi extension: $HOME/.pi/agent/extensions/godot-guard/index.ts (loads on the next pi start/resume)"
fi

# Optional: pi lmstudio-sanitize extension (fixes LM Studio Jinja role-order 500s before each request)
if command -v pi >/dev/null 2>&1 && [ -f "$SRC/pi-extensions/lmstudio-sanitize/index.ts" ]; then
  mkdir -p "$HOME/.pi/agent/extensions/lmstudio-sanitize"
  install -m 644 "$SRC/pi-extensions/lmstudio-sanitize/index.ts" "$HOME/.pi/agent/extensions/lmstudio-sanitize/index.ts"
  echo "Installed pi extension: $HOME/.pi/agent/extensions/lmstudio-sanitize/index.ts (loads on the next pi start/resume)"
fi

# Godot 4.8 AGENTS.md template (studio game copies it into new Godot projects)
if [ -f "$SRC/data/godot-AGENTS.md" ]; then
  install -m 644 "$SRC/data/godot-AGENTS.md" "$SHARE_DIR/godot-AGENTS.md"
fi

# Optional: coding-agent skills (only if the agent is installed)
for skills_root in "$HOME/.pi/agent/skills" "$HOME/.hermes/skills"; do
  if [ -d "$skills_root" ]; then
    mkdir -p "$skills_root/local-ai-studio"
    install -m 644 "$SRC/skills/local-ai-studio/SKILL.md" "$skills_root/local-ai-studio/SKILL.md"
    echo "Installed skill: $skills_root/local-ai-studio/SKILL.md"
  fi
done

# Configuration hints
if [ -z "${COMFYUI_DIR:-}" ] && [ ! -d "$HOME/ComfyUI" ]; then
  found=""
  for c in /run/media/"${USER:-$(id -un)}"/*/AI/ComfyUI /media/"${USER:-$(id -un)}"/*/AI/ComfyUI; do
    [ -d "$c" ] && { found="$c"; break; }
  done
  if [ -n "$found" ]; then
    echo "ComfyUI detected at: $found"
  else
    echo "Note: ComfyUI not auto-detected. Set COMFYUI_DIR=/path/to/ComfyUI (it should contain start-comfyui.sh, or set COMFYUI_START)."
  fi
fi
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Note: $BIN_DIR is not on PATH; add it to use the 'studio' command." ;;
esac

echo "Done. Run 'studio' (or open 'Local AI Studio' from your app launcher)."
echo "Tip: Run 'studio models recommend' to see local coding LLMs matched to your GPU & storage."
if [ -x "$HOME/.local/share/studio-3d-venv/bin/python" ]; then
  sed -i "1s|^#!.*|#!$HOME/.local/share/studio-3d-venv/bin/python|" "$SHARE_DIR/mesh_tools.py"
else
  echo "Tip: For 3D mesh repair (studio 3d), create ~/.local/share/studio-3d-venv with: uv venv --python 3.12 ~/.local/share/studio-3d-venv && uv pip install --python ~/.local/share/studio-3d-venv/bin/python trimesh manifold3d scipy networkx lxml"
fi
echo "Guide: $GUIDE_DST"

#!/usr/bin/env python3
"""Claude Pro coding, verified Godot game-dev loop, and Hermes Repair Bot for Local AI Studio.

Real coding (games, apps, scripts) goes to the Claude Pro subscription through the
Claude Code CLI (or ~/.local/bin/hermes-delegate agent coder), always with
ANTHROPIC_API_KEY and ANTHROPIC_TOKEN unset, so it never bills a paid API.
Local Qwen is not used for coding here.

  studio code "<task>" [--cwd DIR] [--edit] [--dry-run]
  studio godot check <project-dir>
  studio godot dev <project-dir> "<task>" [--max-iters 3] [--dry-run]
  studio repair [--status | --check-now] [--log]
  studio prompt ["<rough idea>"] [--engine qwen|claude] [--out FILE] [--dry-run]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
DELEGATE = HOME / ".local/bin/hermes-delegate"
GODOT_CHECK = HOME / ".local/bin/hermes-godot-check"
GODOT_DEV = HOME / ".local/bin/hermes-godot-dev"
REPAIR_BOT = HOME / ".local/bin/hermes-repair-bot"
REPAIR_LOG = HOME / "Documents/Shared-Vault/Ops/Repair-Log.md"


def clean_env() -> dict:
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_TOKEN", None)
    return env


def find_tool(path: Path, name: str) -> str | None:
    if path.is_file() and os.access(path, os.X_OK):
        return str(path)
    return shutil.which(name)


def run(cmd: list[str], cwd: Path | None = None) -> int:
    try:
        return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=clean_env()).returncode
    except KeyboardInterrupt:
        return 130
    except FileNotFoundError as exc:
        print(f"Command not found: {exc.filename}", file=sys.stderr)
        return 127


CODE_HELP = """studio code - real coding with Claude Pro (subscription, $0 extra API)

Usage:
  studio code "<task>" [--cwd DIR] [--edit] [--dry-run]

  Default is safe read-only plan mode: Claude inspects DIR and returns a plan.
  --edit       Allow Claude Pro to modify files in DIR (acceptEdits).
  --cwd DIR    Project folder (default: current directory).
  --dry-run    Show the resolved Claude command without running it.

Engine: ~/.local/bin/hermes-delegate agent coder (Claude Pro), falling back to the
claude CLI. ANTHROPIC_API_KEY and ANTHROPIC_TOKEN are always unset.
For Godot projects prefer: studio godot dev <project-dir> "<task>"
"""

GODOT_HELP = """studio godot - Godot 4.8 editor and verified game-dev loop (Claude Pro + check)

Usage:
  studio godot                                              Launch the Godot 4.8 editor
  studio godot check <project-dir>                          Read-only check (hermes-godot-check):
                                                            project.godot, res:// references, headless --check-only on every .gd
  studio godot dev <project-dir> "<task>" [--max-iters 3] [--dry-run]
                                                            Claude Pro edit -> Godot 4.8 headless check -> auto-fix loop
                                                            (hermes-godot-dev). --dry-run shows the plan and runs the check only.
  studio godot dev --check-only <project-dir>               Same as 'studio godot check'
"""

REPAIR_HELP = """studio repair - Hermes Repair Bot status

Usage:
  studio repair                 Show live status (default, same as --status)
  studio repair --status        Qwen health, Hermes gateway, recent error loops, MEMORY.md size, timer
  studio repair --check-now     Run one repair check pass now (auto-recovers only if something is wrong)
  studio repair --log [N]       Show the last N entries (default 15) of ~/Documents/Shared-Vault/Ops/Repair-Log.md
"""


def cmd_code(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help", "help"):
        print(CODE_HELP)
        return 0
    cwd = Path.cwd()
    edit = False
    dry = False
    task_parts: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--cwd":
            if i + 1 >= len(argv):
                print("--cwd needs a directory", file=sys.stderr)
                return 2
            cwd = Path(argv[i + 1]).expanduser()
            i += 2
            continue
        if a.startswith("--cwd="):
            cwd = Path(a.split("=", 1)[1]).expanduser()
        elif a == "--edit":
            edit = True
        elif a == "--plan":
            edit = False
        elif a == "--dry-run":
            dry = True
        elif a == "--":
            task_parts.extend(argv[i + 1:])
            break
        elif a.startswith("-") and len(a) > 1:
            print(f"Unknown option: {a}", file=sys.stderr)
            print(CODE_HELP, file=sys.stderr)
            return 2
        else:
            task_parts.append(a)
        i += 1
    task = " ".join(task_parts).strip()
    if not task:
        print(CODE_HELP)
        return 2
    cwd = cwd.resolve()
    if not cwd.is_dir():
        print(f"Not a directory: {cwd}", file=sys.stderr)
        return 2

    mode = "edit (files may change)" if edit else "plan (read-only)"
    print(f"Coding engine: Claude Pro (subscription, $0 extra API) | mode: {mode} | cwd: {cwd}", flush=True)

    delegate = find_tool(DELEGATE, "hermes-delegate")
    if delegate:
        cmd = [delegate, "agent", "coder", "--cwd", str(cwd)]
        if edit:
            cmd.append("--edit")
        if dry:
            cmd.append("--dry-run")
        cmd.append(task)
        return run(cmd, cwd)

    claude = shutil.which("claude")
    if not claude:
        print("Neither hermes-delegate nor the claude CLI is installed.", file=sys.stderr)
        return 127
    cmd = ["env", "-u", "ANTHROPIC_API_KEY", "-u", "ANTHROPIC_TOKEN", claude, "-p", task,
           "--permission-mode", "acceptEdits" if edit else "plan", "--output-format", "text"]
    if dry:
        print("dry-run:", " ".join(cmd[:-4] + ["<task>"] + cmd[-3:]))
        return 0
    return run(cmd, cwd)


def cmd_godot(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(GODOT_HELP)
        return 0
    sub = argv[0]
    rest = argv[1:]
    if sub == "check":
        if rest and rest[0] in ("-h", "--help"):
            print(GODOT_HELP)
            return 0
        if not rest:
            print("Usage: studio godot check <project-dir>", file=sys.stderr)
            return 2
        tool = find_tool(GODOT_CHECK, "hermes-godot-check")
        if not tool:
            print("hermes-godot-check is not installed (~/.local/bin/hermes-godot-check).", file=sys.stderr)
            return 127
        return run([tool, str(Path(rest[0]).expanduser())])
    if sub == "dev":
        if rest and rest[0] in ("-h", "--help"):
            print(GODOT_HELP)
            return 0
        tool = find_tool(GODOT_DEV, "hermes-godot-dev")
        if not tool:
            print("hermes-godot-dev is not installed (~/.local/bin/hermes-godot-dev).", file=sys.stderr)
            return 127
        if not rest:
            print('Usage: studio godot dev <project-dir> "<task>" [--max-iters 3] [--dry-run]', file=sys.stderr)
            return 2
        print("Godot dev loop: Claude Pro coder -> Godot 4.8 headless check -> auto-fix (subscription, $0 extra API)", flush=True)
        return run([tool, *rest])
    print(f"Unknown studio godot subcommand: {sub}", file=sys.stderr)
    print(GODOT_HELP, file=sys.stderr)
    return 2


def show_repair_log(n: int) -> int:
    if not REPAIR_LOG.is_file():
        print(f"No repair log yet at {REPAIR_LOG}")
        return 0
    raw = REPAIR_LOG.read_text(errors="replace").splitlines()
    if raw and raw[0].strip() == "---":
        end = next((i for i in range(1, len(raw)) if raw[i].strip() == "---"), 0)
        raw = raw[end + 1:]
    lines = [ln for ln in raw
             if ln.strip() and not ln.startswith("#") and not ln.startswith("Back:")
             and not ln.lower().startswith("one line per incident") and not ln.lower().startswith("newest at")]
    print(f"Repair log ({REPAIR_LOG}):")
    if not lines:
        print("  (no incidents logged)")
        return 0
    for ln in lines[-n:]:
        print("  " + ln)
    return 0


def cmd_repair(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help", "help"):
        print(REPAIR_HELP)
        return 0
    action = "--status"
    log_n = 0
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--status", "status"):
            action = "--status"
        elif a in ("--check-now", "check-now"):
            action = "--check-now"
        elif a in ("--log", "log"):
            log_n = 15
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                log_n = max(1, int(argv[i + 1]))
                i += 1
        else:
            print(f"Unknown option: {a}", file=sys.stderr)
            print(REPAIR_HELP, file=sys.stderr)
            return 2
        i += 1
    rc = 0
    if log_n and action == "--status" and "--status" not in argv and "status" not in argv:
        return show_repair_log(log_n)
    tool = find_tool(REPAIR_BOT, "hermes-repair-bot")
    if not tool:
        print("hermes-repair-bot is not installed (~/.local/bin/hermes-repair-bot).", file=sys.stderr)
        rc = 127
    else:
        rc = run([tool, action])
    if log_n:
        print()
        show_repair_log(log_n)
    return rc


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        print(CODE_HELP)
        print(GODOT_HELP)
        print(REPAIR_HELP)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "code":
        return cmd_code(rest)
    if cmd == "godot":
        return cmd_godot(rest)
    if cmd == "repair":
        return cmd_repair(rest)
    if cmd == "prompt":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import studio_prompt
        return studio_prompt.main(rest)
    print(f"Unknown studio_dev command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

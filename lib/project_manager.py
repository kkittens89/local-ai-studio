#!/usr/bin/env python3
"""Projects & Resume helper for Local AI Studio.

Discovers game/coding projects, detects whether their `pi` session is live
(in a persistent tmux session or in an ordinary terminal window) or saved,
and launches / reattaches `pi` inside a detachable tmux session so closing
the terminal window never stops the work.

Subcommands (normally reached through `studio`):
  list [--json]
  resume [name|number] [--no-tmux] [--force] [--dry-run] [--pick]
  open <name|number>
  add <path>
  record <dir> [--model M] [--thinking T]
  launch --dir DIR [--model M] [--thinking T] [--no-tmux] [--force] [--dry-run] [--fresh]
  menu-preview [--cols N]
  latest-name
  tmux-status
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
SHARE_DIR = Path(os.environ.get("STUDIO_SHARE_DIR", str(HOME / ".local/share/local-ai-studio")))
REGISTRY = Path(os.environ.get("STUDIO_PROJECTS_JSON", str(SHARE_DIR / "projects.json")))
SESSIONS_ROOT = Path(os.environ.get("PI_CODING_AGENT_SESSION_DIR", str(HOME / ".pi/agent/sessions")))
GAMES_DIR = HOME / "Games"
TMUX_PREFIX = "studio-"
BACKUP_RE = re.compile(r"(-bak(-|$|\.)|-backup(-|$|\.)|\.bak(-|$|\.)|\.tar\.gz$|\.zip$|~$)", re.I)
THINKING_LEVELS = {"off", "minimal", "low", "medium", "high", "xhigh", "max"}


# ---------------------------------------------------------------- registry
def load_registry() -> dict:
    try:
        data = json.loads(REGISTRY.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("projects", {})
            return data
    except Exception:
        pass
    return {"projects": {}}


def save_registry(data: dict) -> None:
    try:
        REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        tmp = REGISTRY.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(REGISTRY)
    except Exception as exc:  # never fatal
        print(f"Note: could not write {REGISTRY}: {exc}", file=sys.stderr)


def record_project(path: Path, model: str = "", thinking: str = "", added: bool | None = None) -> None:
    reg = load_registry()
    entry = reg["projects"].setdefault(str(path), {})
    entry["last_opened"] = time.time()
    if model:
        entry["model"] = model
    if thinking:
        entry["thinking"] = thinking
    if added is not None:
        entry["added"] = added
    save_registry(reg)


# ---------------------------------------------------------------- discovery
def is_backup_name(name: str) -> bool:
    return name.startswith(".") or bool(BACKUP_RE.search(name))


def session_dir_for(path: Path) -> Path:
    """pi stores sessions in a folder named --<abs path with '/' -> '-'>--."""
    enc = str(path).strip("/").replace("/", "-")
    return SESSIONS_ROOT / f"--{enc}--"


def decode_session_folder(name: str) -> Path | None:
    """Map a pi session folder name back to an existing directory.

    '-' may stand for '/' or be part of a folder name (e.g. chess-rpg), so walk
    the filesystem and try both interpretations, preferring an exact encoding match.
    """
    if not (name.startswith("--") and name.endswith("--")):
        return None
    enc = name[2:-2]
    results: list[Path] = []

    def walk(cur: Path, rest: str, depth: int) -> None:
        if depth > 24 or len(results) > 8:
            return
        try:
            children = [c for c in cur.iterdir() if c.is_dir()]
        except Exception:
            return
        for c in children:
            n = c.name
            if rest == n:
                results.append(c)
            elif rest.startswith(n + "-"):
                walk(c, rest[len(n) + 1:], depth + 1)

    walk(Path("/"), enc, 0)
    for r in results:
        if str(r).strip("/").replace("/", "-") == enc:
            return r
    return results[0] if results else None


def discover_paths() -> list[Path]:
    found: dict[str, Path] = {}

    def add(p: Path) -> None:
        try:
            p = p.expanduser().resolve()
        except Exception:
            return
        if p.is_dir() and not is_backup_name(p.name):
            found[str(p)] = p

    if GAMES_DIR.is_dir():
        for child in sorted(GAMES_DIR.iterdir()):
            if not child.is_dir() or is_backup_name(child.name):
                continue
            add(child)
            # Container folders such as ~/Games/vibes/<game> (Web games live one level down)
            if child.name == "vibes":
                for sub in sorted(child.iterdir()):
                    if sub.is_dir() and not is_backup_name(sub.name) and sub.name != "assets":
                        add(sub)
                # ~/Games/vibes itself only counts if it is a project (has index.html / package.json)
                subs = [c for c in child.iterdir() if c.is_dir() and not is_backup_name(c.name) and c.name != "assets"]
                own_files = [c for c in child.iterdir() if c.is_file() and not is_backup_name(c.name)]
                if subs and not own_files:
                    found.pop(str(child.resolve()), None)

    if SESSIONS_ROOT.is_dir():
        for sdir in sorted(SESSIONS_ROOT.iterdir()):
            if not sdir.is_dir():
                continue
            if not any(f.suffix == ".jsonl" and ".bak" not in f.name for f in sdir.iterdir()):
                continue
            real = decode_session_folder(sdir.name)
            if real is not None:
                add(real)

    for key, entry in load_registry().get("projects", {}).items():
        if isinstance(entry, dict) and entry.get("added"):
            add(Path(key))
    return list(found.values())


# ---------------------------------------------------------------- session files
def session_files(path: Path) -> list[Path]:
    sdir = session_dir_for(path)
    if not sdir.is_dir():
        return []
    files = [f for f in sdir.iterdir() if f.is_file() and f.name.endswith(".jsonl") and ".bak" not in f.name]
    files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    return files


def read_session_meta(f: Path) -> dict:
    """Extract the last used provider/model and thinking level from a pi .jsonl session."""
    meta = {"model": "", "provider": "", "thinking": ""}
    try:
        with f.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"model_change"' not in line and '"thinking_level_change"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                t = obj.get("type")
                if t == "model_change" and obj.get("modelId"):
                    meta["model"] = str(obj.get("modelId"))
                    meta["provider"] = str(obj.get("provider") or "")
                elif t == "thinking_level_change" and obj.get("thinkingLevel"):
                    meta["thinking"] = str(obj.get("thinkingLevel"))
    except Exception:
        pass
    return meta


# ---------------------------------------------------------------- live detection
def tmux_bin() -> str | None:
    return shutil.which("tmux")


def tmux_sessions() -> dict[str, dict]:
    tb = tmux_bin()
    if not tb:
        return {}
    try:
        out = subprocess.run(
            [tb, "list-sessions", "-F", "#{session_name}\t#{session_attached}\t#{pane_current_path}"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return {}
    res: dict[str, dict] = {}
    if out.returncode != 0:
        return res
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 1 and parts[0]:
            res[parts[0]] = {"attached": parts[1] if len(parts) > 1 else "0", "path": parts[2] if len(parts) > 2 else ""}
    return res


def _proc_tmux_panes() -> set[int]:
    """PIDs of tmux pane shells (their descendants are inside tmux)."""
    tb = tmux_bin()
    if not tb:
        return set()
    try:
        out = subprocess.run([tb, "list-panes", "-a", "-F", "#{pane_pid}"], capture_output=True, text=True, timeout=5)
        return {int(x) for x in out.stdout.split() if x.isdigit()}
    except Exception:
        return set()


def running_pi_processes() -> list[dict]:
    """Find running pi coding-agent processes with their cwd and whether they run inside tmux."""
    procs: list[dict] = []
    pane_pids = _proc_tmux_panes()
    parents: dict[int, int] = {}
    infos: dict[int, list[str]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        try:
            raw = (d / "cmdline").read_bytes()
        except Exception:
            continue
        argv = [a for a in raw.decode("utf-8", "replace").split("\0") if a]
        if not argv:
            continue
        infos[pid] = argv
        try:
            for line in (d / "status").read_text().splitlines():
                if line.startswith("PPid:"):
                    parents[pid] = int(line.split()[1])
                    break
        except Exception:
            pass

    def is_pi(argv: list[str]) -> bool:
        base = os.path.basename(argv[0])
        if base == "pi":
            return True
        if base in ("node", "bun") and len(argv) > 1:
            return os.path.basename(argv[1]) == "pi" or "pi-coding-agent" in argv[1]
        return "pi-coding-agent/pi" in argv[0]

    for pid, argv in infos.items():
        if not is_pi(argv):
            continue
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except Exception:
            continue
        inside = False
        p = pid
        for _ in range(50):
            if p in pane_pids:
                inside = True
                break
            p = parents.get(p, 0)
            if p <= 1:
                break
        model = thinking = ""
        for i, a in enumerate(argv):
            if a == "--model" and i + 1 < len(argv):
                model = argv[i + 1]
            elif a.startswith("--model="):
                model = a.split("=", 1)[1]
            elif a == "--thinking" and i + 1 < len(argv):
                thinking = argv[i + 1]
            elif a.startswith("--thinking="):
                thinking = a.split("=", 1)[1]
        procs.append({"pid": pid, "cwd": cwd, "in_tmux": inside, "model": model, "thinking": thinking})
    return procs


def detect_engine(path: Path) -> str:
    if (path / "project.godot").exists():
        return "Godot"
    if (path / "index.html").exists() or (path / "package.json").exists():
        return "Web"
    try:
        if any(path.glob("*.html")) or any(path.glob("*.js")):
            return "Web"
        if path.name == "vibes" or path.parent.name == "vibes":
            return "Web"
    except Exception:
        pass
    return "Project"


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    return s or "project"


def rel_time(ts: float | None) -> str:
    if not ts:
        return "-"
    d = max(0, time.time() - ts)
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return f"{int(d // 86400)}d ago"


# ---------------------------------------------------------------- step progress plans
PLANS_DIR = SHARE_DIR / "plans"


def plan_file_for(path: Path | str) -> Path:
    """Same naming as the pi step-progress extension: sha256(realpath)[:16].json."""
    import hashlib
    real = os.path.realpath(str(path))
    return PLANS_DIR / (hashlib.sha256(real.encode("utf-8")).hexdigest()[:16] + ".json")


def _short_dur(ms: float) -> str:
    s = max(0, int(round(ms / 1000)))
    if s < 60:
        return f"{max(1, s)}s"
    m = int(round(s / 60))
    if m < 60:
        return f"{m}m"
    return f"{m // 60}h{m % 60:02d}m"


def read_plan_progress(path: Path | str, live: bool = False) -> dict | None:
    """Read the checklist saved by the pi step-progress extension for a project."""
    f = plan_file_for(path)
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or not steps:
        return None
    total = len(steps)
    done = sum(1 for s in steps if isinstance(s, dict) and s.get("status") in ("done", "skipped"))
    complete = done >= total
    now_ms = time.time() * 1000
    try:
        elapsed = float(data.get("workedMs") or 0)
        running = data.get("runningSince")
        if running and live and not complete:
            elapsed += max(0.0, now_ms - float(running))
        if elapsed <= 0 and data.get("startedAt"):
            end = float(data.get("finishedAt") or data.get("savedAt") or now_ms)
            if live and not complete and not data.get("finishedAt"):
                end = now_ms
            elapsed = max(0.0, end - float(data["startedAt"]))
    except Exception:
        elapsed = 0.0
    eta = None
    if not complete and done > 0 and elapsed > 0:
        eta = elapsed / done * (total - done)
    if complete:
        label = f"{done}/{total} done"
        short = f"{done}/{total} done"
    else:
        label = f"{done}/{total}" + (f" ~{_short_dur(eta)}" if eta is not None else "")
        short = label
    cur = ""
    for i, s in enumerate(steps):
        if isinstance(s, dict) and s.get("status") == "in_progress":
            cur = f"step {i + 1}: {s.get('text', '')}"
            break
    if not cur and not complete:
        for i, s in enumerate(steps):
            if isinstance(s, dict) and s.get("status") == "pending":
                cur = f"step {i + 1}: {s.get('text', '')}"
                break
    return {"done": done, "total": total, "complete": complete, "eta_ms": eta,
            "elapsed_ms": elapsed, "label": label, "short": short, "current": cur, "file": str(f)}


def list_projects() -> list[dict]:
    reg = load_registry().get("projects", {})
    sessions = tmux_sessions()
    procs = running_pi_processes()
    out: list[dict] = []
    paths = discover_paths()
    used_slugs: dict[str, int] = {}
    for p in paths:
        slug = slugify(p.name)
        used_slugs[slug] = used_slugs.get(slug, 0) + 1
    for p in paths:
        slug = slugify(p.name)
        if used_slugs[slug] > 1:
            slug = f"{slug}-{slugify(p.parent.name)}"
        files = session_files(p)
        entry = reg.get(str(p), {}) if isinstance(reg.get(str(p)), dict) else {}
        meta = read_session_meta(files[0]) if files else {}
        model = ""
        if meta.get("model"):
            prov = meta.get("provider") or ""
            model = f"{prov}/{meta['model']}" if prov and "/" not in meta["model"] else meta["model"]
        model = model or entry.get("model", "")
        thinking = meta.get("thinking") or entry.get("thinking", "")
        last = 0.0
        if files:
            last = max(last, files[0].stat().st_mtime)
        if entry.get("last_opened"):
            last = max(last, float(entry["last_opened"]))
        if not last:
            try:
                last = p.stat().st_mtime
            except Exception:
                last = 0.0

        tmux_name = ""
        cand = TMUX_PREFIX + slug
        if cand in sessions:
            tmux_name = cand
        else:
            for sname, info in sessions.items():
                if sname.startswith(TMUX_PREFIX) and info.get("path") and os.path.realpath(info["path"]) == str(p):
                    tmux_name = sname
                    break
        win = [pr for pr in procs if not pr["in_tmux"] and (pr["cwd"] == str(p) or pr["cwd"].startswith(str(p) + "/"))]
        tmux_pi = [pr for pr in procs if pr["in_tmux"] and (pr["cwd"] == str(p) or pr["cwd"].startswith(str(p) + "/"))]

        if tmux_name:
            status = "LIVE (tmux)"
        elif win:
            status = "LIVE (window)"
        elif files:
            status = "SAVED"
        else:
            status = "IDLE"
        live = (win or tmux_pi or [None])[0]
        if live and live.get("model"):
            model = live["model"]
        if live and live.get("thinking"):
            thinking = live["thinking"]
        out.append({
            "name": p.name,
            "slug": slug,
            "path": str(p),
            "engine": detect_engine(p),
            "status": status,
            "sessions": len(files),
            "latest_session": str(files[0]) if files else "",
            "last_active": last,
            "last_active_rel": rel_time(last),
            "model": model,
            "thinking": thinking,
            "tmux_session": tmux_name,
            "window_pids": [pr["pid"] for pr in win],
        })
        prog = read_plan_progress(p, live=status.startswith("LIVE"))
        out[-1]["plan"] = prog
        out[-1]["plan_progress"] = prog["label"] if prog else ""
    out.sort(key=lambda d: d["last_active"], reverse=True)
    for i, d in enumerate(out, 1):
        d["number"] = i
    return out


def find_project(projects: list[dict], key: str) -> dict | None:
    if key is None or key == "":
        return None
    if key.isdigit():
        n = int(key)
        for p in projects:
            if p["number"] == n:
                return p
    k = key.rstrip("/")
    kp = str(Path(k).expanduser())
    for p in projects:
        if k in (p["name"], p["slug"]) or kp == p["path"]:
            return p
    kl = k.lower()
    matches = [p for p in projects if p["name"].lower().startswith(kl) or p["slug"].startswith(kl)]
    if len(matches) == 1:
        return matches[0]
    # A path that exists but was not discovered yet
    cand = Path(k).expanduser()
    if cand.is_dir():
        cand = cand.resolve()
        files = session_files(cand)
        return {
            "name": cand.name, "slug": slugify(cand.name), "path": str(cand), "engine": detect_engine(cand),
            "status": "SAVED" if files else "IDLE", "sessions": len(files), "latest_session": str(files[0]) if files else "",
            "last_active": 0, "last_active_rel": "-", "model": "", "thinking": "", "tmux_session": "", "window_pids": [], "number": 0,
        }
    return None


# ---------------------------------------------------------------- resume command
def advisor_default(engine: str) -> tuple[str, str]:
    """Ask model_advisor (if installed) for a recommended model; otherwise return blanks."""
    try:
        sys.path.insert(0, str(SHARE_DIR))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import model_advisor  # type: ignore
        role = "fast" if engine == "Web" else "agent"
        for fn in ("resolve_role_model", "get_role_model"):
            f = getattr(model_advisor, fn, None)
            if callable(f):
                info = f(role)
                if isinstance(info, dict) and info.get("model_id"):
                    return f"lmstudio/{info['model_id']}", str(info.get("thinking") or "")
        cfg = model_advisor._load_routing_config() if hasattr(model_advisor, "_load_routing_config") else {}
        info = (cfg.get("roles") or {}).get(role) or {}
        mid = info.get("model_id") or info.get("id")
        if mid:
            return f"lmstudio/{mid}", str(info.get("thinking") or "")
    except Exception:
        pass
    return "", ""


def build_pi_command(p: dict, fresh: bool = False, model: str = "", thinking: str = "") -> list[str]:
    args = ["pi"]
    if p.get("sessions") and not fresh:
        args.append("-c")
    m = model or p.get("model") or ""
    t = thinking or p.get("thinking") or ""
    if not m:
        am, at = advisor_default(p.get("engine", "Project"))
        m = am
        t = t or at
    if m:
        if "/" not in m and not m.startswith("lmstudio"):
            m = "lmstudio/" + m
        args += ["--model", m]
    if t and t in THINKING_LEVELS:
        args += ["--thinking", t]
    return args


def shell_join(args: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in args)


def _confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def launch(p: dict, *, no_tmux: bool = False, force: bool = False, dry_run: bool = False,
           fresh: bool = False, model: str = "", thinking: str = "", record: bool = True,
           wait: bool = False) -> int:
    path = p["path"]
    slug = p["slug"]
    sess = TMUX_PREFIX + slug
    have_tmux = tmux_bin() is not None
    use_tmux = have_tmux and not no_tmux
    pi_cmd = build_pi_command(p, fresh=fresh, model=model, thinking=thinking)
    pi_str = shell_join(pi_cmd)
    tb = tmux_bin() or "tmux"

    # 1) Live persistent session -> reattach (works even mid-turn)
    if p.get("tmux_session") and not no_tmux and have_tmux:
        attach = [tb, "attach-session", "-t", p["tmux_session"]]
        if os.environ.get("TMUX"):
            attach = [tb, "switch-client", "-t", p["tmux_session"]]
        print(f"{p['name']}: pi is LIVE in tmux session '{p['tmux_session']}'. Reattaching...")
        print("Command: " + shell_join(attach))
        if dry_run:
            print("(dry-run: nothing launched)")
            return 0
        if record:
            record_project(Path(path))
        os.chdir(path)
        if wait:
            if sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get("TMUX"):
                subprocess.run(attach)
            while p["tmux_session"] in tmux_sessions():
                time.sleep(2)
            return 0
        os.execvp(attach[0], attach)

    if p.get("tmux_session") and no_tmux:
        print(f"{p['name']} is LIVE in tmux session '{p['tmux_session']}'. Not opening a second pi.")
        print(f"Reattach with: studio resume {slug}")
        return 1

    # 2) Live pi in an ordinary window -> don't double-open the same session
    if p.get("window_pids") and not force:
        pids = ", ".join(str(x) for x in p["window_pids"])
        print(f"{p['name']}: pi is already running in another window (PID {pids}, outside tmux).")
        print("Opening a second pi here could make both write to the same saved session.")
        print("Switch to that window to keep working. Once it is closed, resume with:")
        print(f"  cd {shlex.quote(path)} && {pi_str}")
        if use_tmux:
            print(f"  (studio resume {slug} will then run it inside persistent tmux session '{sess}',")
            print("   so closing the window afterwards keeps pi running.)")
        opener = f"studio project open {slug}"
        print(f"To open the project itself instead: {opener}")
        print(f"To start a second pi anyway: studio resume {slug} --force")
        if dry_run:
            print("(dry-run: nothing launched)")
        return 0 if dry_run else 2

    # 3) Start (or continue) pi
    if use_tmux:
        inner = f"{pi_str}; printf '\\npi exited. Press Enter to close this session...'; read -r _"
        new_cmd = [tb, "new-session", "-d", "-s", sess, "-c", path, inner]
        plan = [
            shell_join(new_cmd),
            shell_join([tb, "set-option", "-t", sess, "remain-on-exit", "off"]),
            shell_join([tb, "set-option", "-t", sess, "mouse", "on"]),
            shell_join([tb, "switch-client" if os.environ.get("TMUX") else "attach-session", "-t", sess]),
        ]
        print(f"{p['name']}: starting pi in persistent tmux session '{sess}'.")
        print(f"Resume command: cd {shlex.quote(path)} && {pi_str}")
        for c in plan:
            print("  " + c)
        if dry_run:
            print("(dry-run: nothing launched)")
            return 0
        if record:
            record_project(Path(path), model=model or p.get("model", ""), thinking=thinking or p.get("thinking", ""))
        subprocess.run([tb, "kill-session", "-t", sess], capture_output=True) if sess in tmux_sessions() else None
        r = subprocess.run(new_cmd)
        if r.returncode != 0:
            print("tmux could not start the session; running pi directly instead.", file=sys.stderr)
            os.chdir(path)
            os.execvp(pi_cmd[0], pi_cmd)
        subprocess.run([tb, "set-option", "-t", sess, "remain-on-exit", "off"], capture_output=True)
        subprocess.run([tb, "set-option", "-t", sess, "mouse", "on"], capture_output=True)
        print(f"Closing this window keeps pi running in the background (reopen with: studio resume {slug}).")
        sys.stdout.flush()
        if wait:
            # Caller needs to run something after pi really exits (e.g. restore a model).
            # Detaching leaves the session alive, so keep waiting until it is gone.
            if sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get("TMUX"):
                subprocess.run([tb, "attach-session", "-t", sess])
            while sess in tmux_sessions():
                time.sleep(2)
            return 0
        if os.environ.get("TMUX"):
            os.execvp(tb, [tb, "switch-client", "-t", sess])
        os.execvp(tb, [tb, "attach-session", "-t", sess])

    # No tmux (missing or --no-tmux): run pi directly
    if not have_tmux:
        print("Note: tmux is not installed, so pi runs directly in this window; closing the window stops the current turn")
        print("      (pi -c still keeps the chat history for next time).")
    print(f"{p['name']}: running pi directly in this window.")
    print(f"Resume command: cd {shlex.quote(path)} && {pi_str}")
    if dry_run:
        print("(dry-run: nothing launched)")
        return 0
    if record:
        record_project(Path(path), model=model or p.get("model", ""), thinking=thinking or p.get("thinking", ""))
    os.chdir(path)
    if wait:
        return subprocess.run(pi_cmd).returncode
    os.execvp(pi_cmd[0], pi_cmd)
    return 0


# ---------------------------------------------------------------- rendering
def _fit(s: str, w: int) -> str:
    if w <= 0:
        return ""
    if len(s) > w:
        return s[: max(0, w - 1)] + "…" if w > 1 else s[:w]
    return s + " " * (w - len(s))


SHORT_STATUS = {"LIVE (tmux)": "LIVE tmux", "LIVE (window)": "LIVE win", "SAVED": "SAVED", "IDLE": "IDLE"}


def render_projects_panel(width: int = 48, height: int = 40, projects: list[dict] | None = None) -> list[str]:
    projects = list_projects() if projects is None else projects
    inner = max(20, width - 4)
    top = "┌" + "─" * (inner + 2) + "┐"
    bot = "└" + "─" * (inner + 2) + "┘"

    def row(s: str) -> str:
        return "│ " + _fit(s, inner) + " │"

    lines = [top, row("CURRENT PROJECTS"), "├" + "─" * (inner + 2) + "┤"]
    if not projects:
        lines.append(row("(none yet - make one with option 4)"))
    shown = projects[: max(1, height - 10)]
    any_plan = any(p.get("plan_progress") for p in shown)
    prog_w = max([len(p.get("plan_progress") or "") for p in shown] + [0]) if any_plan else 0
    name_w = max(6, inner - 3 - 6 - 9 - 8 - 3 - ((prog_w + 1) if any_plan else 0))
    for p in shown:
        num = f"{p['number']}."
        prog = f" {_fit(p.get('plan_progress') or '', prog_w)}" if any_plan else ""
        lines.append(row(f"{_fit(num, 2)} {_fit(p['name'], name_w)} {_fit(p['engine'], 6)} {_fit(SHORT_STATUS.get(p['status'], p['status']), 9)}{prog} {p['last_active_rel']:>8}"))
    lines.append("├" + "─" * (inner + 2) + "┤")
    latest = projects[0]["name"] if projects else ""
    lines.append(row(f"R   resume latest{(' (' + latest + ')') if latest else ''}"))
    lines.append(row("r1  resume project #1 (r2 = #2 ...)"))
    lines.append(row("o1  open project #1 in Godot/folder"))
    lines.append(row("p   full projects list"))
    if not tmux_bin():
        lines.append(row("tmux not installed: closing window"))
        lines.append(row("stops pi (history is still saved)"))
    lines.append(bot)
    return lines


def render_two_column(left_lines: list[str], right_lines: list[str], left_width: int, total_width: int) -> list[str]:
    if total_width < 92:
        return list(left_lines) + [""] + list(right_lines)
    out = []
    n = max(len(left_lines), len(right_lines))
    for i in range(n):
        l = left_lines[i] if i < len(left_lines) else ""
        r = right_lines[i] if i < len(right_lines) else ""
        out.append((_fit(l, left_width) + "  " + r).rstrip())
    return out


def menu_lines(items: list[str], title: str) -> list[str]:
    w = max([len(title)] + [len(i) for i in items]) + 4
    lines = ["╭" + "─" * w + "╮", "│  " + _fit(title, w - 4) + "  │", "╰" + "─" * w + "╯", ""]
    lines += ["  " + i for i in items]
    return lines


# ---------------------------------------------------------------- CLI
def print_table(projects: list[dict]) -> None:
    if not projects:
        print("No projects found yet. Go back and choose 4. Make a game with AI to create one.")
        return
    name_w = max(7, max(len(p["name"]) for p in projects))
    any_plan = any(p.get("plan_progress") for p in projects)
    prog_w = max([len(p.get("plan_progress") or "") for p in projects] + [8]) if any_plan else 0
    prog_h = f" {'PROGRESS':<{prog_w}}" if any_plan else ""
    print(f"{'#':<3} {'PROJECT':<{name_w}}  {'ENGINE':<7} {'STATUS':<14}{prog_h} {'SESSIONS':<8} {'LAST ACTIVE':<11} MODEL")
    for p in projects:
        model = p["model"] or "-"
        extra = ""
        if p["window_pids"]:
            extra = f"  (pi PID {', '.join(map(str, p['window_pids']))})"
        elif p["tmux_session"]:
            extra = f"  (tmux {p['tmux_session']})"
        print(f"{p['number']:<3} {p['name']:<{name_w}}  {p['engine']:<7} {p['status']:<14}{(f" {(p.get('plan_progress') or '-'):<{prog_w}}") if any_plan else ""} {p['sessions']:<8} {p['last_active_rel']:<11} {model}{extra}")
    print()
    if tmux_bin():
        if any_plan:
            print("PROGRESS = pi step checklist (done/total, ~rough time left); details: /plan inside pi")
        print("Resume: studio resume [name|#]   Open: studio project open <name|#>   Add: studio project add <path>")
        print("Resumed projects run inside tmux, so closing the window keeps pi working.")
    else:
        print("Resume: studio resume [name|#]   Open: studio project open <name|#>   Add: studio project add <path>")
        print("tmux is not installed: pi runs in this window and closing it stops the turn (pi -c keeps history).")


def interactive_projects(projects: list[dict]) -> int:
    """Arrow-key project picker: choose a project, then resume / open / back."""
    import io
    import contextlib
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import tui
    except Exception:
        print_table(projects)
        return 0
    while True:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_table(projects)
        header = [ln for ln in buf.getvalue().rstrip(chr(10)).splitlines() if not ln.startswith("Resume: studio ")]
        if not projects:
            tui.choose(
                ["[b] Back to menu"],
                title="Projects",
                header=["No projects yet.", "Go back and choose 4. Make a game with AI to create one."],
            )
            return 0
        items = []
        for pr in projects:
            prog = f"  {pr['plan_progress']}" if pr.get("plan_progress") else ""
            items.append(f"{pr['name']}  {pr['engine']}  {pr['status']}{prog}  {pr['last_active_rel']}")
        items.append("[b] Back")
        action, idx = tui.choose(items, title="Projects", header=header,
                                 hints="[up/down j/k] move  [Enter] choose project  [b/Esc] back  [?] help  [q] quit")
        if action != "select" or idx >= len(projects):
            return 0
        pr = projects[idx]
        acts = [f"Resume {pr['name']} (pi)", f"Open {pr['name']} in " + ("Godot" if pr["engine"] == "Godot" else "folder"), "[b] Back to projects"]
        a2, i2 = tui.choose(acts, title=f"Project: {pr['name']}")
        if a2 != "select":
            continue
        if i2 == 0:
            return launch(pr_target(pr), no_tmux=False, force=False, dry_run=False)
        if i2 == 1:
            cmd_open(argparse.Namespace(name=str(pr["number"]), folder=False, dry_run=False))
            continue
    return 0


def pr_target(pr: dict) -> dict:
    return pr


def cmd_list(a) -> int:
    projects = list_projects()
    if a.json:
        print(json.dumps({"tmux": tmux_bin() is not None, "projects": projects}, indent=2))
    elif not getattr(a, "no_interactive", False) and not os.environ.get("STUDIO_NO_TUI") and sys.stdin.isatty():
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import tui
            interactive = tui.interactive_enabled()
        except Exception:
            interactive = False
        if interactive:
            return interactive_projects(projects)
        print_table(projects)
    else:
        print_table(projects)
    return 0


def cmd_resume(a) -> int:
    projects = list_projects()
    if not projects and not a.name:
        print("No projects found yet. Go back and choose 4. Make a game with AI to create one.")
        return 1
    target = None
    if a.name:
        target = find_project(projects, a.name)
        if target is None:
            print(f"Project not found: {a.name}", file=sys.stderr)
            print_table(projects)
            return 1
    elif a.pick and sys.stdin.isatty() and len(projects) > 1:
        print_table(projects)
        try:
            ans = input(f"Resume which project? [1-{len(projects)}, Enter = 1 latest]: ").strip()
        except EOFError:
            ans = ""
        target = find_project(projects, ans or "1")
        if target is None:
            print("Cancelled.")
            return 1
    else:
        target = projects[0]
    return launch(target, no_tmux=a.no_tmux, force=a.force, dry_run=a.dry_run)


def cmd_open(a) -> int:
    projects = list_projects()
    p = find_project(projects, a.name)
    if p is None:
        print(f"Project not found: {a.name}", file=sys.stderr)
        return 1
    godot = shutil.which("godot") or str(HOME / ".local/bin/godot")
    if p["engine"] == "Godot" and not a.folder and os.path.exists(godot):
        cmd = [godot, "--editor", "--path", p["path"]]
        label = f"Opened {p['name']} in the Godot editor."
    else:
        cmd = ["xdg-open", p["path"]]
        label = f"Opened folder {p['path']}"
    if a.dry_run:
        print("Command: " + shell_join(cmd))
        return 0
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(label)
    return 0


def cmd_add(a) -> int:
    p = Path(a.path).expanduser()
    if not p.is_dir():
        print(f"Not a folder: {p}", file=sys.stderr)
        return 1
    record_project(p.resolve(), added=True)
    print(f"Added project: {p.resolve()}")
    return 0


def cmd_record(a) -> int:
    p = Path(a.dir).expanduser()
    if p.is_dir():
        record_project(p.resolve(), model=a.model or "", thinking=a.thinking or "")
    return 0


def cmd_launch(a) -> int:
    path = Path(a.dir).expanduser().resolve()
    projects = list_projects()
    p = find_project(projects, str(path))
    if p is None:
        files = session_files(path)
        p = {"name": path.name, "slug": slugify(path.name), "path": str(path), "engine": detect_engine(path),
             "status": "IDLE", "sessions": len(files), "model": "", "thinking": "", "tmux_session": "", "window_pids": []}
        for pr in running_pi_processes():
            if not pr["in_tmux"] and pr["cwd"] == str(path):
                p["window_pids"].append(pr["pid"])
        if TMUX_PREFIX + p["slug"] in tmux_sessions():
            p["tmux_session"] = TMUX_PREFIX + p["slug"]
    # For a fresh game launch, keep the model studio game already picked.
    return launch(p, no_tmux=a.no_tmux, force=a.force, dry_run=a.dry_run, fresh=a.fresh,
                  model=a.model or "", thinking=a.thinking or "", wait=a.wait)


DEFAULT_MENU_ITEMS = [
    "1. Make an image",
    "2. Make a video (from an image)",
    "3. Make game assets (sprite / pixel art / tile / icon)",
    "3D. 3D Printable (Hunyuan3D / OpenSCAD / STL)",
    "4. Make a game with AI (pi / hermes)",
    "5. Switch AI coding model (LM Studio)",
    "6. Open ComfyUI editor",
    "7. Open Godot 4.8",
    "8. Open AI-Studio folder",
    "9. Status & VRAM",
    "10. Free VRAM / Stop ComfyUI",
    "11. Quick Guide",
    "R. Resume Last Project",
    "Quit",
]


def cmd_preview(a) -> int:
    cols = a.cols or shutil.get_terminal_size((100, 30)).columns
    items = [l for l in (a.items or "").split("\n") if l] if a.items else []
    if not items and not sys.stdin.isatty():
        items = [l.rstrip("\n") for l in sys.stdin if l.strip()]
    if not items:
        items = list(DEFAULT_MENU_ITEMS)
    title = a.title or "Local AI Studio"
    projects = list_projects()
    left = menu_lines(items, title)
    left_w = max(len(l) for l in left)
    right_w = max(40, min(60, cols - 2 if cols < 92 else cols - left_w - 2))
    right = render_projects_panel(right_w, 40, projects)
    print("\n".join(render_two_column(left, right, left_w, cols)))
    return 0


def cmd_latest(a) -> int:
    ps = list_projects()
    print(ps[0]["name"] if ps else "")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="project_manager", description="Local AI Studio projects & resume helper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("list")
    l.add_argument("--json", action="store_true")
    l.set_defaults(func=cmd_list)
    r = sub.add_parser("resume")
    r.add_argument("name", nargs="?", default="")
    r.add_argument("--no-tmux", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--pick", action="store_true")
    r.set_defaults(func=cmd_resume)
    o = sub.add_parser("open")
    o.add_argument("name")
    o.add_argument("--folder", action="store_true")
    o.add_argument("--dry-run", action="store_true")
    o.set_defaults(func=cmd_open)
    ad = sub.add_parser("add")
    ad.add_argument("path")
    ad.set_defaults(func=cmd_add)
    rc = sub.add_parser("record")
    rc.add_argument("dir")
    rc.add_argument("--model", default="")
    rc.add_argument("--thinking", default="")
    rc.set_defaults(func=cmd_record)
    la = sub.add_parser("launch")
    la.add_argument("--dir", required=True)
    la.add_argument("--model", default="")
    la.add_argument("--thinking", default="")
    la.add_argument("--no-tmux", action="store_true")
    la.add_argument("--force", action="store_true")
    la.add_argument("--dry-run", action="store_true")
    la.add_argument("--fresh", action="store_true")
    la.add_argument("--wait", action="store_true", help="Return only after pi has exited (not merely detached)")
    la.set_defaults(func=cmd_launch)
    mp = sub.add_parser("menu-preview")
    mp.add_argument("--cols", type=int, default=0)
    mp.add_argument("--title", default="")
    mp.add_argument("--items", default="")
    mp.set_defaults(func=cmd_preview)
    ln = sub.add_parser("latest-name")
    ln.set_defaults(func=cmd_latest)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

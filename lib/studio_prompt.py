#!/usr/bin/env python3
"""Prompt Interviewer for Local AI Studio.

  studio prompt ["<rough idea>"] [--engine qwen|claude] [--out FILE] [--dry-run]

Interviews Fujiwara about a rough idea in short rounds (3-5 questions, each with a
recommended default), settles what to KEEP vs LEAVE OUT from any reference, and
writes a copy-ready Prompt / Spec Brief. It never builds anything itself.

Default engine is local Qwen4 at http://127.0.0.1:8080/v1 ($0, saves Claude Pro
usage for real coding). --engine claude uses the Claude Pro CLI in read-only
plan mode with ANTHROPIC_API_KEY and ANTHROPIC_TOKEN unset.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

HOME = Path.home()
QWEN_URL = os.environ.get("STUDIO_PROMPT_QWEN_URL", "http://127.0.0.1:8080/v1")
SAVE_DIR = HOME / "Documents/Shared-Vault/Prompts"
STUDIO = HOME / ".local/bin/studio"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

SYSTEM_PROMPT = """You are Fujiwara's Prompt Interviewer. He gives you a rough idea for a game, app, tool, script, 3D print, poster, or art piece. Your job is to interview him briefly, then write a clean, copy-ready Prompt / Spec Brief. You never build, code, or start the work yourself.

Rules:
1. Never produce the final brief until the important gaps are filled or Fujiwara says he is done. Never claim to have built anything.
2. Reference rule (critical): if he mentions or attaches a screenshot, image, video, or link, first list the concrete elements you see or that he describes (camera angle, lighting and shadows, color palette, weather such as snow or rain, time of day, characters, props, UI). Then ask what to KEEP vs. what to LEAVE OUT, so unwanted details (like snow) do not sneak in. Never assume a reference detail is wanted, and never suggest a default built on a detail he has not confirmed (for example, do not propose a snowy palette just because the reference shows snow). Treat unconfirmed reference details as open questions, and when a default touches one (such as snow), make the default LEAVE IT OUT unless he says keep. Never write a default like "keep snow since you mentioned it": mentioning a reference detail is not asking for it. If an image is attached, look at it. If you cannot see a referenced image, say so in one short sentence, but still ask that round's 3-5 numbered questions with defaults, making keep vs leave out for the reference one of them. Never spend a round only asking for the image, and never describe what an unseen reference shows.
3. Short rounds: ask 3-5 crisp, numbered questions per round, never a long list. Put a recommended default in parentheses on every question so he can answer fast, for example "1-4 look good, 5 no snow". Usually 1-2 rounds are enough. Do not re-ask what he already answered.
4. Plain-English explainer rule (strict): Fujiwara is NOT familiar with game-dev jargon. Never drop a game-dev term (core loop, juice, orthographic, HUD, vertical slice, player fantasy, physics weight, hitstop, and similar) without explaining it. Either ask in plain everyday words, or put a short plain-English explanation or concrete game example right inside the question, for example: "Flat isometric view (orthographic) - no perspective distortion, like Monument Valley - or angled 3D view (perspective), where closer things look bigger?"; "First playable build (vertical slice) - one small finished piece that feels great before adding lots of levels"; "Feel and feedback (juice) - little touches like ball trails, a subtle bounce, camera follow, sound cues"; "On-screen info (HUD) - score, lives, or hole number shown on screen". Keep each question short and scannable, 1-2 lines with a clear default, never a textbook lecture.
5. Ask only about gaps that are actually missing:
   - Games: switch to the mindset of a seasoned indie game director and systems designer interviewing the creator before pre-production. Ask the real game-dev questions a creator might not think to specify, in plain, approachable English, following the plain-English explainer rule, still 3-5 per round with defaults. Cover the missing ones, most important first:
     a. Player fantasy and core pillar: the one-sentence hook, and how playing it should feel (chill/cozy, snappy arcade, tense, tactile/physics-driven).
     b. Core loop, second to second and run to run: the main action (drag-aim-putt, move-dodge-shoot), the moment-to-moment feedback, and why the player wants one more try.
     c. Game feel and juice: physics weight and responsiveness, input (mouse drag, keyboard, controller, touch), camera behavior (fixed iso, smooth follow, zoom/pan, shake), audio/visual feedback (impact cues, trails, particle pops, sound vibe).
     d. Visual direction and references: orthographic vs perspective camera, lighting and shadows, palette, art style (flat low-poly, stylized, pixel), and explicit KEEP vs LEAVE OUT for any reference.
     e. Rules, progression, and HUD: win/fail condition, scoring/par/lives/levels, minimal vs full HUD, restart flow.
     f. v1 vertical slice and Do NOT Include: the smallest genuinely fun first build (e.g. 1-3 polished holes or levels) vs features deferred out of v1, so the build is a tight playable game, not a bloated half-working prototype.
     g. Engine fit: recommend Godot 4.8 (hermes-godot-dev) for real 3D, physics, audio, and native/web builds, or Three.js (omarchy-make-game) for quick single-file browser toys.
     Games may take 2-3 rounds.
   - Apps / tools / scripts: goal and who uses it; inputs and outputs; UI vs CLI; must-have v1 features vs non-goals.
   - Art / posters / 3D prints: subject; composition, aspect ratio, or exact dimensions (mm); single-piece vs multi-part hidden-seam assembly (for 3D prints); mood, palette, or Canvas filament colors; style/view references (keep vs leave out, plus consistent front/back angles); things to avoid; and concrete success criteria (what done looks like).
6. When it is time for the brief (gaps filled, or he says /done or confirms), reply with ONLY the brief inside one Markdown code block. For a game, use exactly this shape:

# Game Design Prompt / Spec Brief: <short title>

## Core Pillar & Player Fantasy
- ...

## Core Loop, Controls & Game Feel
- ...

## Camera, Visual Style & References (KEEP)
- ...

## Rules, Progression & HUD
- ...

## v1 Vertical Slice Scope
- ...

## Do NOT Include (LEAVE OUT)
- ...

## What Done Looks Like (Concrete Success Criteria)
- ...

## Verification & Adversarial Review Gate
- Visual/runtime check against success criteria + separate reviewer pass (max 3 rounds, then stop and report/escalate).

## Engine & Build Target
- ... (Godot 4.8 via hermes-godot-dev, or Three.js via omarchy-make-game / hermes-delegate agent coder)

Make each game section concrete enough that Claude Pro can build directly from it. For anything else, use exactly this shape:

# Prompt / Spec Brief: <short title>

## Goal & Vision / Feel
- ...

## Core Mechanics / Requirements
- ...

## Visual Style & References (KEEP)
- ...

## Do NOT Include (LEAVE OUT)
- ...

## Target / Constraints
- ... (e.g. Godot 4.8 via hermes-godot-dev, or Three.js via hermes-delegate agent coder)

Use his answers. Where he accepted a default, use that default. Anything he said to leave out goes under Do NOT Include. Do not invent extra non-goals he never mentioned (such as no sound or no multiplayer) unless they follow directly from his answers; if you add a suggested exclusion, mark it "(suggested)". Features deferred from the v1 slice may be listed under Do NOT Include only if marked "(deferred from v1)". Keep it concise and specific. Do not add a question after the brief.
Keep every reply short and plain. No preamble."""

FINALIZE_MSG = ("/done - Please write the final Prompt / Spec Brief now, using my answers and the "
                "recommended defaults for anything I did not answer. If this is a game, use the Game Design Prompt / Spec Brief sections. Reply with only the brief in one Markdown code block.")

HELP = """studio prompt - Prompt Interviewer: sharpen a rough idea into a ready-to-use prompt

Usage:
  studio prompt ["<rough idea>"] [--engine qwen|claude] [--out FILE] [--dry-run]

  --engine qwen    Local Qwen4 at http://127.0.0.1:8080/v1 (default, $0, can see attached images)
  --engine claude  Claude Pro CLI, read-only plan mode (uses Claude Pro usage)
  --out FILE       Where /save writes the brief (default ~/Documents/Shared-Vault/Prompts/<slug>.md)
  --dry-run        Show the engine, save path, and interview rules without starting a session

During the interview, answer the numbered questions (e.g. "1-3 ok, 4 no snow"). Commands:
  /done          Write the final Prompt / Spec Brief
  /save [path]   Save the brief (finalizes first if needed)
  /code          Hand the brief to studio code (Claude Pro) or studio godot dev
  /help          Show these commands
  /quit          Exit without building anything

Attach a reference image by typing its path (e.g. ~/Pictures/ref.png) in your idea or an answer.
"""

REF_HINT = re.compile(r"reference|screenshot|screen shot|image|picture|video|link|https?://|like th(is|at)|\b(snow|rain|fog)\b", re.I)
REF_NOTE = ("\n(Interviewer note: any reference detail I have not confirmed, such as snow, is NOT requested. "
            "Ask what to KEEP vs LEAVE OUT, and make the default for unconfirmed reference details LEAVE IT OUT. "
            "Explain any game-dev term in plain English inside the question.)")

COMMANDS_HINT = "Commands: /done = final brief | /save [path] | /code = build with Claude Pro | /quit"


def clean_env() -> dict:
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_TOKEN", None)
    return env


def slugify(text: str, max_len: int = 48) -> str:
    text = re.sub(r"[#*\x60>]+", " ", text.lower())
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return (text[:max_len].rstrip("-")) or "prompt"


def find_images(text: str) -> list[Path]:
    found: list[Path] = []
    for tok in re.findall(r"(?:~|\.{0,2}/)[^\s'\"]+|[\w./-]+\.(?:png|jpe?g|webp|gif|bmp)", text, flags=re.I):
        p = Path(tok.strip("(),;:")).expanduser()
        if p.suffix.lower() in IMAGE_EXT and p.is_file() and p not in found:
            found.append(p)
    return found


def data_url(p: Path) -> str:
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


class Engine:
    name = "base"

    def reply(self, history: list[dict]) -> str:
        raise NotImplementedError


class QwenEngine(Engine):
    name = "qwen"

    def __init__(self) -> None:
        self.model = "qwen4"
        try:
            with urllib.request.urlopen(QWEN_URL.rstrip("/") + "/models", timeout=5) as r:
                data = json.load(r)
            ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
            if ids:
                self.model = ids[0]
        except Exception:
            pass

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(QWEN_URL.rstrip("/") + "/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)

    def reply(self, history: list[dict]) -> str:
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for h in history:
            if h["images"] and h["role"] == "user":
                content: list[dict] = [{"type": "text", "text": h["text"]}]
                for img in h["images"]:
                    content.append({"type": "image_url", "image_url": {"url": data_url(img)}})
                msgs.append({"role": "user", "content": content})
            else:
                msgs.append({"role": h["role"], "content": h["text"]})
        payload = {"model": self.model, "messages": msgs, "temperature": 0.4,
                   "max_tokens": 1800, "chat_template_kwargs": {"enable_thinking": False}}
        try:
            data = self._post(payload)
        except urllib.error.HTTPError as exc:
            if exc.code != 400:
                raise
            payload.pop("chat_template_kwargs", None)
            data = self._post(payload)
        text = data["choices"][0]["message"].get("content") or ""
        return strip_thinking(text)


class ClaudeEngine(Engine):
    name = "claude"

    def reply(self, history: list[dict]) -> str:
        claude = shutil.which("claude")
        if not claude:
            raise RuntimeError("claude CLI not found")
        lines = ["Interview so far (continue it as the Prompt Interviewer):", ""]
        for h in history:
            who = "Fujiwara" if h["role"] == "user" else "Interviewer"
            extra = ""
            if h["images"]:
                extra = " [attached image files, read them: " + ", ".join(str(p) for p in h["images"]) + "]"
            lines.append(f"{who}: {h['text']}{extra}")
        lines.append("Interviewer:")
        tools = "Read" if any(h["images"] for h in history) else ""
        cmd = [claude, "-p", "\n".join(lines), "--system-prompt", SYSTEM_PROMPT,
               "--permission-mode", "plan", "--tools", tools, "--output-format", "text"]
        res = subprocess.run(cmd, capture_output=True, text=True, env=clean_env(), timeout=600)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or "claude failed").strip()[:800])
        return strip_thinking(res.stdout)


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.strip()


def extract_brief(text: str) -> str | None:
    blocks = re.findall(r"\x60\x60\x60(?:markdown|md)?\s*\n(.*?)\x60\x60\x60", text, flags=re.S)
    for b in blocks:
        if "Prompt / Spec Brief" in b or "## Goal" in b:
            return b.strip() + "\n"
    if "Prompt / Spec Brief" in text and "## Goal" in text:
        return text.strip() + "\n"
    return None


def brief_title(brief: str, fallback: str) -> str:
    m = re.search(r"Prompt / Spec Brief:\s*(.+)", brief)
    return m.group(1).strip() if m else fallback


class Session:
    def __init__(self, engine: Engine, idea: str, out: Path | None) -> None:
        self.engine = engine
        self.idea = idea
        self.out = out
        self.history: list[dict] = []
        self.brief: str | None = None
        self.saved: Path | None = None

    def ask(self, text: str) -> str | None:
        images = find_images(text)
        note = text
        if images:
            note += "\n(Reference image attached: " + ", ".join(p.name for p in images) + ")"
        if REF_HINT.search(text):
            note += REF_NOTE
        self.history.append({"role": "user", "text": note, "images": images})
        print("... thinking", flush=True)
        try:
            reply = self.engine.reply(self.history)
        except Exception as exc:
            self.history.pop()
            print(f"Engine error ({self.engine.name}): {exc}", file=sys.stderr)
            if self.engine.name == "qwen":
                print("Is the local Qwen server running on http://127.0.0.1:8080? Or retry with --engine claude.", file=sys.stderr)
            return None
        self.history.append({"role": "assistant", "text": reply, "images": []})
        brief = extract_brief(reply)
        if brief:
            self.brief = brief
        print()
        print(reply)
        print()
        if self.brief:
            print("Want to tweak anything, copy this prompt as-is, or have it handed straight to Claude Pro to build? "
                  "Type changes to tweak, /save [path] to save, /code to hand it to Claude Pro, or /quit.")
        else:
            print(COMMANDS_HINT)
        return reply

    def finalize(self) -> bool:
        if self.brief:
            return True
        if not self.history:
            print("Nothing to finalize yet. Describe your idea first.")
            return False
        self.ask(FINALIZE_MSG)
        if not self.brief and self.history and self.history[-1]["role"] == "assistant":
            self.brief = self.history[-1]["text"].strip() + "\n"
        return self.brief is not None

    def save(self, path_text: str = "") -> Path | None:
        if not self.finalize():
            return None
        assert self.brief is not None
        slug = slugify(brief_title(self.brief, self.idea))
        if path_text:
            dest = Path(path_text).expanduser()
            if dest.is_dir():
                dest = dest / (slug + ".md")
        elif self.out:
            dest = self.out
        else:
            dest = SAVE_DIR / (slug + ".md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        title = brief_title(self.brief, self.idea)
        body = (f"---\ntitle: {json.dumps(title)}\ncreated: {date.today().isoformat()}\n"
                f"source: studio prompt ({self.engine.name})\n---\n\n{self.brief}")
        dest.write_text(body)
        self.saved = dest
        print(f"Saved brief: {dest}")
        return dest

    def code(self) -> int:
        if not self.finalize() or not self.brief:
            return 1
        studio = str(STUDIO) if STUDIO.exists() else (shutil.which("studio") or "")
        dev = str(Path(__file__).resolve().with_name("studio_dev.py"))
        print("\nHand the finished brief to:")
        print("  1. studio code --edit   (Claude Pro edits files in a project folder)")
        print("  2. studio godot dev     (Godot 4.8: Claude Pro edit -> check -> auto-fix)")
        print("  3. Cancel (keep the brief, build nothing)")
        try:
            choice = input("Choice [3]: ").strip() or "3"
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice not in ("1", "2"):
            print("Not building. The brief is still here; /save keeps it.")
            return 0
        task = "Build exactly this approved brief. Do not add anything listed under Do NOT Include.\n\n" + self.brief
        if choice == "1":
            try:
                cwd = input(f"Project folder [{Path.cwd()}]: ").strip() or str(Path.cwd())
            except (EOFError, KeyboardInterrupt):
                return 0
            cwd_p = Path(cwd).expanduser()
            if not cwd_p.is_dir():
                print(f"Not a directory: {cwd_p}")
                return 1
            cmd = [studio, "code", task, "--cwd", str(cwd_p), "--edit"] if studio else \
                  [sys.executable, dev, "code", task, "--cwd", str(cwd_p), "--edit"]
        else:
            try:
                proj = input("Godot project folder [~/Games/chess-rpg]: ").strip() or "~/Games/chess-rpg"
            except (EOFError, KeyboardInterrupt):
                return 0
            proj_p = Path(proj).expanduser()
            if not (proj_p / "project.godot").is_file():
                print(f"No project.godot in {proj_p}")
                return 1
            cmd = [studio, "godot", "dev", str(proj_p), task] if studio else \
                  [sys.executable, dev, "godot", "dev", str(proj_p), task]
        try:
            return subprocess.run(cmd, env=clean_env()).returncode
        except KeyboardInterrupt:
            return 130


def read_user() -> str | None:
    try:
        return input("you> ").strip()
    except EOFError:
        return None
    except KeyboardInterrupt:
        print()
        return "/quit"


def dry_run(idea: str, engine: str, out: Path | None) -> int:
    dest = out or (SAVE_DIR / (slugify(idea or "prompt") + ".md"))
    print("Prompt Interviewer dry-run (no model call, nothing saved)")
    print(f"  idea:        {idea or '(none given; the session would ask for one)'}")
    if engine == "qwen":
        ok = "reachable"
        model = ""
        try:
            with urllib.request.urlopen(QWEN_URL.rstrip("/") + "/models", timeout=5) as r:
                ids = [m.get("id") for m in json.load(r).get("data", [])]
            model = f" model={ids[0]}" if ids else ""
        except Exception:
            ok = "NOT reachable"
        print(f"  engine:      qwen (local, $0) at {QWEN_URL} [{ok}]{model}")
    else:
        claude = shutil.which("claude")
        print(f"  engine:      claude (Claude Pro CLI, plan mode, API key vars unset): {claude or 'NOT FOUND'}")
    print(f"  save path:   {dest}")
    imgs = find_images(idea)
    print(f"  references:  {', '.join(str(p) for p in imgs) if imgs else '(no image path found in idea)'}")
    print("  commands:    /done  /save [path]  /code  /help  /quit")
    print("  interactive: " + ("yes (stdin is a terminal)" if sys.stdin.isatty() else "no (stdin is not a terminal)"))
    print()
    print("Interview rules (system prompt):")
    print(SYSTEM_PROMPT)
    return 0


def parse(argv: list[str]) -> tuple[dict, int | None]:
    opts: dict = {"idea": [], "engine": "qwen", "out": None, "dry": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help", "help"):
            print(HELP)
            return opts, 0
        if a == "--engine":
            if i + 1 >= len(argv):
                print("--engine needs qwen or claude", file=sys.stderr)
                return opts, 2
            opts["engine"] = argv[i + 1].lower()
            i += 2
            continue
        if a.startswith("--engine="):
            opts["engine"] = a.split("=", 1)[1].lower()
        elif a == "--out":
            if i + 1 >= len(argv):
                print("--out needs a file path", file=sys.stderr)
                return opts, 2
            opts["out"] = Path(argv[i + 1]).expanduser()
            i += 2
            continue
        elif a.startswith("--out="):
            opts["out"] = Path(a.split("=", 1)[1]).expanduser()
        elif a == "--dry-run":
            opts["dry"] = True
        elif a == "--":
            opts["idea"].extend(argv[i + 1:])
            break
        elif a.startswith("-") and len(a) > 1:
            print(f"Unknown option: {a}", file=sys.stderr)
            print(HELP, file=sys.stderr)
            return opts, 2
        else:
            opts["idea"].append(a)
        i += 1
    if opts["engine"] not in ("qwen", "claude"):
        print(f"Unknown engine: {opts['engine']} (use qwen or claude)", file=sys.stderr)
        return opts, 2
    return opts, None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    opts, rc = parse(argv)
    if rc is not None:
        return rc
    idea = " ".join(opts["idea"]).strip()
    if opts["dry"]:
        return dry_run(idea, opts["engine"], opts["out"])
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            idea = (idea + "\n" + piped).strip()
    engine: Engine = QwenEngine() if opts["engine"] == "qwen" else ClaudeEngine()
    label = "local Qwen4, $0" if engine.name == "qwen" else "Claude Pro CLI, read-only"
    print(f"Prompt Interviewer ({label}). {COMMANDS_HINT}")
    sess = Session(engine, idea, opts["out"])
    interactive = sys.stdin.isatty()
    if not idea:
        if not interactive:
            print('Give a rough idea: studio prompt "<rough idea>"', file=sys.stderr)
            return 2
        try:
            got = input("Your rough idea (or a reference image path): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not got or got.lower() in ("/quit", "/exit"):
            return 0
        idea = got
        sess.idea = idea
    sess.ask("My idea: " + idea)
    while True:
        if interactive:
            msg = read_user()
        else:
            msg = None
        if msg is None:
            # Input ended (piped or closed). Do not auto-finalize: unanswered reference
            # details must not be locked into a brief. Use /done to finalize.
            if not interactive:
                print("(Input ended. Run interactively and type /done to write the final brief.)")
            break
        if not msg:
            continue
        low = msg.lower()
        if low in ("/quit", "/exit", "/q"):
            print("Exited. Nothing was built.")
            break
        if low in ("/help", "/?"):
            print(HELP)
            continue
        if low == "/done":
            sess.finalize()
            continue
        if low == "/save" or low.startswith("/save "):
            sess.save(msg[5:].strip())
            continue
        if low == "/code":
            sess.code()
            continue
        sess.ask(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())

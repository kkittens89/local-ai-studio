#!/usr/bin/env python3
"""Scrollable terminal pages and keyboard navigation for Local AI Studio (stdlib only).

Used by the interactive menu (bin/studio), the Hugging Face browser, and result
screens. When stdin/stdout are not a terminal, every helper falls back to plain
printing or line input and never emits escape sequences.

Keys (consistent on every page):
  up/k, down/j        scroll one line          PgUp/u/Ctrl-U   page up
  PgDn/d/Ctrl-D/Space page down               Home/g, End/G   top / bottom
  b/Esc/Left          back                    ?               shortcuts help
  q                   quit                    Enter           select / continue
"""
from __future__ import annotations

import os
import re
import select
import shutil
import signal
import sys
from typing import Any, Callable

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX
    termios = None  # type: ignore
    tty = None  # type: ignore

ESC_TIMEOUT = 0.06

HELP_LINES = [
    "Keyboard shortcuts",
    "",
    "  Up / k              scroll up one line",
    "  Down / j            scroll down one line",
    "  PgUp / u / Ctrl-U   page up",
    "  PgDn / d / Ctrl-D   page down (Space also pages down)",
    "  Home / g            jump to top",
    "  End / G             jump to bottom",
    "  b / Esc / Left      back to the previous screen",
    "  ?                   show this help",
    "  q                   quit",
    "  Enter               select / continue",
    "",
    "Page shortcuts (when shown in the footer):",
    "  /   search            h   top Hugging Face models",
    "  s   search Hugging Face models",
    "  a   show/hide models too big for this PC",
    "  i   show only models you already have",
    "  r   refresh / resume  w   wire model into agents",
    "  1-9 pick a numbered item",
    "",
    "Press any key to close this help.",
]

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


_TTY_FD: int | None = None
_TTY_FILE: Any = None


def _open_tty() -> bool:
    """Open the controlling terminal for keyboard input and drawing."""
    global _TTY_FD, _TTY_FILE
    if _TTY_FD is not None:
        return True
    if termios is None or os.environ.get("STUDIO_NO_TUI"):
        return False
    try:
        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except OSError:
        return False
    if not os.isatty(fd):
        os.close(fd)
        return False
    _TTY_FD = fd
    _TTY_FILE = os.fdopen(os.dup(fd), "w", buffering=1, encoding="utf-8", errors="replace")
    return True


def is_tty() -> bool:
    if _open_tty():
        try:
            return sys.stdout.isatty() or bool(os.environ.get("STUDIO_TUI_FORCE")) or True
        except Exception:
            return True
    return False


def _out() -> Any:
    return _TTY_FILE if _TTY_FILE is not None else sys.stdout


def interactive_enabled() -> bool:
    return is_tty() and not os.environ.get("STUDIO_NO_TUI")


def term_size() -> tuple[int, int]:
    size = shutil.get_terminal_size((100, 30))
    if _TTY_FD is not None:
        try:
            size = os.get_terminal_size(_TTY_FD)
        except OSError:
            pass
    return max(20, size.columns), max(6, size.lines)


def visible_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def clip(s: str, width: int) -> str:
    if visible_len(s) <= width:
        return s
    plain = _ANSI_RE.sub("", s)
    return plain[: max(0, width - 1)] + "…"


# ------------------------------------------------------------------- key input
class RawTerminal:
    """Context manager putting stdin in cbreak mode and restoring it afterwards."""

    def __init__(self) -> None:
        self.fd = _TTY_FD if _TTY_FD is not None else sys.stdin.fileno()
        self.saved: Any = None

    def __enter__(self) -> "RawTerminal":
        if termios is not None:
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.restore()

    def restore(self) -> None:
        if self.saved is not None and termios is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            except Exception:
                pass


def _read_byte(fd: int, timeout: float | None) -> bytes | None:
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:
        return None
    try:
        b = os.read(fd, 1)
    except OSError:
        return b""
    return b


def parse_escape(seq: bytes) -> str:
    """Map the bytes after ESC to a key name."""
    if not seq:
        return "esc"
    table = {
        b"[A": "up", b"OA": "up",
        b"[B": "down", b"OB": "down",
        b"[C": "right", b"OC": "right",
        b"[D": "left", b"OD": "left",
        b"[H": "home", b"OH": "home", b"[1~": "home", b"[7~": "home",
        b"[F": "end", b"OF": "end", b"[4~": "end", b"[8~": "end",
        b"[5~": "pgup", b"[6~": "pgdn",
    }
    return table.get(seq, "unknown")


def read_key(fd: int | None = None) -> str:
    """Read one key press from a cbreak terminal and return a normalized name."""
    if fd is None:
        fd = _TTY_FD if _TTY_FD is not None else sys.stdin.fileno()
    b = _read_byte(fd, None)
    if b is None or b == b"":
        return "eof"
    if b == b"\x1b":
        seq = b""
        while True:
            nb = _read_byte(fd, ESC_TIMEOUT)
            if nb is None or nb == b"":
                break
            seq += nb
            if len(seq) == 1 and seq not in (b"[", b"O"):
                break
            if len(seq) > 1 and (seq[-1:].isalpha() or seq[-1:] == b"~"):
                break
            if len(seq) > 8:
                break
        return parse_escape(seq)
    simple = {
        b"\r": "enter", b"\n": "enter", b" ": "space", b"\x7f": "backspace", b"\x08": "backspace",
        b"\x15": "ctrl-u", b"\x04": "ctrl-d", b"\x03": "ctrl-c", b"\t": "tab",
    }
    if b in simple:
        return simple[b]
    try:
        ch = b.decode("utf-8")
        # multi-byte UTF-8
        need = 0
        if b[0] >= 0xF0:
            need = 3
        elif b[0] >= 0xE0:
            need = 2
        elif b[0] >= 0xC0:
            need = 1
        for _ in range(need):
            nb = _read_byte(fd, 0.2)
            if nb:
                ch_bytes = ch.encode("utf-8") + nb
                ch = ch_bytes.decode("utf-8", errors="replace")
        return ch
    except UnicodeDecodeError:
        return "unknown"


# ---------------------------------------------------------------- scroll math
def clamp_offset(offset: int, total: int, view: int) -> int:
    return max(0, min(offset, max(0, total - view)))


def scroll_key(key: str, offset: int, total: int, view: int) -> int | None:
    """Return the new offset for a scroll key, or None if key is not scrolling."""
    page = max(1, view - 1)
    half = max(1, view // 2)
    if key in ("up", "k"):
        offset -= 1
    elif key in ("down", "j"):
        offset += 1
    elif key in ("pgup", "u", "ctrl-u"):
        offset -= page if key != "ctrl-u" else half
    elif key in ("pgdn", "d", "ctrl-d", "space"):
        offset += page if key != "ctrl-d" else half
    elif key in ("home", "g"):
        offset = 0
    elif key in ("end", "G"):
        offset = total
    else:
        return None
    return clamp_offset(offset, total, view)


# ------------------------------------------------------------------- drawing
class Screen:
    """Alternate-screen drawing with resize tracking."""

    def __init__(self) -> None:
        self.resized = False
        self.old_handler: Any = None

    def __enter__(self) -> "Screen":
        _out().write("\x1b[?1049h\x1b[?25l")
        _out().flush()
        try:
            self.old_handler = signal.signal(signal.SIGWINCH, self._on_resize)
        except (ValueError, AttributeError):
            self.old_handler = None
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.old_handler is not None:
            try:
                signal.signal(signal.SIGWINCH, self.old_handler)
            except (ValueError, AttributeError):
                pass
        _out().write("\x1b[0m\x1b[?25h\x1b[?1049l")
        _out().flush()

    def _on_resize(self, *_a: Any) -> None:
        self.resized = True

    def draw(self, lines: list[str], cols: int) -> None:
        out = ["\x1b[H"]
        for ln in lines:
            out.append(clip(ln, cols) + "\x1b[K\r\n")
        out.append("\x1b[J")
        _out().write("".join(out))
        _out().flush()


def _status(offset: int, total: int, view: int) -> str:
    if total <= 0:
        return "0 / 0"
    start = offset + 1
    end = min(total, offset + view)
    more = "" if end >= total else " v"
    return f"{start}-{end} / {total}{more}"


def _footer(offset: int, total: int, view: int, hints: str) -> str:
    return f" {_status(offset, total, view)}  {hints}"


DEFAULT_HINTS = "[j/k ↑/↓] scroll  [u/d] page  [g/G] top/end  [b/Esc] back  [?] help  [q] quit"


def _help_view(term: RawTerminal, screen: Screen) -> None:
    offset = 0
    while True:
        cols, rows = term_size()
        view = rows - 2
        offset = clamp_offset(offset, len(HELP_LINES), view)
        lines = [" " + HELP_LINES[0], ""]
        body = HELP_LINES[offset: offset + view]
        lines = ["\x1b[1m" + HELP_LINES[0] + "\x1b[0m"]
        lines += body[1:] if offset == 0 else body
        while len(lines) < rows - 1:
            lines.append("")
        lines.append(_footer(offset, len(HELP_LINES), view, "[any key] close help"))
        screen.draw(lines[:rows], cols)
        key = read_key()
        if key == "ctrl-c":
            raise KeyboardInterrupt
        new = scroll_key(key, offset, len(HELP_LINES), view)
        if new is not None and key not in ("space",):
            offset = new
            continue
        return


def _render(screen: Screen, title: str, body: list[str], offset: int, footer: str, extra: list[str] | None = None) -> tuple[int, int]:
    cols, rows = term_size()
    extra = extra or []
    view = max(1, rows - 2 - len(extra))
    offset = clamp_offset(offset, len(body), view)
    lines = ["\x1b[1m " + title + "\x1b[0m"]
    chunk = body[offset: offset + view]
    lines += [" " + c if not c.startswith("\x1b") else c for c in chunk]
    while len(lines) < rows - 1 - len(extra):
        lines.append("")
    lines += extra
    lines.append("\x1b[7m" + clip(footer, cols).ljust(cols) + "\x1b[0m")
    screen.draw(lines[:rows], cols)
    return offset, view


def page(
    lines: list[str] | str,
    title: str = "Local AI Studio",
    hints: str = DEFAULT_HINTS,
    keys: dict[str, str] | None = None,
    start_at_end: bool = False,
) -> str:
    """Show text in a scrollable page. Returns 'back', 'quit', 'eof', or a custom action.

    keys maps extra shortcut characters to action names that are returned.
    Non-TTY: prints the text plainly and returns 'back'.
    """
    if isinstance(lines, str):
        lines = lines.splitlines()
    body = [ln.rstrip("\n") for ln in lines]
    if not interactive_enabled():
        for ln in body:
            print(ln)
        return "back"
    keys = keys or {}
    offset = 10**9 if start_at_end else 0
    try:
        with RawTerminal() as term, Screen() as screen:
            while True:
                cols, rows = term_size()
                view = max(1, rows - 2)
                offset = clamp_offset(offset, len(body), view)
                offset, view = _render(screen, title, body, offset, _footer(offset, len(body), view, hints))
                key = read_key()
                if key == "ctrl-c":
                    return "quit"
                if key == "?":
                    _help_view(term, screen)
                    continue
                new = scroll_key(key, offset, len(body), view)
                if new is not None:
                    offset = new
                    continue
                if key in ("b", "esc", "left", "backspace"):
                    return "back"
                if key in ("q", "eof"):
                    return "quit" if key == "q" else "back"
                if key == "enter":
                    return "back"
                if key in keys:
                    return keys[key]
    except KeyboardInterrupt:
        return "quit"


def prompt_page(
    lines: list[str] | str,
    prompt: str = "Choice: ",
    title: str = "Local AI Studio",
    hints: str = "[↑/↓ j/k] scroll  [u/d] page  [g/G] top/end  [?] help  type a choice + Enter  [q] quit",
) -> str | None:
    """Scrollable page with a typed input line. Returns the typed text, or None on EOF.

    Letters are typed into the input, so scrolling uses arrows / PgUp / PgDn /
    Ctrl-U / Ctrl-D; j/k/g/G/b/q/? act as shortcuts only while the input is empty.
    """
    if isinstance(lines, str):
        lines = lines.splitlines()
    body = [ln.rstrip("\n") for ln in lines]
    if not interactive_enabled():
        for ln in body:
            print(ln)
        try:
            return input(prompt)
        except EOFError:
            return None
    buf = ""
    offset = 0
    try:
        with RawTerminal() as term, Screen() as screen:
            while True:
                cols, rows = term_size()
                view = max(1, rows - 3)
                offset = clamp_offset(offset, len(body), view)
                input_line = "\x1b[1m" + prompt + "\x1b[0m" + buf + "\x1b[7m \x1b[0m"
                offset, view = _render(screen, title, body, offset, _footer(offset, len(body), view, hints), [input_line])
                key = read_key()
                if key == "ctrl-c":
                    return None
                if key == "eof":
                    return None
                if key == "enter":
                    return buf
                if key == "backspace":
                    buf = buf[:-1]
                    continue
                if key == "?":
                    _help_view(term, screen)
                    continue
                if not buf and key in ("q",):
                    return "q"
                if not buf and key in ("b",):
                    return "b"
                if key == "esc":
                    if buf:
                        buf = ""
                    continue
                nav = key
                if buf and key in ("k", "j", "u", "d", "g", "G", "space"):
                    nav = ""
                if buf and key == "ctrl-u":
                    buf = ""
                    continue
                new = scroll_key(nav, offset, len(body), view) if nav else None
                if new is not None and not (buf and key == "space"):
                    offset = new
                    continue
                if len(key) == 1 and key.isprintable():
                    buf += key
    except KeyboardInterrupt:
        return None


# ------------------------------------------------------------- main menu nav
_BOX_SPLIT_RE = re.compile(r"[\u2500-\u257f]")


def _menu_selectable(body: list[str], items: list[str]) -> list[dict[str, Any]]:
    """Locate main-menu items and side-panel project entries inside rendered menu lines.

    Returns entries {line, start, end, value} in navigation order: main items first,
    then side-panel projects (Enter resumes) and the panel shortcut rows.
    """
    main: list[dict[str, Any]] = []
    used: set[int] = set()
    for item in items:
        item = item.strip()
        if not item:
            continue
        for li, ln in enumerate(body):
            if li in used:
                continue
            left = _BOX_SPLIT_RE.split(ln, 1)[0]
            if item == "Quit" or item.startswith("R. "):
                hit = left.strip() == item or left.strip().startswith(item)
            else:
                hit = left.strip() == item
            if hit:
                start = ln.index(left.strip()[:1]) if left.strip() else 0
                main.append({"line": li, "start": start, "end": start + len(left.rstrip()) - start + 1,
                             "value": item.split(".", 1)[0].strip() if item != "Quit" else "q"})
                used.add(li)
                break
    side: list[dict[str, Any]] = []
    for li, ln in enumerate(body):
        pos = ln.find("\u2502")
        if pos < 0:
            continue
        inner = ln[pos + 1:]
        m = re.match(r"\s*(\d+)\.\s+\S", inner)
        if m:
            side.append({"line": li, "start": pos, "end": len(ln), "value": "r" + m.group(1)})
            continue
        m = re.match(r"\s*(R|p)\s{2,}\S", inner)
        if m:
            side.append({"line": li, "start": pos, "end": len(ln), "value": m.group(1)})
    return main + side


def _highlight(line: str, start: int, end: int) -> str:
    end = min(len(line), max(start, end))
    seg = line[start:end]
    return line[:start] + "\x1b[7m> " + seg[2:] if seg.startswith("  ") else line[:start] + "\x1b[7m" + seg + "\x1b[0m" + line[end:]


def menu_page(
    lines: list[str] | str,
    items: list[str],
    prompt: str = "Choice: ",
    title: str = "Local AI Studio",
    hints: str = "[\u2191/\u2193] move  [Enter] select  [PgUp/PgDn] scroll  type a shortcut (1-12, 3d, R, r1, o1, p)  [?] help  [q] quit",
) -> str | None:
    """Main menu with a visible highlight cursor plus typed shortcuts.

    Returns the chosen value (menu number like '5', '3D', 'R', 'q', or side-panel
    action like 'r1'), the typed text, '' on empty Enter with nothing selectable,
    or None on EOF. Non-TTY: prints plainly and reads a line.
    """
    if isinstance(lines, str):
        lines = lines.splitlines()
    body = [ln.rstrip("\n") for ln in lines]
    if not interactive_enabled():
        for ln in body:
            print(ln)
        try:
            return input(prompt)
        except EOFError:
            return None
    entries = _menu_selectable(body, items)
    cur = 0
    buf = ""
    offset = 0
    try:
        with RawTerminal() as term, Screen() as screen:
            while True:
                cols, rows = term_size()
                view = max(1, rows - 3)
                if entries:
                    cl = entries[cur]["line"]
                    if cl < offset:
                        offset = cl
                    elif cl >= offset + view:
                        offset = cl - view + 1
                offset = clamp_offset(offset, len(body), view)
                shown = list(body)
                if entries:
                    e = entries[cur]
                    ln = shown[e["line"]]
                    start, end = e["start"], min(len(ln), e["end"])
                    if start >= 2 and ln[start - 2:start] == "  ":
                        start -= 2
                    seg = ln[start:end]
                    if seg.startswith("  ") and not seg.lstrip().startswith("\u2502"):
                        painted = "\x1b[7m> " + seg[2:] + "\x1b[0m"
                    elif seg.startswith("\u2502 "):
                        painted = "\u2502\x1b[7m> " + seg[2:] + "\x1b[0m" + ("\x1b[0m" if ln[end:].startswith("\u2502") else "")
                    else:
                        painted = "\x1b[7m" + seg + "\x1b[0m"
                    shown[e["line"]] = ln[:start] + painted + ln[end:]
                sel = ""
                if entries and not buf:
                    v = entries[cur]["value"]
                    sel = f"  selected: {v}"
                input_line = "\x1b[1m" + prompt + "\x1b[0m" + buf + "\x1b[7m \x1b[0m" + sel
                offset, view = _render(screen, title, shown, offset, _footer(offset, len(body), view, hints), [input_line])
                key = read_key()
                if key in ("ctrl-c", "eof"):
                    return None
                if key == "enter":
                    if buf:
                        return buf
                    if entries:
                        return entries[cur]["value"]
                    return ""
                if key == "backspace":
                    buf = buf[:-1]
                    continue
                if key == "?" and not buf:
                    _help_view(term, screen)
                    continue
                if not buf and key == "q":
                    return "q"
                if key == "esc":
                    buf = ""
                    continue
                if entries and key in ("up", "down", "pgup", "pgdn", "home", "end") or (entries and not buf and key in ("k", "j")):
                    n = len(entries)
                    if key in ("up", "k"):
                        cur = (cur - 1) % n
                    elif key in ("down", "j"):
                        cur = (cur + 1) % n
                    elif key == "pgup":
                        cur = max(0, cur - max(1, view - 1))
                    elif key == "pgdn":
                        cur = min(n - 1, cur + max(1, view - 1))
                    elif key == "home":
                        cur = 0
                    elif key == "end":
                        cur = n - 1
                    continue
                if not entries:
                    new = scroll_key(key, offset, len(body), view)
                    if new is not None:
                        offset = new
                        continue
                if key == "ctrl-u":
                    buf = ""
                    continue
                if len(key) == 1 and key.isprintable():
                    buf += key
    except KeyboardInterrupt:
        return None


def choose(
    items: list[str],
    title: str = "Select",
    header: list[str] | None = None,
    hints: str = "[↑/↓ j/k] move  [Enter] select  [b/Esc] back  [?] help  [q] quit",
    keys: dict[str, str] | None = None,
    start: int = 0,
) -> tuple[str, int]:
    """Scrollable single-choice list. Returns (action, index).

    action is 'select', 'back', 'quit', or a custom action from keys.
    Non-TTY: prints items and reads a number.
    """
    keys = keys or {}
    header = header or []
    if not interactive_enabled():
        for ln in header:
            print(ln)
        for i, it in enumerate(items, 1):
            print(f"{i:>2}. {it}")
        try:
            ans = input("Number (Enter = back): ").strip()
        except EOFError:
            return "back", -1
        if ans.isdigit() and 1 <= int(ans) <= len(items):
            return "select", int(ans) - 1
        return "back", -1
    cur = max(0, min(start, len(items) - 1)) if items else 0
    offset = 0
    typed = ""
    try:
        with RawTerminal() as term, Screen() as screen:
            while True:
                cols, rows = term_size()
                view = max(1, rows - 2 - len(header))
                if cur < offset:
                    offset = cur
                elif cur >= offset + view:
                    offset = cur - view + 1
                offset = clamp_offset(offset, len(items), view)
                lines = ["\x1b[1m " + title + "\x1b[0m"]
                lines += [" " + h for h in header]
                for i in range(offset, min(len(items), offset + view)):
                    text = f"{i + 1:>2}. {items[i]}" if len(items) < 100 else f"{i + 1:>3}. {items[i]}"
                    if i == cur:
                        lines.append("\x1b[7m" + clip("> " + text, cols).ljust(cols) + "\x1b[0m")
                    else:
                        lines.append("  " + text)
                while len(lines) < rows - 1:
                    lines.append("")
                foot = _footer(offset, len(items), view, hints) + (f"  [{typed}]" if typed else "")
                lines.append("\x1b[7m" + clip(foot, cols).ljust(cols) + "\x1b[0m")
                screen.draw(lines[:rows], cols)
                key = read_key()
                if key == "ctrl-c":
                    return "quit", cur
                if key == "?":
                    _help_view(term, screen)
                    continue
                if key in ("up", "k"):
                    cur = (cur - 1) % len(items) if items else 0
                elif key in ("down", "j"):
                    cur = (cur + 1) % len(items) if items else 0
                elif key in ("pgup", "u", "ctrl-u"):
                    cur = max(0, cur - max(1, view - 1))
                elif key in ("pgdn", "d", "ctrl-d", "space"):
                    cur = min(max(0, len(items) - 1), cur + max(1, view - 1))
                elif key in ("home", "g"):
                    cur = 0
                elif key in ("end", "G"):
                    cur = max(0, len(items) - 1)
                elif key == "enter":
                    if typed:
                        n = int(typed)
                        typed = ""
                        if 1 <= n <= len(items):
                            return "select", n - 1
                        continue
                    if items:
                        return "select", cur
                elif key.isdigit() and len(key) == 1:
                    cand = typed + key
                    if len(items) >= 10 and int(cand) * 10 <= len(items) and len(cand) < len(str(len(items))):
                        typed = cand
                    elif 1 <= int(cand) <= len(items):
                        return "select", int(cand) - 1
                    elif 1 <= int(key) <= len(items):
                        return "select", int(key) - 1
                    else:
                        typed = ""
                elif key == "backspace":
                    typed = typed[:-1]
                elif key in ("b", "esc", "left", "eof"):
                    return "back", cur
                elif key == "q":
                    return "quit", cur
                elif key in keys:
                    return keys[key], cur
    except KeyboardInterrupt:
        return "quit", cur


def confirm(question: str, default: bool = False) -> bool:
    """Yes/no question that works in raw or cooked mode."""
    suffix = " [Y/n] " if default else " [y/N] "
    if not interactive_enabled():
        try:
            ans = input(question + suffix).strip().lower()
        except EOFError:
            return False
        if not ans:
            return default
        return ans in ("y", "yes")
    _out().write(question + suffix)
    _out().flush()
    try:
        with RawTerminal():
            key = read_key()
    except KeyboardInterrupt:
        key = "n"
    _out().write("\r\n")
    _out().flush()
    if key in ("y", "Y"):
        return True
    if key == "enter":
        return default
    return False


def ask(prompt: str) -> str | None:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return None



# ------------------------------------------------------- clean progress runner
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_ANSI_STRIP_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[=>()][0-9A-Za-z]?")
_SPIN_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏|/\\-"


def split_progress_segments(data: str) -> list[str]:
    """Split raw process output on \r, \n and \r\n so progress redraws become segments."""
    return [s for s in re.split(r"\r\n|\r|\n", data)]


def parse_progress(segment: str) -> float | None:
    """Return the percentage in a progress segment, or None."""
    clean = _ANSI_STRIP_RE.sub("", segment)
    m = _PCT_RE.search(clean)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return v if 0 <= v <= 100 else None


def is_progress_segment(segment: str) -> bool:
    clean = _ANSI_STRIP_RE.sub("", segment).strip()
    if not clean:
        return True
    if parse_progress(clean) is not None:
        return True
    # spinner-only frames or bare spinner glyphs
    if all(ch in _SPIN_CHARS or ch.isspace() for ch in clean):
        return True
    if re.match(r"^(loading|downloading)\b", clean, re.I) and len(clean) < 120 and not re.search(r"error|fail", clean, re.I):
        return True
    return False


def progress_bar(pct: float | None, width: int = 16, tick: int = 0) -> str:
    if pct is None:
        pos = tick % width
        return "[" + "░" * pos + "▓" + "░" * (width - pos - 1) + "]"
    filled = int(round(width * pct / 100.0))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def render_progress_line(label: str, pct: float | None, elapsed: float, tick: int = 0) -> str:
    if pct is None:
        return f"{label}... {progress_bar(None, 16, tick)}  ({elapsed:.1f}s)"
    return f"{label}... {progress_bar(pct)} {pct:.0f}%  ({elapsed:.1f}s)"


def collapse_progress(text: str) -> str:
    """Remove per-percent progress spam from captured output (for saved screens)."""
    out: list[str] = []
    for line in text.split("\n"):
        segs = split_progress_segments(line)
        kept = [s for s in segs if not is_progress_segment(s)]
        if kept:
            out.append(kept[-1] if len(segs) > 1 else line)
        elif len(segs) == 1 and line.strip() == "":
            out.append("")
    return "\n".join(out)



def summarize_failure(lines: list[str]) -> list[str]:
    """Keep the real error reason and drop runtime stack frames."""
    kept: list[str] = []
    for ln in lines:
        text = ln.strip()
        if not text:
            continue
        if text.startswith("at "):
            continue
        if "processTicksAndRejections" in text:
            continue
        kept.append(text)
    cause_at = next((i for i, ln in enumerate(kept) if "CAUSE" in ln), None)
    if cause_at is not None:
        head = [ln for ln in kept[:cause_at] if not ln.startswith("(X)")]
        cause = [ln for ln in kept[cause_at + 1:] if not ln.startswith("(X)")]
        kept = head + cause
    if not kept:
        kept = ["No error details were printed."]
    return kept[-12:]


def failure_explanation(lines: list[str]) -> str | None:
    blob = "\n".join(lines)
    low = blob.lower()
    if "unknown model architecture" in low:
        m = re.search(r"unknown model architecture:\s*'([^']+)'", blob, re.I)
        arch = f" '{m.group(1)}'" if m else ""
        if m and m.group(1).lower().startswith("strata"):
            return (
                f"LM Studio's current runtime does not support architecture{arch}. "
                "strata-ple is a Strata-engine architecture, not a standard llama.cpp / LM Studio architecture. "
                "Pick a supported LM Studio model below. A newer llama.cpp runtime is not a substitute for the Strata engine."
            )
        return (
            f"LM Studio's current runtime does not support architecture{arch}. "
            "Update the runtime in LM Studio, or pick a supported model below."
        )
    if any(w in low for w in ("out of memory", "not enough memory", "insufficient memory", "failed to allocate", "unable to allocate", "cuda error", "cuda0")):
        return (
            "LM Studio could not fit this model in memory. "
            "A model larger than GPU VRAM needs partial CPU offload instead of full GPU offload."
        )
    return None


def run_with_progress(
    cmd: list[str],
    label: str,
    success: str | None = None,
    cwd: str | None = None,
) -> tuple[int, list[str]]:
    """Run a command, showing progress on ONE rewritten line instead of streaming percents.

    Returns (returncode, non-progress output lines). On a TTY the progress line is
    rewritten with \r\x1b[2K; otherwise only the start and final result are printed.
    Ctrl-C terminates the child and restores the cursor.
    """
    import pty as _pty
    import time as _time
    import errno

    tty_mode = False
    try:
        tty_mode = sys.stdout.isatty() and not os.environ.get("STUDIO_NO_TUI")
    except Exception:
        tty_mode = False
    start = _time.monotonic()
    if not tty_mode:
        print(f"{label}...", flush=True)
    pid, fd = _pty.fork()
    if pid == 0:  # child
        try:
            if cwd:
                os.chdir(cwd)
            os.execvp(cmd[0], cmd)
        except Exception:
            os._exit(127)
    buf = ""
    lines: list[str] = []
    pct: float | None = None
    tick = 0
    interrupted = False

    def handle(seg: str) -> None:
        nonlocal pct
        p = parse_progress(seg)
        if p is not None:
            pct = p
        if not is_progress_segment(seg):
            clean = _ANSI_STRIP_RE.sub("", seg).rstrip()
            if clean:
                lines.append(clean)

    def draw() -> None:
        nonlocal tick
        if tty_mode:
            tick += 1
            txt = render_progress_line(label, pct, _time.monotonic() - start, tick)
            cols = term_size()[0] if _TTY_FD is not None or True else 100
            sys.stdout.write("\r\x1b[2K\x1b[?25l" + clip(txt, cols - 1))
            sys.stdout.flush()

    try:
        while True:
            r, _, _ = select.select([fd], [], [], 0.1)
            if r:
                try:
                    chunk = os.read(fd, 65536)
                except OSError as e:
                    if e.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                parts = re.split(r"(\r\n|\r|\n)", buf)
                buf = parts[-1]
                for seg in parts[:-1:2]:
                    handle(seg)
            draw()
        if buf:
            handle(buf)
    except KeyboardInterrupt:
        interrupted = True
        try:
            os.kill(pid, signal.SIGINT)
        except OSError:
            pass
        deadline = _time.monotonic() + 3
        while _time.monotonic() < deadline:
            try:
                wpid, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                break
            if wpid == pid:
                break
            _time.sleep(0.1)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        if tty_mode:
            sys.stdout.write("\r\x1b[2K\x1b[?25h")
            sys.stdout.flush()
    status = 1
    try:
        _, st = os.waitpid(pid, 0)
        status = os.waitstatus_to_exitcode(st)
    except ChildProcessError:
        pass
    elapsed = _time.monotonic() - start
    if interrupted:
        print(f"✗ {label} cancelled after {elapsed:.1f}s")
        return 130, lines
    if status == 0:
        done = success or f"✓ {label} in {elapsed:.1f}s"
        print(done.replace("{elapsed}", f"{elapsed:.1f}"))
    else:
        print(f"✗ {label} failed (exit {status}) after {elapsed:.1f}s")
        for ln in summarize_failure(lines):
            print("  " + ln)
        note = failure_explanation(lines)
        if note:
            print("  " + note)
    return status, lines

def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="tui.py", description="Scrollable pages for Local AI Studio")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("page", help="Show stdin in a scrollable page")
    p.add_argument("--title", default="Local AI Studio")
    p.add_argument("--end", action="store_true", help="Start at the bottom")
    pp = sub.add_parser("prompt", help="Show stdin in a scrollable page and read a typed choice")
    pp.add_argument("--title", default="Local AI Studio")
    pp.add_argument("--prompt", default="Choice: ")
    pm = sub.add_parser("menu", help="Main menu with arrow-key highlight; items listed on stdin after a line '@@ITEMS@@'")
    pm.add_argument("--title", default="Local AI Studio")
    pm.add_argument("--prompt", default="Choice: ")
    pc = sub.add_parser("choose", help="Arrow-key list chooser; items one per line on stdin")
    pc.add_argument("--title", default="Select")
    pc2 = sub.add_parser("confirm", help="Yes/no question; exit 0 for yes")
    pc2.add_argument("question")
    pc2.add_argument("--default-yes", action="store_true")
    pcol = sub.add_parser("collapse", help="Drop per-percent progress lines from stdin")
    ppr = sub.add_parser("progress", help="Run a command with a single-line progress display")
    ppr.add_argument("--label", required=True)
    ppr.add_argument("--success", default=None)
    ppr.add_argument("prog_cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "confirm":
        return 0 if confirm(a.question, default=a.default_yes) else 1
    if a.cmd == "collapse":
        sys.stdout.write(collapse_progress(sys.stdin.read()))
        return 0
    if a.cmd == "progress":
        cmd = list(a.prog_cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            print("progress: missing command", file=sys.stderr)
            return 2
        rc, _ = run_with_progress(cmd, a.label, success=a.success)
        return rc
    text = sys.stdin.read()
    if a.cmd == "page":
        action = page(text, title=a.title, start_at_end=a.end)
        return 0 if action != "quit" else 3
    if a.cmd == "choose":
        items = [ln for ln in text.splitlines() if ln.strip()]
        action, idx = choose(items, title=a.title)
        if action == "select" and 0 <= idx < len(items):
            print(items[idx])
            return 0
        return 1
    if a.cmd == "menu":
        body, _, item_text = text.partition("\n@@ITEMS@@\n")
        ans = menu_page(body, item_text.splitlines(), prompt=a.prompt, title=a.title)
        if ans is None:
            return 1
        print(ans)
        return 0
    ans = prompt_page(text, prompt=a.prompt, title=a.title)
    if ans is None:
        return 1
    print(ans)
    return 0


if __name__ == "__main__":
    sys.exit(main())

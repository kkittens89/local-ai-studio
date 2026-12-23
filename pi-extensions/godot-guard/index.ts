/**
 * Godot Guard - Godot 4.8 guardrails for pi (Local AI Studio)
 *
 * 1. Bash guard (tool_call, before the command runs):
 *    - Blocks `godot --editor` / `godot -e` unless the command also has
 *      --quit or --quit-after (a bare editor opens a GUI window and the bash
 *      tool waits for it forever).
 *    - Blocks `godot -s scene.tscn` / `godot --script=scene.tscn` (Godot's
 *      --script expects a .gd script, not a .tscn scene).
 *    Suggests `timeout 15 godot --headless --path . --quit-after 5` (or
 *    `timeout 30 godot --headless --path . --import`) instead.
 *
 * 2. Scene/resource validator (tool_result, after write / edit, and after a
 *    bash command that mentions a .tscn/.tres file):
 *    - First non-empty line must be `[gd_scene ... format=3 ...]` (.tscn) or
 *      `[gd_resource ... format=3 ...]` (.tres).
 *    - `ExtResource("res://...")` / `SubResource("res://...")` are invalid:
 *      resources must be declared with `[ext_resource ... id="..."]` and
 *      referenced by that id.
 *    Problems are appended to the tool result so the model fixes them right
 *    away. Files are only read, never modified.
 */

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, isAbsolute, join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export const HEADLESS_CHECK = "timeout 15 godot --headless --path . --quit-after 5";
export const HEADLESS_IMPORT = "timeout 30 godot --headless --path . --import";

// ------------------------------------------------------------------ shell parsing

/** Split a shell command into simple commands (token arrays), respecting quotes. */
export function splitShellCommands(command: string): string[][] {
	const commands: string[][] = [];
	let current: string[] = [];
	let token = "";
	let hasToken = false;
	let quote: '"' | "'" | null = null;
	const endToken = () => {
		if (hasToken) current.push(token);
		token = "";
		hasToken = false;
	};
	const endCommand = () => {
		endToken();
		if (current.length) commands.push(current);
		current = [];
	};
	for (let i = 0; i < command.length; i++) {
		const c = command[i];
		if (quote === "'") {
			if (c === "'") quote = null;
			else token += c;
			continue;
		}
		if (c === "\\") {
			const next = command[i + 1];
			if (next === undefined) continue;
			if (next === "\n") {
				i++;
				continue;
			}
			if (quote === '"' && !'"\\$`'.includes(next)) token += c;
			else {
				token += next;
				hasToken = true;
			}
			i++;
			continue;
		}
		if (quote === '"') {
			if (c === '"') quote = null;
			else token += c;
			continue;
		}
		if (c === "'" || c === '"') {
			quote = c;
			hasToken = true;
			continue;
		}
		if (c === "#" && !hasToken) {
			// comment until end of line
			while (i < command.length && command[i] !== "\n") i++;
			endCommand();
			continue;
		}
		if (c === "\n" || c === ";" || c === "|" || c === "&" || c === "(" || c === ")" || c === "`") {
			endCommand();
			continue;
		}
		if (c === " " || c === "\t" || c === "\r") {
			endToken();
			continue;
		}
		token += c;
		hasToken = true;
	}
	endCommand();
	return commands;
}

const PREFIX_WORDS = new Set(["!", "{", "}", "then", "do", "else", "elif", "if", "while", "until", "time", "exec", "command", "builtin", "nohup", "setsid", "stdbuf"]);
const SHELLS = new Set(["bash", "sh", "zsh", "dash"]);

function isGodotBinary(word: string): boolean {
	const b = basename(word).toLowerCase();
	return /^(godot|godot4|godot-4|godot_v?4)[\w.\-]*$/.test(b) || /^godot[\w.\-]*\.x86_64$/.test(b);
}

/** Return the argv of a godot invocation inside one simple command, or null. */
function godotArgv(tokens: string[], depth = 0): string[] | null {
	let i = 0;
	while (i < tokens.length) {
		const t = tokens[i];
		if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(t) || PREFIX_WORDS.has(t)) {
			i++;
			continue;
		}
		const b = basename(t);
		if (b === "timeout") {
			i++;
			while (i < tokens.length && tokens[i].startsWith("-")) {
				if (tokens[i] === "-k" || tokens[i] === "--kill-after" || tokens[i] === "-s" || tokens[i] === "--signal") i++;
				i++;
			}
			i++; // duration
			continue;
		}
		if (b === "nice") {
			i++;
			if (tokens[i] === "-n") i += 2;
			else if (tokens[i]?.startsWith("-")) i++;
			continue;
		}
		if (b === "env") {
			i++;
			while (i < tokens.length && (tokens[i].startsWith("-") || /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[i]))) i++;
			continue;
		}
		if (b === "xvfb-run") {
			i++;
			while (i < tokens.length && tokens[i].startsWith("-")) {
				if (["-s", "--server-args", "-n", "--server-num", "-f", "--auth-file", "-e", "--error-file"].includes(tokens[i])) i++;
				i++;
			}
			continue;
		}
		if (depth < 3 && SHELLS.has(b)) {
			// bash -c '...godot...' : inspect the inner command string
			const ci = tokens.findIndex((x, k) => k > i && /^-[a-zA-Z]*c[a-zA-Z]*$/.test(x));
			if (ci >= 0 && tokens[ci + 1] !== undefined) {
				for (const inner of splitShellCommands(tokens[ci + 1])) {
					const argv = godotArgv(inner, depth + 1);
					if (argv) return argv;
				}
			}
			return null;
		}
		if (isGodotBinary(t)) return tokens.slice(i + 1);
		return null;
	}
	return null;
}

export type GuardFinding = { kind: "editor" | "scene-script"; command: string };

function checkGodotArgv(argv: string[]): GuardFinding["kind"] | null {
	let editor = false;
	let quits = false;
	let sceneScript = false;
	for (let i = 0; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--") break;
		if (a === "--editor" || a === "-e") editor = true;
		else if (a === "--quit" || a === "--quit-after" || a.startsWith("--quit-after=")) quits = true;
		else if ((a === "-s" || a === "--script") && /\.tscn$/i.test(argv[i + 1] ?? "")) sceneScript = true;
		else if (a.startsWith("--script=") && /\.tscn$/i.test(a.slice("--script=".length))) sceneScript = true;
		else if (a.startsWith("-s") && a.length > 2 && !a.startsWith("--") && /\.tscn$/i.test(a.slice(2).replace(/^=/, ""))) sceneScript = true;
	}
	// --quit-after 5 is two tokens; the flag itself is enough to know it quits.
	if (sceneScript) return "scene-script";
	if (editor && !quits) return "editor";
	return null;
}

/** Inspect a bash command string; returns the first Godot problem found, if any. */
export function inspectBashCommand(command: string): GuardFinding | null {
	if (!/godot/i.test(command)) return null;
	for (const tokens of splitShellCommands(command)) {
		const argv = godotArgv(tokens);
		if (!argv) continue;
		const kind = checkGodotArgv(argv);
		if (kind) return { kind, command: tokens.join(" ") };
	}
	return null;
}

export function blockReason(finding: GuardFinding): string {
	if (finding.kind === "editor") {
		return [
			"Blocked by godot-guard: `godot --editor` / `godot -e` opens the Godot editor window, and the bash tool then waits for that window to close (it can hang for many minutes).",
			"The command was NOT run. Check the project headless instead:",
			"  " + HEADLESS_CHECK,
			"To (re)import resources/assets:",
			"  " + HEADLESS_IMPORT,
			"Read the printed errors; fix .tscn/.tres/.gd files with the write/edit tools. Never launch the Godot GUI from bash.",
		].join("\n");
	}
	return [
		"Blocked by godot-guard: `godot -s` / `--script` runs a GDScript (.gd) file, not a .tscn scene, so this command cannot work.",
		"The command was NOT run. To check that scenes load, run:",
		"  " + HEADLESS_CHECK,
		"To check one .gd script: timeout 15 godot --headless --path . --check-only --script path/to/script.gd",
	].join("\n");
}

// ------------------------------------------------------------------ .tscn / .tres validation

export interface SceneProblem {
	line: number;
	message: string;
}

const MAX_FILE_BYTES = 2 * 1024 * 1024;

export function validateGodotResourceText(path: string, text: string): SceneProblem[] {
	const isScene = /\.tscn$/i.test(path);
	const tag = isScene ? "gd_scene" : "gd_resource";
	const problems: SceneProblem[] = [];
	const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
	let first = -1;
	for (let i = 0; i < lines.length; i++) {
		if (lines[i].trim() !== "") {
			first = i;
			break;
		}
	}
	const header = first >= 0 ? lines[first].trim() : "";
	if (!header.startsWith("[" + tag) || !/\bformat\s*=\s*3\b/.test(header)) {
		problems.push({
			line: first >= 0 ? first + 1 : 1,
			message:
				"first non-empty line is " +
				(header ? "`" + header.slice(0, 80) + "`" : "missing (file is empty)") +
				", but a Godot 4.8 " +
				(isScene ? ".tscn scene" : ".tres resource") +
				" must start with `[" +
				tag +
				(isScene ? " format=3]`" : " type=\"...\" format=3]`"),
		});
	}
	const rawRef = /\b(ExtResource|SubResource)\(\s*["']res:\/\//g;
	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		if (/^\s*\[ext_resource\b/.test(line)) continue;
		rawRef.lastIndex = 0;
		let m: RegExpExecArray | null;
		while ((m = rawRef.exec(line))) {
			problems.push({
				line: i + 1,
				message:
					"`" +
					m[1] +
					'(\"res://...\")` uses a raw path; ' +
					m[1] +
					"() must use a declared id: add `[ext_resource type=\"Script\" path=\"res://...\" id=\"1_abc\"]` near the top and write `ExtResource(\"1_abc\")`",
			});
		}
	}
	return problems;
}

function formatProblems(path: string, problems: SceneProblem[]): string {
	const shown = problems.slice(0, 8).map((p) => "  - line " + p.line + ": " + p.message);
	if (problems.length > 8) shown.push("  - ... and " + (problems.length - 8) + " more");
	return [
		"[godot-guard] " + path + " will NOT load in Godot 4.8:",
		...shown,
		"Fix this file now before moving on, keeping any existing valid header and [ext_resource] lines. Then verify with: " + HEADLESS_CHECK,
	].join("\n");
}

function resolvePath(p: string, cwd: string): string {
	let s = p.trim().replace(/^['"]|['"]$/g, "");
	if (s.startsWith("~/")) s = join(homedir(), s.slice(2));
	return isAbsolute(s) ? s : resolve(cwd, s);
}

function checkFile(abs: string, label: string): string | null {
	try {
		if (!existsSync(abs)) return null;
		const st = statSync(abs);
		if (!st.isFile() || st.size > MAX_FILE_BYTES) return null;
		const problems = validateGodotResourceText(abs, readFileSync(abs, "utf8"));
		return problems.length ? formatProblems(label, problems) : null;
	} catch {
		return null;
	}
	}

const RESOURCE_EXT = /\.(tscn|tres)$/i;

/** Collect .tscn/.tres paths mentioned in a bash command (written or generated files). */
export function mentionedResourcePaths(command: string): string[] {
	const out = new Set<string>();
	const re = /([^\s'"`;|&<>()=]+\.(?:tscn|tres))\b/gi;
	let m: RegExpExecArray | null;
	while ((m = re.exec(command))) out.add(m[1]);
	return [...out];
}

function walkResources(dir: string, depth: number, out: string[]): void {
	if (depth > 6 || out.length > 500) return;
	let entries;
	try {
		entries = readdirSync(dir, { withFileTypes: true });
	} catch {
		return;
	}
	for (const e of entries) {
		if (e.name.startsWith(".") || e.name === "node_modules") continue;
		const p = join(dir, e.name);
		if (e.isDirectory()) walkResources(p, depth + 1, out);
		else if (e.isFile() && RESOURCE_EXT.test(e.name)) out.push(p);
	}
}

export function checkAfterBash(command: string, cwd: string, sinceMs: number): string[] {
	const notes: string[] = [];
	if (!/\.(tscn|tres)\b/i.test(command)) return notes;
	const candidates = new Set<string>();
	for (const p of mentionedResourcePaths(command)) {
		if (p.startsWith("res://")) candidates.add(resolve(cwd, p.slice(6)));
		else candidates.add(resolvePath(p, cwd));
	}
	// Globs or directory-wide commands (e.g. a python script rewriting *.tscn): also
	// check project resource files modified by this command.
	if (/[*?]|find\b|\.tscn['"]?\s*\)|glob|walk|listdir/.test(command) && existsSync(join(cwd, "project.godot"))) {
		const all: string[] = [];
		walkResources(cwd, 0, all);
		for (const p of all) {
			try {
				if (statSync(p).mtimeMs >= sinceMs) candidates.add(p);
			} catch {
				// ignore
			}
		}
	}
	for (const abs of candidates) {
		const note = checkFile(abs, abs.startsWith(cwd + "/") ? abs.slice(cwd.length + 1) : abs);
		if (note) notes.push(note);
	}
	return notes;
}

// ------------------------------------------------------------------ extension

export default function godotGuard(pi: ExtensionAPI) {
	const bashStarts = new Map<string, number>();

	pi.on("tool_call", async (event) => {
		if (event.toolName === "bash") {
			const command = String((event.input as { command?: unknown }).command ?? "");
			bashStarts.set(event.toolCallId, Date.now() - 1000);
			const finding = inspectBashCommand(command);
			if (finding) return { block: true, reason: blockReason(finding) };
			return undefined;
		}
		return undefined;
	});

	pi.on("tool_result", async (event, ctx) => {
		const cwd = ctx?.cwd || process.cwd();
		const notes: string[] = [];
		if (event.toolName === "write" || event.toolName === "edit") {
			const p = String((event.input as { path?: unknown }).path ?? "");
			if (p && RESOURCE_EXT.test(p)) {
				const note = checkFile(resolvePath(p, cwd), p);
				if (note) notes.push(note);
			}
		} else if (event.toolName === "bash") {
			const command = String((event.input as { command?: unknown }).command ?? "");
			const since = bashStarts.get(event.toolCallId) ?? Date.now() - 60_000;
			bashStarts.delete(event.toolCallId);
			notes.push(...checkAfterBash(command, cwd, since));
		}
		if (!notes.length) return undefined;
		const content = Array.isArray(event.content) ? event.content : [];
		return { content: [...content, { type: "text" as const, text: notes.join("\n\n") }] };
	});
}

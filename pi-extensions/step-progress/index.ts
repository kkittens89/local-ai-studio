
/**
 * Step Progress - checklist progress bar for pi (Local AI Studio)
 *
 * - Registers one small tool, "plan", that the model uses to write a step
 *   checklist and tick steps off as it works.
 * - Shows a live progress bar in a widget below the editor:
 *     [####--] 4/6 steps . step 5: Add boss waves . elapsed 2m 48s . ~1m 24s left
 * - Registers /plan (show, clear, done N, start N, skip N, hide, bar).
 * - Saves the checklist to ~/.local/share/local-ai-studio/plans/<hash>.json so
 *   "studio projects" and the CURRENT PROJECTS panel can show "4/6 ~2m".
 *   Nothing is written inside the project folder.
 * - State is also kept in the session (tool result details + custom entries),
 *   so resuming a session (pi -c) restores the checklist.
 */

import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, realpathSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { StringEnum } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext, Theme } from "@earendil-works/pi-coding-agent";
import { Text, truncateToWidth } from "@earendil-works/pi-tui";
import { Type } from "typebox";

export type StepStatus = "pending" | "in_progress" | "done" | "skipped";

export interface PlanStep {
	text: string;
	status: StepStatus;
	startedAt?: number;
	finishedAt?: number;
}

export interface PlanState {
	version: 1;
	cwd: string;
	steps: PlanStep[];
	createdAt: number;
	startedAt: number | null;
	updatedAt: number;
	finishedAt: number | null;
	/** Total ms the agent spent working on this plan (idle pauses excluded). */
	workedMs: number;
	/** When the current working stretch began, or null while idle. */
	runningSince: number | null;
	cleared?: boolean;
}

const PLAN_ENTRY = "step-progress";

// ------------------------------------------------------------------ pure logic
export function emptyPlan(cwd: string, now: number): PlanState {
	return {
		version: 1,
		cwd,
		steps: [],
		createdAt: now,
		startedAt: null,
		updatedAt: now,
		finishedAt: null,
		workedMs: 0,
		runningSince: null,
		cleared: true,
	};
}

export function isFinished(step: PlanStep): boolean {
	return step.status === "done" || step.status === "skipped";
}

export function countDone(plan: PlanState): number {
	return plan.steps.filter(isFinished).length;
}

export function allDone(plan: PlanState): boolean {
	return plan.steps.length > 0 && plan.steps.every(isFinished);
}

export function activeIndex(plan: PlanState): number {
	const i = plan.steps.findIndex((s) => s.status === "in_progress");
	if (i >= 0) return i;
	return plan.steps.findIndex((s) => s.status === "pending");
}

/** Agent working time spent on this plan so far, in ms. */
export function elapsedMs(plan: PlanState, now: number): number {
	let ms = plan.workedMs || 0;
	if (plan.runningSince && !allDone(plan)) ms += Math.max(0, now - plan.runningSince);
	if (ms <= 0 && plan.startedAt && plan.steps.length) {
		const end = plan.finishedAt ?? now;
		ms = Math.max(0, end - plan.startedAt);
	}
	return ms;
}

export interface Progress {
	total: number;
	done: number;
	elapsedMs: number;
	etaMs: number | null;
	complete: boolean;
}

export function computeProgress(plan: PlanState, now: number): Progress {
	const total = plan.steps.length;
	const done = countDone(plan);
	const elapsed = elapsedMs(plan, now);
	const complete = allDone(plan);
	let eta: number | null = null;
	if (!complete && done > 0 && elapsed > 0) {
		eta = (elapsed / done) * (total - done);
	}
	return { total, done, elapsedMs: elapsed, etaMs: eta, complete };
}

export function formatDuration(ms: number): string {
	const s = Math.max(0, Math.round(ms / 1000));
	if (s < 60) return s + "s";
	const m = Math.floor(s / 60);
	if (m < 60) return m + "m " + String(s % 60).padStart(2, "0") + "s";
	const h = Math.floor(m / 60);
	return h + "h " + String(m % 60).padStart(2, "0") + "m";
}

export function progressBar(done: number, total: number, width = 10): string {
	if (total <= 0) return "\u2591".repeat(width);
	const filled = Math.max(0, Math.min(width, Math.round((done / total) * width)));
	return "\u2588".repeat(filled) + "\u2591".repeat(width - filled);
}

export interface BarParts {
	bar: string;
	count: string;
	label: string;
	time: string;
	complete: boolean;
}

export function barParts(plan: PlanState, now: number, idle: boolean): BarParts {
	const p = computeProgress(plan, now);
	const bar = "[" + progressBar(p.done, p.total) + "]";
	if (p.complete) {
		return { bar, count: p.done + "/" + p.total + " done", label: "", time: formatDuration(p.elapsedMs), complete: true };
	}
	const idx = activeIndex(plan);
	const step = idx >= 0 ? plan.steps[idx] : undefined;
	const label = step ? "step " + (idx + 1) + ": " + step.text : "";
	let time = "elapsed " + formatDuration(p.elapsedMs);
	if (idle) time += " \u00b7 paused";
	else if (p.etaMs === null) time += " \u00b7 estimating...";
	else time += " \u00b7 ~" + formatDuration(p.etaMs) + " left";
	return { bar, count: p.done + "/" + p.total + " steps", label, time, complete: false };
}

/**
 * Lay out the bar line. When it does not fit, shorten the step label first, then drop it.
 * Returns the pieces actually shown so the colored renderer can style them.
 */
export function layoutBar(plan: PlanState, now: number, idle: boolean, width: number): { head: string; label: string; time: string } {
	const b = barParts(plan, now, idle);
	const head = b.bar + " " + b.count;
	const sep = " \u00b7 ";
	if (!b.label) return { head, label: "", time: b.time };
	const full = head + sep + b.label + sep + b.time;
	if (full.length <= width) return { head, label: b.label, time: b.time };
	const noLabel = head + sep + b.time;
	const room = width - noLabel.length - sep.length;
	if (room >= 8) return { head, label: b.label.slice(0, room - 1) + "\u2026", time: b.time };
	return { head, label: "", time: b.time };
}

export function pausedHint(plan: PlanState, idle: boolean): string {
	if (!idle || !plan.steps.length || allDone(plan)) return "";
	const idx = activeIndex(plan);
	if (idx >= 0) {
		const stepNum = idx + 1;
		return `Paused \u2014 type: continue with step ${stepNum} \u00b7 /plan to view \u00b7 /plan clear to reset`;
	}
	return "Paused \u2014 type: continue \u00b7 /plan to view \u00b7 /plan clear to reset";
}

export function renderBarPlain(plan: PlanState, now: number, idle: boolean, width: number): string {
	const l = layoutBar(plan, now, idle, width);
	const sep = " \u00b7 ";
	let s = l.head + (l.label ? sep + l.label : "") + sep + l.time;
	if (s.length > width) s = l.head + sep + l.time;
	if (s.length > width) s = l.head;
	return s.length > width ? s.slice(0, Math.max(0, width)) : s;
}

function cleanStepText(t: unknown): string {
	return String(t ?? "")
		.replace(/^\s*(?:[-*\u2022]|\d+[.)]|\[\s?[xX ]?\])\s+/, "")
		.replace(/\s+/g, " ")
		.trim()
		.slice(0, 120);
}

export interface PlanArgs {
	action: string;
	steps?: string[];
	step?: number;
	text?: string;
}

export interface ApplyResult {
	plan: PlanState;
	message: string;
	error?: string;
}

function clone<T>(v: T): T {
	return JSON.parse(JSON.stringify(v)) as T;
}

export function summarize(plan: PlanState): string {
	if (!plan.steps.length) return "No checklist.";
	const lines = plan.steps.map((s, i) => {
		const mark = s.status === "done" ? "[x]" : s.status === "skipped" ? "[-]" : s.status === "in_progress" ? "[>]" : "[ ]";
		return mark + " " + (i + 1) + ". " + s.text;
	});
	return countDone(plan) + "/" + plan.steps.length + " steps done\n" + lines.join("\n");
}

function resolveStep(plan: PlanState, n: number | undefined, preferActive: boolean): number {
	if (n !== undefined && n !== null && String(n) !== "" && Number.isFinite(Number(n))) {
		const i = Math.round(Number(n)) - 1;
		return i >= 0 && i < plan.steps.length ? i : -1;
	}
	if (preferActive) {
		const a = plan.steps.findIndex((s) => s.status === "in_progress");
		if (a >= 0) return a;
	}
	return plan.steps.findIndex((s) => !isFinished(s));
}

function settleFinish(plan: PlanState, now: number): void {
	if (allDone(plan)) {
		if (plan.runningSince) {
			plan.workedMs += Math.max(0, now - plan.runningSince);
			plan.runningSince = null;
		}
		if (!plan.finishedAt) plan.finishedAt = now;
	} else {
		plan.finishedAt = null;
	}
}

/** Apply one plan action. Pure: returns a new state. */
export function applyAction(prev: PlanState, args: PlanArgs, now: number, working: boolean): ApplyResult {
	const plan = clone(prev);
	const action = String(args.action ?? "")
		.toLowerCase()
		.trim();
	const fail = (error: string): ApplyResult => ({ plan: prev, message: "Error: " + error, error });

	switch (action) {
		case "set": {
			let raw: unknown[] = Array.isArray(args.steps) ? args.steps : [];
			if (!raw.length && args.text) raw = String(args.text).split(/\n|;/);
			const steps = raw
				.map(cleanStepText)
				.filter(Boolean)
				.slice(0, 30);
			if (!steps.length) return fail('action "set" needs steps, e.g. {"action":"set","steps":["Read code","Fix bug","Test"]}');
			const next: PlanState = {
				version: 1,
				cwd: prev.cwd,
				steps: steps.map((text) => ({ text, status: "pending" as StepStatus })),
				createdAt: now,
				startedAt: now,
				updatedAt: now,
				finishedAt: null,
				workedMs: 0,
				runningSince: working ? now : null,
			};
			return { plan: next, message: "Checklist set.\n" + summarize(next) };
		}
		case "start":
		case "done":
		case "skip":
		case "pending": {
			if (!plan.steps.length) return fail('no checklist yet; call plan with action "set" and steps first');
			const i = resolveStep(plan, args.step, action === "done" || action === "skip");
			if (i < 0) return fail("step " + (args.step ?? "") + " not found (checklist has " + plan.steps.length + " steps)");
			const s = plan.steps[i];
			if (action === "start") {
				for (const o of plan.steps) {
					if (o.status === "in_progress" && o !== s) o.status = "pending";
				}
				s.status = "in_progress";
				s.startedAt = s.startedAt ?? now;
				delete s.finishedAt;
			} else if (action === "done" || action === "skip") {
				s.status = action === "done" ? "done" : "skipped";
				s.finishedAt = now;
			} else {
				s.status = "pending";
				delete s.finishedAt;
			}
			if (plan.startedAt === null) plan.startedAt = now;
			plan.updatedAt = now;
			plan.cleared = false;
			settleFinish(plan, now);
			const verb = action === "start" ? "started" : action === "done" ? "done" : action === "skip" ? "skipped" : "reset";
			return { plan, message: "Step " + (i + 1) + " " + verb + ".\n" + summarize(plan) };
		}
		case "add": {
			const text = cleanStepText(args.text ?? (Array.isArray(args.steps) ? args.steps.join("; ") : ""));
			if (!text) return fail('action "add" needs text');
			if (!plan.steps.length || plan.cleared) {
				return applyAction(prev, { action: "set", steps: [text] }, now, working);
			}
			plan.steps.push({ text, status: "pending" });
			plan.updatedAt = now;
			settleFinish(plan, now);
			return { plan, message: "Added step " + plan.steps.length + ".\n" + summarize(plan) };
		}
		case "clear": {
			return { plan: emptyPlan(prev.cwd, now), message: "Checklist cleared." };
		}
		case "show":
		case "list":
			return { plan: prev, message: summarize(prev) };
		default:
			return fail('unknown action "' + args.action + '" (use set, start, done, add, skip, show, clear)');
	}
}

/** Mark agent working / idle transitions (accumulates workedMs). */
export function setWorking(prev: PlanState, working: boolean, now: number): PlanState {
	const plan = clone(prev);
	if (!plan.steps.length) return plan;
	if (working) {
		if (!plan.runningSince && !allDone(plan)) plan.runningSince = now;
	} else if (plan.runningSince) {
		plan.workedMs += Math.max(0, now - plan.runningSince);
		plan.runningSince = null;
	}
	return plan;
}

// ------------------------------------------------------------------ persistence
export function plansDir(): string {
	const base = process.env.STUDIO_SHARE_DIR || join(homedir(), ".local", "share", "local-ai-studio");
	return join(base, "plans");
}

export function planFileFor(cwd: string): string {
	let real = cwd;
	try {
		real = realpathSync(cwd);
	} catch {
		real = resolve(cwd);
	}
	const hash = createHash("sha256").update(real).digest("hex").slice(0, 16);
	return join(plansDir(), hash + ".json");
}

export function writePlanFile(plan: PlanState, idle: boolean, now: number): void {
	const file = planFileFor(plan.cwd);
	try {
		if (!plan.steps.length) {
			try {
				unlinkSync(file);
			} catch {}
			return;
		}
		mkdirSync(plansDir(), { recursive: true });
		const p = computeProgress(plan, now);
		const idx = activeIndex(plan);
		const data = {
			...plan,
			runningSince: idle ? null : plan.runningSince,
			summary: {
				done: p.done,
				total: p.total,
				complete: p.complete,
				elapsedMs: Math.round(p.elapsedMs),
				etaMs: p.etaMs === null ? null : Math.round(p.etaMs),
				currentStep: idx >= 0 ? idx + 1 : null,
				currentText: idx >= 0 ? plan.steps[idx].text : "",
			},
			savedAt: now,
		};
		const tmp = file + "." + process.pid + ".tmp";
		writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", "utf8");
		renameSync(tmp, file);
	} catch {
		// Progress display is best-effort; never break the agent.
	}
}

// ------------------------------------------------------------------ extension
const PlanParams = Type.Object({
	action: StringEnum(["set", "start", "done", "add", "skip", "show", "clear"] as const, {
		description:
			"set = new checklist, start = begin a step, done = finished a step, add = append a step, skip = drop a step, show = list, clear = remove",
	}),
	steps: Type.Optional(Type.Array(Type.String(), { description: 'For "set": 3-8 short step names in order' })),
	step: Type.Optional(Type.Integer({ description: "Step number (1 = first). Omit to use the current step." })),
	text: Type.Optional(Type.String({ description: 'For "add": the new step name' })),
});

interface PlanDetails {
	plan: PlanState;
}

export default function stepProgressExtension(pi: ExtensionAPI) {
	let plan: PlanState = emptyPlan(process.cwd(), Date.now());
	let working = false;
	let hidden = false;
	let timer: ReturnType<typeof setInterval> | undefined;
	let requestRender: (() => void) | undefined;

	const now = () => Date.now();
	const persistFile = () => writePlanFile(plan, !working, now());

	const stopTimer = () => {
		if (timer) clearInterval(timer);
		timer = undefined;
	};

	const ensureTimer = () => {
		const need = plan.steps.length > 0 && !allDone(plan) && working && !hidden;
		if (need && !timer) {
			timer = setInterval(() => requestRender?.(), 1000);
			(timer as unknown as { unref?: () => void }).unref?.();
		} else if (!need) {
			stopTimer();
		}
	};

	const installWidget = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		if (hidden || !plan.steps.length) {
			ctx.ui.setWidget("step-progress", undefined);
			stopTimer();
			return;
		}
		ctx.ui.setWidget(
			"step-progress",
			(tui, theme: Theme) => {
				requestRender = () => tui.requestRender();
				return {
					invalidate() {},
					render(width: number): string[] {
						const t = now();
						const b = barParts(plan, t, !working);
						const l = layoutBar(plan, t, !working, width);
						const sep = theme.fg("dim", " \u00b7 ");
						let line = theme.fg(b.complete ? "success" : "accent", b.bar) + " " + theme.fg("text", b.count);
						if (l.label) line += sep + theme.fg("muted", l.label);
						line += sep + theme.fg("dim", l.time);
						const lines = [truncateToWidth(line, width)];
						const hint = pausedHint(plan, !working);
						if (hint) {
							lines.push(truncateToWidth(theme.fg("dim", hint), width));
						}
						return lines;
					},
				};
			},
			{ placement: "belowEditor" },
		);
		ensureTimer();
	};

	const restore = (ctx: ExtensionContext) => {
		let restored: PlanState | null = null;
		for (const entry of ctx.sessionManager.getBranch()) {
			const e = entry as unknown as {
				type: string;
				customType?: string;
				data?: { plan?: PlanState };
				message?: { role?: string; toolName?: string; details?: PlanDetails };
			};
			if (e.type === "message" && e.message?.role === "toolResult" && e.message?.toolName === "plan") {
				const d = e.message.details;
				if (d?.plan && Array.isArray(d.plan.steps)) restored = d.plan;
			} else if (e.type === "custom" && e.customType === PLAN_ENTRY && e.data?.plan) {
				restored = e.data.plan;
			}
		}
		const cwd = ctx.cwd || process.cwd();
		plan = restored ? { ...clone(restored), cwd } : emptyPlan(cwd, now());
		// A freshly started/resumed process is idle until the next agent run starts.
		plan = setWorking(plan, false, now());
		working = false;
	};

	pi.on("session_start", async (_event, ctx) => {
		restore(ctx);
		persistFile();
		installWidget(ctx);
	});
	pi.on("session_tree", async (_event, ctx) => {
		restore(ctx);
		persistFile();
		installWidget(ctx);
	});
	pi.on("agent_start", async (_event, ctx) => {
		working = true;
		plan = setWorking(plan, true, now());
		persistFile();
		installWidget(ctx);
	});
	pi.on("agent_settled", async (_event, ctx) => {
		working = false;
		plan = setWorking(plan, false, now());
		persistFile();
		installWidget(ctx);
	});
	pi.on("session_shutdown", async () => {
		stopTimer();
		plan = setWorking(plan, false, now());
		persistFile();
	});

	pi.registerTool({
		name: "plan",
		label: "Plan",
		description:
			'Step checklist with a progress bar. action "set" + steps: ["..."] creates the checklist. action "start"/"done" + step number ticks steps. action "add" + text appends a step. action "clear" removes it.',
		promptSnippet: "Create and update a step checklist shown as a progress bar",
		promptGuidelines: [
			'Before starting multi-step work (3 or more steps), call plan with action "set" and 3-8 short steps.',
			'Call plan with action "start" when beginning a step and action "done" with that step number when it is finished; use action "add" if new work appears.',
			"Do not use plan for simple questions or single-step tasks.",
		],
		parameters: PlanParams,
		async execute(_id, params, _signal, _onUpdate, ctx) {
			let busy = working;
			try {
				busy = busy || !ctx.isIdle();
			} catch {}
			const res = applyAction(plan, params as PlanArgs, now(), busy);
			if (!res.error) {
				plan = res.plan;
				if (busy) working = true;
				persistFile();
				installWidget(ctx);
			}
			return {
				content: [{ type: "text", text: res.message }],
				details: { plan: clone(plan) } as PlanDetails,
				...(res.error ? { isError: true } : {}),
			};
		},
		renderCall(args, theme) {
			let t = theme.fg("toolTitle", theme.bold("plan ")) + theme.fg("muted", String(args.action ?? ""));
			if (args.step !== undefined) t += " " + theme.fg("accent", "#" + args.step);
			if (args.text) t += " " + theme.fg("dim", args.text);
			if (Array.isArray(args.steps)) t += theme.fg("dim", " (" + args.steps.length + " steps)");
			return new Text(t, 0, 0);
		},
		renderResult(result, _opts, theme) {
			const d = result.details as PlanDetails | undefined;
			const first = result.content[0];
			const text = first && first.type === "text" ? first.text : "";
			if (!d?.plan) return new Text(text, 0, 0);
			if (!d.plan.steps.length) return new Text(theme.fg("dim", text.split("\n")[0] || "No checklist."), 0, 0);
			const lines = text.split("\n");
			const out = [theme.fg("muted", lines[0])];
			for (const l of lines.slice(1)) {
				if (l.startsWith("[x]") || l.startsWith("[-]")) out.push(theme.fg("success", l.slice(0, 3)) + theme.fg("dim", l.slice(3)));
				else if (l.startsWith("[>]")) out.push(theme.fg("accent", l));
				else out.push(theme.fg("muted", l));
			}
			return new Text(out.join("\n"), 0, 0);
		},
	});

	pi.registerCommand("plan", {
		description: "Show the step checklist (also: clear, done N, start N, skip N, hide, bar)",
		handler: async (args, ctx) => {
			const parts = String(args ?? "")
				.trim()
				.split(/\s+/)
				.filter(Boolean);
			const sub = (parts[0] ?? "").toLowerCase();
			const n = parts[1] !== undefined && Number.isFinite(Number(parts[1])) ? Number(parts[1]) : undefined;
			if (sub === "hide") {
				hidden = true;
				installWidget(ctx);
				ctx.ui.notify("Progress bar hidden (use /plan bar to show it again)", "info");
				return;
			}
			if (sub === "bar") {
				hidden = false;
				installWidget(ctx);
				return;
			}
			if (["clear", "done", "start", "skip", "pending"].includes(sub)) {
				const res = applyAction(plan, { action: sub, step: n }, now(), working);
				if (res.error) {
					ctx.ui.notify(res.message, "error");
					return;
				}
				plan = res.plan;
				try {
					pi.appendEntry(PLAN_ENTRY, { plan: clone(plan) });
				} catch {}
				persistFile();
				installWidget(ctx);
				ctx.ui.notify(sub === "clear" ? "Checklist cleared." : res.message.split("\n")[0], "info");
				return;
			}
			if (!plan.steps.length) {
				ctx.ui.notify("No checklist yet. pi creates one when it starts multi-step work.", "info");
				return;
			}
			ctx.ui.notify(
				renderBarPlain(plan, now(), !working, 200) + "\n" + summarize(plan) + "\n(/plan clear, /plan done N, /plan hide)",
				"info",
			);
		},
	});
}

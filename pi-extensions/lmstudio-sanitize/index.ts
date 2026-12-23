/**
 * LM Studio Sanitize - keeps requests to LM Studio's Jinja chat templates valid (Local AI Studio)
 *
 * LM Studio renders local models (e.g. Devstral) with the model's Jinja chat
 * template. Devstral's template rejects:
 *   - a `tool` message followed directly by a `user` message (e.g. after an
 *     aborted assistant turn that pi drops from the payload),
 *   - two `user` messages in a row,
 *   - a conversation that starts with `assistant` right after the system prompt,
 *   - any `system`/`developer` message other than the single leading one,
 *   - an assistant `tool_call` that has no tool result.
 * with "After the optional system message, conversation roles must alternate
 * user and assistant roles except for tool calls and results." (pi then shows
 * "Engine protocol predict request returned 500").
 *
 * On `before_provider_request`, for LM Studio requests only, this extension
 * rewrites a COPY of the outgoing `messages` array into a valid order:
 *   1. leading system/developer messages -> at most one leading system message
 *   2. mid-conversation system/developer: empty -> dropped, non-empty -> user
 *   3. empty assistant turns (no text, no tool calls) -> dropped
 *   4. assistant tool_calls without a following tool result -> stripped;
 *      orphan tool results -> dropped
 *   5. consecutive user messages, and consecutive plain assistant messages -> merged
 *   6. tool -> user gets a minimal assistant "(interrupted)" bridge
 *   7. system -> assistant gets a minimal user "(resumed)" bridge
 * If nothing needs changing the original payload is kept untouched (same
 * prompt prefix, so LM Studio's KV cache stays valid). Other providers
 * (Anthropic, OpenAI, ...) and non chat/completions payloads are never touched.
 * Session files are never modified.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

type Msg = Record<string, any>;

export interface SanitizeResult {
	messages: Msg[];
	changed: boolean;
}

export interface SanitizeOptions {
	/** Insert assistant "(interrupted)" between a tool result and a following user message. Default true (Devstral rejects tool -> user). */
	bridgeToolToUser?: boolean;
	/** Insert user "(resumed)" when the first turn after the system prompt is an assistant message. Default true (Devstral rejects system -> assistant). */
	bridgeSystemToAssistant?: boolean;
}

export const INTERRUPTED_TEXT = "(interrupted)";
export const RESUMED_TEXT = "(resumed)";

const isSystemRole = (m: Msg | undefined) => !!m && (m.role === "system" || m.role === "developer");

function textOf(content: unknown): string {
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		return content
			.map((p) => (typeof p === "string" ? p : p && typeof p === "object" && typeof p.text === "string" ? p.text : ""))
			.join("");
	}
	return "";
}

function hasNonTextParts(content: unknown): boolean {
	return Array.isArray(content) && content.some((p) => p && typeof p === "object" && p.type !== "text");
}

function isBlankContent(content: unknown): boolean {
	return textOf(content).trim().length === 0 && !hasNonTextParts(content);
}

function toParts(content: unknown): any[] {
	if (Array.isArray(content)) return content.map((p) => (typeof p === "string" ? { type: "text", text: p } : p));
	if (typeof content === "string") return content.length ? [{ type: "text", text: content }] : [];
	return [];
}

/** Join two message contents with a blank line, keeping multimodal part arrays when present. */
function joinContent(a: unknown, b: unknown): unknown {
	if (isBlankContent(a) && !hasNonTextParts(a)) return hasNonTextParts(b) || Array.isArray(b) ? b : (b ?? "");
	if (isBlankContent(b) && !hasNonTextParts(b)) return a ?? "";
	if (typeof a === "string" && typeof b === "string") return `${a}\n\n${b}`;
	return [...toParts(a), { type: "text", text: "\n\n" }, ...toParts(b)];
}

function toolCallsOf(m: Msg): any[] {
	return Array.isArray(m.tool_calls) ? m.tool_calls : [];
}

function hasToolCalls(m: Msg): boolean {
	return toolCallsOf(m).length > 0;
}

function clone<T>(v: T): T {
	return typeof structuredClone === "function" ? structuredClone(v) : JSON.parse(JSON.stringify(v));
}

/**
 * Pure sanitizer. Never mutates `input`. Returns the sanitized copy and
 * whether anything changed.
 */
export function sanitizeMessages(input: readonly Msg[], options: SanitizeOptions = {}): SanitizeResult {
	const bridgeToolToUser = options.bridgeToolToUser ?? true;
	const bridgeSystemToAssistant = options.bridgeSystemToAssistant ?? true;
	let changed = false;
	const src = input.map((m) => (m && typeof m === "object" ? m : ({} as Msg)));

	// 1. Leading system/developer messages.
	let lead = 0;
	while (lead < src.length && isSystemRole(src[lead])) lead++;
	const out: Msg[] = [];
	if (lead === 1 && src[0].role === "system") {
		out.push(src[0]);
	} else if (lead >= 1) {
		const nonEmpty = src.slice(0, lead).filter((m) => !isBlankContent(m.content));
		if (nonEmpty.length === 0) {
			changed = true; // all leading system messages empty -> drop them
		} else {
			let content: unknown = nonEmpty[0].content;
			for (let i = 1; i < nonEmpty.length; i++) content = joinContent(content, nonEmpty[i].content);
			const merged: Msg = { ...nonEmpty[0], role: "system", content };
			out.push(merged);
			changed = true;
		}
	}

	// 2-4. Walk the rest.
	const body: Msg[] = [];
	for (let i = lead; i < src.length; i++) {
		const m = src[i];
		if (isSystemRole(m)) {
			if (isBlankContent(m.content)) {
				changed = true;
				continue;
			}
			const { sections: _s, ...rest } = m;
			body.push({ ...rest, role: "user" });
			changed = true;
			continue;
		}
		if (m.role === "assistant" && !hasToolCalls(m) && isBlankContent(m.content)) {
			changed = true;
			continue;
		}
		body.push(m);
	}

	// 4. Tool call / tool result matching.
	const matched: Msg[] = [];
	for (let i = 0; i < body.length; i++) {
		const m = body[i];
		if (m.role === "assistant") {
			// Collect the tool results that follow (before the next assistant/user turn).
			const following: Msg[] = [];
			let j = i + 1;
			while (j < body.length && body[j].role === "tool") following.push(body[j++]);
			let kept = m;
			if (hasToolCalls(m)) {
				const resultIds = new Set(following.map((t) => t.tool_call_id));
				const calls = toolCallsOf(m).filter((c) => c && resultIds.has(c.id));
				if (calls.length !== toolCallsOf(m).length) {
					changed = true;
					kept = { ...m };
					if (calls.length) kept.tool_calls = calls;
					else delete kept.tool_calls;
				}
			}
			if (!hasToolCalls(kept) && isBlankContent(kept.content)) {
				changed = true; // nothing left of this assistant turn
			} else {
				matched.push(kept);
			}
			const declared = new Set(toolCallsOf(kept).map((c) => c?.id));
			const seen = new Set<unknown>();
			for (const t of following) {
				if (declared.has(t.tool_call_id) && !seen.has(t.tool_call_id)) {
					seen.add(t.tool_call_id);
					matched.push(t);
				} else {
					changed = true; // orphaned tool result
				}
			}
			i = j - 1;
			continue;
		}
		if (m.role === "tool") {
			changed = true; // tool result not preceded by an assistant tool_calls block
			continue;
		}
		matched.push(m);
	}

	// 5. Merge consecutive user messages and consecutive plain assistant messages.
	const mergedList: Msg[] = [];
	for (const m of matched) {
		const prev = mergedList[mergedList.length - 1];
		if (prev && prev.role === "user" && m.role === "user") {
			mergedList[mergedList.length - 1] = { ...prev, content: joinContent(prev.content, m.content) };
			changed = true;
			continue;
		}
		if (prev && prev.role === "assistant" && m.role === "assistant" && !hasToolCalls(prev) && !hasToolCalls(m)) {
			const next: Msg = { ...prev, content: joinContent(prev.content, m.content) };
			mergedList[mergedList.length - 1] = next;
			changed = true;
			continue;
		}
		mergedList.push(m);
	}

	// 6. tool -> user bridge.
	const bridged: Msg[] = [];
	for (const m of mergedList) {
		const prev = bridged[bridged.length - 1];
		if (bridgeToolToUser && prev && prev.role === "tool" && m.role === "user") {
			bridged.push({ role: "assistant", content: INTERRUPTED_TEXT });
			changed = true;
		}
		bridged.push(m);
	}

	// 7. system -> assistant bridge.
	if (bridgeSystemToAssistant && bridged.length > 0 && bridged[0].role === "assistant") {
		bridged.unshift({ role: "user", content: RESUMED_TEXT });
		changed = true;
	}

	const messages = [...out, ...bridged];
	if (!changed) return { messages: input as Msg[], changed: false };
	return { messages: clone(messages), changed: true };
}

/** True when the active model is served by LM Studio. */
export function isLmStudioRequest(ctx: any, payload: any): boolean {
	const model = ctx?.model;
	const provider = typeof model?.provider === "string" ? model.provider.toLowerCase() : "";
	if (provider) {
		if (provider === "lmstudio" || provider === "lm-studio" || provider === "lm_studio") return true;
		// Provider known and not LM Studio: only treat as LM Studio if it points at LM Studio's port.
		const base = typeof model?.baseUrl === "string" ? model.baseUrl : "";
		return /lmstudio|:1234(\/|$)/i.test(base) && !/anthropic|openai\.com/i.test(base);
	}
	const base = typeof model?.baseUrl === "string" ? model.baseUrl : "";
	if (/lmstudio|:1234(\/|$)/i.test(base)) return true;
	return false;
}

export default function (pi: ExtensionAPI) {
	pi.on("before_provider_request", (event: any, ctx: any) => {
		try {
			const payload = event?.payload;
			if (!payload || typeof payload !== "object" || !Array.isArray(payload.messages)) return undefined;
			if (!isLmStudioRequest(ctx, payload)) return undefined;
			const result = sanitizeMessages(payload.messages);
			if (!result.changed) return undefined;
			return { ...payload, messages: result.messages };
		} catch {
			return undefined; // never break a request because of the sanitizer
		}
	});
}

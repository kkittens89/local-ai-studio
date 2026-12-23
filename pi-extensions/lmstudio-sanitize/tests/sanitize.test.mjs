import assert from "node:assert/strict";
import ext, { sanitizeMessages, isLmStudioRequest } from "../index.ts";

const S = { role: "system", content: "You are a coding agent." };
const u = (t) => ({ role: "user", content: t });
const a = (t) => ({ role: "assistant", content: t });
const call = (id, text = "reading") => ({ role: "assistant", content: text, tool_calls: [{ id, type: "function", function: { name: "read", arguments: "{}" } }] });
const tool = (id) => ({ role: "tool", tool_call_id: id, content: "ok" });

let passed = 0;
function test(name, fn) { fn(); passed++; console.log("ok -", name); }

// The payload LM Studio actually received for session entries [219..222]
// (pi drops the aborted assistant [220] and folds the system update [221]).
const raw219 = [S, u("check the project"), call("jad2", "Let me check ChessBoard.gd"), tool("jad2"), { role: "user", content: [{ type: "text", text: "continue with step 7" }] }];

test("1. exact [219..222] pattern", () => {
  const sessionLevel = [S, u("check the project"), call("prev"), tool("prev"), call("jad2", "Let me check ChessBoard.gd"), tool("jad2"),
    { role: "assistant", content: "I see the issue - the tween_method calls are using incorrect syntax. Let me fix this:", tool_calls: [{ id: "v618", type: "function", function: { name: "edit", arguments: "{}" } }] },
    { role: "system", content: "" }, u("continue with step 7")];
  const r1 = sanitizeMessages(sessionLevel);
  assert.equal(r1.changed, true);
  assert.deepEqual(r1.messages.map((m) => m.role), ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user"]);
  assert.equal(r1.messages[6].tool_calls, undefined);
  assert.equal(r1.messages[7].content, "continue with step 7");
  const snapshot = JSON.stringify(raw219);
  const r2 = sanitizeMessages(raw219);
  assert.equal(r2.changed, true);
  assert.deepEqual(r2.messages.map((m) => m.role), ["system", "user", "assistant", "tool", "assistant", "user"]);
  assert.deepEqual(r2.messages[4], { role: "assistant", content: "(interrupted)" });
  assert.equal(JSON.stringify(raw219), snapshot, "input not mutated");
});

test("2. multiple leading system messages merged into 1", () => {
  const r = sanitizeMessages([{ role: "system", content: "A" }, { role: "developer", content: "B" }, u("hi")]);
  assert.equal(r.changed, true);
  assert.deepEqual(r.messages, [{ role: "system", content: "A\n\nB" }, u("hi")]);
});

test("3. non-empty mid-chat system folded into user", () => {
  const r = sanitizeMessages([S, u("a"), a("b"), { role: "system", content: "Updated rules" }, u("c")]);
  assert.equal(r.changed, true);
  assert.deepEqual(r.messages, [S, u("a"), a("b"), u("Updated rules\n\nc")]);
  const r2 = sanitizeMessages([S, u("a"), a("b"), { role: "system", content: "" }, u("c")]);
  assert.deepEqual(r2.messages, [S, u("a"), a("b"), u("c")]);
});

test("4. orphaned tool message dropped", () => {
  const r = sanitizeMessages([S, u("a"), a("b"), tool("zz"), u("c")]);
  assert.equal(r.changed, true);
  assert.ok(!r.messages.some((m) => m.role === "tool"));
  assert.deepEqual(r.messages.map((m) => m.role), ["system", "user", "assistant", "user"]);
});

test("5. empty assistant error turns dropped", () => {
  const r = sanitizeMessages([S, u("a"), { role: "assistant", content: [] }, { role: "assistant", content: null }, a("b"), u("c")]);
  assert.equal(r.changed, true);
  assert.deepEqual(r.messages, [S, u("a"), a("b"), u("c")]);
});

test("6. valid conversation returned unchanged", () => {
  const valid = [S, u("a"), call("c1"), tool("c1"), a("done"), u("next")];
  const snap = JSON.stringify(valid);
  const r = sanitizeMessages(valid);
  assert.equal(r.changed, false);
  assert.equal(r.messages, valid);
  assert.equal(JSON.stringify(valid), snap);
});

test("7. consecutive user messages merged", () => {
  const r = sanitizeMessages([S, u("a"), u("b"), a("c")]);
  assert.equal(r.changed, true);
  assert.deepEqual(r.messages, [S, u("a\n\nb"), a("c")]);
});

test("8. consecutive plain assistant messages merged", () => {
  const r = sanitizeMessages([S, u("a"), a("b"), a("c"), u("d")]);
  assert.equal(r.changed, true);
  assert.deepEqual(r.messages, [S, u("a"), a("b\n\nc"), u("d")]);
});

test("8b. system -> assistant bridged with user", () => {
  const r = sanitizeMessages([S, a("hello"), u("x")]);
  assert.deepEqual(r.messages, [S, u("(resumed)"), a("hello"), u("x")]);
});

test("8c. dangling tool_call stripped, assistant text kept", () => {
  const r = sanitizeMessages([S, u("a"), call("d1", "Let me fix"), u("b")]);
  assert.deepEqual(r.messages, [S, u("a"), a("Let me fix"), u("b")]);
  const r2 = sanitizeMessages([S, u("a"), call("d1", ""), u("b")]);
  assert.deepEqual(r2.messages, [S, u("a\n\nb")]);
});

test("8d. parallel tool calls keep only answered ones", () => {
  const two = { role: "assistant", content: null, tool_calls: [{ id: "p1", type: "function", function: { name: "read", arguments: "{}" } }, { id: "p2", type: "function", function: { name: "read", arguments: "{}" } }] };
  const r = sanitizeMessages([S, u("a"), two, tool("p1"), tool("p2"), a("d")]);
  assert.equal(r.changed, false);
  const r2 = sanitizeMessages([S, u("a"), two, tool("p1"), a("d")]);
  assert.equal(r2.messages[2].tool_calls.length, 1);
});

async function hookTests() {
  let handler;
  ext({ on: (name, h) => { if (name === "before_provider_request") handler = h; } });
  assert.equal(typeof handler, "function");
  test("9. before_provider_request skips non-lmstudio providers", () => {
    const payload = { model: "claude", messages: raw219 };
    assert.equal(handler({ type: "before_provider_request", payload }, { model: { provider: "anthropic", baseUrl: "https://api.anthropic.com" } }), undefined);
    assert.equal(handler({ type: "before_provider_request", payload }, { model: { provider: "openai", baseUrl: "https://api.openai.com/v1" } }), undefined);
    assert.equal(handler({ type: "before_provider_request", payload: { model: "x", input: [] } }, { model: { provider: "lmstudio" } }), undefined);
  });
  test("9b. lmstudio: changed payload replaced, unchanged returns undefined, input not mutated", () => {
    const ctx = { model: { provider: "lmstudio", baseUrl: "http://127.0.0.1:1234/v1" } };
    const payload = { model: "devstral", messages: raw219, stream: true };
    const snap = JSON.stringify(payload);
    const res = handler({ type: "before_provider_request", payload }, ctx);
    assert.ok(res && res.stream === true && res.model === "devstral");
    assert.deepEqual(res.messages.map((m) => m.role), ["system", "user", "assistant", "tool", "assistant", "user"]);
    assert.equal(JSON.stringify(payload), snap);
    const valid = { model: "devstral", messages: [S, u("a"), call("c1"), tool("c1"), a("done"), u("n")] };
    assert.equal(handler({ type: "before_provider_request", payload: valid }, ctx), undefined);
    assert.equal(isLmStudioRequest({ model: { provider: "lmstudio" } }, {}), true);
  });
}

await hookTests();
console.log(`${passed} tests passed`);

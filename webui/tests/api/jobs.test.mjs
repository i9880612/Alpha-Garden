import assert from "node:assert/strict";
import test from "node:test";
import { awaitingReceipt, postJson, requestIdentity, runLogState } from "../../src/api/console.ts";

const job = { id: "accepted", request_id: "one", request: { kind: "run" }, status: "running" };
const receipt = { id: job.id, sessionToken: "session" };

test("receipt closes once and eviction cannot reopen a run log", () => {
  const empty = { busy: false, items: [] };
  let pending = awaitingReceipt(receipt, "session", empty);
  assert.ok(runLogState(empty, true, pending.id, job.id).logsOpen);
  const unrelated = { busy: false, items: [{ ...job, id: "other" }] };
  assert.equal(awaitingReceipt(pending, "session", unrelated), receipt);
  const busy = { busy: true, items: [job] };
  pending = awaitingReceipt(pending, "session", busy);
  assert.equal(pending, null);
  assert.equal(runLogState(busy, true, null, job.id).activeJob, job);
  const history = { busy: false, items: Array.from({ length: 20 }, (_, i) =>
    ({ ...job, id: String(i), status: "completed" })) };
  assert.equal(awaitingReceipt(pending, "session", history), null);
  assert.equal(runLogState(history, true, null, job.id).logsOpen, false);
  assert.equal(awaitingReceipt(receipt, "replacement", empty), null);
});

test("only a matching run needing attention retains its log after completion", () => {
  const state = (status, kind) => runLogState(
    { busy: false, items: [{ ...job, status, request: { kind } }] }, true, null, job.id);
  assert.ok(state("failed", "resume").logsOpen);
  assert.ok(state("needs_attention", "run").logsOpen);
  assert.equal(state("failed", "submit").logsOpen, false);
  assert.equal(state("completed", "run").logsOpen, false);
});

test("a failed response is never replayed automatically and a manual retry reuses its key", async t => {
  const original = globalThis.fetch;
  t.after(() => { globalThis.fetch = original; });
  const requests = [];
  globalThis.fetch = async (_, options) => {
    requests.push(options.headers["Idempotency-Key"]);
    throw new TypeError("connection lost");
  };
  const body = JSON.stringify(job.request);
  const attempt = requestIdentity(null, body, null);
  await assert.rejects(postJson("/api/jobs", job.request, "session", attempt.id));
  assert.deepEqual(requests, [attempt.id]);
  assert.equal(requestIdentity(attempt, body, null).id, attempt.id);
  assert.notEqual(requestIdentity(attempt, body, { items: [{ ...job, request_id: attempt.id }] }).id, attempt.id);
  assert.notEqual(requestIdentity(attempt, "different", null).id, attempt.id);
});

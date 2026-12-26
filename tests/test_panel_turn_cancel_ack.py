"""Exercise panel behavior with deterministic Node fixtures."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node needed for panel tests")
def test_panel_turn_cancel_requires_requested_ack_and_refuses_repeat():
    source = Path(__file__).resolve().parents[1] / "ui" / "app.js"
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[1], 'utf8');

const errors = [], calls = [];
const context = vm.createContext({
  cancelRequested: false, busy: false, uncertain: true, pendingRequest: null, sessionId: 'sid',
  els: {cancelTurn: {disabled: false}}, userId: 'dev', setBusy() {},
  addErrorMessage: message => errors.push(message),
  fetch: async (path, options) => {
    calls.push([path, JSON.parse(options.body)]);
    return {status: context.status, json: async () => context.body};
  },
});
vm.runInContext(source.slice(source.indexOf('async function cancelTurn('),
  source.indexOf('// ---- saved session reviews')), context);
(async () => {
  for (const [status, body] of [
    [200, {status: 'requested', detail: 'accepted'}],
    [202, {status: 'finished', detail: 'private body'}],
    [202, {status: 'requested', detail: ' '}],
  ]) {
    Object.assign(context, {status, body});
    await context.cancelTurn();
    assert.equal(context.cancelRequested, false);
    assert.match(errors.at(-1), /not confirmed/);
    assert(!errors.at(-1).includes('private body'));
  }
  context.els.cancelTurn.disabled = true;
  await context.cancelTurn();
  assert.equal(calls.length, 3);
  context.els.cancelTurn.disabled = false;
  Object.assign(context, {status: 202, body: {status:'requested', detail:'accepted'}});
  await context.cancelTurn();
  await context.cancelTurn();
  assert.equal(context.cancelRequested, true);
  assert.match(errors.at(-1), /Cancellation requested/);
  assert.equal(calls.length, 4);
  assert.deepEqual(calls.at(-1), ['/sessions/sid/cancel', {user_id: 'dev'}]);
})().catch(error => { console.error(error); process.exitCode = 1; });

"""
    result = subprocess.run(
        ["node", "-e", script, str(source)], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr

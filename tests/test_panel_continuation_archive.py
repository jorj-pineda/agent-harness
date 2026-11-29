"""Exercise panel behavior with deterministic Node fixtures."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node needed for panel tests")
def test_panel_pins_only_an_owned_archive_with_finalized_turn():
    source = Path(__file__).resolve().parents[1] / "ui" / "app.js"
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[1], 'utf8');

const calls = [];
const context = vm.createContext({
  busy:false, reviewInFlight:false, reviewTarget:{sessionId:'sid'},
  continuationTurnId:'stale', userId:'dev', URLSearchParams, AbortController,
  setTimeout, clearTimeout, setBusy(){},
  els:{continuationAck:{checked:true}, continuationTarget:{}},
  fetch: async (path, options) => {
    calls.push([path, options.method]);
    return {ok:true, json:async () => ({session:context.session})};
  },
});
vm.runInContext(source.slice(source.indexOf('async function prepareContinuation('),
  source.indexOf('function submitContinuation(')), context);
(async () => {
  const turn = {turn_id:'turn', finished_at:'2026-11-29T00:00:00Z'};
  for (const session of [
    {session_id:'sid', user_id:'other', turns:[turn]},
    {session_id:'sid', user_id:'dev', turns:[{...turn, turn_id:42}]},
    {session_id:'sid', user_id:'dev', turns:[{...turn, finished_at:true}]},
  ]) {
    context.session = session;
    await context.prepareContinuation();
    assert.equal(context.continuationTurnId, null);
    assert.equal(context.els.continuationAck.checked, false);
    assert.match(context.els.continuationTarget.textContent, /unavailable/);
  }
  context.session = {session_id:'sid', user_id:'dev', turns:[turn]};
  await context.prepareContinuation();
  assert.equal(context.continuationTurnId, 'turn');
  assert.deepEqual(calls, Array(4).fill(['/sessions/sid?user_id=dev', undefined]));
})().catch(error => { console.error(error); process.exitCode = 1; });

"""
    result = subprocess.run(
        ["node", "-e", script, str(source)], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr

"""Exercise panel behavior with deterministic Node fixtures."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node needed for panel tests")
def test_malformed_final_turn_keeps_intent_for_post_and_stream():
    source = Path(__file__).resolve().parents[1] / "ui" / "app.js"
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[1], 'utf8');

const good = {answer:'ok', completion_status:'completed', verification_status:'passed'};
const invalid = [{}, {...good, completion_status:'unknown'}, {...good, verification_status:null}];
const callbacks = {}, errors = [];
let cleared = 0;
const node = () => ({appendChild(){}, remove(){}});
const context = vm.createContext({
  sessionUsable:true, cancelRequested:false, uncertain:false, URLSearchParams,
  el:node, addSpinner:node, els:{messages:node()}, scrollToBottom(){}, setBusy(){},
  clearPending(){ cleared++; }, renderEnvelope(){}, addTurn(){},
  addErrorMessage: x => errors.push(x),
  fetch: async () => ({ok:true, json:async () => context.body}),
  EventSource: class {
    close(){}
    addEventListener(name, fn){ callbacks[name] = fn; }
  },
});
vm.runInContext(source.slice(source.indexOf('function validTurnCompletion('),
  source.indexOf('async function cancelTurn(')), context);
(async () => {
  for (const body of invalid) {
    context.body = body;
    await context.postTurn({}, false);
    assert.equal(cleared, 0);
    assert.equal(context.sessionUsable, false);
    assert.equal(context.uncertain, true);
    assert.match(errors.at(-1), /unconfirmed/);
  }
  for (const data of ['{broken', JSON.stringify({response:{}})]) {
    context.streamTurn({}, false);
    callbacks.turn_done({data});
    assert.equal(cleared, 0);
    assert.equal(context.sessionUsable, false);
    assert.equal(context.uncertain, true);
  }
  context.body = good;
  await context.postTurn({}, false);
  context.streamTurn({}, false);
  callbacks.turn_done({data:JSON.stringify({response:good})});
  assert.equal(cleared, 2);
  assert.equal(context.uncertain, false);
  assert.equal(context.sessionUsable, true);
})().catch(error => { console.error(error); process.exitCode = 1; });

"""
    result = subprocess.run(
        ["node", "-e", script, str(source)], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr

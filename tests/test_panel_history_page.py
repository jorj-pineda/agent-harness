"""Exercise panel behavior with deterministic Node fixtures."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node needed for panel tests")
def test_panel_history_rejects_entire_invalid_page_before_render():
    source = Path(__file__).resolve().parents[1] / "ui" / "app.js"
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[1], 'utf8');

const record = {run_id:'r1', status:'finished', request:{user_id:'dev', message:'saved'}};
const errors = [], calls = [];
const history = {children:['previous'], replaceChildren(){this.children=[];},
  appendChild(child){this.children.push(child);}};
const context = vm.createContext({
  busy:false, historyOffset:0, userId:'dev', setBusy(){},
  els:{history, nextRuns:{dataset:{more:'yes'}}},
  el: (_, cls, text) => ({cls, text, addEventListener(){}}),
  getRuns: async params => {calls.push(params); return context.records;},
  addErrorMessage: error => errors.push(error),
});
vm.runInContext(source.slice(source.indexOf('async function loadHistory('),
  source.indexOf('async function checkPending(')), context);
(async () => {
  for (const records of [
    [record, {...record, run_id:'other', request:{user_id:'other', message:'foreign'}}],
    [record, record], [record, null], Array.from({length:21}, (_, i) => ({...record,run_id:'r'+i})),
  ]) {
    context.records = records;
    await context.loadHistory();
    assert.deepEqual(history.children, ['previous']);
    assert.equal(context.els.nextRuns.dataset.more, 'yes');
    assert.match(errors.at(-1), /history page is inconsistent/);
  }
  context.records = [record];
  await context.loadHistory();
  assert.equal(history.children[0].title, 'r1');
  assert.equal(context.els.nextRuns.dataset.more, '');
  assert.equal(calls.length, 5);
})().catch(error => { console.error(error); process.exitCode = 1; });

"""
    result = subprocess.run(
        ["node", "-e", script, str(source)], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr

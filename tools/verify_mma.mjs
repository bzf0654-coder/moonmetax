// Offline evidence audit. No dynamic loading, device execution or clock estimates.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const hashPattern = /^[a-f0-9]{64}$/;

function gate(window, n) {
  assert.equal(window.legs.map(l => l.label).join(''), 'CXXC');
  const [a, b, c, d] = window.legs.map(l => {
    const t = l.samples.map(r => r.synchronized_call_us);
    assert.equal(t.length, n);
    assert.ok(t.every(x => Number.isFinite(x) && x > 0));
    if (n === 5) return t.reduce((a, b) => a + b) / 5;
    t.sort((x, y) => x - y);
    return (t[9] + t[10]) / 2;
  });
  const C = (a + d) / 2;
  return C - (b + c) / 2 > Math.max(Math.abs(a - d), Math.abs(b - c)) && Math.max(b, c) < C;
}

export function verifyMma({suite, modelPath, auditPath, history, n1, roof}) {
  const timings = history('c500_mma_timings');
  const tasks = history('c500_mma_tasks');
  const model = history('c500_mma_model');
  const rows = new Map(timings.results.map(r => [r.artifact, r]));
  const flop = 2 * 2048 ** 3;
  assert.equal(rows.size, 177);
  assert.equal(timings.results.length, rows.size);
  assert.equal(tasks.records.length, rows.size);
  for (const file of [timings, tasks]) {
    assert.equal(file.baseline, 'artifact:' + n1.source + ':' + n1.key);
    assert.equal(file.execution_mode, 'captured_graph_both');
    assert.equal(file.layout, 'contiguous');
    assert.deepEqual(file.shape, [2048, 2048, 2048]);
    assert.equal(file.anchor.matrix_tflops, roof.matrix_tflops);
    assert.equal(file.anchor.threshold_fraction, 0.9);
    assert.equal(file.threshold_us, flop / 1e6 / roof.matrix_tflops / 0.9);
  }
  assert.deepEqual(tasks.profile, {prepare:5, load_seconds:2, events:160});
  const passed = [];
  const ids = new Set();
  for (const task of tasks.records) {
    assert.ok(!ids.has(task.id));
    ids.add(task.id);
    const row = rows.get(task.id);
    assert.ok(row);
    assert.equal(row.snapshots.x, n1.x);
    assert.equal(row.snapshots.y, n1.y);
    assert.equal(row.snapshots.C, n1.output);
    assert.match(row.snapshots.X, hashPattern);
    assert.equal(row.precision_after_timing, 'passed_3_repeats');
    assert.deepEqual(task.checks.map(r => [r.strided, r.stable_runs]), [[false,3], [true,3]]);
    for (const field of ['binary_sha256','device_sha256','cpp_sha256','wrapper_sha256','runtime_sha256','trace_sha256']) {
      assert.match(task[field], hashPattern);
    }
    const times = [...task.task_us].sort((a,b) => a-b);
    assert.equal(times.length, 160);
    assert.ok(times.every(t => Number.isFinite(t) && t > 0));
    assert.equal(task.median_us, (times[79] + times[80]) / 2);
    assert.equal(task.tflops, flop / task.median_us / 1e6);
    const windows = [5,20].map(n => gate(row.windows[n], n));
    assert.equal(row.both_windows_pass, windows.every(Boolean), task.id);
    if (row.both_windows_pass) passed.push(task);
  }
  assert.equal(tasks.stopped.length, 34);
  for (const row of tasks.stopped) {
    assert.ok(!ids.has(row.id) && row.reason && !rows.has(row.id));
    ids.add(row.id);
  }
  assert.equal(passed.length, 128);
  const best = passed.sort((a,b) => a.median_us - b.median_us)[0];
  assert.equal(best.id, tasks.approved_fastest);
  assert.equal(best.id, model.prototype);
  assert.equal(best.median_us, (87.62 + 87.621) / 2);
  assert.ok(best.median_us > tasks.threshold_us);
  assert.equal(rows.get('AK5').both_windows_pass, false);
  assert.equal(model.device_launched, false);
  const cases = read(join(suite, 'suite.json'));
  assert.equal(cases.length, 11);
  assert.equal(model.compile.length, cases.length);
  assert.equal(model.cpu.length, 7);
  const cpu = new Map(model.cpu.map(r => [r.kernel,r]));
  for (const [index, [name,m,n,k,enabled]] of cases.entries()) {
    const compiled = model.compile[index];
    const path = join(suite, name);
    const manifest = read(join(path,'manifest.json'));
    const cpp = join(path,'kernel.cpp');
    assert.equal(manifest.native.enabled, enabled);
    assert.equal(compiled.name, name);
    assert.equal(compiled.verified, true);
    assert.equal(compiled.native, enabled);
    assert.equal(existsSync(cpp), enabled);
    assert.equal(cpu.has(name), enabled);
    if (!enabled) continue;
    assert.equal(digest(readFileSync(cpp)), compiled.source);
    assert.equal(manifest.native.source_sha256, compiled.source);
    assert.ok(compiled.active_blocks >= 1);
    assert.match(compiled.sha, hashPattern);
    assert.deepEqual(cpu.get(name).shape, [m,n,k]);
    assert.equal(cpu.get(name).passed, true);
  }
  // Only the occupancy query was added to the historical prototype.
  const emitted = readFileSync(join(suite,'large_matmul','kernel.cpp'), 'utf8');
  const split = emitted.indexOf('\nextern "C" int resident_blocks()');
  assert.ok(split > 0);
  assert.equal(digest(emitted.slice(0,split)), best.cpp_sha256);
  assert.equal(digest(readFileSync(modelPath)), model.model_source_sha256);
  assert.equal(model.crosscheck.file, model.model_source_sha256);
  assert.equal(model.crosscheck.vs_serial.mismatch, 0);
  assert.equal(model.crosscheck.vs_old_device.errors, 0);
  const main = cpu.get('large_matmul');
  assert.equal(main.left, n1.x);
  assert.equal(main.right, n1.y);
  assert.equal(main.model, model.crosscheck.model);
  assert.equal(main.model, model.crosscheck.reference);
  const shared = model.publication;
  assert.equal(digest(readFileSync(auditPath)), shared.main.file);
  assert.equal(shared.main.model, main.model);
  assert.equal(shared.main.vs_serial.mismatch, 0);
  assert.equal(shared.main.passed, true);
  assert.deepEqual(shared.edges.map(r => r.name), model.cpu.slice(1).map(r => r.kernel));
  assert.ok(shared.edges.every(r => r.passed && r.model === r.reference && r.code === shared.main.file));
  assert.deepEqual(shared.controls.map(r => r.stderr.trim()), [
    'model invariant failed: duplicate shared producer',
    'model invariant failed: read before publication',
    'model invariant failed: shared bounds or alignment',
  ]);
  assert.ok(shared.controls.every(r => r.passed && r.status !== 0));
  assert.deepEqual(model.controls.map(c => c.fault), ['wrong_byte','missing_store','wrong_page']);
  for (const row of model.controls) {
    const positive = cpu.get(row.kernel);
    for (const key of ['left','right','reference']) assert.equal(row[key], positive[key]);
    assert.equal(row.passed, false);
    if (row.fault === 'missing_store') assert.match(row.stderr, /missing output/);
    else assert.ok(row.status === 0 && row.diff_elements > 0);
  }
  return {
    measured:rows.size, passed:passed.length, stopped:tasks.stopped.length,
    device_tasks:rows.size * tasks.profile.events, prototype:best.id,
    median_us:best.median_us, anchor_fraction:best.tflops / roof.matrix_tflops,
    threshold_us:tasks.threshold_us, emitted_device_validation:'pending',
  };
}

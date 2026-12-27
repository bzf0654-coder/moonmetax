#!/usr/bin/env node
// Recompute the archived *prototypes* in MoonBit. No GPU access or timing here.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const args = process.argv.slice(2);
if (args.length && (args.length !== 1 || args[0] !== '--all')) {
  throw new Error('Usage: node tools/attainment.mjs [--all]');
}
const read = file => readFileSync(new URL('../' + file, import.meta.url), 'utf8');
function invoke(command, input) {
  const result = spawnSync(process.execPath, command, { cwd:root, input, encoding:'utf8', maxBuffer:16*1024*1024 });
  if (result.status !== 0) throw result.error ?? Error(result.stderr || 'Build with moon build --target js --release first');
  const value = JSON.parse(result.stdout);
  assert.equal(value.ok, true, JSON.stringify(value.error));
  return value;
}
function median(values, n) {
  assert.equal(values.length, n);
  assert.ok(values.every(v => Number.isFinite(v) && v > 0));
  const sorted = [...values].sort((a,b) => a - b);
  return (sorted[Math.floor((n-1)/2)] + sorted[Math.floor(n/2)]) / 2;
}
function near(a,b,id) {
  assert.ok(Number.isFinite(a) && Math.abs(a-b) <= 1e-11 * Math.max(1,Math.abs(b)), id + ': ' + a + ' vs ' + b);
}
const spec = read('benchmarks/c500_mma.json');
const tasks = JSON.parse(read('validation/c500_mma_tasks.json'));
const timings = JSON.parse(read('validation/c500_mma_timings.json'));
const profile = JSON.parse(read('profiles/c500_bf16.json'));
const anchors = JSON.parse(read('validation/c500_tasks.json'));
for (const key of ['target','compute_units','warp_size','seed','sdk','shape','dtype','baseline','execution_mode','layout','anchor']) {
  assert.deepEqual(tasks[key], timings[key], key);
}
const {device,compute_units,warp_size,maca,torch,triton,seed} = anchors.environment;
assert.deepEqual([device,compute_units,warp_size,seed],['MetaX C500',tasks.compute_units,tasks.warp_size,tasks.seed]);
assert.equal(tasks.sdk, 'MACA ' + maca + ' / PyTorch ' + torch + ' / Triton ' + triton);
assert.deepEqual([tasks.layout,tasks.execution_mode,tasks.dtype],['contiguous','captured_graph_both','bf16']);
const gemm = anchors.records.find(r => r.name === tasks.anchor.name);
const copy = anchors.records.find(r => r.name === 'copy_1024');
assert.equal(gemm.name,'bf16_8192');
assert.equal(gemm.flops,2 * 8192 ** 3);
assert.equal(copy.known_total_bytes,2 * 1024 ** 3);
near(gemm.flops / median(gemm.task_us,160) / 1e6, profile.matrix_tflops,'GEMM anchor');
near(copy.known_total_bytes / median(copy.task_us,40) / 1000, profile.bandwidth_gbs,'copy anchor');
assert.equal(tasks.anchor.matrix_tflops,profile.matrix_tflops);
assert.equal(tasks.profile.events,160);
assert.equal(tasks.anchor.threshold_fraction,0.9);
assert.equal(tasks.records.length,177);
assert.equal(tasks.stopped.length,34);
const task_runs = {
  metric:'device_task_us', kind:'matmul', target:tasks.target, compute_units:tasks.compute_units,
  dtype:tasks.dtype, shape:tasks.shape, samples_per_record:tasks.profile.events,
  target_fraction:tasks.anchor.threshold_fraction,
  records:tasks.records.map(({id,task_us}) => ({id,task_us})),
};
// Use the same stdin protocol as the CLI so all 28,320 durations are analyzed
// in one MoonBit process without a platform command-line length dependency.
const analysis = invoke(['tools/compiler_host.mjs','_build/js/release/build/cmd/main/main.js','--analyze'],
  JSON.stringify([spec, JSON.stringify({...profile,task_runs})]));
const paired = invoke(['bin/moonmetax.mjs','replay','validation/c500_mma_timings.json']);
assert.equal(paired.samples,17700);
assert.equal(paired.measured,177);
const {records} = analysis.attainment;
assert.equal(Object.keys(records).length,177);
const flops = 2 * 2048 ** 3, bytes = 6 * 2048 ** 2;
assert.equal(analysis.matrix_flops,flops);
assert.equal(analysis.min_bytes,bytes);
const roof = Math.max(flops / profile.matrix_tflops / 1e6, bytes / profile.bandwidth_gbs / 1000);
near(analysis.roof_us,roof,'logical roof');
const all = tasks.records.map(task => {
  const {id} = task;
  const result = records[id];
  const calls = paired.results[id];
  const time = median(task.task_us,160);
  const threshold = roof / task_runs.target_fraction;
  near(result.median_us,time,id);
  near(result.effective_tflops,flops / time / 1e6,id);
  near(result.minimum_io_gbs,bytes / time / 1000,id);
  near(result.compute_fraction,flops / time / 1e6 / profile.matrix_tflops,id);
  near(result.minimum_io_fraction,bytes / time / 1000 / profile.bandwidth_gbs,id);
  near(result.roof_fraction,roof / time,id);
  near(result.target_task_us,threshold,id);
  near(result.required_reduction_us,Math.max(0,time-threshold),id);
  assert.equal(result.samples,160);
  assert.equal(result.meets_target,time <= threshold);
  assert.equal(result.above_reference,time < roof);
  const first5 = calls.first5.synchronized_call_us;
  const first20 = calls.first20.synchronized_call_us;
  assert.equal(calls.both_windows_pass, first5.passes_drift && first20.passes_drift);
  return {id,...result,first5,first20,both_windows_pass:calls.both_windows_pass};
});
const eligible = all.filter(r => r.both_windows_pass).sort((a,b) => a.median_us-b.median_us);
assert.equal(eligible.length,128);
assert.equal(eligible[0].id,tasks.approved_fastest);
assert.equal(eligible[0].id,'AK8');
const excluded = all.find(r => r.id === 'AK5');
assert.equal(excluded.first5.passes_drift,false);
assert.ok(excluded.median_us < eligible[0].median_us);
const summary = {
  scope:'C500 2048^3 contiguous BF16 historical prototypes only',
  anchors:profile, logical_roof_us:analysis.roof_us,
  measured:all.length, stopped:tasks.stopped.length, passed_both_windows:eligible.length,
  passed_both_and_target:eligible.filter(r => r.meets_target).length,
  independent_tasks:all.length*task_runs.samples_per_record, synchronized_calls:paired.samples,
  best_passing:eligible[0], faster_but_excluded:excluded, generated_kernel_status:'pending',
};
console.log(JSON.stringify(args.length ? {...summary,records:all} : summary, null, 2));

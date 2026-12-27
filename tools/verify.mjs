#!/usr/bin/env node
// CPU-only review entry point. No GPU packages, credentials or device access.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { verifyMma } from './verify_mma.mjs';
import { verifyPanel } from './verify_panel.mjs';
import { verifyPipeline } from './verify_pipeline.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
if (args.length && (args.length !== 2 || args[0] !== '--python')) {
  console.error('Usage: node tools/verify.mjs [--python PATH_TO_PYTHON]');
  process.exit(2);
}
const python = args[1] || process.env.MOONMETAX_PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const review = join(root, '.moonmetax', 'review');
mkdirSync(review, { recursive: true });
const run = mkdtempSync(join(review, 'run-'));
const report = { scope: 'cpu-only', passed: false, node: process.version, steps: [], artifacts: [] };
const sha = content => createHash('sha256').update(content).digest('hex');

function command(name, executable, argv) {
  const start = performance.now();
  const result = spawnSync(executable, argv, {
    cwd: root, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
  });
  const log = `${String(report.steps.length + 1).padStart(2, '0')}-${name}.log`;
  writeFileSync(join(run, log), `${result.stdout || ''}${result.stderr || ''}${result.error || ''}`);
  report.steps.push({ name, status: result.status, milliseconds: performance.now() - start, log });
  if (result.error || result.status !== 0) {
    throw new Error(`${name} failed: ${result.error || result.stderr || result.stdout}. See ${join(run, log)}`);
  }
  console.log(`PASS ${name}`);
  return result.stdout.trim();
}

try {
  if (existsSync(join(root,'.git'))) {
    const git = spawnSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8'});
    if (git.status === 0) report.commit = git.stdout.trim();
  }
  report.moon = command('moon-version', 'moon', ['version', '--all']);
  report.python = command('python-version', python, ['--version']);
  command('format', 'moon', ['fmt', '--check']);
  const targets = 'js,wasm,wasm-gc';
  command('check', 'moon', ['check', '--target', 'all', '--deny-warn']);
  command('moon-tests', 'moon', ['test', '--target', targets, '--deny-warn']);
  command('release-build', 'moon', ['build', '--target', targets, '--release', '--deny-warn']);
  const demo = JSON.parse(command('demo', 'moon', ['run', 'examples/demo', '--target', 'wasm-gc']));
  assert.deepEqual(demo, {
    mode:'persistent', active_groups:2, active_tiles:2, task_bound:4, last_group:2,
    min_bytes:60, matrix_flops:16, cpu_reference:[0.73046875,-0.5390625],
    generated_dot:true, device_validation:'pending',
  });
  command('packaged-consumer', process.execPath, ['tools/consumer.mjs', python]);
  command('cli-tests', process.execPath, ['--test', 'tests/cli.test.mjs']);
  command('adapter-tests', python, ['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py']);
  const output = join(run, 'examples');
  command('compile-examples', process.execPath, ['tools/build_examples.mjs', output]);
  const history = name => JSON.parse(readFileSync(join(root,'validation',name + '.json'),'utf8'));
  const frozen = history('c550_contracts');
  const results = history('c550').results;
  const examples = readdirSync(join(root, 'examples')).filter(f => f.endsWith('.json')).sort();
  const names = examples.map(file => file.slice(0,-5));
  assert.equal(names.length,13);
  assert.deepEqual(Object.keys(frozen).sort(),names);
  assert.deepEqual(results.map(r => r.directory.split('/').pop()).sort(),names);
  for (const example of examples) {
    const name = example.slice(0, -5);
    const artifact = join(output, name);
    const manifest = JSON.parse(readFileSync(join(artifact, 'manifest.json'), 'utf8'));
    assert.equal(manifest.ok, true, name);
    assert.equal(manifest.device_validation, 'pending', name);
    assert.equal(manifest.source_sha256, sha(readFileSync(join(artifact, 'kernel.py'))), name);
    const {specification, shape, target, dtype, warp_size, compute_units, source_sha256,
      schedule:{mode,block_m,block_n,block_k,num_warps,num_stages}} = manifest;
    const actual = {specification, shape, target, dtype, warp_size, compute_units,
      source_sha256, mode, block_m, block_n, block_k, num_warps, num_stages};
    if (manifest.kind.startsWith('grouped_')) actual.task_bound = manifest.task_bound;
    assert.deepEqual(actual, frozen[name], 'Historical C550 contract mismatch: ' + name);
    const record = results.find(r => r.directory.split('/').pop() === name);
    assert.equal(record.passed, true, name);
    assert.equal(record.source_sha256, source_sha256, name);
    assert.deepEqual(record.checks.map(c => [c.strided, c.stable_runs]), [[false,3],[true,3]], name);
    const resources = record.compiled_resources;
    assert.equal(resources.device_launch, shape.m > 0, name);
    if (shape.m > 0) {
      assert.equal(resources.backend,'maca',name);
      assert.match(resources.binary_sha256,/^[a-f0-9]{64}$/,name);
    }
    report.artifacts.push({ name, source_sha256: manifest.source_sha256 });
  }
  report.historical_replay = {};
  for (const [suite, expected] of Object.entries({
    eager_timings:12, throughput_timings:6, gemm_tiling_timings:6, index_width_timings:1,
    c500_timings:11, c500_step2:4, c500_layout_timings:19, c500_optimization_timings:18,
    c500_mma_timings:177,
  })) {
    const audit = JSON.parse(command('replay-' + suite, process.execPath,
      ['bin/moonmetax.mjs','replay','validation/' + suite + '.json']));
    assert.equal(audit.measured, expected);
    assert.equal(audit.samples, expected * 100);
    report.historical_replay[suite] = { samples:audit.samples, measured:audit.measured };
    if (suite === 'eager_timings') {
      assert.deepEqual(Object.keys(audit.results).sort(),names);
      assert.equal(audit.results.empty_grouped.status,'empty_no_work');
      const oldSources = history(suite).results.filter(r => r.status === 'measured' &&
        r.source_sha256 !== frozen[r.artifact].source_sha256).map(r => r.artifact).sort();
      assert.deepEqual(oldSources, ['fp16_matmul','matmul']);
      report.historical_replay[suite].earlier_kernel_sources = oldSources;
    }
  }
  const c500 = history('c500');
  assert.deepEqual(c500.suite.map(r => r.directory), names.map(name => 'suite/' + name));
  const inputs500 = join(run, 'c500-inputs');
  const suite500 = join(run, 'c500-suite');
  mkdirSync(inputs500);
  for (const example of examples) {
    const spec = JSON.parse(readFileSync(join(root, 'examples', example), 'utf8'));
    writeFileSync(join(inputs500, example), JSON.stringify({...spec, device:{name:'metax-c500'}}));
  }
  command('compile-c500-suite', process.execPath, ['tools/build_examples.mjs', suite500, inputs500]);
  for (const record of c500.suite) {
    const name = record.directory.split('/').pop();
    const dir = join(suite500, name);
    const manifest = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'));
    assert.equal(manifest.target, 'metax-c500');
    assert.equal(manifest.implementation, 'generated_triton');
    assert.equal(record.source_sha256, sha(readFileSync(join(dir, 'kernel.py'))), name);
    assert.equal(record.passed, true, name);
    assert.equal(record.compiled_resources.device_launch, manifest.shape.m > 0, name);
    assert.deepEqual(record.checks.map(c => [c.strided,c.stable_runs]), [[false,3],[true,3]]);
  }
  const builds = join(run, 'c500-benchmarks');
  command('compile-c500-benchmarks', process.execPath, ['tools/build_examples.mjs', builds, 'benchmarks/c500']);
  const dense = history('c500_timings').results;
  const step2 = history('c500_step2').results;
  for (const [name, rows, id] of [
    ['large_matmul',dense,'base_graph'], ['large_matmul_native',dense,'N1'],
    ['large_matmul_step2',step2,'S2'],
  ]) {
    const dir = join(builds, name);
    const manifest = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'));
    const record = rows.find(r => r.artifact === id);
    assert.deepEqual(manifest.specification, record.specification);
    assert.equal(sha(readFileSync(join(dir,'kernel.py'))), record.source_sha256);
    assert.equal(manifest.schedule.num_warps, id === 'S2' ? 8 : 4);
    assert.equal(manifest.implementation, id === 'N1' ? 'maca_torch_mm' : 'generated_triton');
  }
  assert.equal(c500.native.length, 3);
  const layout = history('c500_layout_timings');
  const spans = history('c500_layout_tasks');
  assert.deepEqual(layout.stopped.map(r => r.artifact), ['P3']);
  assert.equal(spans.checks.length, 6);
  for (const check of spans.checks) {
    assert.equal(check.passed, true);
    assert.deepEqual(check.checks.map(c => [c.strided, c.stable_runs]), [[false,3],[true,3]]);
    if (check.checks[1].route === 'maca_pack_mm') {
      assert.equal(check.packed_replay_updates, 2);
      assert.equal(check.mixed_stride_checks, 2);
      assert.equal(check.checks[0].route, 'maca_torch_mm');
      const res = check.checks[1].resources;
      assert.equal(res.binary_sha256, null);
      assert.match(res.pack_binary_sha256, /^[a-f0-9]{64}$/);
    }
  }
  for (const [name, prefix, route] of [
    ['large_matmul_transposed_loads','single','generated_triton'],
    ['large_matmul_packed','K1','maca_pack_mm'],
  ]) {
    const dir = join(builds, name);
    const m = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'));
    const check = spans.checks.find(r => r.directory === prefix + '/large_matmul');
    assert.equal(check.source_sha256, sha(readFileSync(join(dir, 'kernel.py'))));
    assert.equal(check.checks[1].route, route);
    if (prefix === 'K1') {
      assert.equal(m.pack.workspace_bytes, 16 * 1024 * 1024);
      assert.equal(check.checks[1].resources.workspace_bytes, m.pack.workspace_bytes);
    }
    for (const suffix of prefix === 'K1' ? ['-S2','-torch','-eager',''] : ['-S2','-torch']) {
      const r = layout.results.find(row => row.artifact === prefix + suffix);
      assert.deepEqual(r.specification, m.specification);
      assert.equal(r.source_sha256, check.source_sha256);
      assert.equal(r.layout, 'strided_step2');
      assert.equal(r.route, route);
      assert.equal(r.execution_mode, suffix === '-eager' ? 'eager_both' : 'captured_graph_both');
    }
  }
  const widths = { anchor:1, dense:1, single:1, packed:2, torch:3 };
  assert.deepEqual(spans.records.map(r => r.key), Object.keys(widths));
  for (const r of spans.records) {
    const width = widths[r.key];
    assert.equal(r.calls, 160);
    assert.equal(r.count, r.calls * width);
    assert.equal(r.order.length, width);
    assert.equal(r.streams.length, 1);
    assert.equal(r.parts_us.length, r.calls);
    assert.equal(r.span_us.length, r.calls);
    for (const [i, parts] of r.parts_us.entries()) {
      assert.equal(parts.length, width);
      assert(parts.every(t => Number.isFinite(t) && t > 0));
      assert(Number.isFinite(r.span_us[i]) && r.span_us[i] >= Math.max(...parts));
    }
    const sorted = [...r.span_us].sort((a,b) => a-b);
    assert.equal((sorted[79] + sorted[80]) / 2, r.median);
    assert.equal(r.tflops, 2 * (r.key === 'anchor' ? 8192 : 2048) ** 3 / r.median / 1e6);
  }
  assert.equal(spans.records.find(r => r.key === 'packed').order[0], 'pack_pair');
  const optimization = history('c500_optimization_timings');
  const evidence = history('c500_optimization_tasks');
  const corrections = history('c500_snapshot_corrections');
  const rechecks = new Map(corrections.confirmations.map(r => [r.id, r]));
  assert.equal(rechecks.size, 27);
  assert.equal(corrections.checks.length, 25);
  const suites = { c500_timings:dense, c500_step2:step2, c500_layout_timings:layout.results,
    c500_optimization_timings:optimization.results };
  for (const item of corrections.checks) {
    const row = suites[item.suite].find(r => r.artifact === item.artifact);
    const C = rechecks.get(item.control), X = rechecks.get(item.artifact);
    assert.equal(row.baseline, `artifact:${C.source}:${C.key}`);
    assert.equal(row.source_sha256, X.source);
    assert.equal(row.snapshots.C, C.output);
    assert.equal(row.snapshots.X, C.output);
    assert.equal(item.changed_digest, X.output !== row.snapshots.X);
    for (const [label, check] of [['C',C], ['X',X]]) {
      assert.equal(check.cpu, 'passed');
      assert.equal(check.stable_runs, 3);
      assert.match(check.output, /^[a-f0-9]{64}$/);
      for (const name of ['x', 'y']) assert.equal(check[name], row.snapshots[name]);
      for (const name of ['binary_sha256', 'pack_binary_sha256']) {
        assert.equal(check.resources[name] ?? null, row.compiled[label][name] ?? null);
      }
    }
  }
  assert.deepEqual(corrections.checks.filter(i => i.changed_digest).map(i => i.artifact),
    ['N1', 'K1', 'D1f', 'D2f']);
  assert.deepEqual(optimization.stopped.map(r => r.artifact), ['D1','D2','U5','U6']);
  assert.equal(evidence.tests.length, 16);
  assert.equal(evidence.checks.length, 16);
  for (const record of [...evidence.tests, ...evidence.checks]) {
    assert.deepEqual(record.checks.map(c => [c.strided,c.stable_runs]), [[false,3],[true,3]]);
  }
  assert.ok(evidence.tests.every(r => r.passed));
  assert.deepEqual(evidence.tests.filter(r => r.checks[1].route === 'maca_pack_mm')
    .map(r => [r.packed_dispatch_checks, r.packed_replay_updates, r.mixed_stride_checks]),
    [[6,2,2], [6,2,2]]);
  assert.equal(evidence.dense.length, 8);
  assert.equal(evidence.packed.length, 5);
  for (const r of [...evidence.dense, ...evidence.packed]) {
    const times = [...(r.task_us ?? r.span_us)].sort((a,b) => a-b);
    assert.equal(times.length, 160);
    assert.ok(times.every(v => Number.isFinite(v) && v > 0));
    const median = (times[79] + times[80]) / 2;
    assert.equal(r.median_us ?? r.median, median);
    assert.equal(r.tflops, 2 * 2048 ** 3 / median / 1e6);
    if (r.parts_us) {
      assert.equal(r.count, 320);
      assert.equal(r.streams.length, 1);
      assert.equal(r.order[0], 'pack_pair');
      assert.equal(r.parts_us.length, 160);
      assert.ok(r.parts_us.every((pair,i) => pair.length === 2 &&
        pair.every(v => v > 0 && v <= r.span_us[i])));
    }
  }
  const packed = rechecks.get('K1');
  const winner = optimization.results.find(r => r.artifact === 'U6f');
  assert.equal(winner.baseline_runtime_sha256, packed.runtime);
  assert.equal(winner.compiled.X.pack_binary_sha256, packed.resources.pack_binary_sha256);
  // U6f predates the native compiler backend. Replay its precise runtime.
  assert.equal(winner.runtime_sha256, sha(readFileSync(join(root, 'validation/c500_u6f_runtime.py.txt'))));
  const wins = [];
  for (const row of optimization.results) {
    const passes = [5,20].every(n => {
      const [a,b,c,d] = row.windows[n].legs.map(leg => {
        const times = leg.samples.map(s => s.synchronized_call_us).sort((x,y) => x-y);
        return n === 5 ? times.reduce((sum,t) => sum + t, 0) / 5 : (times[9] + times[10]) / 2;
      });
      const C = (a+d)/2, X = (b+c)/2;
      return C-X > Math.max(Math.abs(a-d),Math.abs(b-c)) && Math.max(b,c) < C;
    });
    if (passes) wins.push(row.artifact);
    if (row.artifact.startsWith('U6f')) {
      assert.equal(row.runtime_sha256, winner.runtime_sha256);
      assert.equal(row.source_sha256, packed.source);
      assert.deepEqual(row.snapshots, {x:packed.x, y:packed.y, C:packed.output, X:packed.output});
    }
  }
  assert.deepEqual(wins, ['U6f','U6f-torch-eager','U6f-torch-graph']);
  for (const record of c500.native) {
    assert.equal(record.passed, true);
    assert.equal(record.source_sha256, dense.find(r => r.artifact === 'N1').source_sha256);
    const routes = record.directory === 'extra/empty' ? [null,null] : ['maca_torch_mm','generated_triton'];
    assert.deepEqual(record.checks.map(c => c.route), routes);
    assert.ok(record.checks.every(c => c.stable_runs === 3));
  }
  const tasks = history('c500_tasks').records;
  assert.equal(tasks.length, 15);
  for (const r of tasks) {
    assert.equal(r.kernel_count, r.profile_calls);
    assert.equal(r.kernels.length, 1);
    const t = [...r.task_us].sort((a,b) => a-b);
    assert.equal(t.length, r.profile_calls);
    assert.ok(t.every(x => Number.isFinite(x) && x > 0));
    assert.equal((t[t.length/2-1]+t[t.length/2])/2, r.median_us);
    if (r.flops) assert.equal(r.tflops, r.flops / r.median_us / 1e6);
    if (r.bytes) assert.equal(r.GBps, r.bytes / r.median_us / 1000);
  }
  const model = JSON.parse(command('c500-roof', process.execPath, ['bin/moonmetax.mjs','analyze',
    'benchmarks/c500/large_matmul.json', 'profiles/c500_bf16.json']));
  assert.equal(model.matrix_tflops, Math.max(...tasks.filter(r => r.name.startsWith('bf16_')).map(r => r.tflops)));
  assert.equal(model.bandwidth_gbs, Math.max(...tasks.filter(r => r.mode === 'copy').map(r => r.GBps)));
  assert.equal(model.roof_us, Math.max(model.compute_us, model.memory_us));
  report.c500 = { examples:c500.suite.length, task_samples:tasks.reduce((n,r)=>n+r.task_us.length,0), roof_us:model.roof_us };
  const suite = join(run, 'mma-suite');
  const modelPath = join(run, 'mma-model.cpp');
  const auditPath = join(run, 'mma-publication.cpp');
  command('compile-mma-suite', process.execPath, ['tools/build_mma_suite.mjs', suite]);
  command('emit-mma-model', process.execPath, ['tools/mma_model/emit.mjs', suite, modelPath]);
  command('audit-mma-model', process.execPath, ['tools/mma_model/audit.mjs', modelPath, auditPath]);
  report.c500.mma = verifyMma({suite, modelPath, auditPath, history, n1:rechecks.get('N1'), roof:model});
  const attainment = JSON.parse(command('attainment', process.execPath, ['tools/attainment.mjs','--all']));
  assert.equal(attainment.records.length,report.c500.mma.measured);
  assert.equal(attainment.passed_both_windows,report.c500.mma.passed);
  assert.equal(attainment.best_passing.id,report.c500.mma.prototype);
  assert.equal(attainment.passed_both_and_target,0);
  delete attainment.records; // full results retained in the step log
  report.c500.attainment = attainment;
  report.c500.panel_layout = verifyPanel({command, root, run, suite, auditPath, history});
  report.c500.pipelines = verifyPipeline({command, run, history});
  const packedSuite = join(run, 'packed-mma-suite');
  command('compile-packed-mma', process.execPath, ['tools/build_mma_suite.mjs', packedSuite, '--pack']);
  report.c500.packed_panel = JSON.parse(command('audit-packing', python,
    ['-B', 'tools/mma_model/check_pack.py', packedSuite]));
  assert.deepEqual(report.c500.packed_panel,
    {layouts:18, empty:1, faults_rejected:6, device_launch:false});
  for (const [name,,,,enabled] of JSON.parse(readFileSync(join(suite,'suite.json')))) {
    if (enabled) assert.deepEqual(readFileSync(join(packedSuite,name,'kernel.cpp')),
      readFileSync(join(suite,name,'kernel.cpp')), name);
  }
  const panel = JSON.parse(readFileSync(join(packedSuite,'large_matmul','manifest.json')));
  const chain = history('c500_packed_panel');
  const checked = history('c500_mma_model').publication.main;
  assert.equal(chain.device_launch, false);
  assert.deepEqual(chain.primary_shape, [2048,2048,2048]);
  assert.deepEqual(chain.input, [winner.snapshots.x, winner.snapshots.y]);
  assert.equal(chain.diagnostic_old.sha, winner.snapshots.X);
  assert.equal(chain.diagnostic_old.excess, 0);
  assert.equal(chain.pack, winner.source_sha256);
  assert.equal(chain.pack, panel.source_sha256);
  assert.equal(chain.matrix, panel.native.source_sha256);
  assert.equal(chain.model_code, sha(readFileSync(auditPath)));
  assert.equal(chain.model, checked.sha);
  assert.equal(chain.input_bytes, panel.pack.workspace_bytes);
  assert.equal(chain.candidate, chain.reference);
  assert.ok(chain.exact_cpu && chain.passed);
  for (const digest of [chain.reference,chain.reference_binary,chain.packed_sha256])
    assert.match(digest, /^[a-f0-9]{64}$/);
  const combined = JSON.parse(command('packed-cost', process.execPath, ['bin/moonmetax.mjs',
    'analyze','benchmarks/c500_pack_mma.json','profiles/c500_bf16.json']));
  const step = combined.both_step2;
  assert.equal(step.launches, 2);
  assert.equal(step.workspace_bytes, chain.input_bytes);
  assert.equal(step.pack_logical_bytes, 2 * step.workspace_bytes);
  assert.equal(step.panel_logical_bytes, combined.min_bytes);
  assert.equal(step.combined_logical_bytes, 56 * 1024 * 1024);
  assert.equal(step.serialized_reference_us, combined.roof_us + step.pack_transfer_us);
  report.documentation = JSON.parse(command('documentation',process.execPath,['tools/check-docs.mjs']));
  command('python-syntax', python, ['-m', 'compileall', '-q', 'runtime', 'tools', 'tests', output, suite500, builds]);
  report.passed = true;
  console.log(`PASS ${report.artifacts.length} generated artifacts with matching source hashes`);
  console.log('PASS historical C550 contracts and 2500 archived timing samples');
  report.c500.layout_calls = spans.records.reduce((n,r) => n + r.calls, 0);
  report.c500.layout_kernels = spans.records.reduce((n,r) => n + r.count, 0);
  console.log('PASS historical C500 contracts, 5200 timing samples, ' + report.c500.task_samples +
    ' prior device tasks and ' + report.c500.layout_calls + ' additional device spans');
  console.log('PASS C500 snapshot corrections, 1280 dense tasks and 800 packed spans');
  console.log('PASS C500 MMA prototype evidence, 17700 calls, 28320 device events and 11 generated routes');
  console.log('PASS C500 shared layouts, 114688 CPU offsets and 16 modeled configurations');
  console.log('PASS three-page pipelines, 28 generated routes and archived CPU checksums');
  console.log('PASS packed panel, 18 CPU layouts, 6 rejected faults and archived full-shape checksums');
  console.log('CPU review passed. GPU execution and performance require separate device validation.');
} catch (error) {
  report.error = error.message;
  console.error(error.message);
  process.exitCode = 1;
} finally {
  writeFileSync(join(run, 'report.json'), JSON.stringify(report, null, 2) + '\n');
  writeFileSync(join(review, 'latest.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(`Report: ${join(run, 'report.json')}`);
}

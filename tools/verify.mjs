#!/usr/bin/env node
// CPU-only review entry point. No GPU packages, credentials or device access.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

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
  report.moon = command('moon-version', 'moon', ['version', '--all']);
  report.python = command('python-version', python, ['--version']);
  command('format', 'moon', ['fmt', '--check']);
  const targets = 'js,wasm,wasm-gc';
  command('check', 'moon', ['check', '--target', 'all']);
  command('moon-tests', 'moon', ['test', '--target', targets]);
  command('release-build', 'moon', ['build', '--target', targets, '--release']);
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
    c500_timings:11, c500_step2:4,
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
  command('python-syntax', python, ['-m', 'compileall', '-q', 'runtime', 'tools', 'tests', output, suite500, builds]);
  report.passed = true;
  console.log(`PASS ${report.artifacts.length} generated artifacts with matching source hashes`);
  console.log('PASS historical C550 contracts and 2500 archived timing samples');
  console.log('PASS historical C500 contracts, 1500 timing samples and ' + report.c500.task_samples + ' device tasks');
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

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
  command('python-syntax', python, ['-m', 'compileall', '-q', 'runtime', 'tools', 'tests', output]);
  report.passed = true;
  console.log(`PASS ${report.artifacts.length} generated artifacts with matching source hashes`);
  console.log('PASS historical C550 contracts and 2500 archived timing samples');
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

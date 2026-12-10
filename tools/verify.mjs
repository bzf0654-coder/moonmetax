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
  command('check', 'moon', ['check', '--target', 'js']);
  command('moon-tests', 'moon', ['test', '--target', 'js']);
  command('release-build', 'moon', ['build', '--target', 'js', '--release']);
  command('cli-tests', process.execPath, ['--test', 'tests/cli.test.mjs']);
  command('adapter-tests', python, ['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py']);
  const output = join(run, 'examples');
  command('compile-examples', process.execPath, ['tools/build_examples.mjs', output]);
  for (const example of readdirSync(join(root, 'examples')).filter(f => f.endsWith('.json')).sort()) {
    const name = example.slice(0, -5);
    const artifact = join(output, name);
    const manifest = JSON.parse(readFileSync(join(artifact, 'manifest.json'), 'utf8'));
    assert.equal(manifest.ok, true, name);
    assert.equal(manifest.device_validation, 'pending', name);
    assert.equal(manifest.source_sha256, sha(readFileSync(join(artifact, 'kernel.py'))), name);
    report.artifacts.push({ name, source_sha256: manifest.source_sha256 });
  }
  command('python-syntax', python, ['-m', 'compileall', '-q', 'runtime', 'tools', 'tests', output]);
  report.passed = true;
  console.log(`PASS ${report.artifacts.length} generated artifacts with matching source hashes`);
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

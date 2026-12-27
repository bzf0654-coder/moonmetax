// Offline viewer for the published Mooncakes module. Only dependency resolution
// can use the network. The generated HTML has no external runtime resources.
import assert from 'node:assert/strict';
import { execFileSync as run, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync as read, readdirSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve, relative, posix, win32 } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Script } from 'node:vm';
import { checkEngine } from './check.mjs';

process.chdir(dirname(fileURLToPath(import.meta.url)));
const root = resolve('../..');
const text = file => read(file, 'utf8').replace(/^\uFEFF/, '');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const config = JSON.parse(text('project.json'));
const { NAME, VER, MOD, RELEASE } = config;
const moduleDir = join('.mooncakes', MOD);
const out = join(root, '.moonmetax/review');
const files = dir => readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
  const file = join(dir, entry.name);
  if (entry.isDirectory()) return files(file);
  assert.ok(entry.isFile(), 'Unexpected module entry ' + file);
  return [file];
});

const version = JSON.parse(run('moon', ['version', '--all', '--json'], { encoding: 'utf8' })).items;
const compiler = version.find(item => item.name === 'moonc');
// moon version abbreviates the home directory even in JSON output.
// Node's filesystem API interprets a literal "~" as a relative directory.
function expandHome(path, home = homedir(), combine = join) {
  if (path === '~') return home;
  if (/^~[\\/]/.test(path)) return combine(home, ...path.slice(2).split(/[\\/]/));
  return path;
}
// Run both path implementations on every CI platform. A POSIX join does
// not treat embedded backslashes in a Windows path as separators.
for (const [paths, home] of [[posix, '/home/demo'], [win32, 'C:\\demo']]) {
  for (const input of ['~/.moon/bin/moonc', '~\\.moon\\bin\\moonc.exe']) {
    const binary = input.endsWith('.exe') ? 'moonc.exe' : 'moonc';
    const expected = paths.join(home, '.moon', 'bin', binary);
    assert.equal(expandHome(input, home, paths.join), expected);
    assert.equal(expandHome(expected, home, paths.join), expected);
  }
}
const toolRoot = process.env.MOON_TOOLCHAIN_ROOT
  ? expandHome(process.env.MOON_TOOLCHAIN_ROOT)
  : dirname(dirname(expandHome(compiler.path)));
const core = process.env.MOON_CORE_OVERRIDE
  ? resolve(expandHome(process.env.MOON_CORE_OVERRIDE))
  : join(toolRoot, 'lib', 'core');
const args = process.argv.slice(2);
if (args.length === 0) {
  run('moon', ['update'], { stdio: 'inherit' });
} else {
  assert.deepEqual(args, ['--cached'], 'Only --cached is supported');
}
run('moon', ['fmt', '--check'], { stdio: 'inherit' });
run('moon', ['test', '--target', 'wasm-gc,js', '--release', '--deny-warn'], { stdio: 'inherit' });
// The CLI and the compiled browser entry share the implementation. Keep
// command-line usage errors separate from data errors in automated callers.
function invoke(args, status = 0) {
  const result = spawnSync('moon', ['run', 'cmd/inspect', '--target', 'wasm-gc', '--deny-warn', '--', ...args], { encoding: 'utf8' });
  if (result.error) throw result.error;
  assert.equal(result.status, status, result.stderr + result.stdout);
  return result.stdout.trim();
}
const command = JSON.parse(invoke(['--example']));
assert.match(invoke(['extra', '--example'], 2), /^Usage:/);
assert.equal(JSON.parse(invoke(['operator', '{"bad":1,"bad":2}'], 1)).ok, false);
run('moon', ['build', '--target', 'js', '--release', '--deny-warn'], { stdio: 'inherit' });
const installed = files(moduleDir);
assert.equal(installed.length, 27);
for (const file of installed) {
  const path = relative(moduleDir, file);
  assert.ok(read(file).equals(read(join(root, path))), 'Release differs from checkout at ' + path);
}
assert.ok(text(join(moduleDir, 'moon.mod')).includes('version = "' + VER + '"'));
const engine = text('_build/js/release/build/' + NAME.toLowerCase() + '_demo.js');
for (const marker of ['</script', 'require(', 'import(', 'file:///']) {
  assert.ok(!engine.toLowerCase().includes(marker), 'Unexpected JS marker ' + marker);
}
assert.ok(!engine.includes(root));
const exports = {};
new Script(engine).runInNewContext({ exports });
const data = {};
const original = file => JSON.parse(text(join(root, file)));
const raw = original('validation/c500_mma_tasks.json');
const task_runs = {
  metric: 'device_task_us', kind: 'matmul', target: raw.target,
  compute_units: raw.compute_units, dtype: raw.dtype, shape: raw.shape,
  samples_per_record: raw.profile.events, target_fraction: raw.anchor.threshold_fraction,
  records: raw.records.map(({ id, task_us }) => ({ id, task_us })),
};
data.anchor = original('profiles/c500_bf16.json');
data.matrix = original('benchmarks/c500_mma.json');
data.profile = { ...data.anchor, task_runs };
data.paired = original('validation/c500_mma_timings.json');
data.group = original('examples/grouped.json');
data.fused = original('examples/grouped_swiglu.json');
data.offsets = original('profiles/grouped.json');
data.stopped = raw.stopped.length;
data.c550 = {
  contracts: original('validation/c550_contracts.json'),
  eager: original('validation/eager_timings.json'),
  first: original('validation/peak_distance_c550.json'),
  second: original('validation/peak_distance_c550_r2.json'),
  diagnostic: original('validation/c550_diagnostic_legs.json'),
};
const reportArgs = ['run','cmd/roofline','--target','wasm-gc','--deny-warn','--','../../validation','--json'];
const cliReport = JSON.parse(run('moon', reportArgs, { encoding:'utf8', maxBuffer: 4*1024*1024 }));
const badPath = spawnSync('moon', [...reportArgs.slice(0,-2), 'missing-input', '--json'], { encoding:'utf8' });
assert.equal(badPath.status, 1);
assert.match(JSON.parse(badPath.stdout).error, /missing-input[\\/]c550_contracts\.json/);
const tileReport = JSON.parse(run('moon', ['run','cmd/tiles','--target','wasm-gc','--deny-warn','--','--example','--json'],
  { encoding:'utf8', maxBuffer:1024*1024 }));
const checks = checkEngine(exports, data, cliReport, tileReport);
assert.deepEqual(command, JSON.parse(exports.inspectProgram(exports.sampleSSA(), 'ssa')));
const notices = ['LICENSE'];
const legal = [
  NAME + ' · ' + MOD + '@' + VER, 'Source and example adapter · Apache-2.0',
  ...notices.map(f => f + '\n' + text(join(moduleDir, f))),
  ...['LICENSE', 'NOTICE'].map(f => 'MoonBit core · ' + f + '\n' + text(join(core, f))),
].join('\n\n');
const values = {
  ...config, HEAD: RELEASE, ABBR: RELEASE.slice(0, 7), ENGINE: engine, SHA: hash(engine),
  DATA: JSON.stringify(data).replaceAll('<', '\\u003c'),
  LICENSE: legal.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;'),
  BODY: text('body.html'), CSS: text('review.css'), JS: text('page.js') + '\n' + text('tiles.js'),
};
const html = text('template.html').replace(/@@([A-Z]+)@@/g, (_, k) => {
  assert.ok(Object.hasOwn(values, k), 'Missing template key ' + k);
  return values[k];
});
assert.doesNotMatch(html, /@@[A-Z]+@@/);
assert.doesNotMatch(html, /<(script|img|iframe|link)\b[^>]*\s(?:src|href)\s*=/i);
const scripts = [...html.matchAll(/<script(?: id="moon-engine")?>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length, 2);
for (const [, source] of scripts) new Script(source);
assert.ok(html.includes("connect-src 'none'"));
// Hash only authored sources. Exclude installed packages, caches, generated
// binaries and OS-dependent path separators from the portable identity.
const sourcePaths = ['.', 'cmd/inspect', 'cmd/roofline', 'cmd/tiles', 'roofline', 'planner'].flatMap(dir => readdirSync(dir, { withFileTypes: true })
  .filter(entry => entry.isFile() && /\.(?:mbt|mbti|mod|pkg|js|mjs|json|css|html)$/.test(entry.name))
  .map(entry => posix.join(dir, entry.name))).sort();
const sources = sourcePaths.map(path => [path, hash(text(path).replaceAll('\r\n', '\n'))]);
const report = {
  name: NAME, dependency: MOD + '@' + VER, release_commit: RELEASE,
  compiler: compiler.version, verified_files: installed.length, checks,
  source_sha256: hash(JSON.stringify(sources)), example_sha256: hash(JSON.stringify(command)),
  engine_sha256: hash(engine), input_sha256: hash(values.DATA), html_sha256: hash(html),
};
mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'demo.html'), html);
writeFileSync(join(out, 'grouped-tiles.json'), JSON.stringify(tileReport,null,2) + '\n');
writeFileSync(join(out, 'c550-report.json'), JSON.stringify(cliReport,null,2) + '\n');
writeFileSync(join(out, 'browser-build.json'), JSON.stringify(report, null, 2) + '\n');
if (process.env.GITHUB_ACTIONS === 'true') {
  const proof = JSON.stringify({ sha: process.env.GITHUB_SHA, ...report });
  console.log('::notice title=Offline Mooncakes demo::' + proof.replaceAll('%', '%25'));
}
console.log('PASS offline example', JSON.stringify(report));
console.log('Open ' + relative(root, join(out, 'demo.html')) + ' in a browser.');

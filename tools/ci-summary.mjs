// Publish a small summary tied to this checkout and the archived report.
// Run after verify.mjs. Read only the newest report's own step logs.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { stripVTControlCharacters } from 'node:util';

const directory = '.moonmetax/review';
const hash = data => createHash('sha256').update(data).digest('hex');
const latest = readFileSync(join(directory,'latest.json'));
const matches = readdirSync(directory).filter(name => /^run-[A-Za-z0-9]{6}$/.test(name))
  .filter(name => existsSync(join(directory,name,'report.json')))
  .filter(name => readFileSync(join(directory,name,'report.json')).equals(latest));
assert.equal(matches.length,1,'Expected one matching complete report');
const run = join(directory,matches[0]);
const report = JSON.parse(latest);
assert.ok(report.passed && report.scope === 'cpu-only');
assert.ok(report.steps.length && report.steps.every(s => s.status === 0));
function log(name) {
  const steps = report.steps.filter(s => s.name === name);
  assert.equal(steps.length,1,name);
  return stripVTControlCharacters(readFileSync(join(run,steps[0].log),'utf8'));
}
const tests = {};
for (const [,total,passed,target] of log('moon-tests').matchAll(/Total tests: (\d+), passed: (\d+), failed: 0\. \[([\w-]+)\]/g)) {
  assert.equal(total,passed);
  assert.ok(+total > 0 && !Object.hasOwn(tests,target));
  tests[target] = +total;
}
assert.deepEqual(Object.keys(tests).sort(),['js','wasm','wasm-gc']);
const consumer = log('packaged-consumer');
const release = consumer.match(/PASS downstream (\S+) from ZIP/)[1];
const files = +consumer.match(/Checked (\d+) files against the source tree/)[1];
const zip = consumer.match(/ZIP SHA-256 ([a-f0-9]{64})/)[1];
const contentSha256 = consumer.match(/Content SHA-256 ([a-f0-9]{64})/)[1];
const docs = JSON.parse(log('documentation'));
assert.equal(docs.release,release);
assert.equal(zip,hash(readFileSync(join('_build','publish',release.replace('/','-').replace('@','-') + '.zip'))));
const snippets = {};
for (const [,target,total,passed] of consumer.matchAll(/(wasm-gc|wasm|js) Total tests: (\d+), passed: (\d+), failed: 0/g)) {
  assert.equal(total,passed);
  snippets[target] = +total;
}
assert.deepEqual(Object.keys(snippets).sort(),Object.keys(tests).sort());
const sha = execFileSync('git',['rev-parse','HEAD'],{encoding:'utf8'}).trim();
assert.match(sha,/^[0-9a-f]{40}$/);
assert.equal(report.commit,sha,'Re-run verification for this checkout');
if (process.env.GITHUB_ACTIONS === 'true') assert.equal(sha,process.env.GITHUB_SHA);
const a = report.c500.attainment;
const summary = {
  sha, platform:process.platform, release, files, zip, contentSha256, reportSha256:hash(latest),
  scope:report.scope, tests, snippets, checkedSteps:report.steps.length,
  sourceMatches:report.artifacts.length, links:docs.links,
  archived:{prototypes:a.measured, tasks:a.independent_tasks, paired:a.synchronized_calls,
    driftPass:a.passed_both_windows, targetPass:a.passed_both_and_target, best:a.best_passing.id,
    medianUs:a.best_passing.median_us, referenceFraction:a.best_passing.roof_fraction},
  generatedDeviceStatus:a.generated_kernel_status,
};
const core = JSON.parse(readFileSync(join(directory,'core-summary.json'),'utf8').replace(/^\uFEFF/,''));
assert.equal(core.zip,zip);
assert.equal(core.files,files);
assert.equal(core.version,release.split('@')[1]);
assert.ok(core.toolchain_only_path && core.native_source_generated && core.triton_fallback_generated);
assert.ok(core.wrong_target_rejected && core.device_validation === 'pending');
// The immutable 0.3.0 archive has 47 library tests. The checkout also
// exercises the public replay API as a separate downstream test package.
const replayTests = (readFileSync('tests/replay/replay_test.mbt','utf8').match(/^test "/gm) ?? []).length;
assert.ok(replayTests >= 4);
assert.deepEqual(core.tests,{wasm:47,'wasm-gc':47});
for (const target of ['js','wasm','wasm-gc']) {
  assert.equal(tests[target],core.tests.wasm + replayTests,target + ' checkout vs published library');
}
summary.replayTests = replayTests;
assert.deepEqual([core.active_tiles,core.publications_per_block],[104,21]);
summary.isolatedCore = core;
const line = JSON.stringify(summary);
writeFileSync(join(run,'summary.json'),line+'\n');
if (process.env.GITHUB_ACTIONS === 'true') {
  console.log('::notice title=MoonMetaX CPU review::' + line.replaceAll('%','%25'));
} else {
  console.log(line);
}

#!/usr/bin/env node
// Run README code in a downstream module. In local mode the only library
// sources visible to this downstream build come from the actual release ZIP.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const registry = args.length === 1 && args[0] === '--registry';
if (!registry && (args.length > 1 || args[0]?.startsWith('-'))) throw new Error('Usage: node tools/consumer.mjs [PYTHON | --registry]');
const python = args[0] || (process.platform === 'win32' ? 'python' : 'python3');
const metadata = readFileSync(join(root,'moon.mod'),'utf8');
const name = metadata.match(/^name\s*=\s*"([^"]+)"/m)[1];
const version = metadata.match(/^version\s*=\s*"([^"]+)"/m)[1];
const id = name + '@' + version;
const allowed = [
  'LICENSE','THIRD_PARTY.md','README.mbt.md','moon.mod','moon.pkg','pkg.generated.mbti',
  'attainment.mbt','attainment_test.mbt','api.mbt','decode.mbt','emit.mbt','matrix.mbt','panel.mbt','panel_banks.mbt','panel_pipeline.mbt',
  'reference.mbt','schedule.mbt',
  'timing.mbt','types.mbt','workload.mbt','compiler_wbtest.mbt','numerical_wbtest.mbt',
  'dispatch_test.mbt','timing_test.mbt','cmd/main/main.mbt','cmd/main/moon.pkg','cmd/main/pkg.generated.mbti',
];
const text = path => readFileSync(path,'utf8').replaceAll('\r\n','\n');
assert.equal(name,'bzf0654-coder/moonmetax');
assert.ok(text(join(root,'api.mbt')).includes('"compiler": "moonmetax/' + version + '"'));
const dir = mkdtempSync(join(tmpdir(), 'moonmetax-consumer-'));
const app = join(dir,'consumer');
const lib = registry ? join(app, '.mooncakes', ...name.split('/')) : join(dir,'library');
function run(cwd, tool, ...argv) {
  const p = spawnSync(tool,argv,{cwd,encoding:'utf8',maxBuffer:8*1024*1024});
  if (p.status !== 0) throw new Error([tool, ...argv, p.error, p.stdout, p.stderr].join(' '));
  return p.stdout + p.stderr;
}
try {
  mkdirSync(app);
  writeFileSync(join(app,'moon.mod'), 'name = "review/consumer"\nversion = "0.1.0"\n' +
    (registry ? '' : 'import { "' + id + '", }\n'));
  writeFileSync(join(app,'moon.pkg'), 'import { "' + name + '" @mx, }\n');
  if (registry) {
    console.log(run(app,'moon','add',id).trim());
    assert.ok(readFileSync(join(app,'moon.mod'),'utf8').includes(id));
  } else {
    run(root,'moon','package');
    const zip = join(root,'_build','publish',name.replace('/','-') + '-' + version + '.zip');
    const files = run(root,python,'-m','zipfile','-l',zip).trim().split(/\r?\n/).slice(1)
      .map(line => line.trim().split(/\s+/)[0].replaceAll('\\','/'));
    assert.deepEqual(files.sort(),allowed.sort(),'Unexpected publication contents');
    run(root,python,'-m','zipfile','-e',zip,lib);
    console.log('ZIP SHA-256',createHash('sha256').update(readFileSync(zip)).digest('hex'));
    run(dir,'moon','work','init','library','consumer');
  }
  // ZIP entry order and container metadata can differ across packagers.
  // Bind the exact relative names and bytes independently of the container.
  const entries = [...allowed].sort().map(file => {
    const bytes = readFileSync(join(lib,file));
    assert.ok(bytes.equals(readFileSync(join(root,file))), 'Packaged bytes changed: ' + file);
    return [file,createHash('sha256').update(bytes).digest('hex')];
  });
  console.log('Content SHA-256',createHash('sha256').update(JSON.stringify(entries)).digest('hex'));
  console.log('Checked ' + allowed.length + ' files against the source tree');
  const docs = text(join(lib,'README.mbt.md'));
  const snippets = Array.from(docs.matchAll(/```moonbit(?: nocheck)?\r?\n([\s\S]*?)```/g),m=>m[1]);
  assert.equal(snippets.length,4,'Expected four executable consumer examples');
  writeFileSync(join(app,'use.mbt'),snippets.join('\n'));
  for (const target of ['js','wasm','wasm-gc']) {
    const output = run(app,'moon','test','.','--target',target,'--deny-warn');
    console.log(target,output.trim());
    assert.match(output,/Total tests: 4, passed: 4, failed: 0/);
  }
  console.log('PASS downstream ' + id + (registry ? ' from Mooncakes' : ' from ZIP'));
} finally {
  const resolved = realpathSync(dir);
  assert.equal(dirname(resolved),realpathSync(tmpdir()));
  assert.match(basename(resolved),/^moonmetax-consumer-[A-Za-z0-9]{6}$/);
  rmSync(resolved, { recursive:true, force:true });
}

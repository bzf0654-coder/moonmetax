#!/usr/bin/env node
// Run README code in a downstream module. In local mode the only library
// sources visible to this downstream build come from the actual release ZIP.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const registry = args.length === 1 && args[0] === '--registry';
if (!registry && args.length > 1) throw new Error('Usage: node tools/consumer.mjs [PYTHON | --registry]');
const python = args[0] || (process.platform === 'win32' ? 'python' : 'python3');
const metadata = readFileSync(join(root,'moon.mod'),'utf8');
const name = metadata.match(/^name\s*=\s*"([^"]+)"/m)[1];
const version = metadata.match(/^version\s*=\s*"([^"]+)"/m)[1];
const id = name + '@' + version;
const dir = mkdtempSync(join(tmpdir(), 'moonmetax-consumer-'));
const app = join(dir,'consumer');
const lib = join(dir,'library');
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
    const allowed = [
      'LICENSE','THIRD_PARTY.md','README.mbt.md','moon.mod','moon.pkg','pkg.generated.mbti',
      'attainment.mbt','attainment_test.mbt','api.mbt','decode.mbt','emit.mbt','matrix.mbt','panel.mbt','panel_banks.mbt','panel_pipeline.mbt',
      'reference.mbt','schedule.mbt',
      'timing.mbt','types.mbt','workload.mbt','compiler_wbtest.mbt','numerical_wbtest.mbt',
      'dispatch_test.mbt','timing_test.mbt','cmd/main/main.mbt','cmd/main/moon.pkg','cmd/main/pkg.generated.mbti',
    ];
    assert.deepEqual(files.sort(),allowed.sort(),'Unexpected publication contents');
    run(root,python,'-m','zipfile','-e',zip,lib);
    for (const file of files) {
      const text = path => readFileSync(path,'utf8').replaceAll('\r\n','\n');
      assert.equal(text(join(lib,file)),text(join(root,file)),file);
    }
    run(dir,'moon','work','init','library','consumer');
    console.log('Checked ' + files.length + ' packaged files');
  }
  const docs = readFileSync(join(registry ? root : lib, 'README.mbt.md'),'utf8');
  const snippets = Array.from(docs.matchAll(/```moonbit(?: nocheck)?\r?\n([\s\S]*?)```/g),m=>m[1]);
  assert.ok(snippets.length >= 2,'Missing executable consumer examples');
  writeFileSync(join(app,'use.mbt'),snippets.join('\n'));
  const output = run(app,'moon','test','.','--target','js,wasm,wasm-gc');
  console.log(output.trim());
  assert.equal((output.match(/Total tests: 2, passed: 2, failed: 0/g) || []).length,3);
  console.log('PASS downstream ' + id + (registry ? ' from Mooncakes' : ' from ZIP'));
} finally {
  rmSync(dir, { recursive:true, force:true });
}

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
const cli = resolve('bin/moonmetax.mjs');
function run(args) {
  return new Promise((done) => {
    const p = spawn(process.execPath,[cli,...args]);
    let stdout='',stderr='';
    p.stdout.on('data',d=>stdout+=d);
    p.stderr.on('data',d=>stderr+=d);
    p.on('error',error=>done({status:-1,stderr:String(error)}));
    p.on('close',status=>done({status,stdout,stderr}));
  });
}
test('artifact publication is deterministic under concurrent compilers',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moonmetax-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const output=join(dir,'artifact');
  const results=await Promise.all(Array.from({length:4},()=>run(['compile','examples/grouped.json','--out',output])));
  for(const r of results) assert.equal(r.status,0,r.stderr);
  const manifest=JSON.parse(await readFile(join(output,'manifest.json'),'utf8'));
  assert.equal(manifest.implementation,'generated_triton');
  const conflict=await run(['compile','examples/add.json','--out',output]);
  assert.equal(conflict.status,1);
  assert.match(conflict.stderr,/different artifact/);
});
test('invalid input returns a machine readable error and nonzero exit',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moonmetax-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const input=join(dir,'broken.json');
  await writeFile(input,JSON.stringify({kind:'matmul',dtype:'fp4'}));
  const result=await run(['explain',input]);
  assert.equal(result.status,1);
  assert.match(JSON.parse(result.stderr).error,/unsupported dtype/);
});
test('CLI preserves raw JSON so duplicate keys reach the MoonBit validator',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'moonmetax-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const input=join(dir,'duplicate.json');
  await writeFile(input,'{"kind":"matmul","kind":"transpose"}');
  const result=await run(['explain',input]);
  assert.equal(result.status,1);
  assert.match(JSON.parse(result.stderr).error,/invalid_json/);
});

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
const cli = resolve('bin/moonmetax.mjs');
test('replay rejects an altered result, missing sample, label swap and lost precision check', async t => {
  const dir = await mkdtemp(join(tmpdir(),'moonmetax-'));
  t.after(() => rm(dir,{recursive:true,force:true}));
  const record = JSON.parse(await readFile('validation/eager_timings.json','utf8')).results[0];
  const file = join(dir,'replay.json');
  for (const change of [
    r => r.windows[5].synchronized_call_us.X++,
    r => r.windows[20].legs[3].samples.pop(),
    r => r.windows[5].legs[0].label = 'X',
    r => delete r.precision_after_timing,
  ]) {
    const copy = structuredClone(record);
    change(copy);
    await writeFile(file,JSON.stringify({results:[copy]}));
    const result = await run(['replay',file]);
    assert.equal(result.status,1);
    assert.match(result.stderr,/invalid_contract/);
  }
});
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
test('changed schedule cannot reuse an unchanged kernel and cache key', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const output = join(dir, 'artifact');
  const args = ['compile', 'examples/grouped.json', '--out', output];
  assert.equal((await run(args)).status, 0);
  const file = join(output, 'manifest.json');
  const original = JSON.parse(await readFile(file, 'utf8'));
  original.schedule.block_n *= 2;
  await writeFile(file, JSON.stringify(original));
  const result = await run(args);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /different artifact/);
});
test('analyze explains a ragged tail without compiling a device binary', async () => {
  const result = await run(['analyze','examples/grouped.json','profiles/grouped.json']);
  assert.equal(result.status, 0, result.stderr);
  const plan = JSON.parse(result.stdout);
  assert.deepEqual([plan.active_groups, plan.active_tiles, plan.unused_slots], [3,12,6]);
  assert.equal(plan.min_bytes,53506);
  assert.equal(plan.matrix_flops,940094);
  assert.deepEqual(plan.tile, { group:3, first_row:124, end_row:137, first_col:64,
    end_col:73, program:11, iteration:0 });
  assert.equal(plan.roof_us, Math.max(plan.memory_us, plan.compute_us));
  assert.ok(!('hardware_efficiency' in plan));
});
test('reject invalid profile rates, offset types and duplicate fields', async t => {
  const dir = await mkdtemp(join(tmpdir(),'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const input = join(dir, 'profile.json');
  const profile = JSON.parse(await readFile('profiles/grouped.json','utf8'));
  for (const raw of [JSON.stringify({...profile, matrix_tflops:0}),
    JSON.stringify({...profile, offset_bytes:2}),
    JSON.stringify({...profile, offsets:[0,0,1.2,2,137]}),
    '{"bandwidth_gbs":1,"bandwidth_gbs":2}']) {
    await writeFile(input, raw);
    const result = await run(['analyze','examples/grouped.json',input]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /invalid_(json|contract)/);
  }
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

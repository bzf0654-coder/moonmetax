import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { gunzipSync } from 'node:zlib';
import { checkPanelOffsets } from '../tools/verify_panel.mjs';
const cli = resolve('bin/moonmetax.mjs');

test('A fragment verification rejects address swaps that preserve all bank histograms', async () => {
  for (const layout of ['paired','xor']) {
    const input = 'benchmarks/c500_mma' + (layout === 'xor' ? '_xor' : '') + '.json';
    const report = await run(['analyze', input, 'profiles/c500_bf16.json']);
    assert.equal(report.status, 0, report.stderr);
    const model = JSON.parse(report.stdout).panel_banks;
    const raw = gunzipSync(await readFile('validation/c500_panel_' + layout + '.gz'));
    checkPanelOffsets(raw, model);
    // The first write, a second-page write from the final 32 rows, and
    // first and last reads in opposite CTAs. Exchange two adjacent lanes.
    for (const vector of [6, 56 + 15, 16, 56 + 55]) {
      const bad = Buffer.from(raw);
      const start = vector * 512 * 4;
      bad.writeUInt32LE(raw.readUInt32LE(start + 4), start);
      bad.writeUInt32LE(raw.readUInt32LE(start), start + 4);
      assert.throws(() => checkPanelOffsets(bad, model), /wrong (lower|upper) A row or K/);
    }
  }
});

test('C500 XOR changes only the native panel and reports modeled bank demand', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const input = join(dir, 'spec.json');
  const spec = JSON.parse(await readFile('benchmarks/c500_mma.json', 'utf8'));
  const profile = 'profiles/c500_bf16.json';
  const reports = [];
  const sources = [];
  for (const layout of ['paired','xor']) {
    const out = join(dir,layout);
    await writeFile(input, JSON.stringify({...spec, panel_layout:layout}));
    const result = await run(['compile', input, '--out', out]);
    assert.equal(result.status, 0, result.stderr);
    const manifest = JSON.parse(await readFile(join(out,'manifest.json'),'utf8'));
    assert.equal(manifest.native.panel_layout, layout);
    assert.equal(manifest.device_validation, 'pending');
    sources.push(manifest);
    const report = JSON.parse((await run(['analyze', input, profile])).stdout);
    assert.equal(report.panel_banks.measured, false);
    assert.equal(report.panel_banks.layout, layout);
    assert.equal(report.panel_banks.scenarios.length, 16);
    reports.push(report);
  }
  assert.equal(sources[0].source_sha256, sources[1].source_sha256);
  assert.notEqual(sources[0].cache_key, sources[1].cache_key);
  assert.notEqual(sources[0].native.source_sha256, sources[1].native.source_sha256);
  assert.equal(reports[0].roof_us, reports[1].roof_us);
  assert.equal(reports[0].panel_banks.scenarios.at(-1).write_mean, 3.6);
  assert.ok(reports[1].panel_banks.scenarios.every(r =>
    [r.read_mean, r.read_max, r.write_mean, r.write_max].every(x => x === 1)));
  for (const bad of [{panel_layout:0}, {panel_layout:'invalid'}, {panel_layout:null},
      {implementation:'maca_pack_mm'}, {implementation:'generated_triton'}]) {
    await writeFile(input, JSON.stringify({...spec, panel_layout:'xor', ...bad}));
    const result = await run(['explain',input]);
    assert.equal(result.status,1);
    assert.match(result.stderr, /panel_layout/);
  }
  await writeFile(input, JSON.stringify({...spec,panel_layout:'xor',k:47}));
  const fallback = JSON.parse((await run(['analyze', input, profile])).stdout);
  assert.equal(fallback.panel_banks, undefined);
});

test('C500 panel pipeline selection changes only the native schedule and identity', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const input = join(dir, 'spec.json');
  const base = JSON.parse(await readFile('benchmarks/c500_mma.json', 'utf8'));
  const manifests = [];
  for (const pipeline of [undefined, 'double', 'triple', 'triple_prefetch']) {
    const triple = pipeline?.startsWith('triple') ?? false;
    await writeFile(input, JSON.stringify({...base, panel_pipeline:pipeline}));
    const compiled = await run(['explain', input]);
    assert.equal(compiled.status, 0, compiled.stderr);
    const meta = JSON.parse(compiled.stdout);
    assert.equal(meta.native.panel_pipeline, pipeline ?? 'double');
    assert.equal(meta.native.schedule.num_stages, triple ? 3 : 2);
    assert.equal(meta.native.schedule.shared_estimate_bytes, triple ? 61440 : 65536);
    assert.equal(meta.device_validation, 'pending');
    const model = JSON.parse((await run(['analyze',input,'profiles/c500_bf16.json'])).stdout);
    assert.equal(model.panel_traffic.publications_per_block, triple ? 21 : 32);
    assert.equal(model.panel_traffic.global_operand_bytes, 185597952);
    assert.equal(model.panel_traffic.measured, false);
    manifests.push(meta);
  }
  assert.equal(manifests[0].native.source_sha256, manifests[1].native.source_sha256);
  assert.equal(new Set(manifests.map(m => m.native.source_sha256)).size, 3);
  assert.equal(new Set(manifests.map(m => m.source_sha256)).size, 1);
  assert.equal(new Set(manifests.slice(1).map(m => m.cache_key)).size, 3);
  for (const change of [{panel_pipeline:null}, {panel_pipeline:true}, {panel_pipeline:'single'},
    {panel_layout:'xor'}, {implementation:'maca_pack_mma'}, {implementation:'generated_triton'}]) {
    await writeFile(input, JSON.stringify({...base, panel_pipeline:'triple', ...change}));
    const result = await run(['explain', input]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /panel_pipeline|three-page/);
  }
  for (const change of [{k:63}, {n:5120}, {device:{...base.device, shared_bytes:61439}}]) {
    await writeFile(input, JSON.stringify({...base,panel_pipeline:'triple_prefetch', ...change}));
    const meta = JSON.parse((await run(['explain', input])).stdout);
    assert.equal(meta.native.enabled, false);
    assert.equal(meta.native.source_sha256, undefined);
    const model = JSON.parse((await run(['analyze', input, 'profiles/c500_bf16.json'])).stdout);
    assert.equal(model.panel_traffic, undefined);
  }
});

test('maca_pack_mma preserves both input packing and the generated dense panel', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const packed = 'benchmarks/c500_pack_mma.json';
  const spec = JSON.parse(await readFile(packed, 'utf8'));
  const profile = 'profiles/c500_bf16.json';
  const codes = [];
  for (const [name, path] of [['combined',packed],['pack','benchmarks/c500/large_matmul_packed.json'],
    ['dense','benchmarks/c500_mma.json']]) {
    const out = join(dir, name);
    const result = await run(['compile', path, '--out', out]);
    assert.equal(result.status, 0, result.stderr);
    codes.push(JSON.parse(await readFile(join(out,'manifest.json'),'utf8')));
  }
  const [both, pack, dense] = codes;
  assert.equal(both.source_sha256, pack.source_sha256);
  assert.deepEqual(both.pack, pack.pack);
  assert.deepEqual(both.native, dense.native);
  assert.equal(new Set(codes.map(c => c.cache_key)).size, 3);
  assert.deepEqual(both.routes.both_step2, ['maca_pack_mma', 'maca_pack_mm']);
  const model = JSON.parse((await run(['analyze',packed,profile])).stdout);
  assert.equal(model.both_step2.workspace_bytes, 16 * 1024 ** 2);
  assert.equal(model.both_step2.serialized_reference_us, model.roof_us + model.both_step2.pack_transfer_us);
  assert.equal(model.both_step2.combined_logical_bytes, model.min_bytes + 32 * 1024 ** 2);
  const file = join(dir, 'spec.json');
  for (const changes of [{dtype:'f16'}, {device:{name:'metax-c550'}}, {kind:'grouped_matmul'},
    {panel_layout:'unknown'}]) {
    await writeFile(file, JSON.stringify({...spec,...changes}));
    assert.equal((await run(['explain',file])).status, 1);
  }
  await writeFile(file, JSON.stringify({...spec,panel_layout:'xor'}));
  const alternate = JSON.parse((await run(['explain',file])).stdout);
  assert.equal(alternate.native.panel_layout,'xor');
  assert.notEqual(alternate.native.source_sha256, both.native.source_sha256);
  assert.equal(alternate.source_sha256, both.source_sha256);
});

test('maca_mma emits both sources, detects a stale native file and exposes its true grid', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const spec = 'benchmarks/c500_mma.json';
  const output = join(dir, 'artifact');
  const args = ['compile', spec, '--out', output];
  const built = await run(args);
  assert.equal(built.status, 0, built.stderr);
  const meta = JSON.parse(await readFile(join(output, 'manifest.json'), 'utf8'));
  assert.equal(meta.schedule_scope, 'fallback');
  assert.equal(meta.native.enabled, true);
  assert.deepEqual(meta.native.grid, [8, 13]);
  assert.equal(meta.native.workspace_bytes, 0);
  const cpp = await readFile(join(output, 'kernel.cpp'), 'utf8');
  assert.equal(createHash('sha256').update(cpp).digest('hex'), meta.native.source_sha256);
  assert.match(cpp, /__builtin_mxc_mma_16x16x16bf16/);
  assert.ok(!('native_source' in meta));
  const explained = JSON.parse((await run(['explain', spec])).stdout);
  assert.deepEqual(explained.native, meta.native);
  assert.ok(!('native_source' in explained));
  assert.equal((await run(args)).status, 0);
  await writeFile(join(output, 'kernel.cpp'), cpp + '\n');
  assert.equal((await run(args)).status, 1);
  const inputs = join(dir, 'profile.json');
  await writeFile(inputs, JSON.stringify({matrix_tflops:220, bandwidth_gbs:1450, task:1}));
  const model = JSON.parse((await run(['analyze', spec, inputs])).stdout);
  assert.equal(model.schedule.mode, 'maca_mma');
  assert.equal(model.active_tiles, 104);
  assert.equal(model.padding_fraction, 1/64);
  assert.deepEqual([model.tile.first_row, model.tile.first_col], [160, 0]);
  assert.equal(model.matrix_flops, 2 * 2048**3);
  assert.equal(model.min_bytes, 6 * 2048**2);
});

test('maca_mma keeps a generated fallback and rejects the wrong target or type', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const spec = JSON.parse(await readFile('benchmarks/c500_mma.json', 'utf8'));
  const input = join(dir, 'spec.json');
  const fallbacks = [
    {m:0}, {k:127}, {n:4096}, {n:73},
    {device:{name:'metax-c500', max_block_elements:40959}},
    {device:{name:'metax-c500', shared_bytes:65535}},
  ];
  for (const [id, change] of fallbacks.entries()) {
    const output = join(dir, 'artifact-' + id);
    await writeFile(input, JSON.stringify({...spec, ...change}));
    const result = await run(['compile', input, '--out', output]);
    assert.equal(result.status, 0, result.stderr);
    assert.equal(JSON.parse(result.stdout).native.enabled, false);
    await assert.rejects(readFile(join(output,'kernel.cpp')), {code:'ENOENT'});
    assert.match(await readFile(join(output,'kernel.py'),'utf8'), /tl\.dot/);
  }
  for (const change of [{dtype:'f16'}, {device:{name:'metax-c550'}}, {kind:'map'}]) {
    await writeFile(input, JSON.stringify({...spec, ...change}));
    assert.equal((await run(['explain',input])).status, 1);
  }
});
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
    r => r.both_windows_pass = 'true',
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
test('only matching single-task measurements can contribute an attainment ratio', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'moonmetax-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const file = join(dir, 'profile.json');
  const anchors = JSON.parse(await readFile('profiles/c500_bf16.json', 'utf8'));
  const tasks = {
    kind:'matmul', target:'metax-c500', dtype:'bf16', compute_units:104, shape:[2048,2048,2048],
    metric:'device_task_us', samples_per_record:3, target_fraction:0.9,
    records:[{id:'trial',task_us:[105,96,90]}],
  };
  async function analyze(changes, spec = 'benchmarks/c500_mma.json') {
    await writeFile(file, JSON.stringify({...anchors,task_runs:{...tasks,...changes}}));
    return run(['analyze',spec,file]);
  }
  const positive = await analyze({});
  assert.equal(positive.status,0,positive.stderr);
  const result = JSON.parse(positive.stdout);
  const estimate = result.attainment.records.trial;
  assert.equal(estimate.median_us,96);
  assert.equal(estimate.roof_fraction,result.roof_us/96);
  assert.equal(estimate.meets_target,false);
  assert.equal(estimate.minimum_io_gbs,25165824/1000/96);
  for (const changed of [
    {target:'metax-c550'}, {compute_units:26}, {dtype:'f16'}, {kind:'grouped_matmul'},
    {metric:'synchronized_call_us'}, {shape:[2048,2048,2047]}, {samples_per_record:4},
    {offsets:[0,2048]}, {records:[{id:'trial',task_us:[105,96,0]}]},
  ]) {
    const result = await analyze(changed);
    assert.equal(result.status,1,JSON.stringify(changed));
    assert.match(result.stderr,/invalid_contract/);
  }
  const packed = await analyze({}, 'benchmarks/c500_pack_mma.json');
  assert.equal(packed.status,1);
  assert.match(packed.stderr,/two-stage packed panel/);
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

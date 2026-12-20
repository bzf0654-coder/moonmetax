// Compare MoonBit's bank model with archived accesses from the translated C++.
// Inputs to this check are byte offsets within A or the shared allocation.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';

const sha = x => createHash('sha256').update(x).digest('hex');
const digest = name => sha(readFileSync(name));
const read = name => JSON.parse(readFileSync(name, 'utf8'));
const size = 2 * 56 * 512 * 4;

function summarize(rows, width, {lanes, banks, bank_bytes:unit}) {
  const lower = Math.ceil(lanes * width / (banks * unit));
  let sum = 0, count = 0, worst = 0;
  const hits = new Uint16Array(banks);
  for (const row of rows) {
    for (let base = 0; base < 512; base += lanes) {
      hits.fill(0);
      for (let t = base; t < base + lanes; ++t) {
        for (let b = 0; b < width; b += unit) hits[((row[t] + b) / unit) % banks]++;
      }
      const peak = Math.max(...hits);
      sum += peak;
      count++;
      worst = Math.max(worst, peak);
    }
  }
  return [sum / (count * lower), worst / lower];
}

// Track logical A data independently of the two bank-address formulas. A
// permutation within a lane group leaves coverage and bank counts unchanged
// but can still send the wrong row or K fragment to every subsequent MMA.
function checkFlow(writes, reads, page, layout) {
  const published = new Map();
  const origin = page * 32768;
  for (let i = 0; i < 5; i++) {
    for (const [t, addr] of writes[5 * page + i].entries()) {
      const row = i === 4 ? 128 + (t >> 4) : (i >> 1) * 64 + (t >> 3);
      const q = i === 4 ? t % 16 : (t % 8) * 2 + i % 2;
      assert.ok(addr >= origin && addr < origin + 20480 && addr % 8 === 0);
      assert.ok(!published.has(addr), 'duplicate A producer');
      published.set(addr, row * 16 + q);
    }
  }
  // On the second page the steady-state scheduler issues the first read
  // after its neighbor. Its destination is still the first pair of rows.
  for (let i = 0; i < 20; i++) {
    const fragment = page === 1 && i < 2 ? 1 - i : i;
    const k16 = Math.floor(fragment / 5);
    const swap = layout === 'xor' && k16 >= 2;
    for (const [t, addr] of reads[20 * page + i].entries()) {
      assert.equal(addr % 16, 0);
      const row = (fragment % 5) * 32 + t % 16;
      const q = k16 * 4 + ((t % 64) >> 4);
      assert.equal(published.get(addr + (swap ? 8 : 0)), row * 16 + q, 'wrong lower A row or K');
      assert.equal(published.get(addr + (swap ? 0 : 8)), (row + 16) * 16 + q, 'wrong upper A row or K');
    }
  }
}

export function checkPanelOffsets(buffer, model) {
  assert.equal(buffer.length, size);
  assert.ok(['paired', 'xor'].includes(model.layout));
  assert.equal(model.measured, false);
  assert.equal(model.scenarios.length, 16);
  const settings = new Set();
  for (const row of model.scenarios) {
    assert.ok([8,16,32,64].includes(row.lanes));
    assert.ok([32,64].includes(row.banks) && [4,8].includes(row.bank_bytes));
    settings.add([row.lanes,row.banks,row.bank_bytes].join('/'));
  }
  assert.equal(settings.size, 16);
  const lhs = [];
  for (const block of [0, 1]) {
    const vectors = Array.from({length:56}, (_, i) => Array.from({length:512},
      (_, t) => buffer.readUInt32LE(((block * 56 + i) * 512 + t) * 4)));
    const writes = vectors.slice(6,16);
    const reads = vectors.slice(16);
    const global = vectors.slice(0,6);
    lhs.push(...global);
    for (const [i, row] of global.entries()) {
      for (const [t, pos] of row.entries()) {
        const v = i % 3;
        const r = v === 2 ? 128 + (t >> 4) : v * 64 + (t >> 3);
        const k = v === 2 ? 4 * (t % 16) : 8 * (t % 8);
        const y = Math.min(2047, block * 1920 + r);
        assert.equal(pos, 2 * (2048 * y + Math.floor(i / 3) * 64 + k));
      }
    }
    for (const page of [0,1]) {
      checkFlow(writes, reads, page, model.layout);
    }
    for (const s of model.scenarios) {
      assert.deepEqual(summarize(writes, 8, s), [s.write_mean,s.write_max]);
      assert.deepEqual(summarize(reads, 16, s), [s.read_mean,s.read_max]);
    }
  }
  return sha(JSON.stringify(lhs));
}

export function verifyPanel({command, root, run, suite, auditPath, history}) {
  const evidence = history('c500_panel_layout');
  assert.equal(evidence.device_launched, false);
  const reference = history('c500_mma_model').publication.main;
  assert.deepEqual(evidence.shape, [2048,2048,2048]);
  const xdir = join(run, 'xor-suite');
  const model = join(run, 'xor-model.cpp');
  const audited = join(run, 'xor-publication.cpp');
  const node = (name,...args) => command(name, process.execPath, args);
  node('compile-xor', 'tools/build_mma_suite.mjs', xdir, '--xor');
  node('emit-xor', 'tools/mma_model/emit.mjs', xdir, model);
  node('audit-xor', 'tools/mma_model/audit.mjs', model, audited);
  assert.equal(digest(model), evidence.model_sha256);
  assert.equal(digest(audited), evidence.checked_sha256);
  assert.deepEqual(read(join(xdir,'suite.json')), read(join(suite,'suite.json')));
  assert.deepEqual(read(join(xdir,'suite.json')), evidence.cases);
  assert.equal(evidence.primary.file, evidence.checked_sha256);
  assert.deepEqual([evidence.primary.left, evidence.primary.right], [reference.left, reference.right]);
  assert.equal(evidence.primary.vs_serial.mismatch, 0);
  assert.equal(evidence.primary.model, reference.reference);
  assert.equal(evidence.primary.reference, reference.reference);
  assert.equal(evidence.primary.vs_old_device.errors, 0);
  assert.equal(evidence.primary.passed, true);
  const edges = evidence.cases.filter(([name,,,,ok])=>ok && name !== 'large_matmul');
  assert.deepEqual(evidence.edges.map(r=>[r.name,r.m,r.n,r.k,true]), edges);
  for (const row of evidence.edges) {
    assert.ok(row.passed && row.rc === 0 && row.model === row.reference);
    assert.equal(row.code, evidence.checked_sha256);
    assert.equal(row.exe, evidence.primary.sha);
  }
  for (const [name,,,,enabled] of evidence.cases) {
    const dir = join(xdir,name);
    const meta = read(join(dir,'manifest.json'));
    assert.equal(meta.native.panel_layout, 'xor');
    assert.equal(meta.native.enabled, enabled);
    assert.equal(meta.source_sha256, digest(join(suite,name,'kernel.py')));
    assert.equal(digest(join(dir,'kernel.py')), meta.source_sha256);
    assert.equal(existsSync(join(dir,'kernel.cpp')),enabled);
    if (enabled) {
      assert.equal(digest(join(dir,'kernel.cpp')), evidence.sources[name]);
      assert.equal(meta.native.source_sha256,evidence.sources[name]);
    }
  }
  const global = [];
  for (const [layout, dir, checked, spec] of [
    ['paired',suite,auditPath,'c500_mma'], ['xor',xdir,audited,'c500_mma_xor'],
  ]) {
    const row = evidence.captures[layout];
    const path = join(run, layout+'-capture.cpp');
    node(layout+'-capture','tools/mma_model/capture.mjs',checked,path);
    assert.equal(digest(path),row.capture_source);
    assert.equal(digest(join(dir,'large_matmul','kernel.cpp')),row.kernel);
    assert.deepEqual(row.inputs, [reference.left,reference.right]);
    assert.equal(row.model, reference.reference);
    assert.equal(row.file, 'c500_panel_'+layout+'.gz');
    const raw = gunzipSync(readFileSync(join(root,'validation',row.file)), {maxOutputLength:size});
    assert.equal(sha(raw), row.offsets);
    assert.equal(row.count * 4, size);
    const report = JSON.parse(node(layout+'-banks','bin/moonmetax.mjs','analyze',
      'benchmarks/'+spec+'.json','profiles/c500_bf16.json'));
    assert.equal(report.panel_banks.layout,layout);
    global.push(checkPanelOffsets(raw,report.panel_banks));
  }
  assert.equal(global[0],global[1]);
  return {cpu_cases:1+edges.length, layouts:2, offsets:2*size/4, scenarios:16,
    checked_fragment_halves:2*2*2*20*512*2,
    identical_global_a:true, device_validation:'pending'};
}

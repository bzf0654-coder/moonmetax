// Regenerate each suite and the CPU model before accepting an archived check.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync, readFileSync} from 'node:fs';
import {join} from 'node:path';

const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const file = path => digest(readFileSync(path));
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const hash = /^[a-f0-9]{64}$/;

export function verifyPipeline({command, run, history}) {
  const archive = history('c500_panel_pipeline');
  const reference = history('c500_mma_model').publication.main;
  assert.equal(archive.device_launch, false);
  assert.equal(archive.device_validation, 'pending');
  assert.deepEqual(archive.precision, {atol:0.02, rtol:0.02});
  assert.deepEqual(archive.records.map(r => r.pipeline), ['triple','triple_prefetch']);
  const results = [];
  for (const r of archive.records) {
    const name = r.pipeline;
    const suite = join(run, name);
    const model = suite + '.cpp';
    const audit = suite + '-checked.cpp';
    const execute = (label, ...args) => command(name + '-' + label, process.execPath, args);
    execute('suite', 'tools/build_mma_suite.mjs', suite, '--' + name.replace('_', '-'));
    const rows = read(join(suite,'suite.json'));
    assert.equal(rows.length, 14);
    const sources = [];
    const edges = [];
    for (const [key,m,n,k,enabled] of rows) {
      const dir = join(suite,key);
      const meta = read(join(dir,'manifest.json'));
      const cpp = join(dir,'kernel.cpp');
      assert.equal(meta.specification.panel_pipeline, name);
      assert.equal(meta.native.panel_pipeline, name);
      assert.equal(meta.native.panel_layout, 'paired');
      assert.equal(meta.native.enabled, enabled);
      assert.equal(meta.native.schedule.num_stages, 3);
      assert.equal(meta.native.schedule.shared_estimate_bytes, 61440);
      assert.equal(meta.device_validation, 'pending');
      assert.equal(existsSync(cpp), enabled);
      if (!enabled) continue;
      assert.equal(meta.native.source_sha256, file(cpp));
      sources.push(file(cpp));
      if (key !== 'large_matmul') edges.push([key,[m,n,k]]);
      else {
        const bytes = readFileSync(cpp);
        const split = bytes.indexOf('\nextern "C" int resident_blocks()');
        assert.ok(split > 0);
        assert.equal(digest(bytes.subarray(0,split)), r.prototype);
      }
    }
    assert.equal(sources.length, 10);
    assert.deepEqual(sources, r.sources);
    assert.deepEqual(edges, r.edges.map(e => [e.name,e.shape]));
    for (const e of r.edges) {
      assert.match(e.input, hash);
      assert.match(e.reference, hash);
      assert.equal(e.model, e.reference);
    }
    execute('model', 'tools/mma_model/emit.mjs', suite, model);
    assert.equal(file(model), r.code);
    const stats = JSON.parse(execute('audit', 'tools/mma_model/audit.mjs', model, audit));
    assert.deepEqual(stats, {reads:140, writes:35, fault:null});
    assert.equal(file(audit), r.audited);
    const s = r.snapshot;
    for (const field of ['left','right','reference','model']) assert.equal(s[field], reference[field]);
    assert.equal(s.model, s.reference);
    assert.equal(s.vs_serial.mismatch, 0);
    assert.equal(s.vs_old_device.errors, 0);
    const cost = JSON.parse(execute('cost', 'bin/moonmetax.mjs', 'analyze',
      join(suite,'specs','large_matmul.json'), 'profiles/c500_bf16.json'));
    const t = cost.panel_traffic;
    assert.equal(t.measured, false);
    assert.equal(t.pipeline, name);
    assert.equal(t.publications_per_block, r.publications);
    assert.equal(t.total_publications, r.publications * cost.active_tiles);
    assert.deepEqual(r.traffic, {
      blocks:cost.active_tiles, mma:t.wave_mma_instructions, a_bytes:t.a_load_bytes,
      b_bytes:t.b_load_bytes, output_bytes:t.output_store_bytes,
      smem_write:t.shared_store_bytes, smem_read:t.shared_load_bytes,
    });
    if (name === 'triple') {
      assert.deepEqual(archive.controls.map(c => c.fault), ['duplicate','unpublished','padding']);
      assert.deepEqual(archive.controls.map(c => c.error), [
        'model invariant failed: duplicate shared producer',
        'model invariant failed: read before publication',
        'model invariant failed: shared bounds or alignment',
      ]);
      for (const c of archive.controls) {
        const path = suite + '-' + c.fault + '.cpp';
        execute(c.fault, 'tools/mma_model/audit.mjs', model, path, c.fault);
        assert.equal(file(path), c.code);
      }
    }
    results.push({name, native:sources.length, fallback:rows.length - sources.length,
      publications:r.publications, device_validation:archive.device_validation});
  }
  assert.notDeepEqual(archive.records[0].sources, archive.records[1].sources);
  assert.deepEqual(archive.records[0].edges, archive.records[1].edges);
  return results;
}

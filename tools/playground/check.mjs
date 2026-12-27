import assert from 'node:assert/strict';

// Exercise the compiled MoonBit exports with the exact page inputs.
// DOM-level checks are separate from this portable CI test.
export function checkEngine(engine, data) {
  const analyze = (spec, profile) =>
    JSON.parse(engine.analyzeSpec(JSON.stringify(spec), JSON.stringify(profile)));
  const compile = spec => JSON.parse(engine.compileSpec(JSON.stringify(spec)));
  const ssa = JSON.parse(engine.sampleSSA());
  const inspect = (spec, syntax='ssa') => JSON.parse(engine.inspectProgram(JSON.stringify(spec),syntax));
  const sample = inspect(ssa);
  assert.equal(sample.ok, true);
  assert.deepEqual(sample.preview.output,[6.5,10.5,12.5,12.5,10.5,6.5]);
  assert.deepEqual(sample.artifact,compile(sample.operator));
  assert.deepEqual(inspect(sample.operator,'operator'),sample);
  assert.ok(sample.artifact.source.includes('result = ((x * y) + 0.5)'));
  const broken = structuredClone(ssa);
  broken.blocks[0].operations[2].operands[0] = 'missing';
  assert.match(inspect(broken).error.message,/operations\[2\]\.operands\[0\]/);
  assert.equal(JSON.parse(engine.inspectProgram('{"m":2,"m":1}','operator')).error.code,'invalid_json');
  const large = inspect(data.matrix,'operator');
  assert.equal(large.preview,null);
  assert.equal(large.artifact.device_validation,'pending');
  assert.ok(large.artifact.native_source && large.artifact.source);
  for (const [spec, flops, bytes] of [
    [data.group, 940094, 53506], [data.fused, 1880188, 74092],
  ]) {
    const result = analyze(spec, data.offsets);
    assert.equal(result.ok, true);
    assert.deepEqual([result.active_groups, result.active_tiles, result.unused_slots], [3, 12, 6]);
    assert.deepEqual([result.matrix_flops, result.min_bytes], [flops, bytes]);
    const t = result.tile;
    assert.deepEqual([t.group, t.end_row - t.first_row, t.end_col - t.first_col], [3, 13, 9]);
    const bad = analyze(spec, { ...data.offsets, offsets: [0, 46, 45, 92, 137] });
    assert.equal(bad.error.code, 'invalid_contract');
  }
  assert.deepEqual(JSON.parse(engine.groupedReference(1)), [0.73046875, -0.5390625]);
  assert.deepEqual(JSON.parse(engine.groupedReference(0)), [0, -0.5390625]);
  for (const [pipeline, shared, publications] of [
    ['double', 65536, 32], ['triple', 61440, 21], ['triple_prefetch', 61440, 21],
  ]) {
    const spec = { ...data.matrix, panel_pipeline: pipeline };
    const manifest = compile(spec);
    assert.ok(manifest.native.enabled && manifest.native_source.includes('#include'));
    assert.ok(manifest.source.includes('tl.dot('));
    assert.equal(manifest.device_validation, 'pending');
    const plan = analyze(spec, data.anchor);
    assert.equal(plan.active_tiles, 104);
    assert.equal(plan.schedule.shared_estimate_bytes, shared);
    assert.equal(plan.panel_traffic.publications_per_block, publications);
    const fallback = compile({ ...spec, n: 2050 });
    assert.ok(!fallback.native.enabled && !fallback.native_source && fallback.source.includes('tl.dot('));
    const other = compile({ ...spec, device: { name: 'metax-c550' } });
    assert.equal(other.error.code, 'invalid_contract');
  }
  const result = analyze(data.matrix, data.profile);
  const calls = JSON.parse(engine.replayCalls(JSON.stringify(data.paired)));
  assert.equal(calls.samples, 17700);
  assert.equal(calls.measured, 177);
  assert.equal(data.stopped, 34);
  const stats = result.attainment.records;
  const ids = Object.keys(stats);
  assert.equal(ids.length, 177);
  assert.ok(ids.every(id => stats[id].samples === 160 && calls.results[id].status === 'measured'));
  const eligible = ids.filter(id => calls.results[id].both_windows_pass);
  assert.equal(eligible.length, 128);
  assert.equal(eligible.filter(id => stats[id].meets_target).length, 0);
  assert.equal(eligible.sort((a, b) => stats[a].median_us - stats[b].median_us)[0], 'AK8');
  assert.equal(stats.AK8.median_us.toFixed(4), '87.6205');
  assert.equal(calls.results.AK5.first5.synchronized_call_us.passes_drift, false);
  return { pipelines: 3, prototypes: ids.length, eligible: eligible.length, paired: calls.samples, device: 'pending' };
}

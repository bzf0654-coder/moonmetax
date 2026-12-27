import assert from 'node:assert/strict';

// Exercise the compiled MoonBit exports with the exact page inputs.
// DOM-level checks are separate from this portable CI test.
export function checkEngine(engine, data, cliReport, tileReport) {
  const planner = checkTiles(engine,tileReport);
  const diagnostics = JSON.parse(engine.auditC550(JSON.stringify(data.c550)));
  assert.equal(diagnostics.ok, true, JSON.stringify(diagnostics.error));
  assert.deepEqual(diagnostics, cliReport, 'Wasm-GC and browser reports must agree');
  assert.deepEqual(diagnostics.counts, {
    cases:13, eager_calls:1200, layout_calls:1200, control_calls:200, timeline_calls:200,
  });
  const rejected = checkC550Failures(engine,data.c550);
  const byName = Object.fromEntries(diagnostics.operators.map(r => [r.name,r]));
  assert.equal(byName.empty_grouped.layout,null);
  assert.deepEqual(diagnostics.operators.filter(r => r.eager?.source_match === false).map(r => r.name),
    ['fp16_matmul','matmul']);
  assert.equal(byName.add.layout.contiguous.task_us,8.448);
  assert.equal(byName.add.layout.step2.task_us,14.272);
  assert.equal(byName.grouped_swiglu.work.matrix_flops,1880188);
  assert.equal(byName.grouped_swiglu.work.min_bytes,74092);
  assert.equal(diagnostics.anchors.large_gemm.continuous_fraction.toFixed(4),'0.3966');
  assert.equal(diagnostics.counters.write.inverse_slope,8);
  assert.equal(diagnostics.power.samples,376);
  assert.equal(diagnostics.power.phases.length,31);
  assert.deepEqual(diagnostics.counters.copy_cross_checks.map(x=>x.mib),[512,1024]);
  assert.ok(diagnostics.counters.copy_cross_checks.every(x=>Math.abs(x.read_error_fraction)<0.0003
    && Math.abs(x.write_error_fraction)<0.000001));
  assert.deepEqual(diagnostics.streams.map(s=>s.first20.overlap.dual.overlapping_calls),[0,40]);
  assert.equal(diagnostics.swiglu_controls[1].first20.task_us.candidate_us,8.192);
  for (const row of diagnostics.operators.filter(r=>r.layout)) {
    assert.equal(row.layout.step2.hbm_bytes,null);
    assert.equal(row.layout.contiguous.pipe_utilization,null);
  }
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
  return { pipelines: 3, prototypes: ids.length, eligible: eligible.length, paired: calls.samples, device: 'pending',
    c550: diagnostics.counts, rejected_c550_changes: rejected, planner };
}

// Recompile the selected alternatives and independently check the six
// static costs. Every excluded row must have a concrete frontier witness.
function checkTiles(engine, cli) {
  const spec = JSON.parse(engine.sampleTiles());
  const compare = input => JSON.parse(engine.compareTiles(JSON.stringify(input)));
  const r = compare(spec);
  assert.deepEqual(r,cli);
  assert.equal(r.device_validation,'pending');
  assert.equal(r.baseline,'32x64x32');
  assert.deepEqual([r.candidates.length,r.frontier.length,r.rejected.length],[8,7,1]);
  assert.equal(r.candidates.at(-1).dominated_by,'16x32x64');
  assert.equal(r.rejected[0].id,'128x128x64');
  const {tiles,...grid} = spec;
  const all = compare(grid);
  assert.equal(all.candidates.length+all.rejected.length,48);
  const costs = p => [p.tiled_flops,p.accesses.tensor_bytes,p.scheduled_slots,
    p.k_steps,p.shared_estimate_bytes,p.accumulator_elements];
  const dominates = (a,b) => a.every((v,i)=>v<=b[i]) && a.some((v,i)=>v<b[i]);
  for (const report of [r,all]) {
    for (const p of report.candidates) {
      const build = JSON.parse(engine.compileSpec(JSON.stringify(p.operator)));
      assert.equal(build.ok,true);
      assert.equal(build.device_validation,'pending');
      assert.deepEqual([build.schedule.block_m,build.schedule.block_n,build.schedule.block_k],p.tile);
      assert.equal(build.schedule.shared_estimate_bytes,p.shared_estimate_bytes);
      assert.equal(build.task_bound,p.scheduled_slots);
      assert.equal(build.workload.matrix_flops,report.matrix_flops);
      const better=report.candidates.filter(q=>dominates(costs(q),costs(p)));
      assert.equal(report.frontier.includes(p.id),better.length===0);
      if (better.length) {
        assert.ok(better.some(q=>q.id===p.dominated_by));
        assert.ok(report.frontier.includes(p.dominated_by));
      } else assert.equal(p.dominated_by,null);
    }
  }
  const bad=compare({...spec,offsets:[0,2,1,92,137]});
  assert.equal(bad.error.code,'invalid_contract');
  const empty=compare({...spec,operator:{...spec.operator,m:0},offsets:[0,0,0,0,0]});
  assert.equal(empty.status,'NoWork');
  assert.deepEqual(empty.frontier,[]);
  return {example:r.candidates.length,frontier:r.frontier.length,grid:48,
    accepted:all.candidates.length,rejected:all.rejected.length};
}

// Exercise joins and invariants on a private copy of each changed field.
// Never write back to the archived evidence, even when an assertion fails.
function checkC550Failures(engine, archive) {
  const data = structuredClone(archive);
  const add = data.diagnostic.records.find(row => row.name === 'add');
  const old = data.eager.results.find(row => row.artifact === 'add');
  const sample = data.second.streams[1].samples[25];
  const histogram = data.second.sustained.find(row => row.name === 'sustained_float16_4096');
  const bytes = data.diagnostic.byte_samples;
  const historical = data.eager.results.find(row => row.artifact === 'matmul');
  const edits = [
    [data.diagnostic,'target','metax-c500',/device/],
    [data.diagnostic,'records',data.diagnostic.records.slice(1),/13 cases/],
    [add,'source_sha256','0'.repeat(64),/layout pair/],
    [add,'same_logical_values',false,/layout pair/],
    [add.legs[4],'label','X',/order/],
    [add.legs[0],'rows',add.legs[0].rows.slice(1),/samples/],
    [add.legs[6].rows[0],0,0,/positive/],
    [old,'source_sha256','1'.repeat(64),/formal source/],
    [data.second.anchors[0],'known_total_bytes',1,/byte count/],
    [histogram,'calls',histogram.calls+1,/task count/],
    [data.second.byteCalibration.write.points[2],'reported_bytes',1,/write/],
    [data.diagnostic.cycles[0].samples[0],3,0,/tensor signals/],
    [sample.kernels[1],'stream',sample.kernels[0].stream+1,/stream assignment/],
    [data.second.power[0],'thermal_count',-1,/flag counts/],
    [data.second, 'power', data.second.power.slice(1), /power timeline/],
    [historical, 'source_sha256', '1'.repeat(64), /historical kernel/],
    [historical.specification, 'k', historical.specification.k+1, /specification/],
    [bytes.calibration[0].samples[0][4], 2, 0, /alias check/],
    [bytes.operators[0].samples[0], 0, 1, /raw events/],
    [data.second.byteCalibration.read,'raw_sector_coefficient_bytes',32,/coefficient/],
    [data.second.copyCrossValidation[0],'known_read_bytes',1,/copy cross-check/],
    [data.second.calibratedRequests[0],'min_bytes',1,/logical minimum/],
  ];
  for (const [parent,key,replacement,expected] of edits) {
    const before = parent[key];
    try {
      parent[key] = replacement;
      const result = JSON.parse(engine.auditC550(JSON.stringify(data)));
      assert.equal(result.ok,false, String(key));
      assert.equal(result.error.code,'invalid_evidence');
      assert.match(result.error.message,expected);
    } finally {
      parent[key] = before;
    }
  }
  assert.deepEqual(data,archive);
  return edits.length;
}

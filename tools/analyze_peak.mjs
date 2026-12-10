// Derive workload and timing tables from retained JSON; no GPU work here.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';

const evidence = path.resolve(process.argv[2]);
const artifacts = path.resolve(process.argv[3]);
const read = p => JSON.parse(fs.readFileSync(p, 'utf8'));
const median = v => { const a = [...v].sort((x,y)=>x-y); return (a[Math.floor((a.length-1)/2)] + a[Math.floor(a.length/2)])/2; };
const mean = v => v.reduce((s,x)=>s+x,0)/v.length;
const f = (x, n=3) => x === null || x === undefined ? '未知' : x.toFixed(n);
const table = (headers, rows) => '| '+headers.join(' | ')+' |\n| '+headers.map(()=>'---').join(' | ')+' |\n'+rows.map(r=>'| '+r.join(' | ')+' |').join('\n')+'\n';
const calibration = read(path.join(evidence,'calibration/calibration.json'));
const followup = read(path.join(evidence,'followup/followup.json'));
const bw = Math.max(...calibration.copy.map(r=>r.median_GBps))*1e9;
const theoreticalBW = 2*calibration.properties.memory_clock_rate*1000*calibration.properties.memory_bus_width/8;
const sustained = {f32: Math.max(...followup.strict_fp32.map(r=>r.median_TFLOPS))*1e12};
for (const [dtype, torchtype] of [['f16','torch.float16'],['bf16','torch.bfloat16']]) {
  sustained[dtype] = Math.max(...calibration.blas.filter(r=>r.dtype===torchtype).map(r=>r.median_TFLOPS))*1e12;
}
const formal = ['contiguous','strided'].map(layout=>({layout, ...read(path.join(evidence,`results/formal_${layout}.json`))}));
let formalCalls=0;
for (const suite of formal) {
  assert.equal(suite.results.length,13);
  for (const row of suite.results) {
    assert.ok(['measured','empty_no_work'].includes(row.status));
    if(row.status==='empty_no_work') continue;
    assert.equal(row.precision_after_timing,'passed_3_repeats');
    for(const n of [5,20]) {
      const legs=row.windows[n].legs;
      assert.deepEqual(legs.map(r=>r.label),['C','X','X','C']);
      for(const leg of legs) {assert.equal(leg.samples.length,n); formalCalls+=n;}
      for(const metric of ['event_interval_us','synchronized_call_us']) {
        for(const label of ['C','X']) {
          const values=legs.filter(r=>r.label===label).map(r=> (n===5?mean:median)(r.samples.map(s=>s[metric])));
          assert.ok(Math.abs(mean(values)-row.windows[n][metric][label])<1e-7);
        }
      }
    }
  }
}
function expr(node, count) {
  if(!node) return 0;
  if(['x','y','constant'].includes(node.op)) return 0;
  if(node.op==='square') return count+expr(node.arg,count);
  if(node.op==='silu') return 5*count+expr(node.arg,count);
  return count+expr(node.lhs,count)+expr(node.rhs,count);
}
const uses = (node, kind) => node && (node.op===kind || uses(node.arg,kind) || uses(node.lhs,kind) || uses(node.rhs,kind));
function workload(dir) {
  const a=read(path.join(dir,'manifest.json')), s=a.specification, {m,n,k,groups:e}=a.shape;
  const bytes=s.dtype==='f32'?4:2, bm=a.schedule.block_m, bn=a.schedule.block_n, bk=a.schedule.block_k;
  const grouped=s.kind.startsWith('grouped_'), matrix=grouped || s.kind==='matmul';
  const lengths=Array(e).fill(0);
  if(grouped) for(let i=0;i<m;i++) lengths[e>1 ? 1+i%(e-1):0]++;
  const live=grouped?lengths.filter(x=>x>0):[m];
  let matrixFlops=0, fp32Ops=0, sfu=0, minBytes=0, paddedMatrix=0;
  if(matrix && m) {
    const projections=s.kind==='grouped_swiglu'?2:1;
    matrixFlops=2*m*n*k*projections;
    paddedMatrix=2*live.reduce((z,l)=>z+Math.ceil(l/bm)*bm,0)*Math.ceil(n/bn)*bn*Math.ceil(k/bk)*bk*projections;
    minBytes=bytes*(m*k+(grouped?live.length:1)*k*n*projections+m*n)+(grouped?(e+1)*8:0);
    if(projections===2) {fp32Ops=5*m*n;sfu=m*n;}
  } else if(s.kind==='map') {
    fp32Ops=expr(s.expression,m*n);
    minBytes=m*n*bytes*(1+Number(Boolean(uses(s.expression,'x')))+Number(Boolean(uses(s.expression,'y'))));
  } else if(s.kind==='transpose') minBytes=2*m*n*bytes;
  else if(s.kind==='rmsnorm') {fp32Ops=4*m*n+m;sfu=m;minBytes=(2*m*n+n)*bytes;}
  else if(s.kind==='row_sum'||s.kind==='row_reduce') {
    fp32Ops=m*Math.max(n-1,0)+expr(s.expression,m*n)+(s.reduction==='mean'?m:0);
    minBytes=(m*n+m)*bytes;
  }
  const math=matrixFlops+fp32Ops;
  const memoryUs=minBytes/bw*1e6, theoreticalMemoryUs=minBytes/theoreticalBW*1e6;
  const computeProxyUs=Math.max(matrixFlops/sustained[s.dtype],fp32Ops/sustained.f32)*1e6;
  const proxyUs=Math.max(memoryUs,computeProxyUs);
  return {name:path.basename(dir),kind:s.kind,dtype:s.dtype,shape:a.shape,source_sha256:a.source_sha256,
    group_lengths:grouped?lengths:null,active_groups:live.length, matrix_flops:matrixFlops,
    fp32_aux_ops:fp32Ops,sfu_ops:sfu,effective_flops:math,min_bytes:minBytes,
    padded_matrix_flops:paddedMatrix,matrix_padding_extra_ratio:matrixFlops?paddedMatrix/matrixFlops-1:null,
    active_matrix_tiles:matrix?live.reduce((sum,l)=>sum+Math.ceil(l/bm)*Math.ceil(n/bn),0):null,
    launched_blocks: m===0?0:grouped?(a.schedule.mode==='persistent'?Math.min(a.task_bound,a.compute_units):a.task_bound):
      matrix||s.kind==='transpose'?Math.ceil(m/bm)*Math.ceil(n/bn):s.kind==='map'?Math.ceil(m*n/bn):Math.ceil(m/bm),
    AI_FLOPs_per_byte:minBytes?math/minBytes:null,
    T_compute_theory_us:null,T_mem_theoretical_us:theoreticalMemoryUs,T_mem_streaming_us:memoryUs,T_roof_theory_us:null,
    T_compute_sustained_reference_us:computeProxyUs,T_streaming_reference_us:proxyUs,
    ridge_theoretical_FLOPs_per_byte:null,ridge_sustained_reference_FLOPs_per_byte:sustained[s.dtype]/bw,
    resource_reference:math===0&&minBytes===0?'NoWork':computeProxyUs>memoryUs?'Compute-bound reference':'Memory-bound reference',
    classification: minBytes===0?'NoWork':'Launch-bound candidate at eager entry; device resource classification provisional'};
}
const rows=fs.readdirSync(artifacts).filter(n=>fs.existsSync(path.join(artifacts,n,'manifest.json'))).map(n=>workload(path.join(artifacts,n)));
function summary(filename) {
  const trace=read(path.join(evidence,filename));
  const kernels=trace.traceEvents.filter(e=>e.cat==='kernel' && e.ph==='X');
  assert.ok(kernels.length>0,filename+' has no native kernel records');
  const groups={};
  for(const k of kernels) (groups[k.args.stream]??=[]).push(k);
  const times=[...new Set(kernels.flatMap(k=>[k.ts,k.ts+k.dur]))].sort((a,b)=>a-b);
  let union=0, overlap=0;
  for(let i=1;i<times.length;i++) {
    const mid=(times[i-1]+times[i])/2;
    const active=new Set(kernels.filter(k=>k.ts<=mid&&k.ts+k.dur>mid).map(k=>k.args.stream)).size;
    if(active) union+=times[i]-times[i-1];
    if(active>1) overlap+=times[i]-times[i-1];
  }
  return {file:filename,kernel_count:kernels.length,duration_us:kernels.map(k=>k.dur),median_task_us:median(kernels.map(k=>k.dur)),
    streams:Object.fromEntries(Object.entries(groups).map(([s,v])=>[s,{count:v.length,median_task_us:median(v.map(k=>k.dur))}])),
    kernel_union_us:union,cross_stream_overlap_us:overlap,overlap_over_union:overlap/union,
    trace_registers:kernels[0].args['registers per thread'],trace_grid:kernels[0].args.grid,
    matched_iterations: trace.traceEvents.filter(e=>e.cat==='user_annotation'&&e.name.includes('/iteration_')).map(range=>{
      const launches=trace.traceEvents.filter(e=>e.cat==='cuda_runtime'&&e.ts>=range.ts&&e.ts<=range.ts+range.dur);
      const correlated=kernels.filter(k=>launches.some(l=>l.args?.correlation===k.args.correlation));
      return {name:range.name,profiled_host_range_us:range.dur,kernel_durations_us:correlated.map(k=>k.dur),
        kernel_intervals:correlated.map(k=>({start:k.ts,end:k.ts+k.dur,stream:k.args.stream,correlation:k.args.correlation})),
        launch_API_us:launches.filter(e=>/Launch/.test(e.name)).map(e=>({name:e.name,dur:e.dur,start:e.ts,end:e.ts+e.dur,correlation:e.args?.correlation})),
        allocation_API_us:launches.filter(e=>/Malloc/.test(e.name)).map(e=>e.dur)};
    })};
}
const traces = Object.fromEntries(['add_contiguous','add_strided','grouped_swiglu','dual_stream_eager','large_gemm'].map(n=>[n,summary('profiles/'+n+'.trace.json')]));
traces.empty=summary('followup/empty.trace.json');
traces.dual_graph=summary('followup/dual_graph.trace.json');
const monitor=fs.readFileSync(path.join(evidence,'calibration/load-monitor.log'),'utf8');
const values=re=>[...monitor.matchAll(re)].map(m=>Number(m[1]));
const hardwareMonitor={xcore_MHz:values(/XCORE\s*:\s*(\d+) MHz/g),board_power_W:values(/Total\s*:\s*([0-9.]+) W/g),
  over_power_active_count:[...monitor.matchAll(/Over Power\s*:\s*Active/g)].length,
  note:'sparse 0.5s sampling plus command duration; no claim about unsampled instants'};
const control=read(path.join(evidence,'pmu_control/pmu.json'));
const memoryValidation={status:'rejected_for_absolute_traffic_and_bandwidth',controls:control.cases.map(r=>({
  name:r.name,expected_bytes_per_direction:r.expected_each_direction_bytes,
  reported_read_bytes:r.evaluated_metrics.filter(v=>v.name==='dram_read_bytes').map(v=>v.value),
  reported_write_bytes:r.evaluated_metrics.filter(v=>v.name==='dram_write_bytes').map(v=>v.value),
  write_reported_over_expected:median(r.evaluated_metrics.filter(v=>v.name==='dram_write_bytes').map(v=>v.value))/r.expected_each_direction_bytes,
  read_reported_over_expected:median(r.evaluated_metrics.filter(v=>v.name==='dram_read_bytes').map(v=>v.value))/r.expected_each_direction_bytes
})),reason:'128/512 MiB direct copy reports roughly 1/8 expected writes and 1/16 expected reads, far beyond L2 capacity. Unit/alias mapping unresolved. No guessed scale factor applied; L2 metrics also unvalidated.'};
assert.ok(memoryValidation.controls.every(r=>r.write_reported_over_expected<0.2));
const sourceLines=fs.readFileSync(path.join(evidence,'discovery/device_source_sha256.txt'),'utf8').trim().split(/\r?\n/);
for(const r of rows) {
  const source=sourceLines.find(l=>l.endsWith('/'+r.name+'/kernel.py'));
  assert.ok(source && source.split(/\s+/)[0]===r.source_sha256, r.name+' device/source identity mismatch');
  for(const suite of formal) {
    const result=suite.results.find(v=>v.artifact===r.name);
    if(result.status==='measured') assert.equal(result.source_sha256,r.source_sha256);
  }
}
const report={formal_timed_invocations:formalCalls,achievable_copy_Bps:bw,inferred_theoretical_HBM_Bps:theoreticalBW,
  sustained_compute_references:sustained,theoretical_compute_peak:null,
  warning:'Streaming references use empirically sustained BLAS and copy rates, are not rigorous hardware lower bounds; cache, SFU, reductions and frequency/power limits need separate interpretation',
  floor_e2e_median_us:Object.fromEntries(Object.entries(calibration.floor).map(([n,v])=>[n,median(v.map(s=>s.synchronized_call_us))])),hardware_monitor:hardwareMonitor,workloads:rows,traces,memory_counter_validation:memoryValidation};
fs.writeFileSync(path.join(evidence,'analysis.json'),JSON.stringify(report,null,2)+'\n');
let md='# 自动推导表（全部数据来自保留的 JSON）\n\n';
md+='两布局共 '+formalCalls+' 次正式计时，逐腿统计重算一致。事件区间包含队列空档，不能当 Task Duration。\n\n';
for(const suite of formal) {
 md+='## 正式 '+suite.layout+'\n\n';
 md+=table(['样例','C5 / X5 µs','C20 / X20 µs','C20÷X20','精度'],suite.results.map(r=>[r.artifact,
  r.windows?f(r.windows[5].synchronized_call_us.C)+' / '+f(r.windows[5].synchronized_call_us.X):'NoWork',
  r.windows?f(r.windows[20].synchronized_call_us.C)+' / '+f(r.windows[20].synchronized_call_us.X):'NoWork',
  r.windows?f(r.windows[20].synchronized_call_us.speedup):'—',r.precision_after_timing??'NoWork']));
}
md+='\n## 13 样例有效工作量及 streaming 参考\n\n';
md+='有效矩阵 FLOPs 按非空组真实维度；offsets 为实际 int64。padding 列为矩阵 tile 计算包络的额外比例，非空组之外的无工作 task 不计入有效 FLOPs。所有理论 T_compute/T_roof 均未知；下表“参考”使用实测持续吞吐，不能作为已认证理论下限或利用率。\n\n';
md+=table(['样例','矩阵FLOPs + FP32辅助Ops','Min Bytes','AI','有效矩阵tiles','矩阵padding额外','T_mem理论 / 持续 µs','T_compute参考 µs','streaming参考 µs','资源参考分类'],rows.map(r=>[r.name,r.matrix_flops+' + '+r.fp32_aux_ops,r.min_bytes,f(r.AI_FLOPs_per_byte),r.active_matrix_tiles??'—',r.matrix_padding_extra_ratio===null?'—':f(r.matrix_padding_extra_ratio*100,1)+'%',f(r.T_mem_theoretical_us)+' / '+f(r.T_mem_streaming_us),f(r.T_compute_sustained_reference_us),f(r.T_streaming_reference_us),r.resource_reference]));
md+='\n## 原生 Task 时间与双 stream\n\n';
md+=table(['代表','Task中位数 µs','kernel数量','各stream Task中位数','跨stream交集 µs'],Object.entries(traces).map(([name,t])=>[name,f(t.median_task_us),t.kernel_count,Object.entries(t.streams).map(([s,v])=>s+': '+f(v.median_task_us)).join('; '),f(t.cross_stream_overlap_us)]));
md+='\n## PMU 字节计数核验失败\n\n';
md+=table(['纯拷贝单buffer','期望每方向Bytes','接口读Bytes中位数','接口写Bytes中位数','写/期望','读/期望'],memoryValidation.controls.map(r=>[r.name,r.expected_bytes_per_direction,f(median(r.reported_read_bytes),0),f(median(r.reported_write_bytes),0),f(r.write_reported_over_expected),f(r.read_reported_over_expected)]));
md+='\n未对上述数值乘经验系数。原计数、接口返回码和trace均保留，绝对流量、实际HBM带宽、访存放大倍数及L2命中率均未验真。\n';
fs.writeFileSync(path.join(evidence,'TABLES.md'),md);
console.log(JSON.stringify({formal_timed_invocations:formalCalls,copy_GBps:bw/1e9,theoretical_GBps:theoreticalBW/1e9,over_power_flags:hardwareMonitor.over_power_active_count,traces:Object.fromEntries(Object.entries(traces).map(([k,v])=>[k,v.median_task_us]))},null,2));

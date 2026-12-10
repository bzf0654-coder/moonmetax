// Deterministic analysis of native activity, four-size unit controls and matched values.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
const root=path.resolve(process.argv[2]);
const old=path.resolve(process.argv[3]);
const read=p=>JSON.parse(fs.readFileSync(path.join(root,p),'utf8'));
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const median=a=>{const b=[...a].sort((x,y)=>x-y);return (b[Math.floor((b.length-1)/2)]+b[Math.floor(b.length/2)])/2;};
const fmt=(v,d=3)=>v===null||v===undefined?'—':v.toFixed(d);
const pct=v=>v===null||v===undefined?'—':(v*100).toFixed(2)+'%';
const table=(h,rows)=>'| '+h.join(' | ')+' |\n| '+h.map(()=>'---').join(' | ')+' |\n'+rows.map(r=>'| '+r.join(' | ')+' |').join('\n')+'\n';
function paired(record,metric='task_sum_us') {
 const result={};
 for(const count of [5,20]) {
  const legs=[...new Set(record.samples.filter(s=>s.leg.startsWith('n'+count+'-')).map(s=>s.leg))];
  assert.equal(legs.length,4);
  result[count]={};
  for(const label of ['C','X']) {
   const groups=legs.map(l=>record.samples.filter(s=>s.leg===l&&s.label===label)).filter(a=>a.length);
   assert.equal(groups.length,2);
   assert.ok(groups.every(g=>g.length===count));
   result[count][label]=mean(groups.map(g=>(count===5?mean:median)(g.map(s=>s[metric]))));
  }
  result[count].ratio_X_over_C=result[count].X/result[count].C;
 }
 return result;
}
function intervals(sample) {
 const ks=sample.kernels;
 const ts=[...new Set(ks.flatMap(k=>[k.start_us,k.start_us+k.duration_us]))].sort((a,b)=>a-b);
 let union=0,overlap=0;
 for(let i=1;i<ts.length;i++) {
  const active=new Set(ks.filter(k=>k.start_us<=(ts[i]+ts[i-1])/2&&k.start_us+k.duration_us>(ts[i]+ts[i-1])/2).map(k=>k.stream)).size;
  if(active) union+=ts[i]-ts[i-1];
  if(active>1) overlap+=ts[i]-ts[i-1];
 }
 return {union_us:union,overlap_us:overlap,overlap_over_union:overlap/union};
}
const original=read('native/anchors.json');
const resumed=read('native_resume/anchors.json');
const confirm=read('state_confirmation/state_anchors.json');
const sustained=read('sustained_task/sustained.json');
assert.equal(sustained.status,'complete');
assert.equal(resumed.status,'complete');assert.equal(confirm.status,'complete');
const anchors=[...original.records,...resumed.records];
assert.equal(anchors.length,21);
assert.ok(anchors.every(r=>r.samples.length===20&&r.samples.every(s=>s.kernels.length===1)));
for(const a of anchors) a.origin=original.records.includes(a)?'native':'native_resume';
const bw={};
for(const mode of ['read','write','copy']) {
 const cases=anchors.filter(a=>a.mode===mode&&a.mib>=256);
 bw[mode]=Math.max(...cases.map(a=>a.GBps))*1e9;
}
const compute={};
for(const [dtype,kind] of [['f16','torch.float16'],['bf16','torch.bfloat16'],['f32_matrix','torch.float32']]) {
 compute[dtype]={best_short_native_FLOPs:Math.max(...anchors.filter(a=>a.dtype===kind).map(a=>a.TFLOPS))*1e12};
 const state=confirm.records.find(r=>r.dtype===kind&&r.name.startsWith('state_gemm'));
 if(state) compute[dtype].monitored_sustained_FLOPs=state.flops/median(state.samples.map(s=>s.task_sum_us))*1e6;
 const hot=sustained.records.filter(r=>r.dtype===kind&&r.name.startsWith('sustained_'));
 if(hot.length) {
  compute[dtype].after_load_20_sample_FLOPs=compute[dtype].monitored_sustained_FLOPs;
  compute[dtype].monitored_sustained_FLOPs=Math.max(...hot.map(r=>r.effective_TFLOPS))*1e12;
 }
}
const vector=confirm.records.find(r=>r.name==='state_fp32_vector_fma');
compute.f32_vector={after_load_20_sample_FLOPs:vector.flops/median(vector.samples.map(s=>s.task_sum_us))*1e6,
 monitored_sustained_FLOPs:sustained.records.find(r=>r.name==='sustained_vector_fma').effective_TFLOPS*1e12};
assert.ok(Object.values(compute).every(c=>(c.monitored_sustained_FLOPs??c.best_short_native_FLOPs)>1e12));
const ops=read('native/operators.json');
assert.equal(ops.status,'complete');assert.equal(ops.records.length,13);
const workloads=JSON.parse(fs.readFileSync(path.join(old,'analysis.json'),'utf8')).workloads;
const empiricalTensor={f16:compute.f16.monitored_sustained_FLOPs,bf16:compute.bf16.monitored_sustained_FLOPs};
const paper={f16:280e12,bf16:280e12,f32:36e12,HBM_Bps:1.8432e12,
 source:'SICA secondary industry comparison C550=FP32 36, TF32 140, FP16/BF16 280; not a verified frequency-specific vendor peak',
 url:'https://semibay.oss-cn-shenzhen.aliyuncs.com/20250801/e76308b852ef4953b8900a6ad8a91f46.pdf#page=14'};
const rows=ops.records.map(record=>{
 const w=workloads.find(w=>w.name===record.name);assert.ok(w);
 if(record.status==='NoWork') return {...w,status:'NoWork',measurements:null};
 assert.equal(record.source_sha256,w.source_sha256);assert.equal(record.precision,'passed_3_per_layout');
 assert.ok(record.samples.every(s=>s.kernels.length===1));
 const task=paired(record),host=paired(record,'synchronized_call_us');
 const mathReference=Math.max(w.matrix_flops/(empiricalTensor[w.dtype]??compute.f32_vector.monitored_sustained_FLOPs),w.fp32_aux_ops/compute.f32_vector.monitored_sustained_FLOPs)*1e6;
 const memReference=w.min_bytes/bw.copy*1e6;
 return {...w,task,host,same_values:record.same_logical_values,
  memory_reference_us:memReference,math_reference_us:mathReference,roof_reference_us:Math.max(mathReference,memReference),
  measurements:Object.fromEntries(['C','X'].map(label=>{
   const t=task[20][label];
   return [label,{task_us:t,effective_GBps:w.min_bytes/t/1000,effective_GFLOPs:w.effective_flops/t/1000,
    eta_bandwidth_copy:w.min_bytes/t*1e6/bw.copy,eta_bandwidth_read:w.min_bytes/t*1e6/bw.read,
    eta_bandwidth_paper:w.min_bytes/t*1e6/paper.HBM_Bps,
    eta_compute:Math.max(w.matrix_flops/(empiricalTensor[w.dtype]??compute.f32_vector.monitored_sustained_FLOPs),w.fp32_aux_ops/compute.f32_vector.monitored_sustained_FLOPs)*1e6/t,
    eta_compute_paper:Math.max(w.matrix_flops/paper[w.dtype],w.fp32_aux_ops/paper.f32)*1e6/t,
    eta_roof_reference:Math.max(mathReference,memReference)/t}];
  }))};
});
const controls=read('native/controls.json').records.map(r=>({name:r.name,task:paired(r),host:paired(r,'synchronized_call_us'),precision:r.precision,source_sha256:r.control.source_sha256,schedule:r.control.schedule,
 resources:Object.fromEntries(['C','X'].map(l=>[l,{registers:r.samples.find(s=>s.label===l).kernels[0].registers}]))}));
const streams=read('native/streams.json').records.map(r=>{
 const sample=r.samples.map(s=>({...s,...intervals(s)}));
 return {name:r.name,sum:paired(r),span:paired(r,'task_span_us'),host:paired(r,'synchronized_call_us'),
  overlap:Object.fromEntries(['C','X'].map(l=>{const ss=sample.filter(s=>s.label===l&&s.leg.startsWith('n20'));return [l,{median_overlap_us:median(ss.map(s=>s.overlap_us)),median_union_us:median(ss.map(s=>s.union_us)),median_overlap_over_union:median(ss.map(s=>s.overlap_over_union)),calls_with_overlap:ss.filter(s=>s.overlap_us>0.01).length,total_calls:ss.length}];})),samples:sample};
});
const bytes=read('counter_bytes/bytes.json');assert.equal(bytes.status,'complete');
function rawmetric(record,key){return median(record.raw.map(r=>r.metric_values[key].value));}
function fit(x,y) {
 const mx=mean(x),my=mean(y);const slope=x.reduce((s,v,i)=>s+(v-mx)*(y[i]-my),0)/x.reduce((s,v)=>s+(v-mx)**2,0);
 const intercept=my-slope*mx;const residual=x.reduce((s,v,i)=>s+(y[i]-(slope*v+intercept))**2,0);
 return {slope,intercept,R_squared:1-residual/y.reduce((s,v)=>s+(v-my)**2,0),inverse_slope:1/slope};
}
const byteCalibration={};
for(const mode of ['read','write']) {
 const rs=bytes.cases.filter(r=>r.name.startsWith(mode+'_'));
 const key='dram_'+mode+'_bytes';
 const x=rs.map(r=>r.known_payload_bytes),y=rs.map(r=>rawmetric(r,key));
 byteCalibration[mode]={fit:fit(x,y),points:rs.map((r,i)=>({mib:r.mib,known_bytes:x[i],reported_bytes:y[i],known_over_reported:x[i]/y[i]})),
  observed_factor:mode==='read'?16:8,
  raw_sector_coefficient_bytes:mode==='read'?64:32,
  per_unique_alias_count_bytes:mode==='read'?128:64,
  scope:mode==='read'?'empirically calibrated request-equivalent bytes; extra factor2 beyond companion32-byte expression remains physically unconfirmed':'32-byte-sector conversion supported by companion throughput expression and four-size write controls'};
}
const decodeThroughput=v=>{
 if(v!==0&&Math.abs(v)<1e-200) {const b=Buffer.alloc(8);b.writeDoubleLE(v);return Number(b.readBigUInt64LE());}
 return v;
};
const throughputABI=bytes.cases.map(r=>({name:r.name,samples:r.raw.map(row=>{
 const values=row.metric_values;
 const read=decodeThroughput(values.dram_read_throughput.value),write=decodeThroughput(values.dram_write_throughput.value);
 const derivedRead=values.dram_read_bytes.value*8/(row.matched_task_us*1000);
 const derivedWrite=values.dram_write_bytes.value*8/(row.matched_task_us*1000);
 assert.ok(Math.abs(read-derivedRead)<1.01&&Math.abs(write-derivedWrite)<1.01,'throughput unit expression mismatch');
 return {decoded_read_integer:read,decoded_write_integer:write,formula_read_bytes_per_ns:derivedRead,formula_write_bytes_per_ns:derivedWrite};
}),note:'SDK enum kind3 is uint64 throughput. First collector read the union as double; retained IEEE bits restored offline. Companion expression returns B/ns for ns duration argument, not the documented B/s. Original raw JSON remains unchanged.'}));
const aliasIdentity=bytes.cases.every(r=>r.raw.every(row=>row.groups.every(g=>{
 const m=Object.fromEntries(g.events.map(e=>[e.name,e.values]));
 return ['read','write'].every(kind=>JSON.stringify(m['fb_subp0_'+kind+'_sectors'])===JSON.stringify(m['fb_subp1_'+kind+'_sectors']));
})));
const copyCrossValidation=bytes.cases.filter(r=>r.name.startsWith('copy_')).map(r=>({name:r.name,
 known_read_bytes:r.known_payload_bytes/2,known_write_bytes:r.known_payload_bytes/2,
 calibrated_read_bytes:16*rawmetric(r,'dram_read_bytes'),calibrated_write_bytes:8*rawmetric(r,'dram_write_bytes'),
 read_error_ratio:16*rawmetric(r,'dram_read_bytes')/(r.known_payload_bytes/2)-1,
 write_error_ratio:8*rawmetric(r,'dram_write_bytes')/(r.known_payload_bytes/2)-1}));
const formerMemory=JSON.parse(fs.readFileSync(path.join(old,'pmu_memory/pmu.json'),'utf8'));
const calibratedRequests=formerMemory.cases.map(r=>{
 const value=n=>median(r.evaluated_metrics.filter(m=>m.name===n).map(m=>m.value));
 const name=r.name==='add_contiguous'||r.name==='add_strided'?'add':r.name;
 const minimum=name==='large_gemm'?3*2048*2048*2:workloads.find(w=>w.name===name).min_bytes;
 const rd=value('dram_read_bytes')*16,wr=value('dram_write_bytes')*8;
 return {name:r.name,source:'previous same-SDK memory-only raw observations, recomputed, not a new official measurement',
  calibrated_read_request_bytes:rd,calibrated_write_request_bytes:wr,min_bytes:minimum,request_amplification:(rd+wr)/minimum,
  scope:'calibrated global-memory-request equivalent; native L2 vs off-chip boundary not confirmed, so not declared physical HBM bytes'};
});
const cycles=read('counter_cycles/cycles.json');assert.equal(cycles.status,'complete');
const cycleRows=cycles.cases.map(r=>{
 const vals=name=>r.raw.map(row=>row.groups.flatMap(g=>g.events.filter(e=>e.name===name).map(e=>e.values.reduce((s,v)=>s+v,0))).reduce((s,v)=>s+v,0));
 const active=vals('active_cycles'),elapsed=vals('elapsed_cycles_sm');
 const f=elapsed.map((v,i)=>v/r.samples[i].task_sum_us);
 return {name:r.name,expected_MMA:r.expected_MMA,task_us:median(r.samples.map(s=>s.task_sum_us)),reported_cycles:median(elapsed),implied_MHz:median(f),
  all_tensor_equals_elapsed:r.raw.every(row=>row.groups.every(g=>{const es=Object.fromEntries(g.events.map(e=>[e.name,e.values[0]]));return Object.keys(es).filter(n=>n.startsWith('tensor_pipe')).every(n=>es[n]===es.elapsed_cycles_sm);})),
  instance_shapes:r.raw[0].groups.map(g=>({domain:g.domain,instances:g.instances,total:g.total_instances})),active_cycles:median(active)};
});
const phaseSources=[original,resumed,ops,read('native/controls.json'),read('native/streams.json'),confirm,sustained];
const phases=phaseSources.flatMap(s=>s.power_phases??[]);
const sensors=[];
for(const file of ['discovery/power-states.log','discovery/power-resume.log','discovery/power-state-confirmation.log','discovery/power-sustained-task.log']) {
 const text=fs.readFileSync(path.join(root,file),'utf8');
 for(const block of text.split(/(?=^\d{4}-\d\d-\d\dT)/m)) {
  const stamp=block.match(/^(\d{4}-\d\d-\d\dT[^\r\n]+)/m)?.[1];if(!stamp)continue;
  const unixMs=Date.parse(stamp.replace(',','.').replace(/(\.\d{3})\d+/,'$1'));
  const get=re=>Number(block.match(re)?.[1]);
  sensors.push({file,unix_ms:unixMs,frequency_MHz:get(/XCORE\s*:\s*(\d+)/),power_W:get(/Total\s*:\s*([\d.]+) W/),power_limit_W:get(/Limit\s*:\s*([\d.]+) W/),temperature_C:get(/hotspot\(sensor\d+\)\s*:\s*([\d.]+)/),GPU_percent:get(/GPU\s*:\s*(\d+) %/),
   over_power:/Over Power\s*:\s*Active\b/.test(block),thermal:/\b(?:Chip|VR|Hbm|Thermal) Over Temperature\s*:\s*Active\b/.test(block)});
 }
}
const power=phases.map(p=>{
 const ss=sensors.filter(s=>s.unix_ms>=p.start_unix_ns/1e6&&s.unix_ms<=p.end_unix_ns/1e6);
 const stat=k=>{const v=ss.map(s=>s[k]).filter(Number.isFinite);return v.length?{min:Math.min(...v),median:median(v),max:Math.max(...v)}:null;};
 return {name:p.name,samples:ss.length,frequency_MHz:stat('frequency_MHz'),power_W:stat('power_W'),limit_W:stat('power_limit_W'),temperature_C:stat('temperature_C'),GPU_percent:stat('GPU_percent'),over_power_count:ss.filter(s=>s.over_power).length,thermal_count:ss.filter(s=>s.thermal).length};
});
const large=confirm.records.find(r=>r.name==='state_current_large_gemm');
const largeTask=median(large.samples.map(s=>s.task_sum_us));
const largeHot=sustained.records.find(r=>r.name==='sustained_current_large');
const result={anchors,bw_Bps:bw,compute,paper,operators:rows,controls,streams,byteCalibration,aliasIdentity,cycleRows,power,
 sustained:sustained.records,copyCrossValidation,calibratedRequests,throughputABI,
 large:{task_us:largeTask,effective_TFLOPS:large.flops/largeTask/1e6,eta_measured_sustained:large.flops/largeTask*1e6/compute.bf16.monitored_sustained_FLOPs,eta_best_short:large.flops/largeTask*1e6/compute.bf16.best_short_native_FLOPs,eta_paper:large.flops/largeTask*1e6/paper.bf16},
 scope:'Effective rates use known logical bytes/FLOPs and native Task. They are workload efficiency against measured references, not proof of absolute theoretical saturation. Counter-unit and cycle controls assessed independently.'};
result.large.continuous_task_us=largeHot.median_task_us;
result.large.continuous_effective_TFLOPS=largeHot.effective_TFLOPS;
result.large.continuous_eta_sustained=largeHot.effective_TFLOPS*1e12/compute.bf16.monitored_sustained_FLOPs;
result.large.continuous_eta_paper=largeHot.effective_TFLOPS*1e12/paper.bf16;
fs.writeFileSync(path.join(root,'analysis.json'),JSON.stringify(result,null,2)+'\n');
let md='# 第二轮数据表\n\n';
md+='## 原生Task双锚点\n\n';
md+=table(['项目','尺寸','Task中位数 µs','持续GB/s / TFLOP/s'],anchors.map(a=>[a.mode??a.dtype,a.mib?a.mib+'MiB':a.n+'³',fmt(a.median_task_us),fmt(a.GBps??a.TFLOPS)]));
md+='\n## 同时段连续负载的纯Task算力锚点\n\n';
md+=table(['项目','调用数','全部Task中位µs','首/末五分之一中位µs','有效TFLOP/s'],sustained.records.map(r=>[r.name,r.calls,fmt(r.median_task_us),fmt(r.first_fifth_median_us)+' / '+fmt(r.last_fifth_median_us),fmt(r.effective_TFLOPS)]));
md+='\n## 13样例：相同逻辑值的连续/跨步\n\n';
md+='以下首20按每腿中位数再等权合并；C为当前连续，X为当前step2，不是原正式PyTorch/Candidate成绩。ηBW以已知最少逻辑字节除Task再除copy锚点，含缓存影响；ηF以相应实测计算路径为参照。\n\n';
md+=table(['样例','C / X Task µs','跨步/连续','C / X 有效GB/s','C ηBW实测 / 纸面','C ηF实测 / 纸面','C 有效roof参考比'],rows.map(r=>r.measurements?[r.name,fmt(r.task[20].C)+' / '+fmt(r.task[20].X),fmt(r.task[20].ratio_X_over_C),fmt(r.measurements.C.effective_GBps)+' / '+fmt(r.measurements.X.effective_GBps),pct(r.measurements.C.eta_bandwidth_copy)+' / '+pct(r.measurements.C.eta_bandwidth_paper),pct(r.measurements.C.eta_compute)+' / '+pct(r.measurements.C.eta_compute_paper),pct(r.measurements.C.eta_roof_reference)]:[r.name,'NoWork','—','—','—','—','—']));
md+='\n## 同FLOPs对照\n\n';
md+=table(['对照','C / X Task µs','C÷X','精度'],controls.map(r=>[r.name,fmt(r.task[20].C)+' / '+fmt(r.task[20].X),fmt(1/r.task[20].ratio_X_over_C),r.precision]));
md+='\n## 双stream关键路径\n\n';
md+=table(['入口','C / X Task总和','C / X 完成span','span加速','X跨流交集中位数','X交集/union','有重叠调用'],streams.map(r=>[r.name,fmt(r.sum[20].C)+' / '+fmt(r.sum[20].X),fmt(r.span[20].C)+' / '+fmt(r.span[20].X),fmt(1/r.span[20].ratio_X_over_C),fmt(r.overlap.X.median_overlap_us),pct(r.overlap.X.median_overlap_over_union),r.overlap.X.calls_with_overlap+'/'+r.overlap.X.total_calls]));
md+='\n## 功耗、频率与温度分阶段\n\n';
md+=table(['阶段','样本数','频率min/median/max MHz','功耗min/median/max W','上限W','温度min/max C','功耗/热标志次数'],power.map(r=>[r.name,r.samples,r.frequency_MHz?[r.frequency_MHz.min,r.frequency_MHz.median,r.frequency_MHz.max].join('/'):'—',r.power_W?[r.power_W.min,r.power_W.median,r.power_W.max].map(v=>fmt(v,1)).join('/'):'—',r.limit_W?.median??'—',r.temperature_C?fmt(r.temperature_C.min,1)+'/'+fmt(r.temperature_C.max,1):'—',r.over_power_count+'/'+r.thermal_count]));
md+='\n## 四档字节倍率\n\n';
for(const [mode,c] of Object.entries(byteCalibration)) {
 md+='\n'+mode+'：报告值 = '+c.fit.slope.toPrecision(10)+'×已知字节 + '+fmt(c.fit.intercept)+'，R²='+c.fit.R_squared.toPrecision(12)+'。\n\n';
 md+=table(['MiB','已知Bytes','报告Bytes','已知/报告'],c.points.map(r=>[r.mib,r.known_bytes,r.reported_bytes,fmt(r.known_over_reported,6)]));
}
md+='\n## 周期独立核验\n\n';
md+=table(['负载','是否MMA','Task µs','报告cycles','隐含MHz','Tensor四值是否均等于elapsed'],cycleRows.map(r=>[r.name,r.expected_MMA,fmt(r.task_us),r.reported_cycles,fmt(r.implied_MHz),r.all_tensor_equals_elapsed]));
md+='\n## 标定后的请求量（不声明为真实离片HBM流量）\n\n';
md+=table(['代表','读请求等效Bytes','写请求等效Bytes','MinBytes','请求放大'],calibratedRequests.map(r=>[r.name,fmt(r.calibrated_read_request_bytes,0),fmt(r.calibrated_write_request_bytes,0),r.min_bytes,fmt(r.request_amplification)]));
assert.ok(power.filter(r=>r.name.startsWith('sustained_')).every(r=>r.samples>=5),'missing simultaneous power coverage');
fs.writeFileSync(path.join(root,'TABLES.md'),md);
console.log(JSON.stringify({bw,compute,large:result.large,controls:controls.map(r=>({name:r.name,ratio:1/r.task[20].ratio_X_over_C})),streams:streams.map(r=>({name:r.name,span_speedup:1/r.span[20].ratio_X_over_C,overlap:r.overlap.X})),power:power.filter(r=>r.samples&&(/state_|anchor_gemm/.test(r.name))),byteCalibration,cycles:cycleRows},null,2));

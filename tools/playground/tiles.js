// Presentation only. Planning, feasibility, load distribution and the
// dominance comparison run in the same MoonBit module as cmd/tiles.
let tileReport, selectedPlan;
function clearPlans(message) {
  tileReport=selectedPlan=undefined;
  show('tileResults',false); show('tileDetails',false);
  $('tileRows').replaceChildren(); write('tileCode','');
  $('tileFilter').checked=false;
  write('tileStatus',message);
}
function planLabel(plan) { return plan.tile.join(' × '); }
function changeLabel(value, base) {
  if (!base) return '无有效工作';
  const delta=100*(value-base)/base;
  return delta===0?'与原始相同':(delta>0?'+':'')+delta.toFixed(2)+'%';
}
function showPlan(plan) {
  selectedPlan=plan;
  const base=tileReport.candidates[0];
  const build=compile(plan.operator);
  if (!build.ok || build.task_bound!==plan.scheduled_slots ||
      build.schedule.shared_estimate_bytes!==plan.shared_estimate_bytes) throw Error('导出配置与编译器调度不一致');
  for (const button of $('tileRows').querySelectorAll('button')) {
    button.setAttribute('aria-pressed',String(button.value===plan.id));
  }
  write('tileHeading',planLabel(plan)+(plan===base?' · 原始配置':' · 选中配置'));
  $('tileDifferences').replaceChildren(
    field('补齐后计算量',changeLabel(plan.tiled_flops,base.tiled_flops),
      '有效占比 '+(plan.padding.useful_fraction*100).toFixed(2)+'%'),
    field('逻辑张量读写',changeLabel(plan.accesses.tensor_bytes,base.accesses.tensor_bytes),
      '独立数据量的 '+plan.accesses.tensor_ratio.toFixed(3)+' 倍'),
    field('每块共享内存',changeLabel(plan.shared_estimate_bytes,base.shared_estimate_bytes),
      '估计 '+fmt(plan.shared_estimate_bytes)+' 字节')
  );
  const a=plan.accesses,load=plan.program_load;
  write('tileLoad',load?'逻辑程序 '+fmt(load.active_programs)+' / '+fmt(plan.programs)+' 个有工作。程序 '+fmt(load.peak_program)+
    ' 负责最多的 '+fmt(load.peak_output_elements)+' 个输出元素，为全部程序均值的 '+load.max_over_all_mean.toFixed(3)+
    ' 倍。该值描述逻辑分工，无法推断物理核耗时。':'该虚拟设备超出交互式负载分析的程序数上限。');
  write('tileAccess','按源代码计数，读输入 '+fmt(a.a_load_bytes)+' B、读权重 '+fmt(a.weight_load_bytes)+
    ' B、写输出 '+fmt(a.output_store_bytes)+' B。偏移表的每槽扫描另列。未计缓存、合并访存或编译优化，实际 HBM 流量与设备耗时待测。');
  write('tileCode',json(plan.operator)+'\n\n'+build.source);
  show('tileDetails',true);
}
function listPlans() {
  if (!tileReport) return;
  const body=$('tileRows');body.replaceChildren();
  const choices=tileReport.candidates.filter((p,i)=>i===0||!$('tileFilter').checked||!p.dominated_by);
  for (const p of choices) {
    const row=el('tr',''),left=el('td',''),button=el('button',planLabel(p));
    button.value=p.id;
    button.onclick=safe(()=>showPlan(p));
    left.append(button); row.append(left);
    const metrics=[fmt(p.tiled_flops),fmt(p.accesses.tensor_bytes),fmt(p.accesses.offset_scan_bytes),
      fmt(p.active_tiles)+' / '+fmt(p.scheduled_slots),p.k_steps,fmt(p.shared_estimate_bytes/1024),
      fmt(p.accumulator_elements),p.dominated_by||'—'];
    for (const value of metrics) row.append(el('td',value));
    body.append(row);
  }
  const current=choices.includes(selectedPlan)?selectedPlan:choices[1]||choices[0];
  showPlan(current);
}
function runPlans() {
  clearPlans('正在比较分块');
  const r=JSON.parse(engine.compareTiles($('tileInput').value));
  if (!r.ok) {
    write('tileStatus',r.error.code+' · '+r.error.message);
    $('tileInputBox').open=true;
    return;
  }
  if (r.status==='NoWork') {
    write('tileStatus','NoWork · 所有组均为空。没有设备任务和实际读写，不对空工作量做分块排名。');
    return;
  }
  tileReport=r;
  const op=r.candidates[0].operator;
  write('tileStatus',r.target+' · '+op.kind+' · '+op.m+' × '+op.n+' × '+op.k+' · '+r.mode+
    '　原始分块 '+r.baseline+'。保持输入、数据类型、调度策略、warp 数与流水级数不变。');
  $('tileStats').replaceChildren(
    field('有效矩阵 FLOPs',fmt(r.matrix_flops),r.active_groups+' 个非空组'),
    field('最小读写量',fmt(r.min_bytes)+' B','含一份完整偏移表'),
    field('通过编译器检查',r.candidates.length+' 种',r.frontier.length+' 种未被支配，'+r.rejected.length+' 种被拒绝')
  );
  write('tileRejected',r.rejected.map(p=>p.id+' · '+p.reason).join('\n'));
  show('tileRejected',r.rejected.length>0);
  show('tileResults',true);
  listPlans();
  $('tileRows').parentElement.scrollTo(0,0);
}
function tilePreset(key) {
  const request=JSON.parse(engine.sampleTiles());
  if (key==='resident') {
    request.operator={kind:'grouped_matmul',dtype:'bf16',m:4097,n:73,k:47,groups:4,scheduling:'persistent'};
    request.offsets=[0,0,1366,2732,4097];
    delete request.tiles;
  } else if (key==='empty') {
    request.operator.m=0;
    request.offsets=[0,0,0,0,0];
  }
  $('tileInput').value=JSON.stringify(request,null,2).replace(/\[\s+([0-9,\s]+)\]/g,(_,s)=>'['+s.trim().replace(/,\s+/g,', ')+']');
  $('tileInput').dataset.ready='yes';
  $('tileInputBox').open=key==='empty';
  $('tileInput').scrollTop=0;
  choose('tileExamples',key);
  runPlans();
}
function savePlan(name, data) {
  const href=URL.createObjectURL(new Blob([json(data)+'\n'],{type:'application/json'}));
  const a=document.createElement('a'); a.download=name; a.href=href; a.click();
  setTimeout(()=>URL.revokeObjectURL(href),1000);
}
buttons('tileExamples',tilePreset);
$('tileInput').oninput=safe(()=>{
  choose('tileExamples','');
  clearPlans('输入已更改。重新比较后可导出新配置。');
});
$('tileInput').onkeydown=safe(event=>{
  if (event.key==='Enter'&&(event.metaKey||event.ctrlKey)) { event.preventDefault();runPlans(); }
});
$('tileFilter').onchange=safe(listPlans);
$('runTiles').onclick=safe(runPlans);
$('saveOperator').onclick=safe(()=>{ if (selectedPlan) savePlan('operator-'+selectedPlan.id+'.json',selectedPlan.operator); });
$('saveTiles').onclick=safe(()=>{ if (tileReport) savePlan('grouped-tiles.json',tileReport); });

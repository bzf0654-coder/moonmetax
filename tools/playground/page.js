const compile=s=>JSON.parse(engine.compileSpec(JSON.stringify(s)));
const analyze=(s,p)=>JSON.parse(engine.analyzeSpec(JSON.stringify(s),JSON.stringify(p)));
const el=(tag,txt,cls='')=>{const n=document.createElement(tag);n.textContent=txt;n.className=cls;return n;};
const state={mode:'static',offsetmode:'empty',task:11};
function viewTile(t,btn) {
  state.task=t.task;
  for(const b of $('tiles').querySelectorAll('button'))b.setAttribute('aria-pressed',String(btn===b));
  const z=t.tile;
  write('tile','任务 '+t.task+'　·　组 '+z.group+'　·　行 ['+z.first_row+', '+z.end_row+')　·　列 ['+z.first_col+', '+z.end_col+')　·　实际 '+(z.end_row-z.first_row)+' × '+(z.end_col-z.first_col));
}
function group() {
  choose('offsetmode',state.offsetmode);choose('mode',state.mode);
  const s={...archive[$('kind').value],scheduling:state.mode};
  const offsets={empty:archive.offsets.offsets,equal:[0,34,68,102,137],invalid:[0,46,45,92,137]}[state.offsetmode];
  const p={...archive.offsets,offsets,task:0},m=compile(s),d=analyze(s,p);
  if(!m.ok)throw Error(m.error.message);
  write('shape','M '+s.m+' × N '+s.n+' × K '+s.k);
  write('offsets',JSON.stringify(offsets));
  show('graph',d.ok);show('gbad',!d.ok);show('gfields',d.ok);
  if(!d.ok) {
    write('gbad','拒绝此偏移表。组边界必须单调不减，偏移从 46 回到了 45。\n'+d.error.code+' · '+d.error.message);
    write('graw',json({spec:s,profile:p,analysis:d}));return;
  }
  $('gfields').replaceChildren(
    field('有效任务',d.active_tiles+' / '+d.task_bound,d.active_groups+' 个非空组'),
    field('有效 FLOPs',fmt(d.matrix_flops),s.kind==='grouped_swiglu'?'两次矩阵投影':'单次矩阵投影'),
    field('最小字节',fmt(d.min_bytes)+' B','含偏移表')
  );
  const q=d.schedule;
  write('block','tile '+q.block_m+' × '+q.block_n+' × '+q.block_k);
  write('gcaption','任务编号从 0 起 · G 为组号 · '+d.unused_slots+' 个空槽');
  write('gfoot','分块计算量 '+fmt(d.tiled_flops)+' FLOPs，含补齐。'+(state.offsetmode==='empty'?'G0 为空，跳过该组。':'四组都有数据。')+'当前调度为 '+q.mode+'，发射计划含 '+d.programs+' 个程序实例。');
  const tiles=$('tiles');tiles.replaceChildren();
  const chosen=Math.min(state.task,d.active_tiles-1);
  for(let i=0;i<d.task_bound;i++) {
    if(i>=d.active_tiles){tiles.append(el('span','—','blank'));continue;}
    const r=analyze(s,{...p,task:i}),button=el('button',String(i),'g'+r.tile.group);
    button.append(el('small','G'+r.tile.group));button.dataset.task=String(i);
    button.setAttribute('aria-label','任务 '+i+'，组 '+r.tile.group);
    const select=()=>{viewTile(r,button);write('graw',json({spec:s,profile:{...p,task:i},analysis:r})+'\n\n'+m.source)};
    button.onclick=safe(select);tiles.append(button);if(i===chosen)select();
  }
  for(const b of tiles.querySelectorAll('button'))b.setAttribute('aria-pressed',String(Number(b.dataset.task)===chosen));
}
function reference(){
  const f=Number($('scale').value);
  write('xval',f.toFixed(2));write('reference',engine.groupedReference(f));
}
let code={};
function displaySource(k) {
  choose('sourceType',k);write('psource',code[k]||'');
  $('psource').scrollTop=0;$('psource').scrollLeft=0;
}
function panel() {
  const route=$('route').value, pipe=$('pipeline').value;
  const s={...archive.matrix,n:route==='tail'?2050:2048,panel_pipeline:pipe,device:{name:route==='wrong'?'metax-c550':'metax-c500'}};
  const manifest=compile(s), native=!!manifest.native?.enabled;
  const report=analyze(s,archive.anchor);
  show('pfields',manifest.ok);show('pipelineStats',native);
  code={native:manifest.native_source,triton:manifest.source,config:json(s)};
  document.querySelector('#sourceType [data-value=native]').hidden=!native;
  document.querySelector('#sourceType [data-value=triton]').hidden=!manifest.ok;
  $('routeStatus').className=native?'pill':'pill warm';
  write('sourceTitle',manifest.ok?'生成源码':'请求参数');
  if(!manifest.ok) {
    write('routeStatus','目标不支持');
    write('pmessage','当前目标卡不支持该原生路径，未生成设备源码。\n'+manifest.error.code+' · '+manifest.error.message);
    displaySource('config');return;
  }
  if(!report.ok)throw Error(report.error.message);
  write('routeStatus',native?'原生 + 回退':'仅 Triton 回退');
  const sh=report.schedule.shared_estimate_bytes/1024;
  $('pfields').replaceChildren(field('有效块',fmt(report.active_tiles),'BF16 矩阵乘'),field('每块共享内存',fmt(sh)+' KiB','静态估计'),field('每块发布次数',native?report.panel_traffic.publications_per_block:'—',native?'调度模型':'未采用原生面板'));
  write('pmessage',native?'生成 '+manifest.native.panel_pipeline+' 面板和 Triton 回退代码。分块为 '+report.schedule.block_m+' × '+report.schedule.block_n+' × '+report.schedule.block_k+'。此处没有发射 GPU 任务。':'N 为 2050，无法整除 256。编译器保留带边界保护的 Triton 路径，未生成原生面板。');
  if(native){
    const bars=$('pipelineRows');bars.replaceChildren();
    for(const [mode,title] of [['double','双页'],['triple','三页'],['triple_prefetch','三页预取']]){
      const r=analyze({...s,panel_pipeline:mode},archive.anchor);
      const row=el('div','','pipe'+(mode===pipe?' active':'')),v=r.panel_traffic.publications_per_block;
      const bar=el('div','','bar'),fill=el('div','');fill.style.width=(v/32*100)+'%';bar.append(fill);
      row.append(el('div',title),bar,el('div',v+' 次  ·  '+(r.schedule.shared_estimate_bytes/1024)+' KiB','right'));bars.append(row);
    }
  }
  displaySource(native?'native':'triton');
}
let summary;
function replay(){
  if(summary)return;
  const d=analyze(archive.matrix,archive.profile);
  const pairs=JSON.parse(engine.replayCalls(JSON.stringify(archive.paired)));
  if(!d.ok||!pairs.ok) throw Error('无法回放原始数据');
  const ranks=Object.entries(d.attainment.records).map(([id,value])=>({id,...value,...pairs.results[id]})).sort((a,b)=>a.median_us-b.median_us);
  const valid=ranks.filter(x=>x.both_windows_pass);
  const tasks=ranks.reduce((n,x)=>n+x.samples,0);
  if(ranks.length!==177||tasks!==28320||pairs.samples!==17700||valid.length!==128||valid[0].id!=='AK8'||pairs.results.AK5.first5.synchronized_call_us.passes_drift)throw Error('原始数据与固定验收口径不符');
  for(const row of ranks){
    const option=el('option',row.id+' · '+row.median_us.toFixed(4)+' µs'+(row.both_windows_pass?'':' · 排除'));
    option.value=row.id;$('candidate').append(option);
  }
  $('candidate').value=valid[0].id;
  write('anchors','对齐大矩阵实测 '+archive.anchor.matrix_tflops.toFixed(2)+' TFLOP/s，连续拷贝 '+archive.anchor.bandwidth_gbs.toFixed(2)+' GB/s。它们只用于相同设备与功耗状态。');
  write('archiveStats','已回放 '+fmt(tasks)+' 个设备任务和 '+fmt(pairs.samples)+' 次同步调用。'+valid.length+' / '+ranks.length+' 个原型通过双窗口，其中 '+valid.filter(x=>x.meets_target).length+' 个达到了 90% 目标。当前编译器生成的代码仍待真机复验。');
  summary=ranks;
}
function historyView(){
  replay();
  const id=$('candidate').value, r=summary.find(x=>x.id===id);
  choose('quick',id);write('hHeading',id+' · 历史原型');
  $('valid').className=r.both_windows_pass?'pill':'pill warm';
  write('valid',r.both_windows_pass?'通过双窗口':'排除');
  $('hfields').replaceChildren(field('同机算力达成率',(r.compute_fraction*100).toFixed(2)+'%','以实测 GEMM 为参照'),
    field('设备任务中位数',r.median_us.toFixed(4)+' µs',r.samples+' 次独立采集'),field('有效算力',r.effective_tflops.toFixed(2),'TFLOP/s'));
  $('rate').style.width=Math.min(100,r.compute_fraction*100)+'%';
  $('rate').style.background=r.both_windows_pass?'var(--a)':'#a05e13';
  const reason=!r.first5.synchronized_call_us.passes_drift?'首五':!r.first20.synchronized_call_us.passes_drift?'首二十':'';
  write('gap',(r.both_windows_pass?(id==='AK8'?'这是通过两档窗口的最快原型。':'通过两档窗口。'):reason+'未通过漂移检查，以下仅作诊断。')+
  '达到 90% 需将单次设备任务降至 '+r.target_task_us.toFixed(4)+' µs，仍差 '+r.required_reduction_us.toFixed(3)+' µs。');
  const legs=$('legs');legs.replaceChildren();
  for(const [title,k] of [['首五','first5'],['首二十','first20']]){
    const x=r[k].synchronized_call_us, tr=el('tr','');
    for(const v of [title,x.baseline_us.toFixed(4),x.candidate_us.toFixed(4),x.max_drift_us.toFixed(4),x.passes_drift?'通过':'排除'])tr.append(el('td',v));
    legs.append(tr);
  }
  write('hraw',json({device:archive.profile.task_runs.records.find(t=>t.id===id),calls:archive.paired.results.find(t=>t.artifact===id),computed:r}));
}
// The editor hands the unmodified string to MoonBit, including duplicate keys.
let preparedFiles, selectedFile;
function invalidateSource(message='输入已更改，重新编译后查看输出。') {
  preparedFiles = undefined;
  selectedFile = undefined;
  show('compiled',false);
  write('filePreview','');
  write('sourceSize',$('sourceText').value.length+' / 32,768');
  write('sourceFormat',$('syntax').value==='ssa'?'SSA → Map':'Operator v1');
  write('sourceNotice',message);
  $('sourceStatus').className='pill off';
  write('sourceStatus','未编译');
}
function selectFile(key) {
  if(!preparedFiles?.[key]) return;
  choose('fileType',key);
  selectedFile=preparedFiles[key];
  write('fileName',selectedFile.name);
  write('filePreview',selectedFile.body);
  $('filePreview').scrollTop=0;
  $('filePreview').scrollLeft=0;
}
function compileEditor() {
  invalidateSource();
  const result=JSON.parse(engine.inspectProgram($('sourceText').value,$('syntax').value));
  if(!result.ok){
    $('sourceStatus').className='pill warm';
    write('sourceStatus','输入被拒绝');
    write('sourceNotice',result.error.code+'\n'+result.error.message);
    return;
  }
  const {source,native_source,...manifest}=result.artifact;
  const {shape,schedule,target,kind,dtype}=manifest;
  preparedFiles={
    triton:{name:'kernel.py',body:source},
    metadata:{name:'schedule.json',body:json(manifest)+'\n'},
    spec:{name:'operator.json',body:json(result.operator)+'\n'},
  };
  if(native_source) preparedFiles.native={name:'kernel.cpp',body:native_source};
  show('nativeFile',!!native_source);
  $('sourceStatus').className='pill';
  write('sourceStatus','生成成功');
  write('sourceNotice',kind+' · '+target+' · '+dtype+'  /  '+shape.m+' × '+shape.n+
    (kind.includes('matmul')||kind==='grouped_swiglu'?' × '+shape.k:'')+
    (manifest.schedule_scope==='fallback'?'。下列分块描述 Triton 回退路径。':'。'));
  $('sourceFields').replaceChildren(field('分块',schedule.block_m+' × '+schedule.block_n,'M × N'),
    field('任务上界',fmt(manifest.task_bound),'静态估算'),field('共享内存',fmt(schedule.shared_estimate_bytes/1024)+' KiB','每块估计值'));
  const p=result.preview;
  write('cpuValues',p?.output?'输出  ['+p.output.map(fmt).join(', ')+']':'未进行小样例求值');
  write('cpuDetails',p?.output?'X = ['+p.x.join(', ')+']'+(manifest.contract.requires_y?' · Y = ['+p.y.join(', ')+']':''):
    p?.note||'只对 1 至 64 个元素的 F32 逐元素、转置、行归约与 RMSNorm 示例生成参考值。');
  show('compiled',true);
  selectFile(native_source?'native':'triton');
}
function useExample(key) {
  const ssa=key==='ssa'||key==='error';
  const spec=ssa?JSON.parse(engine.sampleSSA()):key==='mean'?
    {kind:'row_reduce',dtype:'f32',m:2,n:3,reduction:'mean',expression:{op:'square',arg:{op:'x'}}}:
    {...archive.matrix,panel_pipeline:'triple'};
  if(key==='error')spec.blocks[0].operations[2].operands[0]='missing';
  $('syntax').value=ssa?'ssa':'operator';
  $('sourceText').value=json(spec);
  $('sourceText').scrollTop=0;
  choose('examples',key);
  compileEditor();
}
$('saveFile').onclick=safe(()=>{
  if(!selectedFile)return;
  const href=URL.createObjectURL(new Blob([selectedFile.body],{type:'text/plain;charset=utf-8'}));
  const a=document.createElement('a');
  a.download=selectedFile.name;
  a.href=href;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(href),1000);
});
const changed=safe(()=>{choose('examples','');invalidateSource()});
$('sourceText').oninput=changed;
$('syntax').onchange=changed;
$('runSource').onclick=safe(compileEditor);
$('sourceText').onkeydown=safe(event=>{
  if(event.key==='Enter'&&(event.ctrlKey||event.metaKey)){event.preventDefault();compileEditor()}
});
buttons('examples',useExample);
buttons('fileType',selectFile);
function openTab(tab){
  choose('tabs',tab);for(const k of ['group','panel','history','editor'])show(k,k===tab);
  if(tab==='editor'){
    if(!$('sourceText').dataset.ready){useExample('ssa');$('sourceText').dataset.ready='yes'}
  }else if(tab==='history')historyView();else if(tab==='panel')panel();else {group();reference();}
}
buttons('tabs',openTab);
buttons('mode',v=>{state.mode=v;group()});
buttons('offsetmode',v=>{state.offsetmode=v;state.task=11;group()});
buttons('sourceType',displaySource);
buttons('quick',v=>{$('candidate').value=v;historyView()});
$('kind').onchange=safe(group);$('scale').oninput=safe(reference);
$('pipeline').onchange=safe(panel);$('route').onchange=safe(panel);
$('candidate').onchange=safe(historyView);
$('reset').onclick=safe(()=>{
  $('kind').value='fused';$('scale').value='1';state.offsetmode='empty';state.mode='static';state.task=11;
  $('pipeline').value='triple';$('route').value='aligned';
  if(summary)$('candidate').value='AK8';
  $('sourceText').value='';
  delete $('sourceText').dataset.ready;
  invalidateSource();
  openTab('group');
});
safe(()=>openTab('group'))();

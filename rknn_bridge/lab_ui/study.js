'use strict';
// Every verdict comes from the Python decision engine. Editing a limit invalidates
// both the displayed verdict and the current question until a fresh reply arrives.
let studyRevision=0, reviewTimer, draft, focusTrial;
const fmt=n=>n==null?'—':Number(n.toPrecision(5)).toString();
const bytes=n=>n.toLocaleString('en-US');
const limitFields=['studyRmse','studyGroups','studySize'];
const statusLabels={confirmed:'独立复核通过',validation_only:'仅验证集达标',preview:'条件预览',
  no_match:'没有达标方案',rejected:'独立复核未通过'};
const percent=n=>(100*n).toFixed(2)+'%';

function sourceLocation(s) {
  if (s.record_tool) return '实验记录 · '+s.document+' · SHA-256 '+s.sha256.slice(0,12);
  const kind={guide:'项目手册',case:'实测案例',local:'本地文档'}[s.kind]||'本地资料';
  const lines=s.lines[0]===s.lines[1]?s.lines[0]:s.lines.join('–');
  return kind+' · '+s.document+(s.page?' · 第 '+s.page+' 页':'')+' · 第 '+lines+' 行';
}

function quoteSource(source,claims=[]) {
  const item=el('p');
  const spans=claims.filter(c=>c.ref===source.id).map(c=>[source.excerpt.indexOf(c.text),c.text])
    .filter(([i])=>i>=0).sort((a,b)=>a[0]-b[0]);
  let cursor=0;
  for (const [i,text] of spans) {
    if (i<cursor) continue;
    item.append(source.excerpt.slice(cursor,i),el('mark',text));
    cursor=i+text.length;
  }
  item.append(source.excerpt.slice(cursor));
  return item;
}

function saveDownload(content,type,filename) {
  const link=el('a');
  link.href=URL.createObjectURL(new Blob([content],{type}));
  link.download=filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}

byId('downloadAnswer').onclick=()=>{
  if (!exchange?.data.schema_version) return;
  saveDownload(JSON.stringify(exchange.data,null,2),'application/json','rknn-answer-'+Date.now()+'.json');
};

async function downloadCase(isReport) {
  if (isReport ? !report : !decision || decision.preview) return;
  const record=isReport?report:study;
  const name=byId(isReport?'reportCaseName':'caseName').value.trim();
  const note=isReport?'reportCaseNote':'saveCaseNote';
  const current=()=>record===(isReport?report:study);
  try {
    const kind=isReport?'report':'study';
    const key=kind+'_id';
    const file=await postJson('/api/'+kind+'/case',{[key]:record[key],name:name||undefined});
    if (!current()) return;
    saveDownload(file.markdown,'text/markdown;charset=utf-8',file.filename);
    status(note,'已生成 '+file.filename+'，本次会话的索引保持不变。');
  } catch(e) {
    if (current()) status(note,e.message,true);
  }
}
byId('saveCaseButton').onclick=()=>downloadCase(false);
byId('saveReportButton').onclick=()=>downloadCase(true);

function classificationLine(c,n) {
  const parts=['Top-1 · '+n+' 组带标签样本','ONNX '+percent(c.top1.reference)];
  if (c.top1.baseline!=null) parts.push('基线 '+percent(c.top1.baseline));
  parts.push('当前 '+percent(c.top1.candidate));
  const pairs=c.vs_baseline||c.vs_reference;
  parts.push('相对'+(c.vs_baseline?'基线':'ONNX')+'纠正 '+pairs.rescued+' 例，新增错误 '+pairs.regressed+' 例');
  if (pairs.first_regressions.length) parts.push('优先复查第 '+pairs.first_regressions.join('、')+' 组');
  return parts.join(' · ');
}

function showClassAudit(data) {
  const peaks=[];
  for (const item of data.outputs) {
    const peak=item.squared_error_peak;
    if (peak?.share) peaks.push(item.name+' 第 '+peak.sample+' 组贡献了 '+percent(peak.share)+' 的平方误差。');
  }
  byId('errorShares').hidden=!peaks.length;
  byId('errorShares').textContent=peaks.join(' ');
  const c=data.classification, rows=byId('recallRows');
  rows.replaceChildren();
  byId('recallPanel').hidden=!c?.per_class?.length;
  if (!c?.per_class?.length) return;
  const pairs=c.vs_reference;
  const identities=c.new_errors?.pairs||[];
  byId('confusions').textContent=(c.gate==='rejected'?'新增错误超限，拒绝推荐。':'')
    +identities.map(p=>p.float+' → '+p.quantized+'　样本 '+p.samples.join('、')+(p.count>p.samples.length?'…':'')).join('　');
  byId('recallStatus').textContent='相对 ONNX 纠正 '+pairs.rescued+' 例，新增错误 '+pairs.regressed
    +' 例。按召回率降幅排序，显示 '+c.per_class.length+' / '+c.observed_classes+' 个实测类别。';
  for (const entry of c.per_class) {
    const d=entry.vs_reference, first=d.first_regression;
    const row=el('tr');
    if (d.recall_drop>0) row.className='lost';
    row.append(el('td',entry.label),el('td',entry.samples),el('td',percent(entry.recall.reference)),
      el('td',percent(entry.recall.candidate),d.recall_drop>0?'higher':d.recall_drop<0?'lower':''),
      el('td',d.rescued+' / '+d.regressed),el('td',first?'#'+first.row+' → '+first.predicted:'—'));
    rows.append(row);
  }
}

function groupLabel(row) {
  return row.groups.map(i=>study.study.groups[i].name).join(' + ')||'PTQ';
}

function constraintName(problem) {
  if (problem.metric==='new_errors') return '相对 ONNX 的新增错误数';
  return problem.output??(problem.metric==='bytes'?'文件字节数':'FP16 分支数');
}

function violationText(problem) {
  // Show the unrounded inputs when rounding could disguise a failure.
  const exact=fmt(problem.actual)===fmt(problem.limit);
  return constraintName(problem)+' '+(exact?problem.actual:fmt(problem.actual))+' > '+(exact?problem.limit:fmt(problem.limit));
}

function renderHeader() {
  const s=study.study, d=decision;
  const focus=s.trials.find(t=>t.id===(d.selected||d.closest));
  const output=byId('studyOutput').value;
  const confirm=!d.preview?s.confirmation:null;
  const test=study.test && d.status==='confirmed'?study.test:null;
  byId('studyChip').textContent=s.target.toUpperCase()+'  /  TOOLKIT2 '+s.sdk_version+'  /  PC 模拟器';
  const badge=byId('decisionStatus');
  badge.textContent=(d.preview && d.status!=='preview'?'预览 · ':'')+statusLabels[d.status];
  badge.className=d.recommended?'pass':d.status==='preview'?'preview':'reject';
  byId('winnerTitle').textContent=(d.selected?'':'最接近 · ')+focus.id+'  '+groupLabel(focus);
  const figures=byId('studyFigures');
  figures.replaceChildren();
  function figure(label,value) {
    const item=el('div');
    item.append(el('span',label),el('b',value,'mono'));
    figures.append(item);
  }
  figure('PTQ 基线 RMSE',fmt(s.trials[0].rmse[output]));
  figure('候选验证 RMSE',fmt(focus.rmse[output]));
  if (confirm) figure('留出 RMSE',fmt(confirm.holdout[output]));
  else figure('模型字节数',bytes(focus.bytes));
  if (test) figure('独立测试 Top-1',percent(test.classification.top1.candidate));
  const issues=[...(d.violations[focus.id]||[]),...(d.recheck.validation||[]),...(d.recheck.holdout||[])];
  let foot='按各输出的阈值筛选，同等达标条件下优先选择体积小的模型。';
  if (test) {
    const c=test.classification;
    foot=test.samples+' 个独立样本 · PTQ '+percent(c.top1.baseline)+' → 搜索所选方案 '+percent(c.top1.candidate)
      +' · 纠正 '+c.vs_baseline.rescued+' 例，新增错误 '+c.vs_baseline.regressed+' 例。普通模型 PTQ 答对 '
      +test.ordinary_ptq_correct+' 例。';
  } else if (issues.length) {
    foot=(d.status==='rejected'?'重新编译复核超限，未生成推荐模型。':'未推荐模型。')+issues.map(violationText).join('，');
  } else if (d.status==='validation_only') foot='本次未提供留出集，请用未见数据独立复核。';
  if (d.preview) foot='仅复算已有测量，新条件尚未独立复核。'+(issues.length?foot:'');
  const peak=study.holdout_report?.outputs.find(o=>o.name===output)?.squared_error_peak;
  if (!d.preview && peak?.share) foot+=' 留出集第 '+peak.sample+' 组占平方误差的 '+percent(peak.share)+'。';
  byId('studyFoot').textContent=foot;
}

function detail(row) {
  if (!decision) return;
  const box=byId('trialDetail');
  focusTrial=row.id;
  box.replaceChildren();
  for (const tr of byId('trials').rows) {
    tr.classList.toggle('focus',row.id===tr.dataset.id);
    tr.querySelector('button').setAttribute('aria-pressed',String(row.id===tr.dataset.id));
  }
  box.append(el('h3',row.id+' · '+groupLabel(row)));
  if (row.error) box.append(el('p','本次 SDK 尝试失败，请查阅编译日志。','alert'));
  else {
    for (const [name,value] of Object.entries(row.rmse)) {
      const limit=decision.limits.rmse[name];
      const line=el('div',null,'row between');
      line.append(el('span',name,'mono'),el('span','RMSE '+numberText(value)+(limit==null?' · 未设上限':' / '+limit),
        value>limit?'alert mono':'mono'));
      box.append(line);
    }
    const issues=decision.violations[row.id];
    if (issues.length) box.append(el('p',issues.map(violationText).join('，'),'alert'));
  }
  if (row.groups.length) {
    const layers=row.groups.flatMap(i=>study.study.groups[i].layers);
    const list=el('details');
    list.append(el('summary','请求 FP16 的 '+layers.length+' 个 SDK 层'),el('p',layers.join(' · '),'mono'));
    box.append(list);
  }
  box.append(el('p','配方 '+row.id+'.json · 实际算子精度以编译日志为准。','hint'));
}

function renderStudy(allowManual=false) {
  const s=study.study, d=decision, name=byId('studyOutput').value;
  const successful=s.trials.filter(t=>!t.error);
  const max=Math.max(...successful.map(t=>t.rmse[name]));
  const rows=byId('trials');
  rows.replaceChildren();
  renderHeader();
  const budget=s.trials.length+(s.confirmation?1:0);
  byId('trialCount').textContent='编译 '+budget+' / '+s.budget+' 次 · 验证达标 '+d.feasible.length+' / '+s.trials.length+' 个方案';
  for (const row of s.trials) {
    const tr=el('tr'), id=el('td'), pick=el('button',row.id,'text-button mono');
    tr.dataset.id=row.id;
    pick.type='button';
    pick.onclick=()=>detail(row);
    id.append(pick);
    if (d.frontier.includes(row.id)) id.append(el('span',' ◆','diamond'));
    const metric=el('td',row.error?'—':fmt(row.rmse[name]));
    const label=el('td',row.groups.length?groupLabel(row):'PTQ','branch');
    if (!row.error) {
      const bar=el('span',null,'measure'), segment=el('i');
      segment.style.width=(max?row.rmse[name]/max*100:0)+'%';
      bar.append(segment);metric.append(bar);
    }
    const ok=d.feasible.includes(row.id);
    const state=row.error?'失败':d.selected===row.id?(d.status==='rejected'?'复核失败':d.preview?'预选':'入选'):ok?'达标':'超限';
    tr.append(id,label,metric,el('td',row.error?'—':bytes(row.bytes)),
      el('td',state,ok&&state!=='复核失败'?'lower':'higher'));
    rows.append(tr);
  }
  detail(s.trials.find(t=>t.id===focusTrial)||s.trials.find(t=>t.id===(d.selected||d.closest)));
  const range=d.coverage;
  const count=range.search_space.length>9?'超过 10 亿':range.search_space;
  byId('limitsNote').textContent='原搜索空间 '+count+' 种 · '+(range.exhaustive?'已全部测量':'已尝试 '+range.attempted+' 种')
    +(range.failed?'，失败 '+range.failed+' 种':'')+' · 同时检查 '+Object.keys(d.limits.rmse).length+' 个输出。修改条件只预览。';
  byId('studyContent').classList.remove('updating');
  byId('sweepPanel').hidden=d.preview||!study.sweep;
  byId('saveCase').hidden=d.preview;
  status('studyNote','');
  if (tab==='study') {
    const retain=allowManual && byId('context').value==='manual';
    if (retain) {
      if (!byId('context').querySelector('[value=study]')) {
        byId('context').add(new Option('混合精度实验','study'),0);
        byId('context').value='manual';
      }
    } else chooseContext();
  }
}

function setLimits(limits) {
  draft={...limits,rmse:{...limits.rmse}};
  byId('studyRmse').value=draft.rmse[byId('studyOutput').value]??'';
  byId('studyGroups').value=draft.fp16_groups??'';
  byId('studySize').value=draft.bytes??'';
}

function recompute() {
  const current=++studyRevision;
  clearTimeout(reviewTimer);
  decision=null;focusTrial=null;
  byId('sweepPanel').hidden=true;
  byId('saveCase').hidden=true;
  status('saveCaseNote','');
  byId('studyContent').classList.add('updating');
  if (tab==='study' && byId('context').value==='study') resetQuestion();
  updateControls();
  if (limitFields.some(id=>!byId(id).validity.valid || (id!=='studyRmse'&&byId(id).value!==''&&!Number.isSafeInteger(byId(id).valueAsNumber)))) {
    status('studyNote','请核对输入范围。字节数和组数须为整数，RMSE 不能为负。',true);
    return;
  }
  const number=id=>byId(id).value===''?null:byId(id).valueAsNumber;
  const output=byId('studyOutput').value, value=number('studyRmse');
  if (value===null) delete draft.rmse[output];
  else Object.defineProperty(draft.rmse,output,{value,enumerable:true,configurable:true,writable:true});
  draft.bytes=number('studySize');
  draft.fp16_groups=number('studyGroups');
  if (!Object.keys(draft.rmse).length) {
    status('studyNote','请至少为一个输出填写 RMSE 上限。',true);
    return;
  }
  status('studyNote','正在复算…');
  reviewTimer=setTimeout(async()=>{
    try {
      const result=await postJson('/api/study/review',{study_id:study.study_id,limits:draft});
      if (current!==studyRevision) return;
      decision=result;
      renderStudy(true);
    } catch(e) {
      if(current===studyRevision)status('studyNote',e.message,true);
    }
  },160);
}

async function loadStudy(file,kind,scale=32) {
  const current=++studyRevision;
  clearTimeout(reviewTimer);
  study=null;decision=null;focusTrial=null;
  byId('caseName').value=kind==='digits'?'手写数字倍率'+scale:kind==='demo'?'灰度与边缘双输出':kind==='mnist'?'MNIST12':'';
  byId('saveCase').open=false;
  status('saveCaseNote','');
  if (tab==='study') chooseContext();
  byId('studyContent').hidden=true;
  status('studyNote','读取并核对实验数据…');
  for (const [id,type] of [['digitsDemo','digits'],['studyDemo','demo'],['cnnDemo','mnist']]) {
    byId(id).setAttribute('aria-pressed',String(type===kind));
  }
  try {
    if (file && file.size>2*1024*1024) throw Error('实验记录超过 2 MiB。');
    const data=file?await callApi('/api/study',{method:'POST',headers:{'Content-Type':'application/json'},body:file})
        :await callApi('/api/study/'+kind+(kind==='digits'?'/'+scale:''));
    if (current!==studyRevision) return;
    study=data; decision=data.decision;
    const s=data.study, sets=s.splits;
    const caption=file?file.name:kind==='digits'?'手写数字 · '+(scale===1?'原始模型对照':'单隐藏通道放大 '+scale+' 倍的压力实验')
      :kind==='mnist'?'MNIST-12 · 公开 CNN 原始权重':'灰度与边缘双输出 · 合成图像';
    byId('studyCaption').textContent=caption+' · '+sets.calibration.rows+' 校准 / '+sets.validation.rows+' 验证'
      +(sets.holdout?' / '+sets.holdout.rows+' 留出':'');
    const select=byId('studyOutput');
    select.replaceChildren();
    for(const name of Object.keys(s.trials[0].rmse)) select.add(new Option(name,name));
    select.value=Object.keys(s.limits.rmse)[0];
    setLimits(s.limits);
    if (study.sweep) renderSweep();
    byId('studyContent').hidden=false;
    renderStudy();
  } catch(e) {
    if(current===studyRevision) {
      status('studyNote',e.message,true);
      byId('studyCaption').textContent='请导入 tune 导出的 study.json。';
    }
  }
}

function renderOperation(data) {
  const names={selection:'条件筛选',one_group:'限制一组 FP16',ptq_size:'限制 PTQ 体积',
    interaction:'分支组合',holdout:'独立复核',board:'板端验证',benchmark:'SDK 对照实验'};
  const box=byId('actions');
  box.append(el('h3','只读分析 · '+(names[data.operation] || data.sources?.[0]?.title || data.operation)));
  if (data.proposed_limits) {
    const apply=el('button','在实验中预览这组条件','line');
    apply.onclick=()=>{setLimits(data.proposed_limits);recompute();byId('studyTitle').scrollIntoView({block:'nearest'});};
    box.append(apply);
  }
}

function appendStudy(lines) {
  const s=study.study;
  lines.push('## 混合精度实验',plain(byId('studyCaption').textContent),plain(byId('studyChip').textContent),
    '模型 SHA-256 '+s.model_sha256,plain(byId('decisionStatus').textContent)+' · '+plain(byId('winnerTitle').textContent),
    plain(byId('studyFoot').textContent),'约束 '+plain(JSON.stringify(decision.limits)));
  for (const [name,split] of Object.entries(s.splits)) lines.push(name+' SHA-256 '+split.sha256);
  for (const row of s.trials) {
    lines.push('- '+row.id+' '+plain(groupLabel(row))+(row.error?' 编译失败':'　'+row.bytes+' 字节　'
      +Object.entries(row.rmse).map(([name,v])=>plain(name)+' RMSE '+numberText(v)).join('，')));
  }
  if (s.confirmation && !decision.preview) lines.push('独立复核 '+plain(JSON.stringify(s.confirmation)));
  if (study.test && !decision.preview) {
    lines.push('## SDK 对照实验',plain(byId('sweepConclusion').textContent),
      plain(byId('balanceConclusion').textContent),plain(byId('balanceExplanation').textContent),
      plain(byId('balanceDigest').textContent));
    for (const [key,label] of sweepMethods) {
      const m=study.test.comparison.methods[key];
      lines.push('- '+label+'　'+m.bytes+' 字节　验证 RMSE '+m.validation_rmse+'　Top-1 '+m.correct+'/'+study.test.samples
        +(m.vs_ptq?'　相对 PTQ 新增错误 '+m.vs_ptq.regressed+' 例':''));
    }
  }
}

byId('studyTab').onclick=()=>openTab('study');
byId('digitsDemo').onclick=()=>loadStudy(null,'digits');
byId('cnnDemo').onclick=()=>loadStudy(null,'mnist');
byId('studyDemo').onclick=()=>loadStudy(null,'demo');
bindUpload('studyInput','studyDrop',file=>loadStudy(file,'file'));
byId('restoreStudy').onclick=()=>{setLimits(study.study.limits);recompute();};
byId('studyOutput').onchange=()=>{
  byId('studyRmse').value=draft.rmse[byId('studyOutput').value]??'';
  if (decision) renderStudy(true); else recompute();
};
for(const id of limitFields) byId(id).oninput=recompute;
callApi('/api/knowledge').then(info=>{
  byId('libraryTitle').textContent='本地知识库 · '+info.documents.length+' 份文档 / '+info.chunks+' 个片段';
  for (const doc of info.documents) byId('libraryDocs').append(el('p',doc.document+' · '+doc.chunks+' 段 · '+doc.sha256.slice(0,10),'mono'));
}).catch(()=>{byId('libraryTitle').textContent='知识库状态暂不可用';});
async function openLocation() {
  const studio=location.pathname==='/lab';
  const home=byId('studioHome');
  home.hidden=!studio;
  const run=studio && location.hash.match(/^#run\/([a-f0-9]{24})\/(study|report|validation|holdout)\.json$/);
  if (run) {
    const [,id,kind]=run, panel=kind==='study'?'study':'report';
    home.href='/#jobs/'+id;
    openTab(panel,'run');
    status(panel+'Note','正在核对任务产物…');
    try {
      const result=await fetch('/api/studio/jobs/'+id+'/files/'+kind+'.json');
      if (!result.ok) throw Error('任务记录已移除或指纹不匹配。请返回转换工作台核对。');
      const file=new File([await result.blob()],kind+'.json',{type:'application/json'});
      if (location.hash!==run[0]) return;
      if (panel==='study') await loadStudy(file,'upload');
      else await importReport(file);
    } catch(error) { status(panel+'Note',error.message,true); }
    return;
  }
  home.href='/';
  if (location.hash.startsWith('#records')) {
    byId('recordSelect').value='';
    if (tab==='records') refreshLibrary();
    else openTab('records');
    return;
  }
  openTab(location.hash==='#audio'?'audio':['#report','#mnist'].includes(location.hash)?'report':'study',
    location.hash==='#mnist-study'?'mnist':null);
  if (location.hash==='#mnist') importReport(null,'mnist');
  if (location.hash==='#sweep') byId('sweepPanel').open=true;
}
openLocation();
window.addEventListener('hashchange',openLocation);

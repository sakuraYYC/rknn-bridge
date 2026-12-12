'use strict';

let recordRevision=0, activeFact=null;

function metricPlot(table,{title,options,initial,selectLabel,id,sliderLabel,plotLabel,labels,paired=false}) {
  const section=el('section',null,'timing');
  const header=el('div',null,'row between');
  const select=el('select'), plot=document.createElementNS('http://www.w3.org/2000/svg','svg');
  const slider=el('input'), caption=el('output'), legend=el('div',null,'timing-legend');
  if (paired) section.classList.add('paired');
  options.forEach((option,i)=>select.add(new Option(option,String(i))));
  select.setAttribute('aria-label',selectLabel);
  select.selectedIndex=Math.max(0,initial);
  slider.type='range';slider.min='1';slider.step='1';slider.id=id;
  slider.setAttribute('aria-label',sliderLabel);
  plot.setAttribute('viewBox','0 0 600 164');
  plot.setAttribute('role','img');
  plot.setAttribute('aria-label',plotLabel);
  caption.setAttribute('for',slider.id);
  for (const label of labels) legend.append(el('span',label));
  header.append(el('h3',title),select);
  section.append(header,legend,plot,slider,caption);
  table.append(section);
  const append=(tag,attrs,value='')=>{
    const child=document.createElementNS(plot.namespaceURI,tag);
    for (const [key,v] of Object.entries(attrs)) child.setAttribute(key,v);
    child.textContent=value;
    plot.append(child);
    return child;
  };
  return {select,plot,slider,caption,append};
}

function drawTimings(table,jobs) {
  const {select,plot,slider,caption,append}=metricPlot(table,{
    title:'逐轮时延 · ms',options:jobs.map(j=>j.package+' · 掩码 '+j.mask),
    initial:jobs.findIndex(j=>j.timings.some(t=>t.total_ms>j.budget_ms)),
    selectLabel:'查看任务时延',id:'roundSlider',sliderLabel:'选择调度轮次',
    plotLabel:'各轮排队与运行时间堆叠图，虚线表示预算',labels:['排队','运行','超时','预算']
  });
  function paint() {
    plot.replaceChildren();
    const job=jobs[select.selectedIndex],rows=job.timings,budget=job.budget_ms;
    const peak=Math.max(...rows.map(r=>r.total_ms)), bound=Math.max(1e-9,budget,peak)*1.08;
    const step=548/rows.length, y=t=>149-138*(t/bound);
    for (let i=0;i<=3;i++) {
      const t=bound*i/3;
      append('line',{x1:44,x2:592,y1:y(t),y2:y(t),stroke:'#dce6df'});
      append('text',{x:39,y:y(t)+5,'text-anchor':'end',fill:'#52685f','font-size':13},Number(t.toPrecision(3)));
    }
    rows.forEach((r,i)=>{
      const x=44+i*step+step*.09,width=step*.82;
      append('rect',{x,width,y:y(r.queue_ms),height:149-y(r.queue_ms),fill:'#5964a7'});
      append('rect',{x,width,y:y(r.total_ms),height:Math.max(0,y(r.queue_ms)-y(r.total_ms)),
        fill:r.total_ms>budget?'#bc5726':'#23815c'});
    });
    append('line',{x1:44,x2:592,y1:y(budget),y2:y(budget),stroke:'#182e25','stroke-dasharray':'5 4','stroke-width':1.6});
    const cursor=append('rect',{y:8,width:Math.max(3,step),height:144,fill:'none',stroke:'#152b22','stroke-width':1.5});
    slider.max=String(rows.length);
    slider.value=String(1+rows.findIndex(t=>t.total_ms===peak));
    slider.oninput=()=>{
      const i=Number(slider.value)-1,r=rows[i];
      cursor.setAttribute('x',44+i*step);
      caption.textContent='第 '+slider.value+' / '+rows.length+' 轮 · 排队 '+r.queue_ms.toFixed(4)
        +' + 运行 '+r.run_ms.toFixed(4)+' = '+r.total_ms.toFixed(4)+' ms · 预算 '+budget+' ms · '
        +(r.total_ms>budget?'超时':'按时');
    };
    plot.onclick=event=>{
      const bounds=plot.getBoundingClientRect();
      slider.value=String(1+Math.floor(((event.clientX-bounds.left)*600/bounds.width-44)/step));
      slider.oninput();
    };
    slider.oninput();
  }
  select.onchange=paint;
  paint();
}

function drawComparison(table,{jobs,rounds}) {
  const {select,plot,slider,caption,append}=metricPlot(table,{
    title:'每组超时次数',options:jobs.map(j=>j.package+' · '+j.budget_ms+' ms'),
    initial:jobs.findIndex(j=>j.same.timeouts!==j.disjoint.timeouts),paired:true,
    selectLabel:'查看复测任务',id:'pairSlider',sliderLabel:'选择复测组',
    plotLabel:'各组同核和分核的超时次数，满格表示每轮都超时',labels:['同核','分核']
  });
  function paint() {
    plot.replaceChildren();
    const job=jobs[select.selectedIndex],a=job.same.timeouts_by_pair,b=job.disjoint.timeouts_by_pair;
    const step=548/a.length, height=t=>118*t/rounds;
    for (const t of new Set([0,Math.floor(rounds/2),rounds])) {
      const y=134-height(t);
      append('line',{x1:41,x2:589,y1:y,y2:y,stroke:'#dce6df'});
      append('text',{x:35,y:y+4,'text-anchor':'end',fill:'#52685f','font-size':13},t);
    }
    a.forEach((t,i)=>{
      const x=41+i*step;
      [t,b[i]].forEach((count,arm)=>append('rect',{x:x+step*(.14+.39*arm),width:.33*step,
        y:134-height(count),height:height(count),fill:arm?'#23815c':'#5964a7'}));
      if (a.length<=16 || i%2===0)
        append('text',{x:x+step*.5,y:155,'text-anchor':'middle',fill:'#52685f','font-size':13},i+1);
    });
    const cursor=append('rect',{y:10,width:step,height:129,fill:'none',stroke:'#152b22','stroke-width':1.5});
    slider.max=String(a.length);
    slider.value=String(1+b.indexOf(Math.max(...b)));
    slider.oninput=()=>{
      const i=Number(slider.value)-1;
      cursor.setAttribute('x',41+i*step);
      caption.textContent='第 '+slider.value+' / '+a.length+' 组 · '+(i%2?'先分核':'先同核')+
        ' · 同核超时 '+a[i]+'/'+rounds+' · 分核超时 '+b[i]+'/'+rounds;
    };
    plot.onclick=event=>{
      const bounds=plot.getBoundingClientRect();
      slider.value=String(1+Math.floor(((event.clientX-bounds.left)*600/bounds.width-41)/step));
      slider.oninput();
    };
    slider.oninput();
  }
  select.onchange=paint;
  paint();
}

function drawScoreBins(table,rows) {
  const methods={abs:'Abs(x)',negmax:'Max(x, Neg(x))',mulmax:'Max(x, −1×x)'};
  const {select,plot,slider,caption,append}=metricPlot(table,{
    title:'按浮点输出分组 · 板端 RMSE',options:Object.values(methods),initial:0,
    selectLabel:'对照表达式',id:'softsignSlider',sliderLabel:'选择浮点输出区间',
    plotLabel:'每组比较原表达式与对照表达式的误差，竖虚线为零点',labels:['Max(x, 0−x)','对照表达式']
  });
  plot.parentElement.classList.add('score-bins');
  const step=540/rows.length, peak=Math.max(...rows.map(r=>r.rmse.submax));
  const bound=Math.max(.05,Math.ceil(peak*20)/20), height=v=>117*v/bound;
  slider.max=String(rows.length);
  slider.value=String(1+rows.findIndex(r=>r.rmse.submax===peak));
  function paint() {
    plot.replaceChildren();
    const method=Object.keys(methods)[select.selectedIndex];
    for (const t of [0,bound/2,bound]) {
      const y=132-height(t);
      append('line',{x1:45,x2:585,y1:y,y2:y,stroke:'#dce6df'});
      append('text',{x:39,y:y+5,'text-anchor':'end',fill:'#52685f','font-size':13},Number(t.toPrecision(3)));
    }
    rows.forEach((r,i)=>{
      const x=45+i*step;
      [r.rmse.submax,r.rmse[method]].forEach((v,arm)=>append('rect',{x:x+step*(.11+.4*arm),
        width:.37*step,y:132-height(v),height:height(v),fill:arm?'#23815c':'#5964a7'}));
      if (r.lo===0) append('line',{x1:x,x2:x,y1:6,y2:137,stroke:'#182e25','stroke-dasharray':'4 4'});
      if (i===0 || r.lo===0 || i%2===1) append('text',{x,y:155,'text-anchor':'middle',
        fill:'#52685f','font-size':13},r.lo);
    });
    append('text',{x:585,y:155,'text-anchor':'middle',fill:'#52685f','font-size':13},rows.at(-1).hi);
    const cursor=append('rect',{y:8,width:step,height:128,fill:'none',stroke:'#152b22','stroke-width':1.5});
    slider.oninput=()=>{
      const i=Number(slider.value)-1,r=rows[i];
      cursor.setAttribute('x',45+i*step);
      caption.textContent='区间 ['+r.lo+', '+r.hi+') · '+r.count+' 个输出值 · 原写法 '+r.rmse.submax.toFixed(6)
        +' · '+methods[method]+' '+r.rmse[method].toFixed(6);
    };
    plot.onclick=event=>{
      const box=plot.getBoundingClientRect();
      slider.value=String(1+Math.floor(((event.clientX-box.left)*600/box.width-45)/step));
      slider.oninput();
    };
    slider.oninput();
  }
  select.onchange=paint;
  paint();
}

function askUsingRecord(question) {
  byId('context').value='record';
  resetQuestion();
  byId('question').value=question;
  byId('ask').requestSubmit();
  byId('ask').scrollIntoView({block:'nearest'});
}

function showRanks(section,row,baseline) {
  section.replaceChildren();
  const valid=Object.entries(row.methods).filter(([,scores])=>scores.board||scores.simulator);
  if (!valid.length) return;
  const title=el('h3','#'+row.sample+'　真值 '+row.truth+' · 浮点预测 '+row.float);
  const cards=el('div',null,'rank-cards');
  const duplicate=valid.length===2 && ['board','simulator'].every(key=>
    JSON.stringify(valid[0][1][key])===JSON.stringify(valid[1][1][key]));
  for (const [key,scores] of valid) {
    if (duplicate && key==='baseline') continue;
    const scope=duplicate?'候选与 '+baseline:(key==='candidate'?'候选':baseline);
    for (const [side,label] of [['simulator','模拟器'],['board','板端']]) {
      if (!scores[side]) continue;
      const [first,a,second,b]=scores[side],tied=a===b;
      const card=el('div',null,'rank-card'+(tied?' tied':''));
      const head=el('div',null,'row between');
      head.append(el('strong',scope+' · '+label),el('span',tied?'最高分并列':'分差 '+Number((a-b).toPrecision(5))));
      card.append(head);
      for (const [id,value] of [[first,a],[second,b]]) {
        const line=el('div',null,'row between');
        line.append(el('span','类别 '+id+(id===first?' · 选中':'')),el('span',String(Number(value.toPrecision(9))),'mono'));
        card.append(line);
      }
      cards.append(card);
    }
  }
  section.append(title,cards);
  if (cards.querySelector('.tied')) section.append(el('p','最高分相同时取最小类别下标。分数来自模型原始输出。','hint'));
}

function drawBoardLookup(table,{total,full,examples,baseline}) {
  const form=el('form',null,'row board-lookup'),input=el('input');
  const label=el('label','样本编号'),submit=el('button','核对预测','line');
  const choices=el('div',null,'row rank-choices'),preview=el('section',null,'rank-preview');
  preview.setAttribute('aria-live','polite');
  const paint=(extra)=>{
    const number=input.valueAsNumber;
    const row=examples.find(item=>item.sample===number)||extra;
    for (const button of choices.children) button.setAttribute('aria-pressed',String(+button.value===number));
    if (row?.sample===number) showRanks(preview,row,baseline);
    else preview.replaceChildren();
  };
  label.htmlFor='boardRowNumber';
  input.type='number';input.id=label.htmlFor;input.min='1';input.max=String(total);
  input.required=true;input.step='1';input.value=examples.length?String(examples[0].sample):'';
  input.placeholder=full?'1 – '+total:'已抽查编号';
  input.oninput=()=>paint();
  submit.type='submit';
  form.append(label,input,submit);
  form.onsubmit=event=>{
    event.preventDefault();
    if (form.reportValidity()) askUsingRecord('样本 #'+input.valueAsNumber+' 的模拟器和板端结果一致吗？');
  };
  for (const row of examples) {
    const button=el('button','#'+row.sample,'line');
    button.value=row.sample;button.type='button';
    button.onclick=()=>{input.value=row.sample;paint();};
    choices.append(button);
  }
  preview.id='rankPreview';
  preview.addEventListener('ranking',event=>paint(event.detail));
  table.append(form,choices,preview);
  paint();
  if (total>32) table.append(el('p','下表优先列出类别变化或最高分并列的样本。类别按模拟器 / 板端排列。','hint'));
}

function drawLanguage(table, {samples, trials, pooled, trial_count, comparison_invalid}) {
  const section=el('section',null,'language-review');
  const tabs=el('div',null,'row rank-choices');
  const heading=el('h3'),hint=el('p',null,'hint'),cards=el('div',null,'rank-cards');
  const slider=el('input'),actions=el('div',null,'row');
  const ask=el('button','询问当前试算','line'),all=el('button','哪些题会改变结论？','line');
  const pct=value=>(value*100).toFixed(2)+'%';
  const first=trials[0];
  const canOmit=first.examples.length>0;
  let view='original';
  slider.type='range';slider.min='1';slider.max=String(first.examples.length||1);slider.value='1';
  slider.setAttribute('aria-label','暂时移除的题号');
  ask.type=all.type='button';
  all.onclick=()=>askUsingRecord('逐题移除会改变 RKLLM 验收结论吗？');
  ask.onclick=()=>askUsingRecord(view==='pool'?'两批问答合并试算后，RKLLM 哪档达标？':
    'RKLLM 去掉第 '+slider.value+' 题后会怎样？');
  const modes=[['original','正式验收'],['omit','逐题移除'],['pool','两批合并试算']];
  for (const [name,title] of modes) {
    if ((name==='pool'&&!pooled)||(name==='omit'&&!canOmit)) continue;
    const button=el('button',title,'line');
    button.type='button';button.value=name;
    button.onclick=()=>{view=name;paint();};
    tabs.append(button);
  }
  function paint() {
    const omit=view==='omit',merge=view==='pool',n=slider.valueAsNumber;
    for (const b of tabs.children) b.setAttribute('aria-pressed',String(b.value===view));
    slider.hidden=!omit;actions.hidden=view==='original';all.hidden=!omit;
    cards.replaceChildren();
    heading.textContent=merge
      ?pooled.holdouts.map(h=>h.samples).join(' + ')+' 题 · 合并试算'
      :omit?'移除第 '+n+' 题 · 剩余 '+(samples-1)+' 题':'独立留出 · '+samples+' 题';
    hint.textContent=merge
      ?'同档模型指纹一致。按答案 token 加权，沿用本轮门槛。事后试算不改变两次正式结论。'
      :omit?'每次只排除一道题，其余题目与原门槛保持不变。'+
        (samples>first.examples.length?'滑块展示前 '+first.examples.length+' 题。':'')+
        '题号从去重后的第 1 条起算。'
      :'PC 逐 token 对照 · 浮点困惑度 '+first.float_perplexity.toFixed(4)+'。'+
        (canOmit?'':'只有一道题，无法进行逐题移除。');
    if (trials.length<trial_count) hint.textContent+=' 仅展示前 '+trials.length+' 档。';
    trials.forEach((trial,i)=>{
      const t=merge?pooled.trials[i]:omit?trial.examples[n-1]:trial;
      const card=el('div',null,'rank-card'+(t.passed?'':' tied'));
      const line=(a,b)=>{
        const row=el('div',null,'row between');
        row.append(el('span',a),el('span',b,'mono'));card.append(row);
      };
      line(trial.id+' · hybrid_rate='+trial.hybrid_rate,t.passed?'通过':'未通过');
      line('一致率',pct(t.token_agreement));
      line('相同 / 总 token',t.matches+' / '+t.tokens);
      line('困惑度',t.perplexity==null?'超出范围':t.perplexity.toFixed(4));
      if (omit) {
        line('本题匹配',(trial.matches-t.matches)+' / '+(trial.tokens-t.tokens));
        line('本次结论',t.changed?'发生变化':'不变');
        line('改变结论的题数',trial.flips+' / '+trial.examined);
      } else if (merge) {
        line('与本轮正式结论相比',trial.passed===t.passed?'一致':'不同');
      }
      cards.append(card);
    });
  }
  slider.oninput=paint;
  actions.append(ask,all);
  section.append(tabs,heading,hint,slider,cards,actions);
  if (comparison_invalid) {
    section.append(el('p','两批试算资料未通过复核。已保留本轮正式验收，请用 check-rkllm 核对问答和报告。','hint'));
  }
  table.append(section);
  paint();
}

function showFact(panel) {
  activeFact=panel;
  for (const button of byId('recordTools').children)
    button.setAttribute('aria-pressed',String(button.dataset.operation===panel.operation));
  byId('recordFile').textContent=panel.source;
  byId('recordType').textContent=panel.name;
  byId('recordSummary').textContent=panel.sample_range?.caption||panel.summary;
  byId('recordHash').textContent='证据 SHA-256  '+panel.digest;
  const table=byId('recordTable');
  table.replaceChildren();
  if (panel.jobs) drawTimings(table,panel.jobs);
  if (panel.comparison) drawComparison(table,panel.comparison);
  if (panel.score_bins) drawScoreBins(table,panel.score_bins);
  if (panel.sample_range) drawBoardLookup(table,panel.sample_range);
  let rows=table;
  if (panel.language) {
    drawLanguage(table,panel.language);
    rows=el('details',null,'language-details');
    rows.append(el('summary','查看原始验收明细'));
    table.append(rows);
  }
  const attribution=panel.operation==='attribution';
  if (attribution) table.append(el('p','逐组切换精度 · 条长按误差变化的绝对值缩放，绿色为下降，橙色为上升','hint'));
  const magnitudes=panel.items.map(([,v])=>Number(v.match(/([\d.]+)%/)?.[1])||0);
  const bound=Math.max(...magnitudes,0.00001);
  for (const [i,[label,value]] of panel.items.entries()) {
    const row=el('div',null,'fact-row');
    row.append(el('span',label,'fact-label'),el('span',value,'fact-val'));
    if (attribution) {
      const bar=el('progress');
      bar.max=bound;
      bar.value=magnitudes[i];
      bar.className=value.includes('上升')?'loss':'gain';
      bar.setAttribute('aria-label',label+' '+value);
      row.append(bar);
    }
    rows.append(row);
  }
  byId('askRecord').textContent=panel.prompt;
  byId('recordDetail').hidden=false;
}

async function loadRecord() {
  const request=++recordRevision;
  recordView=null;
  activeFact=null;
  byId('recordDetail').hidden=true;
  byId('recordTools').replaceChildren();
  if (tab==='records') chooseContext();
  try {
    const record=await callApi('/api/library/'+encodeURIComponent(byId('recordSelect').value));
    if (request!==recordRevision) return;
    recordView=record;
    for (const panel of record.panels) {
      const button=el('button',panel.name,'line');
      button.type='button';
      button.dataset.operation=panel.operation;
      button.onclick=()=>showFact(panel);
      byId('recordTools').append(button);
    }
    showFact(record.panels[0]);
    status('recordNote','');
    if (tab==='records') chooseContext();
    updateControls();
  } catch(error) {
    if (request===recordRevision) status('recordNote',error.message,true);
  }
}

function drawPackages(records) {
  const list=byId('scheduleEntries');
  list.replaceChildren();
  const packages=records.filter(row=>row.verified);
  byId('scheduleForm').hidden=packages.length<2;
  byId('scheduleHelp').textContent=packages.length<2
    ?'当前不足两个可核验的本机部署包。启动工作台时用 --library 指定部署目录的上级目录。'
    :'按同级目录勾选模型。运行顺序从小到大，预算包含排队时间。保存计划到模型目录的同级。';
  if (packages.length<2) return;
  for (const [i,p] of packages.entries()) {
    const row=el('div',null,'package-line');
    const name=el('label'),pick=el('input');
    pick.type='checkbox';
    pick.value=p.id;
    name.append(pick,document.createTextNode(p.title));
    const order=el('input');
    order.type='number';order.min='1';order.value=i+1;
    const mask=el('select');
    for (const [v,t] of [[1,'核 0'],[2,'核 1'],[4,'核 2'],[3,'核 0 + 1'],[7,'全部核心']])
      mask.add(new Option(t+' · '+v,String(v)));
    mask.value=String([1,2,4][i%3]);
    const budget=el('input');
    budget.type='number';budget.min='0.001';budget.step='any';budget.value='2';
    const dir=el('small','目录 '+p.group.slice(0,6),'mono');
    name.append(dir);
    row.append(name);
    for (const [text,field] of [['顺序',order],['掩码',mask],['预算 ms',budget]]) {
      const label=el('label',text);
      label.append(field);
      row.append(label);
    }
    list.append(row);
  }
}

byId('scheduleForm').onsubmit=async event=>{
  event.preventDefault();
  const jobs=[];
  for (const row of byId('scheduleEntries').children) {
    const [pick,order,mask,budget]=row.querySelectorAll('input,select');
    if (pick.checked) jobs.push({id:pick.value,order:order.valueAsNumber,mask:Number(mask.value),budget_ms:budget.valueAsNumber});
  }
  if (jobs.length<2||jobs.some(j=>!(j.budget_ms>0)||!(j.order>=1))||new Set(jobs.map(j=>j.order)).size!==jobs.length)
    return status('scheduleNote','请至少选择两个模型，填写正数预算与不重复的顺序。',true);
  jobs.sort((a,b)=>a.order-b.order);
  try {
    const payload=await postJson('/api/library/schedule',{jobs,rounds:byId('scheduleRounds').valueAsNumber});
    saveDownload(JSON.stringify(payload,null,2)+'\n','application/json','schedule.json');
    status('scheduleNote','已校验 '+jobs.length+' 个部署目录。请在开发板执行计划后查看实测超时。');
  } catch(error) {status('scheduleNote',error.message,true);}
};

async function refreshLibrary() {
  const request=++recordRevision;
  const select=byId('recordSelect');
  const selected=select.value||location.hash.split('/')[1];
  status('recordNote','核验实验记录…');
  status('scheduleNote','');
  try {
    const {records}=await callApi('/api/library');
    if (request!==recordRevision) return;
    select.replaceChildren();
    for (const item of records) {
      const prefix=item.verified?'已核验 · ':item.group?'本地 · ':'';
      select.add(new Option(prefix+item.title,item.id));
    }
    if (records.some(r=>r.id===selected)) select.value=selected;
    byId('recordCount').textContent=records.length+' 份记录';
    drawPackages(records);
    await loadRecord();
  } catch(error) {
    if (request===recordRevision) status('recordNote',error.message,true);
  }
}

function appendLibrary(lines) {
  lines.push('## '+plain(recordView.title));
  for (const panel of recordView.panels) {
    lines.push('### '+plain(panel.name),plain(panel.summary),plain(panel.source)+' · SHA-256 '+panel.digest);
    for (const [k,v] of panel.items) lines.push('- '+plain(k)+'　'+plain(v));
  }
}

byId('recordsTab').onclick=()=>openTab('records');
byId('reloadRecords').onclick=refreshLibrary;
byId('recordSelect').onchange=loadRecord;
byId('askRecord').onclick=()=>askUsingRecord(activeFact.prompt);

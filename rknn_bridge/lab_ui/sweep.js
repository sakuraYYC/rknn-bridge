'use strict';
// Only the bundled, paired sweep supplies a benchmark. An imported study
// always starts without a classification overlay.
const sweepMethods=[
  ['ptq','PTQ','#a14c1f',''],
  ['auto-hybrid','SDK 自动混合','#4765ae','8 5'],
  ['tune','预算搜索','#14714c',''],
  ['cle-ptq','均衡后 PTQ','#8254a2','3 4']
];
const visibleMethods=new Set(sweepMethods.map(([key])=>key));

function plotSweep() {
  if (!study?.sweep) return;
  const records=study.sweep, scale=study.test.scale;
  const metric=byId('sweepMetric').value, graph=byId('sweepPlot');
  const measured=(r,key)=>metric==='regressed'?(r.methods[key].vs_ptq?.regressed||0):r.methods[key][metric];
  const active=sweepMethods.filter(([k])=>visibleMethods.has(k));
  const maxValue=Math.max(...records.flatMap(r=>active.map(([k])=>measured(r,k))));
  const unit=metric==='bytes'?10000:metric==='regressed'?4:10**Math.floor(Math.log10(maxValue||1));
  const ceiling=metric==='top1'?1:Math.max(unit,Math.ceil(maxValue/unit)*unit);
  const x=i=>64+546*i/(records.length-1), y=v=>174-157*v/ceiling;
  const format=v=>metric==='top1'?percent(v):metric==='bytes'?bytes(v):fmt(v);
  function draw(tag,attrs,text='') {
    const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [label,value] of Object.entries(attrs)) node.setAttribute(label,value);
    if (text) node.textContent=text;
    graph.append(node);
    return node;
  }
  graph.replaceChildren();
  for (let i=0;i<=4;i++) {
    const value=ceiling*i/4;
    draw('line',{x1:56,x2:627,y1:y(value),y2:y(value),stroke:'#dae5dc'});
    const label=metric==='top1'?Math.round(value*100)+'%':metric==='bytes'?(value/1000)+'k':fmt(value);
    draw('text',{x:48,y:y(value)+4,'text-anchor':'end',fill:'#587062','font-size':13},label);
  }
  const chosen=records.findIndex(r=>r.scale===scale);
  draw('rect',{x:x(chosen)-15,y:7,width:30,height:171,rx:7,fill:'#cae9b4',opacity:0.52});
  for (const [idx,[key,label,color,dash]] of sweepMethods.entries()) {
    if (!visibleMethods.has(key)) continue;
    const points=records.map((r,i)=>[x(i),y(measured(r,key))]);
    draw('polyline',{points:points.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,
      'stroke-width':[5,3,2.8,2.4][idx],'stroke-dasharray':dash||'none','stroke-linejoin':'round'});
    for (const [i,[cx,cy]] of points.entries()) {
      const node=draw('circle',{cx,cy,r:[6,4.8,3.8,2.2][idx]+(chosen===i?1:0),fill:color});
      const title=document.createElementNS('http://www.w3.org/2000/svg','title');
      title.textContent=records[i].scale+'× '+label+' '+format(measured(records[i],key));
      node.append(title);
    }
  }
  records.forEach((r,i)=>{
    draw('text',{x:x(i),y:194,'text-anchor':'middle','font-size':13,fill:r.scale===scale?'#173f29':'#597364',
      'font-weight':r.scale===scale?700:400},r.scale+'×');
  });
  graph.setAttribute('aria-label',byId('sweepMetric').selectedOptions[0].textContent+'，'
    +records.map(r=>r.scale+' 倍 '+active.map(([k,l])=>l+' '+format(measured(r,k))).join('，')).join('。'));
}

function renderSweep() {
  const {scale,comparison,replay}=study.test;
  const legend=byId('sweepLegend'),rows=byId('sweepRows'),controls=byId('sweepScales');
  legend.replaceChildren();rows.replaceChildren();controls.replaceChildren();
  for (const [key,label,color] of sweepMethods) {
    const item=el('button',label);
    item.type='button';
    item.title='显示或隐藏这条曲线，至少保留一条';
    item.setAttribute('aria-pressed',String(visibleMethods.has(key)));
    item.onclick=()=>{
      if (visibleMethods.has(key)) {
        if (visibleMethods.size===1) return;
        visibleMethods.delete(key);
      } else visibleMethods.add(key);
      item.setAttribute('aria-pressed',String(visibleMethods.has(key)));
      plotSweep();
    };
    item.style.color=color;
    legend.append(item);
    const m=comparison.methods[key],row=el('tr');
    row.append(el('td',label),el('td',fmt(m.validation_rmse)),el('td',percent(m.top1)),
      el('td',m.vs_ptq?String(m.vs_ptq.regressed):'—'),el('td',bytes(m.bytes)));
    rows.append(row);
  }
  for (const record of study.sweep) {
    const button=el('button',record.scale+'×','line');
    button.type='button';
    button.setAttribute('aria-pressed',String(record.scale===scale));
    button.onclick=async()=>{
      if (record.scale===scale) return;
      await loadStudy(null,'digits',record.scale);
      if (study?.test?.scale===record.scale) {
        byId('sweepScales').querySelector('[aria-pressed=true]').focus({preventScroll:true});
      }
    };
    controls.append(button);
  }
  const found=policy=>policy.first_feasible_at?'第 '+policy.first_feasible_at+' 次首次达标':'未找到达标方案';
  byId('sweepConclusion').textContent=scale+'× · 新增错误相对 PTQ 逐例统计。'
    +'用本档 7 种实测组合回放前 5 次选优。按误差变化幅度选组时，'+found(replay.sensitivity)
    +'。使用贪心策略时，'+found(replay.greedy)+'。第 6 次编译留给复核。';
  const cle=comparison.methods['cle-ptq'],eq=comparison.equalization,delta=cle.vs_ptq;
  const difference=cle.bytes-comparison.methods.tune.bytes;
  const size=difference?'比搜索方案'+(difference<0?'小 ':'大 ')+bytes(Math.abs(difference))+' 字节':'与搜索方案等大';
  byId('balanceConclusion').textContent='均衡后 PTQ 单独改写了 ONNX，未参与上方搜索选优。答对 '
    +cle.correct+' / '+comparison.test_rows+'，'+size+'。相对原始 PTQ 纠正 '+delta.rescued+' 例，新增错误 '
    +delta.regressed+' 例'+(delta.regressed?'，前几例编号为 '+delta.first_regressions.join('、'):'')+'。';
  byId('balanceExplanation').textContent='本档调整 '+eq.pairs[0].changed+' / '+eq.pairs[0].channels+' 个通道，'
    +'浮点模型的校准、验证、留出和测试共 '+eq.verification.rows+' 组输出逐值相同。8 档均衡后 ONNX 指纹、输入和标签相同，'
    +'共用一份 PTQ 对照。均衡后留出 RMSE 为 '+fmt(cle.holdout_rmse)+'。';
  byId('balanceDigest').textContent='均衡后 ONNX SHA-256  '+eq.model_sha256;
  const grid=byId('driftLedger');
  grid.replaceChildren();
  if (eq.drift) {
    for (const [key,label] of [['float','浮点漂移'],['quantization','量化漂移'],['end_to_end','端到端']]) {
      const v=eq.drift[key][0],cell=el('div');
      cell.append(el('span',label),el('strong',fmt(v.rmse)),el('small','最大绝对误差 '+fmt(v.max_abs)));
      grid.append(cell);
    }
    grid.setAttribute('aria-label',eq.drift.samples+' 组验证输入的 RMSE');
  }
  plotSweep();
}

byId('sweepMetric').onchange=plotSweep;

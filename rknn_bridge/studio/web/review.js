import {
  app,
  h,
  div,
  span,
  btn,
  link,
  txt,
  tag,
  select,
  panel,
  api,
  note,
  fold,
  code,
  asyncAction,
  grid,
} from './ui.js';
import { diagnosticModes, diagnosticDefault, diagnosticOptions, traceUsage } from './diagnostics.js';

const names = {
  schedule: '调度计划',
  timeouts: '超时统计',
  queue: '排队时间',
  pairs: '交替复测',
  budget: '预算试算',
  startup: '首轮时延',
  decision: '验收判定',
  baseline: '浮点试跑',
  trials: '候选对比',
  recipe: '输入合同',
  splits: '数据划分',
  errors: '新增错例',
  peaks: '误差峰值',
  holdout: '独立复核',
  interaction: '分支消融',
  priority: '量化学习',
  one_group: '限制一组',
  ptq_size: '限制体积',
  patch: '图适配',
  field: '现场回灌',
  device: '板端证据',
  speed: '性能依据',
  rounds: '逐轮计时',
  method: '方法检索',
  unknown: '记录范围',
};
function comparisonTable(data) {
  if (data?.status !== 'measured') return span('', 'hidden');
  const hasDelta = data.trials.length === 2;
  const signed = (value, format) => (value > 0 ? '+' : '') + format(value);
  const row = (name, metric, format = (v) => Number(v.toPrecision(7)).toString()) => [
    name,
    ...metric.values.map((v) => format(v)),
    ...(hasDelta
      ? [
          signed(metric.delta, format),
          metric.change_pct == null ? '—' : signed(metric.change_pct, (v) => v.toFixed(2)) + '%',
        ]
      : []),
  ];
  return div(
    'stack trial-card',
    grid(
      [
        '验证集 · ' + data.samples + ' 份',
        ...data.trials.map((t) => t.id),
        ...(hasDelta ? ['变化量', '相对变化'] : []),
      ],
      [row('字节数', data.bytes, String), ...data.rmse.map((m) => row(m.output + ' RMSE', m))],
      'trial-comparison',
    ),
    data.trials.map((t) =>
      div(
        'row',
        tag(t.id, t.feasible ? 'ok' : 'bad'),
        span(t.groups.length ? '高精度组 · ' + t.groups.join('、') : '普通 PTQ'),
      ),
    ),
    hasDelta && txt('变化量为后一列减前一列。起点为零或超出数值范围时不计算相对变化。', 'hint'),
  );
}
function saveRecord(question, proof) {
  const blob = new Blob([JSON.stringify({ question, proof }, null, 2)], {
    type: 'application/json;charset=UTF-8',
  });
  const url = URL.createObjectURL(blob);
  h('a', { href: url, download: 'review-' + proof.context_sha256.slice(0, 10) + '.json' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function modelName(name) {
  return (
    { 'rknn-bridge:expert-v2': 'Expert v2', 'rknn-bridge:expert3-lite': 'Expert 3 · 4B', 'qwen3:8b': 'Qwen3 8B' }[
      name
    ] || name
  );
}
function canvasFor(el) {
  return (el.closest('.case-layout') || el.closest('#content'))?.querySelector('canvas[data-review-calls]');
}
function locate(output, timing) {
  const chart = canvasFor(output);
  if (!chart || !timing) return null;
  const seek = (index, label) =>
    btn(label, () => chart.dispatchEvent(new CustomEvent('review-call', { detail: index })), 'text-link small');
  if (timing.point) return seek(timing.point.global_call, '在图中定位 #' + timing.point.global_call);
  if (timing.late_calls?.length) {
    return div('row inquiry-jumps', span('定位超时', 'hint'), timing.late_calls.map((n) => seek(n, '#' + n)));
  }
  if (timing.streak) {
    const { start, count } = timing.streak;
    return seek(start, '定位连续超时 #' + start + '–' + (start + count - 1));
  }
  return null;
}
function budgetInput(el) {
  const scope = el.closest('.case-layout') || el.closest('#content');
  return scope?.querySelector('.timing-control input[type=number], .profile-budget input[type=number]');
}
function applyBudget(output, value) {
  const input = budgetInput(output);
  if (!input || input.valueAsNumber === value) return null;
  const button = btn(
    '在图中试算 ' + value + ' ms',
    () => {
      input.value = String(value);
      input.dispatchEvent(new Event('input', { bubbles: true }));
      input.scrollIntoView({ block: 'nearest' });
      button.remove();
    },
    'text-link small inquiry-apply',
  );
  return button;
}
function timings(output, timing) {
  if (!timing || !timing.caps_ms.length) return null;
  return div(
    'inquiry-timing',
    span((timing.run ? '第 ' + timing.run + ' 轮 · ' : '') + '实测 P95 ' + timing.p95_ms + ' ms'),
    ...timing.caps_ms.map((cap, i) =>
      div(
        'inquiry-limit',
        span('试算 ' + cap + ' ms'),
        span('超时 ' + timing.timeouts[i] + '/' + timing.calls + ' 次'),
        applyBudget(output, cap),
      ),
    ),
  );
}
function trace(answer) {
  const { proof, analysis } = answer;
  const events = (answer.steps || []).map((s) => {
    const step = { tool: '模型选择', focus: '问题约束', next: '模型补查', cite: '模型解读' }[s.step];
    const target = s.tool === 'finish' ? '证据已足够' : names[s.tool] || s.tool;
    const action = s.rejected ? '未采用' : step;
    return div(
      'citation',
      span(action + ' · ' + target),
      s.ms != null && span((s.ms / 1000).toFixed(2) + ' s', 'hint'),
    );
  });
  return div(
    'stack inquiry-trace',
    proof.headline && h('strong', {}, '复算结论 · ' + proof.headline),
    events.length > 0 && div('inquiry-log', events),
    traceUsage(answer.inference),
    (proof.observations || []).map((f) =>
      div(
        'inquiry-fact',
        h('strong', {}, names[f.tool] || f.tool, f.tool === analysis?.citation ? ' · 引用' : ''),
        txt(f.title + f.lines.join('')),
      ),
    ),
    !proof.observations && txt(proof.answer),
    proof.citations.map((v) =>
      div('citation', span(v.name), h('code', { title: v.sha256 }, v.sha256.slice(0, 16) + '…')),
    ),
    proof.sources.map((v) =>
      div(
        'source',
        h('strong', {}, v.title),
        txt(v.excerpt),
        txt(v.document + (v.page ? ' · 第 ' + v.page + ' 页' : ''), 'hint'),
      ),
    ),
    txt('复算与导出只包含问题和证据。模型解读不会写入验收结果。', 'hint'),
    txt('上下文 SHA-256', 'hint'),
    code(proof.context_sha256),
  );
}
function answerBody(output, answer) {
  const { proof, analysis } = answer;
  // Give the model the foreground. The independently calculated decision stays in the evidence.
  let heading = proof.headline || '';
  let body = analysis?.text || proof.answer;
  if (analysis) {
    const start = body.match(/^.{1,44}?[。！？]/u);
    heading = start ? start[0] : '';
  }
  if (heading && body.startsWith(heading)) body = body.slice(heading.length).trim();
  return div(
    'inquiry-answer',
    heading && h('strong', { class: 'inquiry-headline' }, heading),
    body && h('p', { class: 'answer' }, body),
    timings(output, proof.timing),
    locate(output, proof.timing),
  );
}
function show(output, question, answer, endpoint) {
  const { proof } = answer;
  const confirmed = div('min0');
  const generated = Boolean(answer.mode === 'llm' && answer.analysis?.text);
  const check = btn(
    '复算回答',
    async () => {
      const result = await api(endpoint + 'verify-answer', { question, proof });
      confirmed.replaceChildren(
        result.passed
          ? note('ok', '复算一致。已核对数据与判定，未再次调用模型。')
          : note('warn', '回答与当前记录不一致。请重新提问。'),
      );
    },
    'outline small',
    'refresh',
  );
  output.replaceChildren(
    txt(question, 'inquiry-question'),
    div(
      'row inquiry-source',
      generated
        ? h('span', { class: 'badge neutral', title: answer.model }, modelName(answer.model) + ' · 模型解读')
        : tag('本机复算'),
      proof.historical && tag('历史实测'),
    ),
    answerBody(output, answer),
    ...(answer.fallback_reason ? [txt(answer.fallback_reason + ' 已显示可复算的结果。', 'hint')] : []),
    comparisonTable(proof.comparison),
    fold('证据与调用记录 · ' + proof.operations.length + ' 项', trace(answer)),
    div('row', check, btn('保存证据 JSON', () => saveRecord(question, proof), 'text-link', 'download')),
    confirmed,
  );
}

function currentBudget(form, job) {
  if (job.schedule) return;
  const box = budgetInput(form);
  if (box && box.valueAsNumber > 0 && box.valueAsNumber <= 600000) return box.valueAsNumber;
}
export function review(j) {
  const endpoint = (j.schedule ? 'schedules/' : 'jobs/') + j.id + '/',
    field = h('input', {
      type: 'text',
      maxlength: 1000,
      'aria-label': '询问本次任务',
    });
  const output = div('answer-box');
  const status = h('div', { class: 'inquiry-progress', role: 'status' });
  const previous = div('inquiry-previous');
  const history = [];
  const firstHint = j.schedule ? '询问调度结果' : '问这份记录，或分析下一步';
  field.placeholder = firstHint;
  let conversation = null;
  function clear() {
    conversation = null;
    history.length = 0;
    previous.replaceChildren();
    follow.replaceChildren();
    output.replaceChildren();
    status.replaceChildren();
    field.placeholder = firstHint;
    field.value = '';
    field.focus({ preventScroll: true });
  }
  const reset = btn('新对话', clear, 'text-link small', 'refresh');
  const mode = select(
    diagnosticModes(modelName),
    diagnosticDefault(),
    clear,
    { 'aria-label': '诊断模式' },
  );
  const start = btn(
    '提问',
    async () => {
      const question = field.value.trim();
      if (!question) {
        field.focus();
        return;
      }
      const assistant = { ...diagnosticOptions(mode.value), budget_ms: currentBudget(form, j), conversation };
      field.disabled = reset.disabled = mode.disabled = picker.disabled = true;
      output.setAttribute('aria-busy', 'true');
      output.replaceChildren();
      follow.replaceChildren();
      status.replaceChildren(txt(mode.value === 'facts' ? '正在复算…' : '正在查证并分析…', 'hint'));
      if (history.length) {
        previous.replaceChildren(
          fold(
            '上文 · ' + history.length + ' 条',
            div(
              'inquiry-log',
              history.map((turn) =>
                div('inquiry-fact', h('strong', {}, turn.question), txt(turn.text)),
              ),
            ),
          ),
        );
      }
      try {
        const result = await api(endpoint + 'ask', { question, assistant });
        show(output, question, result, endpoint);
        followups(result.proof);
        conversation = result.conversation;
        status.replaceChildren();
        const { proof, analysis } = result;
        history.push({ question, text: analysis?.text || proof.answer });
        if (history.length > 3) history.shift();
        field.value = '';
        field.placeholder = conversation ? '继续追问…' : firstHint;
      } catch (e) {
        status.replaceChildren(note('warn', e.message));
      } finally {
        field.disabled = reset.disabled = mode.disabled = picker.disabled = false;
        output.removeAttribute('aria-busy');
      }
    },
    'primary',
    'spark',
  );
  const form = h(
    'form',
    {
      class: 'ask-form',
      onsubmit: (e) => {
        e.preventDefault();
        start.click();
      },
    },
    field,
    start,
  );
  const suggestions = j.schedule
    ? [
        '分核后还超不超时？',
        '哪一个模型排队最久？',
        '如果预算放宽到 2 ms 呢？',
        '首轮和后面相比慢多少？',
        '同核与分核交替复测有什么差异？',
      ]
    : j.action === 'baseline'
      ? ['CPU 试跑的输出范围和 RMS 怎么样？', '输入如何预处理？', '验证集是如何划分的？']
      : j.action === 'tune'
        ? [
            '为什么推荐这个方案？',
            '普通 PTQ 和推荐方案的误差、体积差多少？',
            '只保留一组还能通过吗？',
            '实机验证通过了吗？',
          ]
        : j.action === 'evaluate'
          ? ['为什么没有通过？', '有哪些新增错误？', '输入如何预处理？']
          : ['目标芯片和输入是什么？', '样本如何划分？'];
  if (j.result.patch) suggestions.unshift('这次改写了哪些节点？');
  if (j.result.guidance) suggestions.unshift('量化学习优先选了哪些分支，实际命中了吗？');
  if (j.result.acceptance_sha256 && app.home.jobs.some((v) => v.parent === j.id && v.status === 'finished'))
    suggestions.unshift('这批现场数据还过不过、哪些样本是新的？');
  if (j.result.validation || j.result.holdout) suggestions.push('哪份样本的平方误差占比最高？');
  const latency = '板端 P95 能控制在 1 ms 内吗？';
  if (j.id === 'showcase') suggestions.unshift('哪一轮超时最多，先排查什么？', latency);
  else if (j.result.acceptance_sha256) suggestions.push(latency);
  function question(q) {
    return btn(q, () => {
      if (start.disabled) return;
      field.value = q;
      start.click();
    }, 'soft small');
  }
  const visible = j.id === 'showcase' ? 2 : 3;
  const follow = div('chips inquiry-follow');
  function followups(proof) {
    const timing = proof.timing;
    const questions = [];
    if (timing && !timing.simulation && timing.caps_ms.length === 1) {
      if (timing.p95_ms > timing.caps_ms[0]) questions.push('只修最慢一次，P95 能过吗？');
      if (timing.timeouts[0] > 0 && timing.timeouts[0] <= 5 && !timing.points) questions.push('具体哪几次超时了？');
      if (timing.timeouts[0] && timing.p95_ms <= timing.caps_ms[0]) questions.push('为什么 P95 通过了还有超时？');
      if (timing.runs && !timing.samples) questions.push('哪份样本的 P95 最高？');
    }
    follow.replaceChildren(...questions.slice(0, 2).map((q) => btn(q, () => {
      if (!start.disabled) {
        field.value = q;
        start.click();
      }
    }, 'outline small')));
  }
  const entries = {
    'study.json': '搜索详情',
    'report.json': '评估报告',
    'validation.json': '验证报告',
    'holdout.json': '留出报告',
  };
  const files = j.result.files.filter((f) => Object.hasOwn(entries, f.name));
  const picker = h('input', { type: 'file', hidden: true, accept: '.json', 'aria-label': '选择回答证据' });
  picker.onchange = asyncAction(async () => {
    const file = picker.files[0];
    if (!file) return;
    if (file.size > 2 * 1024 * 1024) throw Error('回答证据超过 2 MiB。');
    const raw = JSON.parse(await file.text());
    const checked = await api(endpoint + 'verify-answer', { question: raw.question, proof: raw.proof });
    clear();
    output.replaceChildren(
      checked.passed
        ? div(
            'stack',
            note('ok', '导入的证据与本次重新计算的结果一致。', txt(raw.proof.answer)),
            comparisonTable(raw.proof.comparison),
          )
        : note('warn', '该回答与当前任务不一致，不能确认。'),
    );
  });
  return panel(
    '诊断助手',
    '',
    div(
      'stack inquiry',
      div('inquiry-controls', mode, reset),
      mode.options.length === 1 && link('#environment', '连接本机模型，启用分析与建议', 'text-link'),
      form,
      status,
      previous,
      output,
      follow,
      div('chips', suggestions.slice(0, visible).map(question)),
      suggestions.length > visible && h(
        'details', { class: 'wb-questions' },
        h('summary', {}, '更多问题', span(String(suggestions.length - visible))),
        div('chips', suggestions.slice(visible).map(question)),
      ),
      div(
        'row',
        files.map((f) => link('/lab#run/' + j.id + '/' + f.name, entries[f.name], 'text-link', 'open')),
        picker,
        btn(
          '核对已有回答',
          () => {
            picker.value = '';
            picker.click();
          },
          'ghost small',
          'check',
        ),
      ),
    ),
    link('#diagnostics', '诊断评测', 'text-link small'),
  );
}

import {
  app,
  h,
  div,
  span,
  btn,
  link,
  txt,
  tag,
  panel,
  api,
  note,
  fold,
  code,
  asyncAction,
  grid,
} from './ui.js';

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
  unknown: '证据不足',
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
function show(output, question, answer, endpoint) {
  const { proof } = answer,
    confirmed = div('min0');
  const check = btn(
    '复算回答',
    async () => {
      const result = await api(endpoint + 'verify-answer', { question, proof });
      confirmed.replaceChildren(
        result.passed
          ? note('ok', '复算一致。已根据当前任务重新计算所选工具的结果，未再次调用模型。')
          : note('warn', '回答与当前数据不一致。设备记录或知识库可能已更新，请重新提问。'),
      );
    },
    'outline small',
    'refresh',
  );
  output.replaceChildren(
    div(
      'row',
      tag(answer.mode === 'llm' ? answer.model : '本地规则', answer.mode === 'llm' ? 'ok' : 'neutral'),
      proof.operations.map((op) => tag(names[op])),
    ),
    answer.guard
      ? txt(
          (answer.proposed_tools
            ? '模型原选择「' + answer.proposed_tools.map((k) => names[k]).join('、') + '」。'
            : '') +
            '程序根据问题校正了工具选择 · ' +
            (answer.guards || [answer.guard]).map((k) => names[k]).join('、'),
          'hint',
        )
      : span('', 'hidden'),
    answer.fallback_reason ? note('warn', answer.fallback_reason + ' 已使用本地规则。') : span('', 'hidden'),
    h('p', { class: 'answer' }, proof.answer),
    comparisonTable(proof.comparison),
    fold(
      '证据与来源',
      div(
        'stack',
        txt('当前任务的文件指纹可用于核对证据。JSON 含问题与本地资料摘录，请谨慎分享。', 'hint'),
        proof.citations.map((v) =>
          div('citation', span(v.name), h('code', { title: v.sha256 }, v.sha256.slice(0, 16) + '…')),
        ),
        proof.sources.length > 0 && txt('方法参考 · 本次数值由上方记录计算。', 'hint'),
        proof.sources.map((v) =>
          div(
            'source',
            h('strong', {}, v.title),
            txt(v.excerpt),
            txt(v.document + (v.page ? ' · 第 ' + v.page + ' 页' : ''), 'hint'),
          ),
        ),
        txt('上下文 SHA-256', 'hint'),
        code(proof.context_sha256),
      ),
    ),
    div(
      'row',
      check,
      btn('保存证据 JSON', () => saveRecord(question, proof), 'text-link', 'download'),
    ),
    confirmed,
  );
}
export function review(j) {
  const endpoint = (j.schedule ? 'schedules/' : 'jobs/') + j.id + '/',
    field = h('input', {
      type: 'text',
      maxlength: 1000,
      placeholder: j.schedule ? '询问本次调度、排队或超时' : '询问本次数据、误差、分支或设备实测',
      'aria-label': '询问本次任务',
    });
  const output = div('answer-box');
  output.setAttribute('aria-live', 'polite');
  const start = btn(
    '提问',
    async () => {
      const question = field.value.trim();
      if (!question) {
        field.focus();
        return;
      }
      field.disabled = true;
      output.replaceChildren(txt(app.home.model ? '正在选择分析工具并核对数据…' : '正在核对数据…'));
      try {
        const result = await api(endpoint + 'ask', { question });
        show(output, question, result, endpoint);
      } catch (e) {
        output.replaceChildren(note('warn', e.message));
      } finally {
        field.disabled = false;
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
  if (j.result.guidance) suggestions.unshift('Qwen 优先选了哪些分支，实际命中了吗？');
  if (j.result.acceptance_sha256 && app.home.jobs.some((v) => v.parent === j.id && v.status === 'finished'))
    suggestions.unshift('这批现场数据还过不过、哪些样本是新的？');
  if (j.result.validation || j.result.holdout) suggestions.push('哪份样本的平方误差占比最高？');
  if (j.result.acceptance_sha256 || j.id === 'showcase') suggestions.push('板端 P95 能控制在 1 ms 内吗？');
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
    '本地诊断',
    app.home.model
      ? '模型按问题选择只读工具，数值由本机程序复算。'
      : '按任务证据回答。可在运行环境中选择本机 Ollama 模型。',
    div(
      'stack',
      form,
      div(
        'chips',
        suggestions.map((q) =>
          btn(
            q,
            () => {
              if (!start.disabled) {
                field.value = q;
                start.click();
              }
            },
            'soft small',
          ),
        ),
      ),
      output,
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
    link('#environment', app.home.model || '本地规则', 'badge neutral'),
  );
}

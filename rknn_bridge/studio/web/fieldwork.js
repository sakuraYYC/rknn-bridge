import {
  h,
  div,
  span,
  btn,
  link,
  txt,
  field,
  metric,
  panel,
  tag,
  fmt,
  size,
  grid,
  fold,
  note,
  modal,
  api,
  base,
  go,
  refresh,
  active,
  badge,
} from './ui.js';

const features = {
  mean: '均值',
  std: '标准差',
  min: '最小值',
  max: '最大值',
  mean_absolute_difference: '相邻元素绝对差均值',
};
const reasons = { missing_labels: '缺少分类标签', max_new_errors: '新增错例超限' };
const formats = {
  image: ['JPG、PNG、BMP', '.jpg,.jpeg,.png,.bmp'],
  pcm16: ['单声道 PCM16 WAV，16 kHz', '.wav'],
  tensor: ['和原输入一致的 NPY 张量', '.npy'],
};

function entry(jid, b) {
  const download = (name, label) =>
    link(base + 'jobs/' + jid + '/field/' + b.batch + '/' + name, label, 'text-link', 'download');
  const s = b.continuation;
  const rows = Object.entries(b.rmse).map(([name, v]) => {
    const lim = Object.hasOwn(b.limits.rmse, name) ? b.limits.rmse[name] : null;
    return [
      h('code', {}, name),
      fmt(v),
      fmt(lim),
      lim == null ? tag('未设限') : v > lim ? tag('超限', 'warn') : tag('达标', 'ok'),
    ];
  });
  const ids = b.shifted.map((v) => [
    span('#' + v.sample, 'mono'),
    features[v.feature] || v.feature,
    fmt(v.z),
  ]);
  return div(
    'stack',
    div(
      'row between',
      h('strong', { class: 'mono' }, b.batch),
      tag(b.passed ? '现场通过' : '现场拒绝', b.passed ? 'ok' : 'bad'),
    ),
    div(
      'metrics',
      metric('新留出', b.samples),
      metric('分布偏移', b.shifted.length, '阈值 ' + fmt(b.threshold)),
      metric('配方复编', 1, 'PC 模拟器'),
      metric('额外编译', s ? s.used + ' / ' + s.budget : '—'),
    ),
    !b.passed &&
      note(
        'warn',
        '未通过项为 ' +
          b.reasons.map((v) => (Object.hasOwn(reasons, v) ? reasons[v] : v)).join('、') +
          '。停止原配方的交付。',
      ),
    grid(['输出', '现场 RMSE', '原上限', '结果'], rows),
    b.new_errors && txt('新增分类错例 ' + b.new_errors.count + ' 个，允许 ' + b.max_new_errors + ' 个。'),
    ids.length > 0 &&
      fold(
        '偏移样本编号 · ' + ids.length,
        div(
          'stack',
          txt(
            '与校准集对照，每个样本只列偏移最大的统计量。校准集方差很小时偏移倍数会很高，分布偏移本身不触发拒绝。',
            'hint',
          ),
          grid(['批内编号', '统计量', '标准化偏差'], ids),
        ),
        ids.length <= 6,
      ),
    s &&
      div(
        'stack',
        txt('续搜只使用原来的验证集。新候选仍需独立验收。', 'hint'),
        txt(
          'Pareto 前沿从 ' +
            (s.prior_frontier.join('、') || '空') +
            ' 变为 ' +
            (s.frontier.join('、') || '空') +
            '。',
          'hint',
        ),
      ),
    div(
      'row',
      download('batch.json', '批次记录'),
      download('report.json', '现场报告'),
      s && download('continuation.json', '续搜记录'),
    ),
  );
}

function compose(j) {
  const [desc, accept] = formats[j.config.media?.kind || 'tensor'];
  const upload = h('input', { type: 'file', accept, multiple: true });
  const threshold = h('input', { type: 'number', min: 0.000001, max: 1000000, step: 'any', value: 3 });
  const budget = h('input', { type: 'number', min: 0, max: 8, step: 1, value: 0 });
  const hasLabels = !!j.config.labels;
  const selected = div('stack');
  let items = [];
  upload.onchange = () => {
    const files = Array.from(upload.files || []);
    items = [];
    const total = files.reduce((n, f) => n + f.size, 0);
    if (
      files.length > 256 ||
      total > 256 * 1024 * 1024 ||
      files.some((f) => !f.size || f.size > 32 * 1024 * 1024)
    ) {
      selected.replaceChildren(
        note('warn', '每批最多 256 份、合计 256 MiB。每个文件需要非空且不超过 32 MiB。'),
      );
      return;
    }
    items = files.map((file, i) => ({
      file,
      label: hasLabels
        ? h('input', {
            type: 'number',
            min: 0,
            step: 1,
            required: true,
            'aria-label': '第 ' + (i + 1) + ' 份分类标签',
          })
        : null,
    }));
    selected.replaceChildren(
      txt(
        '已选择 ' + items.length + ' 份 · ' + size(total) + (hasLabels ? ' · 请填写从 0 开始的真实类别' : ''),
      ),
      div(
        'field-files',
        items.map(({ file, label }, i) =>
          div(
            'row between',
            span('#' + (i + 1) + '  ' + file.name, 'crop grow'),
            label || span(size(file.size), 'hint'),
          ),
        ),
      ),
    );
  };
  modal(
    '现场回灌',
    div(
      'stack',
      txt('按验收时的前处理与配方复编 1 次。新文件单独保存在本机，用作现场留出，不会加入项目校准集。'),
      field(
        '选择新样本 · ' + desc,
        upload,
        '每批最多 256 份，合计不超过 256 MiB。已使用的输入不能再次回灌。',
      ),
      selected,
      div(
        'fields',
        field('偏移提示阈值', threshold, '仅用于排查分布变化。'),
        field('失败后的额外编译预算', budget, '0 至 8 次，只对原验证集续搜。'),
      ),
      note('warn', '本批将写入验收记录。误差或新增错例超限会停止该配方的交付，后续通过的批次也无法解除。'),
    ),
    '提交回灌',
    async () => {
      if (!items.length) throw Error('请先选择符合要求的新文件。');
      if (!budget.value || !budget.checkValidity() || !threshold.value || !threshold.checkValidity())
        throw Error('请核对偏移提示阈值和额外编译预算。');
      const files = items.map(({ file, label }, i) => {
        if (label && !label.checkValidity()) throw Error('请填写第 ' + (i + 1) + ' 份样本的真实类别。');
        return { name: file.name, bytes: file.size, ...(label ? { label: label.valueAsNumber } : {}) };
      });
      const header =
        JSON.stringify({ files, budget: budget.valueAsNumber, threshold: threshold.valueAsNumber }) + '\n';
      const body = new File([header, ...items.map((i) => i.file)], 'field.bin', {
        type: 'application/octet-stream',
      });
      const job = await api('jobs/' + j.id + '/ingest', null, body);
      await refresh();
      go('jobs/' + job.id);
    },
  );
}

export function batches(j, state) {
  const rows = state.field || [];
  return div(
    'stack',
    div('row between', txt('按原配方验收新样本。回灌失败会阻止交付。'), tag(rows.length + ' 个批次')),
    state.field_failed && note('warn', '历史现场数据有未通过的批次，当前配方已被冻结。'),
    !state.board_failed &&
      div(
        'row',
        btn('新建回灌批次', () => compose(j), 'outline small', 'upload'),
      ),
    rows.map((row, i) =>
      fold(
        row.batch + ' · ' + row.samples + ' 份 · ' + (row.passed ? '通过' : '拒绝'),
        entry(j.id, row),
        i === 0,
      ),
    ),
    rows.length > 0 && txt('使用批次编号在本地诊断中查询具体结论。批内编号按选择顺序从 1 开始。', 'hint'),
  );
}

export function fieldResult(j) {
  const body = div(
    'stack',
    div(
      'card stack',
      div('row', badge(j), link('#jobs/' + j.parent, '打开原验收任务', 'text-link', 'arrow')),
      txt('这批样本按原前处理合同重放，独立于项目的校准、验证和留出集。只在原任务内控制交付。'),
    ),
  );
  if (!active(j) && !j.result) body.append(note('warn', j.note + ' 请返回原任务查看是否已写入批次记录。'));
  if (j.result) {
    const shifted = new Set(j.result.field.shifted.map((r) => r.sample));
    const names = j.config.files.map((r, i) => [
      span('#' + (i + 1), 'mono'),
      r.name,
      r.label ?? '—',
      shifted.has(i + 1) ? tag('有偏移', 'warn') : tag('范围内'),
    ]);
    body.append(
      panel(
        '现场验收',
        '仅描述这批数据。原配方的当前交付状态请在原任务中核对。',
        entry(j.parent, j.result.field),
      ),
      panel('批内样本', '编号与本次上传顺序一致。', grid(['编号', '文件', '真实类别', '分布'], names)),
    );
  }
  return body;
}

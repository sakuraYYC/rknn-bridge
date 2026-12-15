import {
  app,
  h,
  div,
  span,
  btn,
  link,
  txt,
  head,
  metric,
  panel,
  field,
  select,
  note,
  tag,
  date,
  toast,
  modal,
  api,
  render,
  fail,
  pct,
  size,
  fold,
  grid,
  code,
  icon,
  base,
  go,
  refresh,
} from './ui.js';
import { showBenchmark } from './benchmark.js';

const labels = {
  base: '训练前对照',
  previous: '上一启用版',
  candidate: '本轮候选',
  sensitivity: '敏感度策略',
};
const phases = {
  doctor: '检查本机底座与推理引擎',
  retest: '准备重新加载底座和本机版本',
  train: '准备训练',
  verify: '核对权重指纹',
  features: '提取冻结底座特征',
  teacher: '读取原始词元分数',
  folds: '分组交叉验证',
  fit: '训练排序权重',
  base: '复测原始底座',
  previous: '复测上一启用版',
  candidate: '加载并复测候选适配器',
  publish: '写入验收报告',
};
const short = (id) => id.slice(0, 8);
let polling = 0;
let requestId = 0;

function bars(test) {
  const { models, hits } = test.first_pair;
  return div(
    'gain-bars',
    ...['sensitivity', 'base', 'previous', 'candidate']
      .filter((arm) => arm in hits)
      .map((arm) =>
        div(
          'gain-line ' + arm,
          span(labels[arm]),
          h('meter', {
            min: 0,
            max: Math.max(1, models),
            value: hits[arm],
            'aria-label': labels[arm] + '首次命中数',
          }),
          h('strong', {}, hits[arm] + ' / ' + models),
        ),
      ),
  );
}

function summary(current, example, model, enabled) {
  const test = current.evaluation.overall;
  const { models, hits } = test.first_pair;
  const diff = hits.candidate - hits.sensitivity;
  return div(
    'gain-summary',
    div(
      'gain-lead',
      div(
        'row',
        tag(
          example ? '内置实测 · 首轮' : (enabled ? '正在使用 · ' : '未启用 · ') + short(current.id),
          example || enabled ? 'ok' : 'neutral',
        ),
        span(example ? 'Qwen3 8B · LoRA' : model.name + ' · ' + method[model.kind], 'mono'),
      ),
      h('h2', {}, diff > 0 ? '离线复测多命中 ' + diff + ' 次' : '离线复测命中 ' + hits.candidate + ' 次'),
      txt(
        '对照 ' +
          models +
          ' 个已测图，每张图只试一个双组。比 PTQ 和这两组各自单独运行的最佳误差再降至少 20% 即命中。',
      ),
      example
        ? txt('这里只展示合成图的历史对照，当前未使用个人适配器。', 'hint')
        : link('#learning/' + current.id, '查看该版本的完整复测', 'text-link', 'arrow'),
    ),
    div(
      'gain-chart',
      h('h3', {}, '离线复测 · 首个双组命中数'),
      bars(test),
      txt('离线回放结果，无法推断真实应用准确率或板端提速。', 'hint'),
    ),
  );
}

function comparison(test) {
  if (!test) return txt('本轮没有足量的全新复测数据。');
  const data = test.metrics;
  return div(
    'stack',
    div(
      'row between',
      tag(test.passed ? '通过复测' : '未通过', test.passed ? 'ok' : 'warn'),
      span(data.candidate.cases + ' 个组合 · ' + data.candidate.positives + ' 个正例', 'hint'),
    ),
    ...test.reasons.map((r) => note('warn', r)),
    bars(test),
    grid(
      ['对照模型', '平衡准确率', '对数损失 ↓', '识别正例', '误报'],
      ['base', 'previous', 'candidate']
        .filter((k) => data[k])
        .map((k) => {
          const m = data[k];
          return [
            labels[k],
            pct(m.balanced_accuracy),
            m.log_loss.toFixed(4),
            m.tp + ' / ' + m.positives,
            m.fp,
          ];
        }),
    ),
  );
}

function choices(data, path) {
  const result = div('stack learn-decisions');
  const counts = data.comparison;
  let ref = data.reference || (counts.previous ? 'previous' : 'sensitivity');
  let filter = counts[ref].lost ? 'lost' : 'all';
  let page = 0;
  const size = 8;
  const category = (item) => {
    const before = item.choices[ref].hit;
    return item.choices.candidate.hit ? (before ? 'both' : 'gained') : before ? 'lost' : 'neither';
  };
  const status = { gained: '新增命中', lost: '失去命中', both: '都命中', neither: '都未命中' };
  const display = (item) =>
    div(
      'learn-pick',
      h('strong', {}, item.pair.join(' + ')),
      span((item.gain >= 0 ? '降 ' : '升 ') + pct(Math.abs(item.gain)), 'hint'),
      item.fallback && tag('未覆盖，沿用敏感度', 'neutral'),
    );
  function update() {
    const counter = counts[ref];
    const items = data.rows.filter((item) => filter === 'all' || category(item) === filter);
    const pages = Math.max(1, Math.ceil(items.length / size));
    const comparator = select(
      Object.keys(counts).map((k) => [k, labels[k]]),
      ref,
      (k) => {
        ref = k;
        if (filter !== 'all' && !counts[k][filter]) filter = 'all';
        page = 0;
        update();
      },
      { 'aria-label': '对照策略' },
    );
    const filters = select(
      [
        ['all', '全部 · ' + data.models],
        ...Object.entries(status).map(([k, label]) => [k, label + ' · ' + counter[k]]),
      ],
      filter,
      (k) => {
        filter = k;
        page = 0;
        update();
      },
      { 'aria-label': '筛选结果' },
    );
    const prev = btn('上一页', () => {
      page--;
      update();
    });
    const next = btn('下一页', () => {
      page++;
      update();
    });
    prev.disabled = !page;
    next.disabled = page + 1 >= pages;
    result.replaceChildren(
      div(
        'row between',
        h(
          'h3',
          {},
          '逐图复盘 · ' +
            (data.round ? '第 ' + data.round + ' 批' : data.scope === 'fresh' ? '本轮新增' : '累计复测'),
        ),
        path &&
          h(
            'a',
            {
              class: 'text-link',
              href: base + path,
              download: 'pairs-' + short(data.version) + '-' + data.scope + '.json',
            },
            icon('download', 16),
            '导出逐图数据',
          ),
      ),
      div('fields', field('对照策略', comparator), field('筛选结果', filters)),
      txt(
        '对比' +
          labels[ref] +
          '，本轮新增命中 ' +
          counter.gained +
          ' 个，失去命中 ' +
          counter.lost +
          ' 个。两边都命中 ' +
          counter.both +
          ' 个，都未命中 ' +
          counter.neither +
          ' 个。',
      ),
      items.length
        ? grid(
            ['模型指纹', labels[ref], '本轮候选', '实测最高降幅组合', '结果'],
            items
              .slice(page * size, (page + 1) * size)
              .map((item) => [
                h('span', { class: 'mono', title: item.model_sha256 }, short(item.model_sha256)),
                display(item.choices[ref]),
                display(item.choices.candidate),
                display(item.best_gain),
                tag(status[category(item)], { lost: 'warn', gained: 'ok' }[category(item)] || 'neutral'),
              ]),
          )
        : txt('这组对照没有符合条件的图。', 'hint'),
      ...(pages > 1 ? [div('row between', prev, span(page + 1 + ' / ' + pages), next)] : []),
      txt(
        '编号从 0 开始。升降幅度相对各自的 PTQ 和两个单组中最好的结果。最后一组仅供事后复盘，未参与预测。复测数据不会转入训练。',
        'hint',
      ),
    );
  }
  update();
  return result;
}

function retention(data, path) {
  const ref = data.reference;
  const details = div('learn-drill');
  const batches = data.batches;
  const lost = data.regressed;
  const headings = ['复测来源', '首次命中', '新增 / 失去', '平衡准确率', '净变化', '查看模型'];
  const records = batches.map((b, i) => {
    const c = b.comparison[ref];
    const metrics = b.metrics;
    const change = b.delta > 0 ? '+' + b.delta : b.delta === 0 ? '持平' : b.delta;
    const action = btn('复盘第 ' + b.round + ' 批', () => {
      details.replaceChildren(choices({ ...b, reference: ref }));
      details.focus({ preventScroll: true });
      details.scrollIntoView({ block: 'nearest' });
    });
    return [
      '第 ' + b.round + ' 批' + (i === batches.length - 1 ? ' · 本轮' : ''),
      c.both + c.lost + ' → ' + (c.both + c.gained) + ' / ' + b.models,
      c.gained + ' / ' + c.lost,
      pct(metrics[ref].balanced_accuracy) + ' → ' + pct(metrics.candidate.balanced_accuracy),
      tag(change, b.delta < 0 ? 'warn' : b.delta > 0 ? 'ok' : 'neutral'),
      action,
    ];
  });
  details.tabIndex = -1;
  return div(
    'stack learn-retention',
    div(
      'row between',
      h('h3', {}, '旧批次还保留了多少命中？'),
      h(
        'a',
        { class: 'text-link', href: base + path, download: 'history-' + data.version + '.json' },
        icon('download', 16),
        '导出分批数据',
      ),
    ),
    data.parent
      ? note(
          lost.length ? 'warn' : 'ok',
          lost.length
            ? '第 ' + lost.join('、') + ' 批的首次命中数下降。启用历史保护会阻止这次升级。'
            : '各旧批次首次命中数均未下降。是否通过验收仍看累计复测和本轮新增。',
        )
      : txt('没有上一启用版，本次以底座作为参考。'),
    txt(
      labels[ref] +
        (data.parent ? ' ' + short(data.parent) : '') +
        ' → 本轮候选。每一行只看该批首次加入的独立数据，两边均使用本轮实测分数。',
    ),
    grid(headings, records),
    txt(
      '净变化为新增命中减去失去的命中。持平时也可能有个别模型退步。' +
        (data.unassigned_records ? '另有 ' + data.unassigned_records + ' 份关联记录只计入累计复测。' : ''),
      'hint',
    ),
    details,
  );
}

async function activate(selected, data, title, act) {
  const canProtect = selected.parent && selected.parent === data.active;
  const box = h('input', { type: 'checkbox', checked: true });
  let lost = [];
  if (canProtect) {
    const rev = app.revision;
    lost = (await api('learning/review/' + selected.id + '/history')).regressed;
    if (rev !== app.revision) return;
  }
  modal(
    title,
    div(
      'stack',
      txt(
        '启用 ' +
          short(selected.id) +
          ' 后，满足条件的 RK3588 搜索会优先尝试当前排序器选择的组合。现有配方、验收结果及聊天模型保持不变。',
      ),
      canProtect && h('label', { class: 'row' }, box, '保护旧批次的首次命中数'),
      canProtect &&
        txt(
          '保护开启时，每批命中数都须达到当前适配器在同批图上的结果。平衡准确率按原验收门槛检查。',
          'hint',
        ),
      lost.length > 0 && note('warn', '第 ' + lost.join('、') + ' 批命中数下降。保持保护将阻止切换。'),
      !canProtect &&
        data.active &&
        txt('这是历史版本切换，缺少与当前适配器的同轮对照。仅核实所选版本原有的验收结果。', 'hint'),
    ),
    title,
    () =>
      act('switch', { version: selected.id, protect_history: !!canProtect && box.checked }, '已切换版本'),
  );
}

function history(data, example, id, act, reviews) {
  const rows = example
    ? data.benchmark.map((evaluation, i) => ({ id: 'case-' + (i + 1), evaluation })).reverse()
    : data.versions;
  const selected = rows.find((r) => r.id === id) || rows[0];
  if (!selected) return null;
  const selectedId = selected.id;
  const ev = selected.evaluation;
  const number = selected.round || rows.length - rows.indexOf(selected);
  const target = example ? '示例对照' : '本机版本';
  const options = rows.map((v, i) => [
    v.id,
    '第 ' +
      (v.round || rows.length - i) +
      ' 轮 · ' +
      (example ? '内置实测' : short(v.id)) +
      (v.id === data.active ? ' · 使用中' : v.evaluation.passed ? ' · 通过' : ' · 已拒绝'),
  ]);
  const choose = select(options, selectedId, (id) => go('learning/' + id), { 'aria-label': target });
  // A round is immutable. Preserve its drill-down and pagination across background updates.
  const existing = reviews.get(selectedId);
  const part = existing?.part || div('learn-evidence');
  const groups = [
    ['overall', '累计复测'],
    ['fresh', '本轮新增'],
  ];
  if (number > 1) groups.push(['history', '分批对照']);
  const switches = existing?.switches || div('row learn-split');
  switches.dataset.learningVersion = selectedId;
  function show(name) {
    [...switches.children].forEach((el, i) =>
      el.setAttribute('aria-pressed', String(groups[i][0] === name)),
    );
    const path = 'learning/review/' + selectedId + '/' + name;
    if (name === 'history') {
      const pending = txt('正在核对历次复测记录…');
      part.replaceChildren(pending);
      return api(path)
        .then((value) => {
          if (pending.isConnected) pending.replaceWith(retention(value, path));
        })
        .catch((err) => {
          if (pending.isConnected) pending.replaceWith(note('warn', err.message));
        });
    }
    part.replaceChildren(comparison(ev[name]));
    if (!ev[name]) return;
    const open = btn(
      '逐图复盘',
      async () => {
        const value = await api(path);
        if (open.isConnected) open.replaceWith(choices(value, path));
      },
      'outline',
      'layers',
    );
    part.append(open);
  }
  if (!existing) {
    reviews.set(selectedId, { part, switches });
    for (const [k, label] of groups) switches.append(btn(label, () => show(k), 'outline'));
    const section = id === selectedId ? app.route[2] : '';
    const initial = number > 1 && ev.overall.passed && !ev.passed ? 'fresh' : 'overall';
    show(groups.some(([key]) => key === section) ? section : initial);
  }
  const actions = div('row');
  const batches = selected.paired || [];
  const rejected = batches.some((b) => !b.passed);
  if (!example) {
    if (ev.passed && !rejected && data.active !== selectedId && !data.busy) {
      const title = selected !== rows[0] ? '切换到此版本' : '启用此版本';
      actions.append(btn(title, () => activate(selected, data, title, act), 'primary', 'check'));
    }
    actions.append(
      btn(
        '校验报告和权重',
        async () => {
          const report = await api('learning/round/' + selectedId);
          if (app.route[0] !== 'learning') return;
          const cv = report.training.selection;
          modal(
            '本机校验通过',
            div(
              'stack',
              note('ok', '已核对适配器文件、逐条复测分数、模型指纹和数据分区。'),
              h('h3', {}, '适配器 SHA-256'),
              code(report.adapter_sha256),
              h('h3', {}, '底座 SHA-256'),
              code(report.base_sha256),
              cv?.folds
                ? div(
                    'stack',
                    h('h3', {}, '训练区内 ' + cv.folds + ' 折交叉验证'),
                    grid(
                      ['排序权重', '首次命中', '平衡准确率'],
                      cv.scores.map((s) => [
                        (s.weight === cv.weight ? '✓ ' : '') + s.weight,
                        s.hits + ' / ' + s.models,
                        pct(s.balanced_accuracy),
                      ]),
                    ),
                  )
                : null,
              txt('校验通过仅表示记录与文件一致。候选是否达标由独立复测决定。', 'hint'),
            ),
          );
        },
        'outline',
        'lock',
      ),
      h(
        'a',
        {
          class: 'text-link',
          href: base + 'learning/round/' + selectedId,
          download: 'learning-' + short(selectedId) + '.json',
        },
        icon('download', 16),
        '导出 JSON',
      ),
    );
    if (!data.busy && !data.runtime_error) {
      actions.append(
        btn(
          '原生复测',
          () =>
            modal(
              '重新加载模型复测',
              div(
                'stack',
                txt(
                  '将在本机逐条核对训练前对照' +
                    (selected.parent ? '、上一启用版' : '') +
                    '和候选适配器，共 ' +
                    ev.check.pairs * (selected.parent ? 3 : 2) +
                    ' 次判断。',
                ),
                txt('可能需要几分钟并占用显存。此时可继续浏览其他任务，普通问答可能暂时切换到规则。'),
                txt('只比对现有版本，不参与训练、启用或切换。推理引擎须与原验收时一致。', 'hint'),
              ),
              '开始复测',
              () => act('retest', { version: selectedId }, '原生复测已排队'),
            ),
          'outline',
          'play',
        ),
      );
    }
  }
  return panel(
    target,
    example
      ? '两轮共 112 个合成 ONNX 图，来自 Toolkit2 2.5.0 的实际编译。'
      : '版本切换前会重新校验适配器和验收结果。',
    div(
      'stack',
      div(
        'row between',
        div(
          'row',
          h('h3', {}, '第 ' + number + ' 轮'),
          tag(
            rejected ? '编译复核未通过' : ev.passed ? '允许启用' : '未通过验收',
            ev.passed && !rejected ? 'ok' : 'warn',
          ),
          !example && selectedId === data.active && tag('使用中', 'info'),
        ),
        switches,
      ),
      txt(
        ev.train.pairs +
          ' 个训练组合 · ' +
          ev.check.pairs +
          ' 个累计复测组合' +
          (example ? '' : ' · ' + date(selected.created)),
        'hint',
      ),
      part,
      batches.length > 0 &&
        div(
          'stack learn-gate',
          h('h3', {}, '已登记的配对编译'),
          rejected && note('warn', '该版本通过离线复测，但未通过全部编译批次，不能启用或导出部署。'),
          grid(
            ['前缀指纹', '父版 → 候选', '误差比变化', '丢失命中的图号', '结论'],
            batches.map((b) => [
              short(b.prefix_sha256),
              b.previous.hits + ' → ' + b.candidate.hits + ' / ' + b.count,
              b.previous.mean_best_relative.toFixed(4) + ' → ' + b.candidate.mean_best_relative.toFixed(4),
              b.lost_seeds.join('、') || '无',
              tag(b.passed ? '通过' : '拒绝', b.passed ? 'ok' : 'warn'),
            ]),
          ),
          txt(
            '每批对照使用相同的图、前缀和编译预算。候选的命中数不可下降，预算内最佳相对误差的均值不可上升。',
            'hint',
          ),
        ),
      actions,
      fold(
        '如何判定一次升级？',
        txt(
          '每个输出的 RMSE 先除以它在 PTQ 下的误差，再取最差的比值。若双组至少比 PTQ 和两个单组中的最佳值再降 20%，记为正例。候选的平衡准确率至少 65%，对数损失必须优于训练前对照，首组命中必须多于敏感度策略。与当前版相比三项均不能退步，累计和新增复测都要过线。平衡准确率是正负两类召回率的平均值。',
        ),
      ),
    ),
    choose,
  );
}

function importPanel(d, act) {
  const partition = select(
    [
      ['auto', '自动分区'],
      ['train', '只进训练区'],
      ['check', '只进独立复测区'],
    ],
    'auto',
    () => {},
  );
  const tasks = app.home.jobs.filter(
    (j) => j.action === 'tune' && j.status === 'finished' && j.target === 'rk3588',
  );
  const options = tasks.map((j) => [
    j.id,
    (app.home.projects.find((p) => p.id === j.project)?.name || short(j.project)) +
      ' · ' +
      short(j.id) +
      ' · ' +
      date(j.created),
  ]);
  const jobs = select([['', '选择已完成的搜索任务'], ...options], '', () => {});
  const file = h('input', {
    type: 'file',
    accept: '.json',
    multiple: true,
    hidden: true,
    'aria-label': '导入实验文件',
  });
  file.addEventListener('change', async () => {
    try {
      const files = Array.from(file.files);
      if (!files.length) return;
      if (files.length > 64 || files.reduce((n, f) => n + f.size, 0) > 7 * 1024 * 1024)
        throw Error('请分批导入，每批最多 64 个文件、7 MiB。');
      const studies = await Promise.all(files.map((f) => f.text()));
      await act('import', { studies, partition: partition.value });
    } catch (e) {
      fail(e);
    } finally {
      file.value = '';
    }
  });
  return panel(
    '添加量化数据',
    '仅导入 RK3588、Toolkit2 2.5.0 的搜索记录。',
    div(
      'stack',
      field('数据用途', partition, '自动分区会优先沿用关联项目的分区，约四分之一的新模型进入独立复测区。'),
      tasks.length > 0 && field('本机任务', jobs),
      div(
        'row',
        tasks.length > 0 &&
          btn(
            '加入所选任务',
            () => {
              if (!jobs.value) throw Error('请先选择一次搜索任务。');
              return act('import', { jobs: [jobs.value], partition: partition.value });
            },
            'outline',
            'plus',
          ),
        file,
        btn('导入 study.json', () => file.click(), 'outline', 'upload'),
      ),
      fold(
        '参考测量记录',
        div(
          'stack',
          txt(
            '无需重新编译。每批含 175 个训练组合和 175 个独立复测组合。第二批包含第一批，重复导入自动去重。手写数字实验仅作为训练补充。',
          ),
          div(
            'row',
            ...[1, 2, 'digits'].map((stage) =>
              btn(stage === 'digits' ? '手写数字' : '加入第 ' + stage + ' 批', () =>
                act('bootstrap', { stage }),
              ),
            ),
          ),
        ),
        !d.train.pairs,
      ),
      d.last_import &&
        txt(
          d.last_import.skipped
            ? '最近跳过 · ' + d.last_import.skipped
            : '最近新增 ' +
                d.last_import.added.train +
                ' 个训练组合、' +
                d.last_import.added.check +
                ' 个复测组合。',
          'hint',
        ),
    ),
  );
}

function automation(d, act) {
  const current = d.settings;
  const collect = h('input', { type: 'checkbox', checked: current.collect });
  const train = h('input', { type: 'checkbox', checked: current.auto_train });
  const minimum = h('input', { type: 'number', min: 1, max: 512, step: 1, value: current.minimum });
  function sync() {
    if (!collect.checked) train.checked = false;
    train.disabled = !collect.checked;
    minimum.disabled = !train.checked;
  }
  for (const el of [collect, train]) el.addEventListener('change', sync);
  sync();
  return panel(
    '持续学习',
    '仅在这个工作台运行期间生效。',
    div(
      'stack',
      h('label', { class: 'row' }, collect, '收集之后完成的量化搜索'),
      h('label', { class: 'row' }, train, '数据充足后自动训练候选'),
      field(
        '最少新增训练组合',
        minimum,
        '还需要未使用过的独立复测数据。训练会占用本机算力，新版须手动启用。',
      ),
      div(
        'row',
        btn(
          '保存设置',
          () =>
            act(
              'settings',
              { collect: collect.checked, auto_train: train.checked, minimum: minimum.valueAsNumber },
              '已保存学习设置',
            ),
          'outline',
          'check',
        ),
      ),
      txt(
        '学习库单独保留数值摘要、算子类型和内容指纹。不会收集聊天、图片、录音、原始层名或部署留出结果。删除项目不会自动移除已学习的摘要。',
        'hint',
      ),
    ),
  );
}

function readiness(d) {
  const titles = {
    train: '累计训练',
    pending: d.settings.auto_train ? '自动触发' : '手动训练',
    fresh: '新增独立复测',
    policy: '新增完整对照',
  };
  const labels = {
    components: '独立来源',
    pairs: '组合',
    positive: '正例',
    negative: '负例',
    models: '完整图',
    possible: '有收益的图',
    covered: '分组类型全部覆盖的图',
  };
  const rows = Object.entries(d.requirements).flatMap(([area, counters]) =>
    Object.entries(counters).map(([key, value]) => [
      titles[area],
      (area === 'pending' ? '新增训练' : '') + labels[key],
      value.count + ' / ' + value.minimum,
      value.missing ? tag('还差 ' + value.missing, 'warn') : tag('已满足', 'ok'),
    ]),
  );
  return fold(
    '下一轮还需要哪些数据？',
    div(
      'stack',
      grid(['用途', '要求', '已有 / 最低', '进度'], rows),
      txt(
        '同一张图可以同时满足多项要求，缺口不能相加。请用新模型和独立样本收集复测数据。分区按来源固定，缺正例时继续采集，不要按结果换分区。',
      ),
      txt(
        '在项目的「验收门限」选择「估算完整对照预算」，按实际分组数预留所有双组的编译次数。训练区需要测过至少一张完整复测图所涉及的全部分组类型。开启自动训练后，满足条件并导入新数据才会触发。',
        'hint',
      ),
    ),
  );
}

function inProgress(initial, act) {
  const title = h('strong', {});
  const count = span('', 'mono');
  const bar = h('progress', { 'aria-label': '当前学习阶段' });
  const cancel = btn('取消任务', () => act('cancel', {}), 'outline', 'end');
  function update(details) {
    const stopping = details.status === 'cancelling';
    title.textContent = stopping ? '正在取消' : phases[details.phase] || '正在排队';
    count.textContent = details.total > 1 ? details.completed + ' / ' + details.total : '';
    bar.max = Math.max(details.total, 1);
    if (details.total > 1) bar.value = details.completed;
    else bar.removeAttribute('value');
    cancel.hidden = stopping || details.phase === 'publish';
    cancel.disabled = cancel.hidden;
  }
  update(initial);
  return {
    update,
    cancel,
    status: div('stack', h('div', { class: 'row between', role: 'status' }, title, count), bar),
  };
}

function config(d, act, progress) {
  const start = btn('训练候选', () => act('train', {}), 'primary', 'play');
  start.disabled = !!(d.blocked || d.runtime_error);
  const details = d.activity;
  const run = d.busy;
  const active = d.versions.find((v) => v.id === d.active);
  return panel(
    '本机学习库',
    active ? '搜索优先尝试已启用版本的建议，异常时恢复敏感度策略。' : '当前使用原搜索策略。',
    div(
      'stack',
      div(
        'metrics',
        metric(
          '训练组合',
          d.train.pairs,
          d.train.components + ' 个独立来源 · ' + d.train.positive + ' 个正例',
        ),
        metric(
          '新增训练',
          d.pending,
          d.settings.auto_train ? '自动门槛 ' + d.settings.minimum + ' 个' : '手动启动',
        ),
        metric('累计复测', d.check.pairs, d.check.components + ' 个独立来源'),
        metric('新复测组合', d.fresh.pairs, d.fresh.positive + ' 个正例 · ' + d.complete + ' 张完整图'),
      ),
      run
        ? progress.status
        : [
            details.message && note(details.status === 'success' ? 'ok' : 'warn', details.message),
            details.scores &&
              grid(
                ['原生复测', '判断翻转', '首选变化', '最大 logit 差'],
                Object.entries(details.scores).map(([name, check]) => [
                  labels[name],
                  check.flips,
                  check.first_pair_changes,
                  Number(check.max_logit_error.toPrecision(5)),
                ]),
              ),
            d.blocked && txt(d.blocked, 'hint'),
            readiness(d),
            d.runtime_error && note('warn', d.runtime_error),
            fold(
              '本地模型接入说明',
              div(
                'stack',
                txt(
                  '使用 GGUF 时，请在启动工作台前让 RKNN_LLAMA_SERVER 指向本机 llama-server，OLLAMA_MODELS 指向本机模型目录。使用 Ollama 向量接口时只需本机服务。不会下载模型。命令行和工作台需使用同一个 RKNN_LEARN_HOME。',
                ),
                code('rknn-bridge learn register --ollama deepseek-r1:1.5b'),
                code('rknn-bridge learn register --gguf ./model.gguf --name MyModel'),
                code('rknn-bridge learn doctor'),
              ),
            ),
          ],
      div(
        'row',
        run
          ? progress.cancel
          : [
              start,
              btn('检测本机模型', () => act('doctor', {}), 'outline', 'chip'),
              !!d.active &&
                btn('停用适配器', () => act('switch', { version: '' }, '已恢复原搜索策略'), 'outline'),
            ],
      ),
    ),
    tag(
      d.settings.auto_train ? '自动训练' : d.settings.collect ? '仅自动采集' : '手动学习',
      d.settings.auto_train ? 'ok' : 'neutral',
    ),
  );
}

function matched(rows) {
  const pairs = rows.filter((r) => r.paired);
  if (!pairs.length)
    return txt(
      '在同一项目、同一预算下用「仅按敏感度搜索（对照）」再跑一次，就能比较两个真实任务。',
      'hint',
    );
  const change = (value) => {
    if (value == null) return '对照误差为 0';
    if (value === 0) return '持平';
    return tag((value > 0 ? '降低 ' : '升高 ') + pct(Math.abs(value)), value > 0 ? 'ok' : 'warn');
  };
  return div(
    'stack learn-decisions',
    h('h3', {}, '同预算编译对照'),
    grid(
      ['敏感度任务', '学习排序任务', '编译预算', '首个双组误差', '预算内最低误差'],
      pairs.map(({ id, paired: p }) => [
        link('#jobs/' + p.id, short(p.id) + ' · ' + p.control.pair.join(' + '), 'text-link'),
        link('#jobs/' + id, short(id) + ' · ' + p.guided.pair.join(' + '), 'text-link'),
        p.budget + ' 次',
        change(p.reduction.first),
        change(p.reduction.best),
      ]),
    ),
    txt(
      '两列都相对左侧敏感度任务。前者比较首次尝试的双组，后者比较两边全部有效试验的最低误差。误差取各输出验证 RMSE 除以自身 PTQ 值后的最大值。',
      'hint',
    ),
    txt(
      '只配对最近 12 次搜索中同一项目、模型、镜像、数据划分、预算以及 PTQ 和单组测量均一致的最新对照。不使用留出集结果，不代表部署收益。',
      'hint',
    ),
  );
}

function recent(rows) {
  if (!rows.length) return null;
  const valid = rows.filter((r) => r.benefit != null);
  const hits = valid.reduce((sum, r) => sum + r.benefit, 0);
  return panel(
    '本机实际使用',
    '显示最近 12 次搜索中的学习记录。只统计成功测量的组合，无法推测未编译组合的收益。',
    div(
      'stack',
      grid(
        ['任务', '适配器', '首个双组', '相对 PTQ 和单组最优值', '结果'],
        rows.map((r) => [
          link('#jobs/' + r.id, short(r.id), 'text-link'),
          r.version ? short(r.version) : '—',
          r.chosen ? r.chosen.join(' + ') : '—',
          r.gain == null ? '—' : (r.gain < 0 ? '升高 ' : '降低 ') + pct(Math.abs(r.gain)),
          r.benefit == null
            ? r.message || '未测得'
            : tag(r.benefit ? '命中' : '未命中', r.benefit ? 'ok' : 'neutral'),
        ]),
      ),
      valid.length > 0 && matched(rows),
    ),
    valid.length ? tag(hits + ' / ' + valid.length + ' 次命中', 'info') : null,
  );
}

function liveEvidence(live) {
  const rate = (n) => n + ' / ' + live.models;
  const seconds = (n) => n.toFixed(1) + ' 秒';
  return fold(
    '编译对照 · 首轮适配器在 ' + live.models + ' 个新图上的收益与耗时',
    div(
      'stack',
      txt(
        '内置实测，版本 ' +
          short(live.version) +
          '。两边各编译 ' +
          live.budget +
          ' 次，固定 PTQ 与所有单组后只试一个双组。更换建议后，' +
          live.changed +
          ' 个图改变了组合。',
      ),
      grid(
        ['运行方式', '首次命中', '敏感度策略耗时', 'Qwen 辅助耗时'],
        [
          ['每次冷启动', rate(live.guided), seconds(live.seconds.cold[0]), seconds(live.seconds.cold[1])],
          [
            '连续任务复用',
            rate(live.guided),
            seconds(live.seconds.reuse[0]),
            seconds(live.seconds.reuse[1]),
          ],
        ],
      ),
      txt(
        '原策略命中 ' +
          rate(live.control) +
          '。两次辅助搜索结果一致。按预算内可达到的最低 RMSE 比较，' +
          live.better +
          ' 个改善，' +
          live.equal +
          ' 个持平，' +
          live.worse +
          ' 个变差。',
      ),
      txt('记录的是整批主机实测时间，受并发负载和硬件影响。工作台在空闲 45 秒后释放模型。', 'hint'),
    ),
  );
}

const method = { lora: 'GGUF · LoRA', head: 'GGUF · 独立排序层', ollama: 'Ollama · 向量排序层' };
function modelPanel(d, act, refreshView) {
  const m = d.model;
  const choices = d.catalog.models;
  const available = choices.filter((x) => !x.unreadable);
  const line = (x) => x.name + ' · ' + method[x.kind] + (x.active ? ' · 已启用 ' + short(x.active) : '');
  const pick = select(
    choices.map((x) => [x.id, line(x)]),
    m.id,
    () => {
      use.disabled = d.busy || pick.value === m.id || !available.some((x) => x.id === pick.value);
    },
    { 'aria-label': '选择学习底座', disabled: d.busy },
  );
  const use = btn('切换底座', () => {
    const next = available.find((x) => x.id === pick.value);
    modal(
      '切换学习底座',
      div(
        'stack',
        h('strong', {}, line(next)),
        txt('切换后使用该底座自己的数据分区、自动采集设置和训练历史。聊天模型不会改变。'),
        txt(
          next.active
            ? '后续搜索将使用这个底座已验收的版本。'
            : '尚未启用版本，后续搜索将按原敏感度策略执行。',
          'hint',
        ),
      ),
      '确认切换',
      () => act('select', { id: next.id, current: m.id }, '已切换到 ' + next.name),
    );
  });
  use.disabled = true;
  const attach = btn(
    '接入本机模型',
    async () => {
      const ticket = requestId;
      const res = await api('learning/discover', { base_id: m.id });
      if (ticket !== requestId) return;
      if (!res.models.length) throw Error('未找到本地 Ollama 模型。可在命令行登记 GGUF 文件。');
      const name = select(
        res.models.map((x) => [x.name, x.name + ' · ' + size(x.bytes)]),
        res.models[0].name,
        () => {},
      );
      const mode = select(
        [
          ['auto', '自动识别 GGUF'],
          ['lora', '只接受原生 LoRA'],
          ['head', 'GGUF 独立排序层'],
          ['embed', 'Ollama 向量接口'],
        ],
        'auto',
        () => {},
      );
      const status = h('p', { role: 'status', class: 'hint' });
      modal(
        '接入本机模型',
        div(
          'stack',
          field('已安装的 Ollama 模型', name),
          field('训练方式', mode),
          txt(
            '自动模式检查权重文件、词表和输出层，再选择 LoRA 或独立排序层。只有 Ollama 服务时请选择向量接口，建议使用专用嵌入模型。',
          ),
          txt('登记可能需要几秒钟。不会下载模型或改变当前底座。', 'hint'),
          status,
        ),
        '登记底座',
        async () => {
          const row = res.models.find((x) => x.name === name.value);
          status.textContent = '正在本机核对模型指纹和训练方式…';
          try {
            const result = await api('learning/register', {
              base_id: m.id,
              name: row.name,
              digest: row.digest,
              mode: mode.value,
            });
            toast('已登记 ' + result.name + ' · ' + method[result.kind]);
            await refreshView();
          } finally {
            status.textContent = '';
          }
        },
      );
    },
    'outline',
    'plus',
  );
  const sources = available.filter((x) => x.id !== m.id && x.records.train + x.records.check > 0);
  const transfer = btn('复用实测数据', () => {
    const source = select(
      sources.map((x) => [x.id, x.name + ' · 训练 ' + x.records.train + ' / 复测 ' + x.records.check]),
      sources[0].id,
      () => {},
    );
    modal(
      '复用实测数据',
      div(
        'stack',
        field('来源底座', source),
        txt('合并到 ' + m.name + '，保留原训练和复测分区。重复记录会去重，跨区泄漏会阻止本次合并。'),
        txt('只复制数值摘要，不复制模型权重、缓存或设置。本次合并不会自动开始训练。', 'hint'),
      ),
      '确认合并',
      () => act('copy-data', { source: source.value }),
    );
  });
  attach.disabled = d.busy;
  transfer.disabled = d.busy || !sources.length;
  const comparison = h('div', { hidden: true, class: 'stack learn-bench' });
  const compare = btn(
    '对比底座',
    async () => {
      if (!comparison.hidden) {
        comparison.hidden = true;
        return;
      }
      const res = await api('learning/compare');
      comparison.replaceChildren(
        h('h3', {}, '相同数据上的最新一轮'),
        txt(
          '按训练和复测记录的指纹分组。首次命中反映编译收益，平衡准确率反映分类能力。不同分组不可直接比较。',
          'hint',
        ),
        ...(!res.groups.length ? [txt('还没有版本。先训练候选，或切换到有复测记录的学习库。')] : []),
        ...res.groups.map((g) =>
          div(
            'stack',
            div(
              'row',
              tag('快照 ' + short(g.snapshot)),
              span(
                '训练 ' +
                  g.train.pairs +
                  ' 组 · 复测 ' +
                  g.check.pairs +
                  ' 组 · 敏感度命中 ' +
                  g.control +
                  ' / ' +
                  g.graphs,
                'hint',
              ),
            ),
            grid(
              ['模型与方式', '首组命中', '平衡准确率', '对数损失 ↓', '增量体积', '验收'],
              g.rows.map((r) => [
                div(
                  'learn-pick',
                  h('strong', {}, r.name),
                  span(method[r.kind] + ' · ' + short(r.version), 'hint'),
                ),
                r.hits + ' / ' + g.graphs,
                pct(r.balanced_accuracy),
                r.log_loss.toFixed(4),
                size(r.bytes),
                tag(
                  r.passed ? (r.active ? '已启用' : '通过') : r.offline_passed ? '编译复核未通过' : '拒绝',
                  r.passed ? 'ok' : 'warn',
                ),
              ]),
            ),
          ),
        ),
        ...(res.unreadable.length
          ? [note('warn', '无法核验的底座已排除。' + res.unreadable.map(short).join('、'))]
          : []),
        h(
          'a',
          { class: 'text-link', href: base + 'learning/compare', download: 'learning-comparison.json' },
          icon('download', 16),
          '导出对照 JSON',
        ),
      );
      comparison.hidden = false;
    },
    'outline',
  );
  return panel(
    '学习底座',
    '训练、复测与搜索排序共用所选底座，问答模型独立设置。',
    div(
      'stack',
      div('learn-model-pick', pick, use),
      div(
        'row',
        tag(method[m.kind], 'info'),
        span(m.architecture + ' · ' + m.width + ' 维 · ' + size(m.size), 'hint'),
        span('SHA-256 ' + m.sha256.slice(0, 12), 'mono'),
      ),
      txt(
        m.kind === 'lora'
          ? '只更新 A/B 输出分数差。训练前对照使用原模型的两个词元概率。'
          : '底座保持冻结，训练独立排序层。训练前对照为零分，按原敏感度策略选组。',
        'hint',
      ),
      d.catalog.selected !== m.id &&
        note(
          'warn',
          '命令行已修改默认底座。请切换至 ' +
            choices.find((x) => x.id === d.catalog.selected)?.name +
            ' 以同步。',
        ),
      div('row', attach, transfer, compare),
      comparison,
      fold(
        '迁移已验收的版本',
        div(
          'stack',
          txt(
            '在源机导出数值记录与排序权重。迁移包不含底座文件、缓存或原始输入。导出内容可能涉及个人项目，请仅分享允许转交的数据。',
          ),
          d.active
            ? code(
                'rknn-bridge learn --base ' + m.id + ' export --version ' + d.active + ' -o ranking-bundle',
              )
            : txt('请先启用一个通过验收的版本。', 'hint'),
          txt('目标机先登记相同底座并核对指纹，再用以下命令复测。请在命令行使用对应工作台的学习库。'),
          code('rknn-bridge learn check-bundle ranking-bundle'),
          code('rknn-bridge learn --base ' + m.id + ' deploy ranking-bundle -o verified-learning'),
          txt(
            '复测通过后才创建新库。设置 RKNN_LEARN_HOME 指向新目录并重新启动，默认关闭采集和自动训练。',
            'hint',
          ),
        ),
      ),
    ),
    tag(choices.length + ' 个底座'),
  );
}

export async function learning(rev, id, focus = false, reviews = new Map()) {
  clearTimeout(polling);
  const ticket = ++requestId;
  const current = () => rev === app.revision && ticket === requestId;
  const d = await api('learning');
  if (!current()) return;
  if(d.unavailable) {
    render(head('量化学习','学习库暂不可用，公开实测可以独立复算。'),
      div('stack gain-workspace',note('warn',d.unavailable),showBenchmark('default',method)));
    return;
  }
  const active = d.versions.find((v) => v.id === d.active);
  const display = active || d.versions[0];
  const act = async (action, data, message) => {
    const value = await api('learning/' + action, { ...data, base_id: d.model.id });
    if (rev !== app.revision) return;
    if (value.added)
      toast('新增 ' + value.added.train + ' 个训练组合、' + value.added.check + ' 个复测组合');
    else if (message) toast(message);
    if (action === 'select' && id) {
      go('learning');
      return;
    }
    await learning(rev, id, false, action === 'select' ? new Map() : reviews);
  };
  const progress = d.busy && inProgress(d.activity, act);
  const notice = h('div', { role: 'status', hidden: true });
  const exampleOnly = !d.versions.length;
  const missing = id && !d.versions.some((v) => v.id === id) && !['case-1', 'case-2'].includes(id);
  const examples = history(d, true, id, act, reviews);
  render(
    head(
      '量化学习',
      '用真编译译误差训练双分支排序。先定底座，再用独立数据检验第一次选择是否更好。',
      btn(
        '创建三分支示例',
        async () => {
          const project = await api('demo', { kind: 'learning' });
          await refresh();
          if (app.revision === rev) go('project/' + project.id + '/config');
        },
        'primary',
        'plus',
      ),
      btn('刷新', () => learning(rev, id), 'outline', 'refresh'),
    ),
    div(
      'stack gain-workspace',
      missing && note('warn', '找不到链接中的学习版本，以下显示当前学习库和示例。'),
      d.unreadable.length > 0 &&
        note(
          'warn',
          '以下版本未能核实，已禁止使用。请检查本地文件或切换版本。' + d.unreadable.map(short).join('、'),
        ),
      modelPanel(d, act, () => learning(rev, id, false, reviews)),
      (display || d.model.id === 'default') &&
        summary(display || { evaluation: d.benchmark[0] }, !display, d.model, !!active),
      showBenchmark(d.model.id, method),
      d.model.id === 'default' ? liveEvidence(d.live) : fold('内置 Qwen3 对照实验', liveEvidence(d.live)),
      notice,
      config(d, act, progress),
      recent(d.recent),
      !exampleOnly && history(d, false, id, act, reviews),
      !d.busy && div('gain-columns', importPanel(d, act), automation(d, act)),
      exampleOnly && d.model.id === 'default'
        ? examples
        : fold('查看内置 Qwen3 两轮对照', examples, id?.startsWith('case-')),
    ),
  );
  if (focus && id && !missing) {
    const select = [...document.querySelectorAll('[data-learning-version]')].find(
      (node) => node.dataset.learningVersion === id,
    );
    select?.scrollIntoView({ block: 'center' });
  }
  if (!d.busy && !d.settings.collect) return;
  const delay = d.busy ? 1500 : 5000;
  async function poll() {
    if (!current()) return;
    try {
      const state = await api('learning/activity');
      if (!current()) return;
      notice.hidden = true;
      if (d.busy) {
        if (!state.busy) return learning(rev, id, false, reviews).catch(fail);
        progress.update(state.activity);
      } else if (
        state.busy ||
        state.last_import?.at !== d.last_import?.at ||
        state.activity.at !== d.activity.at
      ) {
        // Leave unfinished settings alone when a background search adds training data.
        notice.hidden = false;
        notice.replaceChildren(
          div(
            'row between',
            txt(state.busy ? '后台学习已启动。' : '学习库有新进展。'),
            btn('查看最新状态', () => learning(rev, id, false, reviews)),
          ),
        );
        return;
      }
    } catch {
      if (!current()) return;
      notice.hidden = false;
      notice.replaceChildren(note('warn', '暂时无法读取进度，正在重试。'));
    }
    polling = setTimeout(poll, delay);
  }
  polling = setTimeout(poll, delay);
}

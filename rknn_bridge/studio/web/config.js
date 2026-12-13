import {
  app,
  h,
  div,
  span,
  btn,
  link,
  txt,
  field,
  select,
  number,
  check,
  panel,
  tag,
  fold,
  note,
  modal,
  api,
  refresh,
  go,
  toast,
  restoreDraft,
  saveDraft,
  actions,
  modes,
} from './ui.js';

const session = new Map();
export const profile = (d) => app.home.targets.find((t) => t.chip === d.target);
const lines = (s) =>
  s
    .split(/\r?\n/)
    .map((x) => x.trim())
    .filter(Boolean);
const asNumbers = (s) =>
  s
    .split(/[,，\s×x]+/)
    .filter(Boolean)
    .map(Number);
const shapeFields = (p) => p.info.inputs.filter((v) => v.shape?.some((n) => !Number.isInteger(n)));
export const path = (p, sub) => 'project/' + p.id + '/' + sub;
export const store = (p, d) => {
  session.set(p.id, d);
  saveDraft(p.id, d);
};
export function defaults(p) {
  const image = p.demo === true || p.demo === 'spatial',
    audio = p.demo === 'audio',
    learning = p.demo === 'learning',
    port = p.info.inputs[0];
  const channel = port.shape?.[port.layout === 'NHWC' ? 3 : 1];
  const limits =
    p.demo === 'spatial'
      ? { 'luma/result': 0.1, edges: 7 }
      : image
        ? { 'luma/result': 0.05, edges: 5 }
        : audio || learning
          ? { [p.info.outputs[0].name]: learning ? 0.02 : 0.01 }
          : {};
  return {
    target: 'rk3588',
    mode: p.demo ? 'ptq' : 'none',
    dtype: '',
    algorithm: '',
    granularity: '',
    action: image || learning ? 'tune' : audio ? 'evaluate' : 'plan',
    limit: 0,
    validation: learning ? 16 : image ? 8 : audio ? 2 : 0,
    holdout: image || learning ? 8 : audio ? 2 : 0,
    seed: 2026,
    mean: '',
    std: '',
    shapes: Object.fromEntries(
      shapeFields(p).map((i) => [i.name, i.shape.map((v) => (Number.isInteger(v) ? v : '?')).join(', ')]),
    ),
    media: {
      schema_version: 1,
      kind: 'image',
      layout: port.layout === 'unknown' ? '' : port.layout,
      pad: 114,
      scale: 1,
      color: channel === 1 ? 'L' : 'RGB',
      mode: 'letterbox',
    },
    rmse: limits,
    budget: 6,
    strategy: 'sensitivity',
    groups: '',
    max_fp16: learning ? '2' : '',
    max_bytes: '',
    adapt: false,
    fixed: null,
    requiresFixed: false,
    labels: null,
    requiresLabels: false,
    output: p.info.outputs[0]?.name,
    max_new_errors: 0,
    layerMode: 'keep_layers',
    layers: '',
  };
}
export function getDraft(p) {
  if (session.has(p.id)) return session.get(p.id);
  const init = defaults(p),
    saved = restoreDraft(p.id);
  const d = { ...init, ...saved, media: { ...init.media, ...saved.media } };
  if (
    !profile(d) ||
    !profile(d).modes.includes(d.mode) ||
    !['plan', 'baseline', 'convert', 'evaluate', 'tune'].includes(d.action)
  )
    return init;
  session.set(p.id, d);
  return d;
}
function fromConfig(job) {
  const c = job.config;
  const dir = c.quantize_layers.length ? 'quantize_layers' : 'keep_layers';
  const draft = {
    ...c,
    algorithm: c.algorithm || '',
    granularity: c.granularity || '',
    dtype: c.dtype || '',
    mean: c.mean?.map((row) => row.join(', ')).join('\n') || '',
    std: c.std?.map((row) => row.join(', ')).join('\n') || '',
    groups: c.groups.join('\n'),
    max_fp16: c.max_fp16 ?? '',
    max_bytes: c.max_bytes ?? '',
    layerMode: dir,
    layers: c[dir].join('\n'),
    shapes: Object.fromEntries(Object.entries(c.shapes).map(([k, v]) => [k, v.join(', ')])),
    rmse: { ...c.rmse },
    requiresFixed: !!c.fixed,
    requiresLabels: !!c.labels,
    output: c.labels?.output,
    action: job.action === 'layers' ? 'plan' : job.action,
  };
  if (c.media?.kind !== 'image') delete draft.media;
  if (!draft.output) delete draft.output;
  return draft;
}
export function useSettings(job) {
  const draft = fromConfig(job),
    p = app.project?.id === job.project ? app.project : null;
  session.delete(job.project);
  if (p) store(p, { ...defaults(p), ...draft });
  else {
    saveDraft(job.project, draft);
    // Labels never go to localStorage. Retain them for the in-memory copy only.
    return api('projects/' + job.project).then((proj) => store(proj, { ...defaults(proj), ...draft }));
  }
}
export function resetDraft(p) {
  session.delete(p.id);
  saveDraft(p.id, null);
}
const dataKind = { image: '图片', audio: '音频', tensor: 'NPY 张量' };
export function loadPreset(p) {
  const projects = new Map(app.home.projects.map((v) => [v.id, v.name]));
  const jobs = app.home.jobs.filter((j) => j.status === 'finished' && j.action !== 'ingest');
  const source = select(
    [
      ['', '选择历史任务'],
      ...jobs.map((j) => [
        j.id,
        (projects.get(j.project) || '项目') +
          ' · ' +
          actions[j.action] +
          ' · ' +
          j.target.toUpperCase() +
          ' · ' +
          j.id.slice(0, 8),
      ]),
    ],
    '',
    (v) => {
      if (v) file.value = '';
    },
  );
  const file = h('input', {
    type: 'file',
    accept: '.json',
    onchange: () => {
      if (file.files[0]) source.value = '';
    },
  });
  modal(
    '复用转换设置',
    div(
      'stack',
      txt('从历史任务或转换模板载入。系统先核对输入输出、SDK 和样本类型。'),
      jobs.length ? field('选择已完成的任务', source) : null,
      field('选择转换模板 JSON', file, '在任务详情的「文件与复现」下载模板。大小不超过 2 MiB。'),
      note('info', '不会复制旧项目的样本、标签、模型权重或验收结论。'),
    ),
    '核对兼容性',
    async () => {
      const selected = file.files[0];
      if (!selected && !source.value) throw Error('请先选择一份模板或历史任务。');
      if (selected?.size > 2 * 1024 * 1024) throw Error('模板超过 2 MiB。');
      let payload;
      try {
        payload = selected ? { preset: await selected.text() } : { source: source.value };
      } catch {
        throw Error('无法读取模板，请选择有效的 UTF-8 JSON 文件。');
      }
      const checked = await api('projects/' + p.id + '/preset', { revision: p.revision, ...payload });
      const c = checked.config;
      const settings = div(
        'stack',
        div(
          'row',
          tag('端口匹配', 'ok'),
          tag(c.target.toUpperCase()),
          tag(modes[c.mode]),
          tag(actions[checked.action]),
        ),
        checked.sample_kind &&
          txt(
            '需要至少 ' +
              checked.minimum +
              ' 份独立' +
              dataKind[checked.sample_kind] +
              '。当前项目有 ' +
              p.samples.length +
              ' 份样本。',
          ),
        checked.review_layers && note('warn', '模型内部的层名可能已变化，提交前请核对 SDK 层名和分组。'),
        (checked.fixed_required || checked.classification) &&
          note(
            'warn',
            '原任务使用' +
              [checked.fixed_required ? '固定分组' : '', checked.classification ? '分类标签' : '']
                .filter(Boolean)
                .join('和') +
              '。请重新提供，或在样本页明确取消。',
          ),
        fold('查看将载入的参数', h('pre', { class: 'log' }, JSON.stringify(c, null, 2))),
        txt('会覆盖这个项目的设置草稿。请核对训练时的前处理、输出含义和验收门限。确认后只载入设置。'),
      );
      modal('核对转换模板', settings, '应用到草稿', () => {
        const draft = {
          ...defaults(p),
          ...fromConfig(checked),
          requiresFixed: checked.fixed_required,
          requiresLabels: !!checked.classification,
          sampleKind: checked.sample_kind,
          preset: checked.sha256,
        };
        if (checked.classification) draft.output = checked.classification;
        store(p, draft);
        go(
          path(
            p,
            checked.minimum > p.samples.length || draft.requiresFixed || draft.requiresLabels
              ? 'data'
              : 'config',
          ),
        );
        toast('已载入转换模板，请检查后提交。');
      });
      return false;
    },
  );
}
function numeric(raw, what, integer = false) {
  const n = Number(raw);
  if (String(raw).trim() === '' || !Number.isFinite(n) || n < 0 || (integer && !Number.isInteger(n)))
    throw Error(what + '需要填写非负' + (integer ? '整数' : '数值') + '。');
  return n;
}
function norm(text) {
  if (!text.trim()) return null;
  const matrix = lines(text).map(asNumbers);
  if (!matrix.length || matrix.some((v) => !v.length || !v.every(Number.isFinite)))
    throw Error('请检查均值和标准差，一行对应一个输入。');
  return matrix;
}
export function settings(p, d, action) {
  if (
    d.sampleKind &&
    p.samples.length &&
    p.samples[0].kind !== d.sampleKind &&
    (d.mode !== 'none' || Number(d.validation) || Number(d.holdout))
  ) {
    throw Error('样本类型与已载入的模板不一致。请恢复初始设置或使用模板要求的样本。');
  }
  const c = {
    target: d.target,
    mode: d.mode,
    shapes: Object.fromEntries(
      shapeFields(p).map((port) => {
        const dims = asNumbers(d.shapes[port.name] || '');
        if (dims.length !== port.shape.length || !dims.every((v) => v > 0 && Number.isInteger(v)))
          throw Error('请在模型检查中补齐 ' + port.name + ' 的动态尺寸。');
        return [port.name, dims];
      }),
    ),
    mean: norm(d.mean),
    std: norm(d.std),
    seed: numeric(d.seed, '拆分种子', true),
    limit: d.mode === 'none' ? 0 : numeric(d.limit, '校准数', true),
    validation: numeric(d.validation, '验证数', true),
    holdout: numeric(d.holdout, '留出数', true),
  };
  if (d.requiresFixed && !d.fixed)
    throw Error('此前锁定了分组。请在样本页重新载入固定清单或明确恢复自动划分。');
  if (d.fixed) {
    c.fixed = d.fixed;
    c.limit = d.mode === 'none' ? 0 : d.fixed.calibration.length;
    c.validation = d.fixed.validation.length;
    c.holdout = d.fixed.holdout.length;
  }
  if (d.mode !== 'none') {
    for (const key of ['dtype', 'granularity', 'algorithm']) c[key] = d[key] || null;
    if (d.mode === 'hybrid' && action !== 'layers') c[d.layerMode] = lines(d.layers);
  }
  if (p.samples[0]?.kind === 'image' && (d.mode !== 'none' || c.validation || c.holdout)) {
    c.media = {
      ...d.media,
      pad: numeric(d.media.pad, '填充值', true),
      scale: numeric(d.media.scale, '像素倍率'),
    };
  }
  if (d.requiresLabels && !d.labels)
    throw Error('此前启用了分类验收。请在样本页重新载入标签，或明确取消标签验收。');
  if (d.labels) {
    c.labels = { output: d.output, values: d.labels.values };
    c.max_new_errors = numeric(d.max_new_errors, '新增错例上限', true);
  }
  if (action === 'tune' || action === 'evaluate') {
    c.rmse = Object.fromEntries(
      Object.entries(d.rmse)
        .filter(([, v]) => v !== '')
        .map(([key, v]) => [key, numeric(v, key + ' 的 RMSE 上限')]),
    );
  }
  if (action === 'tune') {
    c.adapt = !!d.adapt;
    c.strategy = d.strategy;
    c.groups = lines(d.groups);
    c.budget = numeric(d.budget, '编译预算', true);
    for (const key of ['max_fp16', 'max_bytes']) if (d[key] !== '') c[key] = numeric(d[key], key, true);
  }
  return c;
}
export async function submit(p, d, action) {
  if (app.upload) throw Error('请先完成正在导入的文件。');
  if (app.pending) throw Error('正在提交上一个任务。');
  const config = settings(p, d, action);
  app.pending++;
  try {
    const result = await api('projects/' + p.id + '/jobs', { revision: p.revision, action, config });
    await refresh();
    go('jobs/' + result.id);
  } finally {
    app.pending--;
  }
}
const canTune = (t, mode) => t.sdk === 'toolkit2' && mode === 'ptq' && t.modes.includes('hybrid');
export function selectTarget(p, d, update) {
  const t = profile(d);
  return field(
    '目标芯片',
    select(
      app.home.targets.map((v) => [v.chip, v.chip.toUpperCase()]),
      d.target,
      (v) => {
        d.target = v;
        const next = profile(d);
        if (!next.modes.includes(d.mode)) d.mode = next.modes[0];
        if (t.sdk !== next.sdk) d.algorithm = d.granularity = d.dtype = '';
        if (
          (d.action === 'tune' && !canTune(next, d.mode)) ||
          (d.action === 'evaluate' && next.sdk !== 'toolkit2')
        )
          d.action = 'plan';
        d.layers = '';
        update();
      },
    ),
    t.requires_data ? '该芯片需要量化校准。' : null,
  );
}
function modeBlock(p, d, update) {
  const t = profile(d),
    algs = t.algorithms[d.dtype || Object.keys(t.algorithms)[0]];
  const options = (list, value, change) => select([['', 'SDK 默认'], ...list], value, change);
  const changeMode = (v) => {
    d.mode = v;
    if (v !== 'hybrid') d.layers = '';
    if (d.action === 'tune' && !canTune(t, v)) d.action = 'plan';
    update();
  };
  return panel(
    '精度方案',
    '可选项由芯片与锁定的工具包版本决定。',
    div(
      'stack',
      div(
        'fields',
        selectTarget(p, d, update),
        field(
          '量化方式',
          select(
            t.modes.map((v) => [v, modes[v]]),
            d.mode,
            changeMode,
          ),
        ),
      ),
      d.mode !== 'none' &&
        div(
          'fields',
          field(
            '数据类型',
            options(Object.keys(t.algorithms), d.dtype, (v) => {
              d.dtype = v;
              d.algorithm = '';
              update();
            }),
          ),
          field(
            '校准算法',
            options(algs, d.algorithm, (v) => {
              d.algorithm = v;
              store(p, d);
            }),
          ),
          t.granularities.length > 0 &&
            field(
              '量化粒度',
              options(
                t.granularities.map((g) => [g, g === 'channel' ? '逐通道' : '逐层']),
                d.granularity,
                (v) => {
                  d.granularity = v;
                  store(p, d);
                },
              ),
            ),
        ),
      d.mode === 'auto-hybrid' && note('info', '由 SDK 决定高精度层。若需限定某个检测头，请选择手动混合。'),
      fold(
        'SDK 输入归一化',
        div(
          'stack',
          txt('留空使用模型原始输入。每个输入一行，通道间用逗号分隔。NHWC 模型请在图内或样本处理时完成。'),
          div(
            'fields',
            field(
              '均值',
              h('textarea', {
                value: d.mean,
                rows: 2,
                placeholder: '0, 0, 0',
                oninput: (e) => {
                  d.mean = e.target.value;
                  store(p, d);
                },
              }),
            ),
            field(
              '标准差',
              h('textarea', {
                value: d.std,
                rows: 2,
                placeholder: '255, 255, 255',
                oninput: (e) => {
                  d.std = e.target.value;
                  store(p, d);
                },
              }),
            ),
          ),
        ),
        !!(d.mean || d.std),
      ),
    ),
  );
}
function layerBlock(p, d) {
  const holder = div('layer-options'),
    items = h('textarea', { rows: 4, value: d.layers, placeholder: 'head/*\noutput_0' });
  const selection = () => new Set(lines(items.value));
  const sync = () => {
    d.layers = items.value;
    store(p, d);
  };
  const draw = async () => {
    const last = p.jobs.find((j) => j.verdict === 'listed' && j.target === d.target);
    if (!last) return holder.replaceChildren(txt('先读取层清单，或直接填写已知的 SDK 层名。'));
    const j = await api('jobs/' + last.id);
    const { layers, precision } = j.result.layers;
    const search = h('input', { type: 'search', placeholder: '筛选层名', 'aria-label': '筛选层名' }),
      list = div('layers'),
      count = span('', 'hint');
    function filter() {
      const visible = layers.filter((n) => n.toLowerCase().includes(search.value.toLowerCase()));
      const chosen = selection();
      count.textContent =
        '共 ' +
        layers.length +
        ' 个候选层 · ' +
        precision.toUpperCase() +
        (visible.length > 150 ? ' · 显示前 150 个，请筛选' : '');
      list.replaceChildren(
        ...visible.slice(0, 150).map((name) =>
          check(name, chosen.has(name), (on) => {
            const next = selection();
            if (on) next.add(name);
            else next.delete(name);
            items.value = [...next].join('\n');
            sync();
          }),
        ),
      );
    }
    search.oninput = filter;
    items.oninput = () => {
      sync();
      filter();
    };
    filter();
    holder.replaceChildren(
      div(
        'stack',
        !j.current_data && note('warn', '样本已改变，建议重新读取 SDK 层清单。'),
        div('row between', count, link('#jobs/' + j.id, '查看来源', 'text-link', 'open')),
        search,
        list,
      ),
    );
  };
  items.oninput = sync;
  draw().catch((e) => holder.replaceChildren(txt(e.message, 'error-text')));
  return panel(
    '分支与层',
    '使用最近一次同芯片的 SDK 清单辅助选择。编译时会重新检查名称。',
    div(
      'stack',
      holder,
      field(
        '选择规则',
        select(
          [
            ['keep_layers', '选中的层保留高精度'],
            ['quantize_layers', '仅量化选中的层'],
          ],
          d.layerMode,
          (v) => {
            d.layerMode = v;
            store(p, d);
          },
        ),
      ),
      field('SDK 层名或分支前缀', items, '每行一个，前缀末尾加 *。这里的名称可能与原图不同。'),
    ),
    btn('读取候选层', () => submit(p, d, 'layers'), 'outline small', 'layers'),
  );
}
function goal(p, d, update) {
  const t = profile(d);
  const options = [
    ['plan', 'report', '生成可重放配方和数据清单，无需 Docker。'],
    [
      'baseline',
      'play',
      '本机运行原始 ONNX，只用验证集，无需 Docker。',
      p.info.inputs.length !== 1 ? '试跑需要单输入 ONNX。' : null,
    ],
    ['convert', 'chip', '只编译 RKNN 文件，不作精度结论。'],
    [
      'evaluate',
      'precision',
      '与浮点模型逐样本对照，可设误差门限。',
      t.sdk === 'toolkit2' ? null : '需要 Toolkit2。',
    ],
    [
      'tune',
      'layers',
      '按预算选择高精度分支，独立复核留出集。',
      canTune(t, d.mode) ? null : '需要支持混合精度的 Toolkit2 与 PTQ 起点。',
    ],
  ];
  return panel(
    '这次要做什么',
    null,
    div(
      'goals',
      options.map(([id, ic, description, disabled]) =>
        h(
          'label',
          { class: 'goal' + (d.action === id ? ' chosen' : '') + (disabled ? ' locked' : '') },
          h('input', {
            type: 'radio',
            name: 'action',
            value: id,
            checked: d.action === id,
            disabled: !!disabled,
            onchange: () => {
              d.action = id;
              update();
            },
          }),
          div('grow', h('strong', {}, actions[id]), txt(disabled || description)),
        ),
      ),
    ),
  );
}
function fullBudget(p, d, update) {
  const groups = lines(d.groups).length;
  if (groups && (groups < 3 || groups > 8)) {
    throw Error('学习排序需要 3–8 个候选分组。请先调整搜索范围。');
  }
  let n = groups || (p.demo === 'learning' ? 3 : 0);
  const summary = div('stack');
  const choices = [['', '请选择预计分组数'], ...Array.from({ length: 6 }, (_, i) => String(i + 3))];
  const input = select(choices, n ? String(n) : '', (v) => {
    n = Number(v);
    paint();
  });
  input.disabled = !!groups;
  const count = () => (n * (n - 1)) / 2;
  const needed = () => 1 + n + count() + 1;
  function paint() {
    if (!n) {
      summary.replaceChildren(txt('自动分组要在首次编译时才能确定。请按真实分组数估算，或先指定候选前缀。'));
      return;
    }
    summary.replaceChildren(
      h('h3', {}, '完整对照最多需要 ' + needed() + ' 次编译'),
      txt(
        '1 次 PTQ、' +
          n +
          ' 次单组、' +
          count() +
          ' 次双组，另留 1 次独立复核。首个双组需要至少 ' +
          (n + 3) +
          ' 次预算。',
      ),
      txt(
        '草稿将设置为 ' +
          needed() +
          ' 次预算，最多 2 个 FP16 组，按敏感度收集对照。若实际分组数不同或有编译失败，可能无法收齐所有组合。',
      ),
    );
  }
  paint();
  modal(
    '估算完整对照预算',
    div(
      'stack',
      field('候选分组数', input),
      summary,
      txt(
        '只更新当前项目的设置草稿，不启动任务。完成的搜索可在「量化学习」中导入，已启用采集时自动加入。',
        'hint',
      ),
    ),
    '应用到草稿',
    () => {
      if (!n) throw Error('请先选择预计分组数。');
      d.budget = needed();
      d.max_fp16 = '2';
      d.strategy = 'sensitivity_only';
      update();
      toast('已预留 ' + needed() + ' 次编译预算');
    },
  );
}

function limits(p, d, update) {
  const tuning = d.action === 'tune';
  const fields = p.info.outputs.map((port) =>
    field(
      port.name,
      number(
        Object.hasOwn(d.rmse, port.name) ? d.rmse[port.name] : '',
        (v) => {
          d.rmse = { ...d.rmse, [port.name]: v };
          store(p, d);
        },
        0,
        null,
        'any',
        '不设上限',
      ),
    ),
  );
  return panel(
    '验收门限',
    tuning
      ? '至少设置一个输出的 RMSE 上限。搜索看验证集，最终推荐还要看独立留出集。'
      : '逐输出填写 RMSE 上限。此处只用验证集，留出集不会参与评估。',
    div(
      'stack',
      div('fields', fields),
      d.labels
        ? field(
            '最多新增分类错误数',
            number(d.max_new_errors, (v) => {
              d.max_new_errors = v;
              store(p, d);
            }),
            '以浮点模型的正确样本为基准。新增错误无法用纠正的错误抵消。',
          )
        : link('#' + path(p, 'data'), '可在样本页添加分类标签', 'text-link', 'plus'),
      tuning &&
        div(
          'fields',
          field(
            '编译预算',
            number(
              d.budget,
              (v) => {
                d.budget = v;
                store(p, d);
              },
              3,
              128,
            ),
            '3–128 次，含最终复核',
          ),
          field(
            '搜索策略',
            select(
              [
                ['sensitivity', '敏感度搜索 · 可用时启用 Qwen'],
                ['sensitivity_only', '仅按敏感度搜索（对照）'],
                ['greedy', '贪心搜索'],
              ],
              d.strategy,
              (v) => {
                d.strategy = v;
                store(p, d);
              },
            ),
            '量化学习仅在已启用版本、3–8 组且预算足够时参与首个双组排序。',
          ),
        ),
      tuning &&
        d.target === 'rk3588' &&
        div(
          'row',
          btn('估算完整对照预算', () => fullBudget(p, d, update), 'outline small', 'layers'),
        ),
      tuning &&
        fold(
          '搜索范围与资源上限',
          div(
            'stack',
            field(
              '候选分组',
              h('textarea', {
                value: d.groups,
                placeholder: 'head/*',
                oninput: (e) => {
                  d.groups = e.target.value;
                  store(p, d);
                },
              }),
              '留空自动分组。每行填写一个 SDK 层名或带 * 的前缀。',
            ),
            div(
              'fields',
              field(
                '最多 FP16 组数',
                number(
                  d.max_fp16,
                  (v) => {
                    d.max_fp16 = v;
                    store(p, d);
                  },
                  0,
                  512,
                  1,
                  '不限',
                ),
              ),
              field(
                '模型字节上限',
                number(
                  d.max_bytes,
                  (v) => {
                    d.max_bytes = v;
                    store(p, d);
                  },
                  1,
                  null,
                  1,
                  '不限',
                ),
              ),
            ),
          ),
          !!(d.groups || d.max_fp16 !== '' || d.max_bytes !== ''),
        ),
      tuning &&
        p.info.preflight?.length > 0 &&
        check('先改写风险节点，并用浮点输出核验补丁', d.adapt, (v) => {
          d.adapt = v;
          store(p, d);
        }),
    ),
  );
}
export function configure(p, d, update) {
  return div(
    'stack',
    d.preset &&
      note(
        'info',
        '基于模板 ' +
          d.preset.slice(0, 10) +
          ' 的草稿。' +
          (d.sampleKind ? '样本类型为' + dataKind[d.sampleKind] + '。' : '') +
          '请核对新模型的前处理和输出含义。',
      ),
    modeBlock(p, d, update),
    d.mode === 'hybrid' && layerBlock(p, d),
    goal(p, d, update),
    ['evaluate', 'tune'].includes(d.action) && limits(p, d, update),
    div(
      'row between',
      btn(
        '恢复初始设置',
        () =>
          modal(
            '恢复初始设置',
            txt('会清除这个项目的设置草稿和已载入的标签。已保存的任务、模型和样本不会改变。'),
            '恢复设置',
            () => {
              resetDraft(p);
              go(path(p, 'config'));
            },
          ),
        'ghost',
        'refresh',
      ),
      txt('浏览器会保存设置草稿。固定清单与标签只保留在本页会话和已提交的任务中。', 'hint'),
    ),
  );
}

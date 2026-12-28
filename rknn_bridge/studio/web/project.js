import {
  app,
  h,
  div,
  span,
  icon,
  btn,
  smallButton,
  link,
  txt,
  field,
  select,
  head,
  metric,
  panel,
  tag,
  grid,
  fold,
  code,
  note,
  render,
  go,
  size,
  active,
  modes,
  actions,
} from './ui.js';
import { recipeBook } from './recipes.js';
import { preflight } from './readiness.js';
import { getDraft, profile, store, selectTarget, configure, path, submit, loadPreset } from './config.js';
import { samples, splitCounts } from './samples.js';
import { projectJobs } from './results.js';

const steps = { model: '模型检查', data: '样本与预处理', config: '转换设置', history: '项目任务' };
const dims = (port) => port.shape?.map((n) => n ?? '?').join(' × ') || '未声明';
const layout = (v) => (v.layout === 'unknown' ? '未确定' : v.layout);
function reason(v) {
  if (v.layout === 'NCHW') return '首个通道敏感算子按 NCHW 读取。';
  if (v.layout === 'NHWC') return '输入经 Transpose [0,3,1,2] 送入通道优先算子。';
  if (v.shape?.length !== 4) return '输入并非已知四维张量。';
  return '计算图缺少一致的通道位置证据，请核对训练配置。';
}
function stepper(p, tab) {
  return h(
    'nav',
    { class: 'stepper', 'aria-label': '项目步骤' },
    Object.entries(steps).map(([k, v], i) =>
      h(
        'a',
        { href: '#' + path(p, k), 'aria-current': tab === k ? 'step' : null },
        k === 'history' ? icon('tasks') : span(i + 1, 'step-index'),
        v,
        k === 'history' && span(p.jobs.length, 'count'),
      ),
    ),
  );
}
function inputs(p, d) {
  const rows = p.info.inputs.map((v) =>
    div(
      'port',
      div(
        'row between',
        h('strong', { class: 'mono' }, v.name),
        div('chips', tag(v.dtype), tag(layout(v), v.layout === 'unknown' ? 'warn' : 'ok')),
      ),
      h('code', { class: 'shape' }, dims(v)),
      txt(reason(v), 'hint'),
      v.shape?.some((n) => !Number.isInteger(n)) &&
        field(
          '固定输入尺寸 · ' + v.name,
          h('input', {
            value: d.shapes[v.name],
            placeholder: '1, 3, 640, 640',
            oninput: (e) => {
              d.shapes = { ...d.shapes, [v.name]: e.target.value };
              store(p, d);
            },
          }),
          '把 ? 替换为实际正整数。具有相同符号的维度需要一致。',
        ),
    ),
  );
  return panel('输入张量', null, div('stack', rows), tag(rows.length + ' 个'));
}
function graph(p) {
  const g = p.info.graph;
  const histogram = g.histogram;
  const line = (item) =>
    div(
      'hist-line',
      h('code', { title: item.op }, item.op),
      h('progress', { max: histogram[0]?.count || 1, value: item.count, 'aria-label': item.op }),
      span(item.count),
    );
  const first = histogram.slice(0, 7).map(line);
  return panel(
    '计算图',
    '仅做结构预检，芯片兼容性仍需通过对应 SDK 确认。',
    div(
      'stack',
      div(
        'metrics',
        metric('节点', g.nodes.toLocaleString()),
        metric('算子类型', g.operators),
        metric('常量元素', g.initializer_elements.toLocaleString()),
      ),
      first.length > 0 &&
        div(
          'histogram',
          first,
          histogram.length > 7 &&
            fold(
              '其他 ' + (histogram.length - 7) + ' 种算子',
              div('histogram', histogram.slice(7).map(line)),
            ),
        ),
      p.info.preflight?.length > 0 &&
        note(
          'warn',
          '发现可适配的节点。搜索时可选择先改写并核对数值。',
          p.info.preflight.map((x) => txt(x.name + ' · ' + x.type)),
        ),
      fold(
        '模型信息与 SHA-256',
        div(
          'stack',
          txt(p.filename + ' · ' + size(p.bytes) + ' · IR ' + p.info.ir_version),
          txt(
            Object.entries(p.info.opsets)
              .map(([name, val]) => name + ' opset ' + val)
              .join(' / '),
          ),
          code(p.model_sha256),
        ),
      ),
    ),
  );
}
function inspect(p, d) {
  const image = p.demo === true || p.demo === 'spatial';
  return div(
    'stack',
    p.demo &&
      note(
        'ok',
        h(
          'strong',
          {},
          p.demo === 'learning'
            ? '已生成三分支量化示例'
            : image
              ? '已生成双分支图像示例'
              : '已生成音频帧能量示例',
        ),
        txt(
          p.demo === 'learning'
            ? '48 个合成张量，分为 24 个校准、16 个验证和 8 个留出样本。用相同设置比较两种搜索顺序，观察首次双组是否命中。'
            : p.demo === 'spatial'
              ? '512 × 512 图像，输出亮度和边缘。先在 CPU 上核对输入，再用 6 次编译预算搜索。全量板端复核会生成约 22 MiB 日志。'
              : image
                ? '模型输出亮度与边缘。普通 PTQ 可能让亮度误差超限，可先评估，再对照混合精度搜索。'
                : '8 个单声道片段用于生成帧能量输入。可在下一步预览其中一段，再比较量化前后的数值。',
        ),
      ),
    inputs(p, d),
    panel(
      '输出张量',
      null,
      grid(
        ['名称', '形状', '类型'],
        p.info.outputs.map((v) => [h('code', {}, v.name), dims(v), tag(v.dtype)]),
      ),
      tag(p.info.outputs.length + ' 个'),
    ),
    graph(p),
  );
}
function summaryPanel(p, d, tab, update) {
  const t = profile(d),
    status = app.doctor?.images[t.sdk];
  const row = (name, value) => div('row between', span(name, 'muted'), h('strong', {}, value));
  const desktop = tab === 'config',
    { n, c, v, h: hold, short } = splitCounts(p, d);
  const changeMode = (v) => {
    d.mode = v;
    if (v !== 'hybrid') d.layers = '';
    if (v !== 'ptq' && d.action === 'tune') d.action = 'plan';
    update();
  };
  const target = desktop ? row('芯片', d.target.toUpperCase()) : selectTarget(p, d, update);
  const mode = desktop
    ? row('精度', modes[d.mode])
    : field(
        '量化方式',
        select(
          t.modes.map((v) => [v, modes[v]]),
          d.mode,
          changeMode,
        ),
      );
  const goTo = (k) => go(path(p, k));
  const compile = btn(actions[d.action], () => submit(p, d, d.action), 'primary', 'play');
  const primary = desktop
    ? compile
    : btn(
        tab === 'model' ? '下一步，准备样本' : '下一步，转换设置',
        () => goTo(tab === 'model' ? 'data' : 'config'),
        'primary',
        'arrow',
      );
  const guide = desktop && !['plan', 'baseline'].includes(d.action) && status && !status.ready;
  const cpu = desktop && d.action === 'baseline';
  const canRun = p.info.inputs.length === 1 && v > 0 && app.doctor?.onnxruntime;
  if (guide || (cpu && !canRun)) compile.disabled = true;
  return div(
    'summary card stack',
    div('row between', h('h2', {}, '当前配方'), btn('保存与载入', () => recipeBook(p, d), 'text-link small')),
    target,
    mode,
    div(
      'summary-part stack',
      row('工具包', (t.sdk === 'toolkit2' ? 'Toolkit2 ' : 'Toolkit ') + t.version),
      div(
        'row between',
        span('运行环境', 'muted'),
        link(
          '#environment',
          status ? (status.ready ? '已就绪' : '待准备') : '检查中',
          status?.ready ? 'badge ok' : 'badge neutral',
        ),
      ),
    ),
    div(
      'summary-part stack',
      div(
        'row between',
        h('strong', {}, '样本划分'),
        link('#' + path(p, 'data'), n + ' 份', 'text-link', 'edit'),
      ),
      div(
        'mini-splits',
        ...[
          [c, '校准'],
          [v, '验证'],
          [hold, '留出'],
        ].map(([a, b]) => div('mini-stat', h('strong', {}, a), span(b, 'hint'))),
      ),
      d.fixed && tag('使用固定分组与行序', 'info'),
      d.requiresFixed && !d.fixed && txt('请重新载入固定清单或恢复自动划分。', 'error-text'),
      short > 0 && txt('还需至少 ' + short + ' 个独立样本。', 'error-text'),
    ),
    guide &&
      note(
        'info',
        '本机 SDK 未就绪，可先检查数据或试跑。',
        link('#environment', '准备编译环境', 'text-link', 'arrow'),
      ),
    cpu &&
      v < 1 &&
      note(
        'warn',
        '请先分出至少 1 份验证数据。',
        link('#' + path(p, 'data'), '设置样本划分', 'text-link', 'arrow'),
      ),
    cpu &&
      app.doctor &&
      !app.doctor.onnxruntime &&
      note('warn', '请先安装 ONNX Runtime。', code('python -m pip install "onnxruntime>=1.18,<2"')),
    cpu &&
      canRun &&
      txt('将实际运行验证集 ' + v + ' 份输入，不消耗 SDK 编译预算。请仅运行可信模型。', 'hint'),
    desktop && d.action === 'convert' && txt('直接编译不会验收精度。', 'hint'),
    desktop &&
      d.action === 'evaluate' &&
      !d.labels &&
      !Object.values(d.rmse).some((v) => v !== '') &&
      txt('未设置门限，只生成评估数据。', 'hint'),
    desktop && d.action === 'tune' && txt('最多编译 ' + d.budget + ' 次，包含复核。', 'hint'),
    desktop && d.requiresLabels && !d.labels && txt('请在样本页重新载入标签。', 'error-text'),
    div(
      'stack run-actions',
      guide ? btn('运行前检查', () => preflight(p, d), 'primary', 'check') : primary,
      desktop && !guide && btn('运行前检查', () => preflight(p, d), 'outline', 'check'),
      (desktop || (tab === 'model' && p.demo)) &&
        !cpu &&
        canRun &&
        btn('先在 CPU 上试跑', () => submit(p, d, 'baseline'), 'soft', 'play'),
      desktop && d.action !== 'plan' && btn('仅生成配方', () => submit(p, d, 'plan'), 'outline', 'report'),
      tab === 'model' && btn(n ? '前往转换设置' : '跳过样本，配置转换', () => goTo('config'), 'text-link'),
      tab === 'model' &&
        p.demo &&
        status?.ready &&
        btn('按当前设置' + actions[d.action], () => submit(p, d, d.action), 'soft', 'play'),
    ),
    p.jobs.length > 0 && link('#jobs/' + p.jobs[0].id, '查看最近任务', 'text-link', 'tasks'),
  );
}
let paintEngine;
document.addEventListener('engine', () => {
  if (app.route[0] === 'project') paintEngine?.();
});
export function projectPage(p, tab, edit) {
  if (!Object.hasOwn(steps, tab)) tab = 'model';
  const d = getDraft(p),
    aside = h('aside', { class: 'recipe-side', 'aria-label': '当前配方' }),
    body = div('work-main');
  const header = head(
    p.name,
    p.filename + '  ·  ' + size(p.bytes) + '  ·  ' + p.info.graph.nodes + ' 个节点',
    p.jobs.some(active) && link('#' + path(p, 'history'), '任务进行中', 'badge info'),
    btn('复用设置', () => loadPreset(p), 'outline small', 'sliders'),
    smallButton('edit', '重命名项目', () => edit(p, 'rename')),
    smallButton('archive', '归档项目', () => edit(p, 'archive')),
  );
  const drawAside = () => aside.replaceChildren(summaryPanel(p, d, tab, redraw));
  function redraw() {
    store(p, d);
    const focus = document.activeElement;
    const scroll = window.scrollY;
    const label = focus?.closest('label')?.innerText;
    const content =
      tab === 'model'
        ? inspect(p, d)
        : tab === 'data'
          ? samples(p, d, redraw, drawAside)
          : configure(p, d, redraw);
    body.replaceChildren(content);
    drawAside();
    if (focus && !focus.isConnected && label) {
      const target = Array.from(document.querySelectorAll('label')).find((l) => l.innerText === label);
      target?.querySelector('select,input')?.focus({ preventScroll: true });
    }
    if (aside.isConnected) window.scrollTo(0, scroll);
  }
  paintEngine = tab === 'history' ? null : drawAside;
  const nav = stepper(p, tab);
  if (tab === 'history') render(header, nav, projectJobs(p));
  else {
    redraw();
    render(header, nav, div('work-layout', body, aside));
  }
}

// Render only reverified measurements returned by the local server.
import {
  h,
  div,
  span,
  btn,
  txt,
  metric,
  field,
  select,
  note,
  tag,
  api,
  pct,
  fold,
  grid,
  icon,
  base,
  fail,
} from './ui.js';

const pair = (indices) => indices.join(' + ');
const short = (s) => s.slice(0, 8);
const number = (n) => n.toFixed(4);
const label = (r) => r.name + (r.parent ? ' · 第二轮' : ' · 首轮');
const hits = (row) => row.guided.hits + ' / ' + row.models;

function buildRows(data, method) {
  const first = data.rows.filter((r) => !r.parent).sort((a, b) => b.guided.hits - a.guided.hits);
  const ref = first[0];
  return div(
    'stack',
    h('h3', {}, '相同编译预算下，谁更容易第一次就选对'),
    txt(
      '每个底座使用相同的 ' +
        ref.training_pairs +
        ' 组训练数据。冻结首轮后，各自编译另外 ' +
        data.count +
        ' 张合成图，每张图只试一个双组。敏感度策略命中 ' +
        ref.control.hits +
        ' 次，每种方法共编译 ' +
        ref.budget +
        ' 次。',
    ),
    grid(
      ['模型与方式', '编译命中', '预算内误差比 ↓', '更好 / 持平 / 更差', '用时'],
      first.map((r) => [
        div(
          'learn-pick',
          h('strong', {}, r.name),
          span(method[r.method] + ' · ' + short(r.version), 'hint'),
        ),
        div(
          'bench-hit',
          h('strong', {}, hits(r)),
          h('meter', { min: 0, max: r.models, value: r.guided.hits, 'aria-label': r.name + ' 编译命中' }),
        ),
        number(r.guided.mean_best_relative),
        [r.better, r.equal, r.worse].join(' / '),
        r.guided.seconds.toFixed(1) + ' s',
      ]),
      'benchmark-models',
    ),
    txt(
      '命中要求双组比 PTQ 和这两组各自单独运行的最优误差再低至少 20%。误差比取每张图预算内最低 RMSE 除以 PTQ 的 RMSE 后求均值。基准为 ' +
        number(ref.control.mean_best_relative) +
        '。时间含主机编译与推理，受硬件和负载影响。',
      'hint',
    ),
  );
}

function changes(data) {
  const batches = [data, data.confirmation];
  const child = data.rows.find((r) => r.parent);
  return div(
    'stack',
    h('h3', {}, 'DeepSeek 继续训练后，该换版本吗'),
    div(
      'row',
      tag(data.upgrade_passed ? '两批均通过' : '保留首轮', data.upgrade_passed ? 'ok' : 'warn'),
      span('仅比较固定父子版本 ' + short(child.parent) + ' → ' + short(child.version), 'mono'),
    ),
    txt(
      '第二轮用了 ' +
        child.training_pairs +
        ' 组训练数据，离线复测命中从 ' +
        child.validation_hits.previous +
        ' 次变成 ' +
        child.validation_hits.candidate +
        ' 次。再用两批新图进行编译，要求每批首组命中数不减且平均误差比不升。',
    ),
    grid(
      ['批次', '命中变化', '预算内误差比', '丢失命中的图号', '结论'],
      batches.map((batch, i) => {
        const row = batch.rows.find((r) => r.parent);
        const u = row.upgrade;
        return [
          i ? '独立复验' : '首批编译',
          u.previous.hits + ' → ' + u.candidate.hits + ' / ' + batch.count,
          number(u.previous.mean_best_relative) + ' → ' + number(u.candidate.mean_best_relative),
          row.lost_seeds.join('、') || '无',
          tag(u.passed ? '通过' : '拒绝', u.passed ? 'ok' : 'warn'),
        ];
      }),
      'benchmark-change',
    ),
    txt(
      '该结论只适用于这两个版本和两批合成图。编译结果不参加训练，不代表其他模型或真实任务的准确率。',
      'hint',
    ),
  );
}

function board(b) {
  const input = b.ports.inputs[0];
  return div(
    'stack',
    h('h3', {}, '图 ' + b.seed + ' · RK3588 上的独立验证'),
    txt(
      'DeepSeek 首轮把首选从 ' +
        pair(b.default) +
        ' 改为 ' +
        pair(b.pair) +
        '。选中 ' +
        b.trial +
        ' 后另留 ' +
        b.samples +
        ' 条输入，核对模拟器、板端与浮点参考。',
    ),
    div(
      'metrics',
      metric('模拟器 RMSE', b.simulator_rmse.toFixed(6), '阈值 ' + b.limit),
      metric('板端 RMSE', b.board.rmse.toFixed(6), b.samples + ' 条留出样本'),
      metric('板端 P95', b.timing.p95_ms.toFixed(3) + ' ms', b.timing.calls + ' 次推理'),
      metric('回读输入', input.layout + ' · ' + input.dtype, '输出 ' + b.ports.outputs[0].dtype),
    ),
    note(
      'info',
      '板上运行的是选出的 RKNN 小图。计时从准备好的输入到得到输出，未在板上计时 DeepSeek 语言模型。',
    ),
  );
}

function drill(data, baseId) {
  const all = [...data.rows, ...data.confirmation.rows];
  const selected = all.find((r) => r.id === baseId && !r.parent) || all[0];
  const output = div('stack');
  const model = select(
    all.map((r, index) => [
      String(index),
      label(r) + (index >= data.rows.length ? ' · 独立复验' : ' · 首批编译'),
    ]),
    String(all.indexOf(selected)),
    update,
  );
  const filter = select(
    [
      ['all', '全部图'],
      ['wins', '新增命中'],
      ['lost', '丢失命中'],
      ['worse', '误差上升'],
      ['change', '更换首选'],
    ],
    'all',
    update,
  );
  const reference = select(
    [
      ['control', '敏感度策略'],
      ['parent', '上一版 DeepSeek'],
    ],
    'control',
    update,
    { 'aria-label': '编译对照' },
  );
  function update() {
    const chosen = all[Number(model.value)];
    const source = Number(model.value) >= data.rows.length ? data.confirmation : data;
    const parent = source.rows.find((r) => r.version === chosen.parent);
    if (!parent) reference.value = 'control';
    reference.disabled = !parent;
    const rows = chosen.rows
      .map((row, i) => ({
        ...row,
        control: reference.value === 'parent' ? parent.rows[i].guided : row.control,
      }))
      .filter(
        ({ control: a, guided: b }) =>
          ({
            all: true,
            wins: b.hit > a.hit,
            lost: b.hit < a.hit,
            worse: b.best_relative > a.best_relative,
            change: pair(b.pair) !== pair(a.pair),
          })[filter.value],
      );
    output.replaceChildren(
      h(
        'p',
        { class: 'hint', role: 'status' },
        '显示 ' +
          rows.length +
          ' / ' +
          chosen.models +
          ' 张图 · 版本 ' +
          short(chosen.version) +
          ' · 分支从 0 开始编号',
      ),
      rows.length
        ? grid(
            ['图号', '对照首选', '本轮首选', '误差比变化', '首选收益', '预算'],
            rows.map((row) => {
              const cell = (r) =>
                div(
                  'row',
                  span(pair(r.pair), 'mono'),
                  tag(r.hit ? '命中' : '未中', r.hit ? 'ok' : 'neutral'),
                );
              return [
                h('span', { title: row.model_sha256 }, String(row.seed)),
                cell(row.control),
                cell(row.guided),
                number(row.control.best_relative) + ' → ' + number(row.guided.best_relative),
                pct(row.guided.gain),
                row.budget,
              ];
            }),
            'benchmark-graphs',
          )
        : txt('该筛选下没有记录。'),
    );
  }
  update();
  return div(
    'stack',
    div(
      'bench-select',
      field('模型与批次', model),
      field('编译对照', reference),
      field('筛选模型图', filter),
    ),
    output,
  );
}

export function showBenchmark(baseId, method) {
  const content = div('stack benchmark-body');
  const details = fold('六款本地模型实测 · 查看逐图选择与板端结果', content);
  let loading = false;
  async function load() {
    if (loading || !details.open || content.dataset.ready) return;
    loading = true;
    content.replaceChildren(txt('正在核对版本、复算编译记录和板端输出…'));
    try {
      const data = await api('learning/benchmark');
      content.replaceChildren(
        div(
          'row',
          h('a', { href: '/lab#records/learning', class: 'text-link' }, '问编译记录', icon('arrow', 16)),
          h(
            'a',
            { href: '/lab#records/deepseek-r1', class: 'text-link' },
            '查看 DeepSeek 本体的量化验收',
            icon('arrow', 16),
          ),
        ),
        buildRows(data, method),
        changes(data),
        board(data.board),
        fold('逐图核对分支与误差', drill(data, baseId)),
        div(
          'row between',
          span('内置公开实测 · ' + short(data.sha256) + ' / ' + short(data.confirmation.sha256), 'hint'),
          h(
            'a',
            { class: 'text-link', href: base + 'learning/benchmark', download: 'paired-learning.json' },
            icon('download', 16),
            '导出编译对照 JSON',
          ),
        ),
      );
      content.dataset.ready = '1';
    } catch (error) {
      content.replaceChildren(note('warn', '未能复算公开实测，请检查安装文件。'), btn('重新核验', load));
      fail(error);
    } finally {
      loading = false;
    }
  }
  details.addEventListener('toggle', load);
  return div('card learn-matrix', details);
}

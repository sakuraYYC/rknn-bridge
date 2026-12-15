import {
  app,
  h,
  div,
  span,
  tag,
  link,
  btn,
  txt,
  pct,
  fmt,
  date,
  field,
  select,
  number,
  empty,
  panel,
  head,
  metric,
  grid,
  fold,
  code,
  note,
  modal,
  toast,
  api,
  base,
  render,
  go,
} from './ui.js';
import { review } from './review.js';

const cores = [
  [1, '核 0'],
  [2, '核 1'],
  [4, '核 2'],
  [3, '核 0 + 1'],
  [7, '全部三核'],
];
const core = (m) => cores.find(([id]) => id === m)?.[1] || '—';
const apiPath = (s) => 'schedules/' + s.id;
const filePath = (s, name) => base + apiPath(s) + '/files/' + name;
const file = (s, name, title) => link(filePath(s, name), title, 'text-link small', 'download');
const ms = (n) => n.toFixed(3) + ' ms';
const callCount = (p, n) => p.pairs * p.rounds * n;

function removePlan(s) {
  const id = s.id.slice(0, 8),
    input = h('input', { placeholder: id, autofocus: true, autocomplete: 'off' });
  modal(
    '删除调度计划',
    div(
      'stack',
      txt('独立保存的计划和本次单次、交替复测日志将永久移除。来源项目和部署包会保留。', 'error-text'),
      field('请输入计划编号 ' + id + ' 确认', input),
    ),
    '永久删除',
    async () => {
      if (input.value !== id) throw Error('计划编号不匹配。');
      await api(apiPath(s) + '/purge', { confirm: input.value, revision: s.revision });
      go('schedules');
      toast('已删除调度计划和对应日志');
    },
    true,
  );
}

function catalog(data) {
  const plans = data.records.map((v) => {
    const names = v.jobs.map((id) => data.candidates.find((c) => c.id === id)?.name || '来源不可用');
    return [
      date(v.created),
      div('min0', names.join(' / '), txt(v.id.slice(0, 8), 'hint mono')),
      v.masks.map(core).join(' → '),
      v.rounds,
      !v.available
        ? tag('来源待复核', 'warn')
        : v.paired
          ? tag('交替复测', 'ok')
          : v.measured
            ? tag('已计时', 'ok')
            : tag('待导入'),
      div(
        'row',
        v.available
          ? link('#schedules/' + v.id, '打开', 'text-link small', 'arrow')
          : span('已锁定', 'muted'),
        btn('删除', () => removePlan(v), 'ghost small', 'trash'),
      ),
    ];
  });
  render(
    head(
      'RK3588 同芯调度',
      '将两份或更多已验收模型放在同一颗芯片上，比较核心分配和排队开销。',
      link('#schedules/case', '查看实机对照回放', 'primary', 'play'),
    ),
    plans.length &&
      panel(
        '调度记录',
        '来源项目不可用时计划暂停使用。计时日志独立保存，删除计划会清除对应日志。',
        grid(['创建', '模型顺序', '核心分配', '轮数', '记录', '详情'], plans),
      ),
    data.candidates.length >= 2
      ? builder(data.candidates)
      : panel(
          '创建计划',
          '每份模型都需要部署戳和通过的板端复核记录。',
          empty(
            'layers',
            '可选部署包 ' + data.candidates.length + ' / 2',
            '在两个不同任务里完成“搜索与复核”，再到任务详情回读端口、装配并导入板端重放结果。',
            div(
              'row',
              link('#jobs', '查看任务记录', 'outline', 'tasks'),
              link('#schedules/case', '查看交替复测示例', 'text-link', 'play'),
            ),
          ),
        ),
    data.unavailable &&
      txt('另有 ' + data.unavailable + ' 条记录尚未完成板端复核、已暂停交付或无法读取。', 'hint'),
    panel(
      '调度如何计时',
      '每轮同时发出请求，固定重放各部署包的第一份输入。',
      div(
        'stack',
        txt(
          '掩码有重叠的任务按计划顺序等待。互不重叠的任务可并行。总时延从发出请求算到输出可用，含软件排队与推理，不含模型加载或原始图像解码。',
        ),
        txt(
          '每次运行包含首轮。交替测试按同核 → 分核、分核 → 同核依次进行。日志用于核对计划和计时，不能证明设备身份或长期稳定性。',
        ),
      ),
    ),
  );
}

function builder(models) {
  const selected = [],
    preview = div('stack'),
    hint = div('min0');
  const rounds = number(160, () => {}, 1, 1000);
  const submit = btn(
    '生成调度计划',
    async () => {
      if (!rounds.value || !rounds.reportValidity()) throw Error('请输入 1 至 1000 之间的整数轮数。');
      if (selected.some((m) => !Number.isFinite(m.budget_ms) || m.budget_ms <= 0))
        throw Error('请为所有模型设置大于零的时延预算。');
      const saved = await api('schedules', {
        rounds: rounds.valueAsNumber,
        jobs: selected.map(({ id, mask, budget_ms }) => ({ id, mask, budget_ms })),
      });
      go('schedules/' + saved.id);
    },
    'primary',
    'layers',
  );
  function status() {
    const overlap = selected.some((a, i) => selected.slice(0, i).some((b) => b.mask & a.mask));
    const compatible = selected.every((m) => m.api === selected[0].api && m.driver === selected[0].driver);
    submit.disabled = selected.length < 2 || selected.length > 16 || !compatible;
    hint.replaceChildren(
      selected.length < 2
        ? txt('还需选择 ' + (2 - selected.length) + ' 份部署包。')
        : !compatible
          ? note('warn', '运行库或驱动版本不一致，请先在同一环境复核。')
          : overlap
            ? note('warn', '部分模型会排队等待同一核心。当前分配支持单次计时。')
            : note('ok', '每个模型独占对应核心。调度包会附带同核对照和交替复测脚本。'),
    );
  }
  function shift(from, to) {
    selected.splice(to, 0, ...selected.splice(from, 1));
    draw();
  }
  function draw() {
    preview.replaceChildren(
      ...selected.map((m, i) =>
        div(
          'fleet-slot',
          div(
            'grow',
            h('strong', {}, i + 1 + ' · ' + m.name),
            txt('样本 #' + m.sample + ' · ' + m.id.slice(0, 8), 'hint'),
          ),
          field(
            '核心掩码',
            select(
              cores.map(([v, n]) => [v, n + '  (' + v + ')']),
              m.mask,
              (v) => {
                m.mask = Number(v);
                status();
              },
            ),
          ),
          field(
            '预算 / ms',
            number(
              m.budget_ms,
              (v) => {
                m.budget_ms = Number(v);
              },
              0,
              null,
              'any',
            ),
          ),
          div(
            'row',
            i > 0 && btn('上移', () => shift(i, i - 1), 'soft small'),
            i < selected.length - 1 && btn('下移', () => shift(i, i + 1), 'soft small'),
          ),
        ),
      ),
    );
    status();
  }
  const choices = models.map((m) => {
    const input = h('input', {
      type: 'checkbox',
      'aria-label': '选择 ' + m.name,
      onchange: () => {
        if (input.checked) {
          if (selected.length >= 16) {
            input.checked = false;
            toast('最多调度 16 份部署包。', true);
            return;
          }
          const free = [1, 2, 4].find((b) => selected.every((t) => !(t.mask & b))) || 1;
          selected.push({ ...m, mask: free, budget_ms: 1 });
        } else
          selected.splice(
            selected.findIndex((x) => x.id === m.id),
            1,
          );
        draw();
      },
    });
    return h(
      'label',
      { class: 'model-choice' },
      input,
      div(
        'grow',
        h('strong', {}, m.name),
        txt(
          m.id.slice(0, 8) +
            ' · ' +
            m.checked +
            ' 份' +
            (m.full ? '全量' : '抽样') +
            '复核 · 驱动 ' +
            m.driver,
          'hint',
        ),
      ),
      tag('已验收', 'ok'),
    );
  });
  draw();
  return panel(
    '创建计划',
    '勾选 2 至 16 份部署包，按勾选先后排列。生成后无法改写。',
    div(
      'stack',
      div('fleet-choices', choices),
      preview,
      hint,
      div('row', field('运行轮数', rounds), div('row', submit)),
    ),
  );
}

function askDownload(s, name, label, description, style = 'primary') {
  return btn(
    label,
    () =>
      modal(label, txt(description), '保存到本机', () => {
        h('a', { href: filePath(s, name), download: '' }).click();
      }),
    style,
    'download',
  );
}

function upload(s, pairs, rev) {
  const kind = pairs ? 'pairs' : 'result',
    label = pairs ? '导入交替复测 ZIP' : '导入单次日志 JSON';
  const picker = h('input', {
    type: 'file',
    accept: pairs ? '.zip' : '.json',
    hidden: true,
    'aria-label': label,
  });
  const trigger = btn(
    label,
    () => {
      picker.value = '';
      picker.click();
    },
    'outline small',
    'upload',
  );
  picker.addEventListener('change', async () => {
    const chosen = picker.files[0];
    if (!chosen) return;
    trigger.disabled = true;
    trigger.textContent = '正在复核…';
    try {
      if (chosen.size > 32 * 1024 * 1024) throw Error('文件超过 32 MiB，请减少轮数或使用 CLI。');
      const fresh = await api(apiPath(s) + '/' + kind, null, chosen);
      toast('已核对模型、计划和每轮计时');
      if (rev === app.revision) detail(fresh, rev);
    } catch (error) {
      toast(error.message, true);
    } finally {
      trigger.disabled = false;
      trigger.textContent = label;
    }
  });
  return div('row', picker, trigger);
}

function packagePanel(s, rev) {
  const p = s.plan,
    ready = !!(s.pairs || s.summary),
    models = s.models;
  const rows = p.jobs.map((j, i) => [
    i + 1,
    link('#jobs/' + models[i].id, models[i].name, 'text-link'),
    core(j.mask) + ' · ' + j.mask,
    fmt(j.budget_ms) + ' ms',
    '#' + models[i].sample,
    span(models[i].stamp.slice(0, 12), 'mono'),
  ]);
  const how = div(
    'stack',
    txt(
      '解压至已授权的 RK3588 开发板，按包内 README.txt 配置 SDK 路径并构建。单次记录和交替记录均限导入一次。',
    ),
    code(
      'cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DRKNN_INCLUDE_DIR="$RKNN_INCLUDE_DIR" -DRKNN_LIBRARY="$RKNN_LIBRARY"',
    ),
    code('cmake --build build --target bridge-runner -j 2'),
    code('build/bridge-runner schedule schedule.json schedule-run.json'),
    s.can_pair && txt('可选交替复测。仅变更核心掩码，同核对照固定为核 0。将生成的 pairs.zip 原样导入。'),
    s.can_pair &&
      code('python3 schedule_pairs.py build/bridge-runner . --pairs 10 -o pairs --archive pairs.zip'),
    txt('请保护原始日志，首轮可能带模型输出。单文件 ≤ 32 MiB，交替复测解压后 ≤ 64 MiB。', 'hint'),
  );
  return panel(
    '计划与部署包',
    p.rounds + ' 轮 · ' + models[0].api + ' · 驱动 ' + models[0].driver,
    div(
      'stack',
      grid(['顺序', '来源任务', '核心 · 掩码', '时延预算', '首样本', '验收戳'], rows),
      fold('在开发板上运行', how, !ready),
      div(
        'row',
        !s.summary && upload(s, false, rev),
        s.can_pair && !s.pairs && upload(s, true, rev),
        file(s, 'schedule.json', '计划 JSON'),
      ),
    ),
    askDownload(
      s,
      'kit.zip',
      '下载调度包',
      '包含模型、留出张量、验收记录和运行器源码。请保存在可信设备上，避免公开转发。',
      ready ? 'outline small' : 'primary',
    ),
  );
}
function trial(s) {
  const p = s.pairs,
    n = s.models.length,
    total = callCount(p, n),
    original = p.jobs.map((j) => j.budget_ms);
  const preview = div('stack'),
    result = div('fleet-totals');
  const limits = number(
    original.every((v) => v === original[0]) ? original[0] : '',
    draw,
    0,
    null,
    'any',
    '按各自预算',
  );
  const reset = btn(
    '恢复原预算',
    () => {
      limits.value = '';
      draw();
    },
    'outline small',
    'refresh',
  );
  const slider = h('input', {
    type: 'range',
    min: 0,
    max: 1000,
    value: 0,
    'aria-label': '调节统一预算',
    oninput: () => {
      limits.value = +(step * (1 + Number(slider.value))).toPrecision(6);
      draw();
    },
  });
  let peak = 0;
  for (const set of s.traces) for (const series of set) for (const v of series) peak = Math.max(v, peak);
  const step = Math.max(0.001, Math.ceil(peak * 10) / 10000);
  const detail = h('details', {}, h('summary', {}, '逐组超时与首轮拆分'), preview);
  const counts = div('min0');
  function draw() {
    const v = limits.valueAsNumber,
      custom = limits.value !== '' && original.some((b) => b !== v);
    const valid = !limits.validity.badInput && (limits.value === '' || (Number.isFinite(v) && v > 0));
    if (!valid) {
      result.replaceChildren(txt('请输入一个大于 0 的统一预算，或清空以恢复原预算。', 'error-text'));
      preview.replaceChildren();
      counts.replaceChildren();
      return;
    }
    if (v > 0) slider.value = Math.round(v / step) - 1;
    const stats = s.traces.map((series) => {
      const by = Array(p.pairs).fill(0);
      let first = 0,
        late = 0;
      series.forEach((times, i) =>
        times.forEach((t, j) => {
          if (t > (custom ? v : original[i])) {
            by[Math.floor(j / p.rounds)]++;
            late++;
            if (j % p.rounds === 0) first++;
          }
        }),
      );
      return { late, first, by };
    });
    result.replaceChildren(
      ...stats.map(({ late, first }, i) =>
        div(
          'fleet-total arm-' + i,
          div('row', span(i ? '分核超时' : '同核超时', 'grow'), span(pct(late / total), 'mono')),
          h('strong', {}, late, h('small', {}, ' / ' + total + ' 次')),
          h('progress', { max: total, value: late, 'aria-label': i ? '分核超时' : '同核超时' }),
          txt('首轮 ' + first + ' 次 · 其余 ' + (late - first) + ' 次', 'hint'),
        ),
      ),
    );
    const [a, b] = stats,
      change = a.late - b.late,
      wins = a.by.filter((t, i) => t > b.by[i]).length;
    counts.replaceChildren(
      div(
        'row',
        tag(custom ? '试算 · ' + fmt(v) + ' ms' : '按原计划', custom ? 'warn' : 'ok'),
        span(
          '分核' +
            (change === 0 ? '总超时相同' : (change > 0 ? '少' : '多') + '超时 ' + Math.abs(change) + ' 次') +
            '，' +
            p.pairs +
            ' 组中有 ' +
            wins +
            ' 组超时更少。',
        ),
      ),
    );
    preview.replaceChildren(
      grid(
        ['组', '先运行', '同核超时', '分核超时'],
        a.by.map((x, i) => [i + 1, i % 2 ? '分核' : '同核', x, b.by[i]]),
      ),
      txt(
        '每组每种配置有 ' +
          p.rounds * n +
          ' 次调用，其中首轮 ' +
          n +
          ' 次。超时按排队加执行时间严格大于预算计算。',
      ),
    );
  }
  draw();
  return panel(
    '同核与分核对照',
    p.pairs + ' 组交替 · 每组每种配置 ' + p.rounds + ' 轮 · ' + n + ' 个模型',
    div(
      'stack',
      result,
      counts,
      div('fleet-limits', field('统一预算 / ms', limits), slider, reset),
      detail,
      txt('试算只改变上方超时计数。下方明细、下载和问答默认使用原始预算。', 'hint'),
    ),
    file(s, 'paired.csv', '逐轮 CSV'),
  );
}
function comparison(s) {
  const p = s.pairs;
  const rows = p.jobs.flatMap((j, i) =>
    [j.same, j.disjoint].map((arm, a) => [
      div('min0', h('strong', {}, s.models[i].name), txt('预算 ' + fmt(j.budget_ms) + ' ms', 'hint')),
      tag((a ? '分核 · ' : '同核 · ') + core(arm.mask), a ? 'ok' : 'neutral'),
      ms(arm.mean_queue_ms),
      ms(arm.p95_total_ms),
      arm.timeouts + ' / ' + p.rounds * p.pairs,
    ]),
  );
  return panel(
    '各模型的排队与总时延',
    '按各自原始预算统计。P95 用所有调用排序后取第 95 百分位，包含每次启动的第一轮。',
    div(
      'stack',
      grid(['模型', '配置', '平均排队', '总时延 P95', '超时 / 调用'], rows),
      div(
        'row',
        file(s, 'comparison.json', '交替复测摘要'),
        !s.historical &&
          askDownload(
            s,
            'pairs.zip',
            '原始交替日志',
            '原始日志可能带模型输出，请保存在可信设备上。',
            'text-link small',
          ),
      ),
      fold(
        '复测方法与指纹',
        div(
          'stack',
          txt(
            '每组只改变核心掩码，先同核后分核与先分核后同核交替进行。每个模型重复相同的首个输入。不计部署包加载，包含调度、排队和执行时间。',
          ),
          txt('软件派发可并行，硬件资源仍可能竞争。首轮包含启动影响，不能直接外推到连续视频或整机吞吐。'),
          txt('运行器 SHA-256', 'hint'),
          code(p.runner_sha256),
          txt('原始交替索引 SHA-256', 'hint'),
          code(p.index_sha256),
          s.historical &&
            txt('此回放从脱敏计时 CSV 复算。运行器和索引指纹为实验记录，不含原始输出或部署戳文件。'),
        ),
      ),
    ),
  );
}
function single(s) {
  const m = s.summary,
    rows = m.jobs.map((j, i) => [
      s.models[i].name,
      core(j.mask),
      ms(j.mean_queue_ms),
      ms(j.p95_total_ms),
      ms(j.max_total_ms),
      j.timeout_rounds.length + ' / ' + m.rounds,
    ]);
  return panel(
    '单次板端计时',
    '独立于交替复测，' + m.rounds + ' 轮中共有 ' + m.timeouts + ' 次调用超过预算。',
    div(
      'stack',
      grid(['模型', '核心', '平均排队', '总时延 P95', '最慢一次', '超时 / 调用'], rows),
      fold(
        '超时轮次',
        grid(
          ['模型', '轮次'],
          m.jobs.map((j, i) => [s.models[i].name, j.timeout_rounds.join('、') || '无']),
        ),
      ),
      div(
        'row',
        file(s, 'summary.json', '单次摘要'),
        file(s, 'timings.csv', '逐轮 CSV'),
        askDownload(
          s,
          'schedule-run.json',
          '原始板端日志',
          '原始日志可能带模型输出，请保存在可信设备上。',
          'text-link small',
        ),
      ),
    ),
    tag(m.timeouts ? '有超时' : '预算内', m.timeouts ? 'warn' : 'ok'),
  );
}
function detail(s, rev) {
  const qa = review({ schedule: true, id: s.id, result: { files: [] } });
  const title = s.historical ? 'RK3588 调度实测回放' : '调度计划 · ' + s.id.slice(0, 8);
  const sub = s.historical
    ? '内置真实计时 · LayerNorm 与双输出图像模型 · 历史数据仅供复算'
    : date(s.created) +
      ' · RK3588 · ' +
      s.models.length +
      ' 个模型 · ' +
      (s.can_pair ? '核心互不重叠' : '部分核心共享');
  render(
    head(title, sub, link('#schedules', '全部调度', 'outline', 'back')),
    s.pairs && div('case-layout', div('stack', trial(s)), div('stack', qa)),
    s.pairs && comparison(s),
    s.summary && single(s),
    !s.historical && packagePanel(s, rev),
    !s.pairs && qa,
    s.historical && link('#showcase', '查看双输出模型的单模型实测', 'text-link', 'arrow'),
  );
}
export async function schedules(id, rev) {
  const data = await api(id ? 'schedules/' + id : 'schedules');
  if (app.revision !== rev) return;
  if (id) detail(data, rev);
  else catalog(data);
}

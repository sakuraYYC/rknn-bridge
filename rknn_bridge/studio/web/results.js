import {
  app,
  $,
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
  empty,
  panel,
  tag,
  badge,
  fmt,
  pct,
  date,
  size,
  grid,
  fold,
  code,
  note,
  modal,
  api,
  base,
  refresh,
  go,
  render,
  actions,
  modes,
  active,
} from './ui.js';
import { useSettings } from './config.js';
import { handoff } from './edge.js';
import { review } from './review.js';
import { trace } from './trace.js';
import { batches, fieldResult } from './fieldwork.js';

const partNames = { validation: '验证集', holdout: '留出集' };
const reasons = {
  baselined: '只在 CPU 上运行了原始 ONNX。下一步可核对浮点幅度、输入布局和分类结果，再设置量化误差限值。',
  planned: '已生成起始配方。下载复现包即可取得相对路径对应的模型和样本。',
  listed: '已从 SDK 获取实际层名。返回转换设置即可勾选层，或填写分支前缀。',
  compiled: '仅完成编译，尚未比较浮点输出。建议用验证集检查数值误差。',
  measured: '已对照模拟器与 ONNX Runtime。没有设置精度门限，不能据此判断是否达标。',
  validation_only: '验证集指标达标。尚未用独立留出集复核，不能当作板端验收。',
  confirmed: '验证集和独立留出集复核均通过。请在目标板上继续核对端口、类别与时延。',
  rejected: '存在超限项。已保留诊断记录，未导出这次的候选二进制。',
  no_match: '预算内没有方案满足全部门限。请检查候选分组、预处理和各输出误差。',
  interrupted: '服务关闭后任务没有自动重跑。可先检查运行环境和上次的日志。',
  cancelled: '任务已停止，已有项目与上次成功的任务均保留。',
};
const download = (id, name, label, cls = 'text-link') =>
  h(
    'a',
    { class: cls, href: base + 'jobs/' + id + '/files/' + name, download: name },
    icon('download', 16),
    label,
  );
const jobName = (j) => actions[j.action] + ' · ' + j.id.slice(0, 8);
const projectName = (j) => app.home.projects.find((p) => p.id === j.project)?.name || '模型项目';
const measured = (j) => j.status === 'finished' && Object.keys(j.rmse || {}).length > 0;
const formatSeconds = (sec) =>
  sec < 60 ? sec.toFixed(1) + ' 秒' : Math.floor(sec / 60) + ' 分 ' + Math.floor(sec % 60) + ' 秒';
const elapsed = (j) =>
  j.started ? formatSeconds(Math.max(0, (j.done || Date.now() / 1000) - j.started)) : '—';
const signed = (n) => (n > 0 ? '+' + fmt(n) : fmt(n));
let currentList = null,
  busy = false,
  lastSync = 0,
  disconnected = false;

function cancel(j) {
  modal(
    '停止本次任务',
    txt('仅停止 ' + jobName(j) + '。若 SDK 已开始运行，清理容器需要少量时间。'),
    '停止任务',
    async () => {
      await api('jobs/' + j.id + '/cancel', {});
      await tick(true);
    },
    true,
  );
}
function choosePair(rows, initial) {
  const group = rows.filter((r) => measured(r) && r.project === initial.project && r.id !== initial.id);
  if (!group.length) return modal('暂无可比较的结果', txt('请为同一项目至少运行两次带有共同评估集的任务。'));
  const choose = select(
    group.map((j) => [j.id, jobName(j) + ' · ' + date(j.created)]),
    group[0].id,
    () => {},
  );
  modal(
    '对照两次测量',
    div(
      'stack',
      field('较早的基准任务 A', choose),
      txt('当前任务 B 为 ' + jobName(initial) + '。差值按 B − A 计算。'),
      txt('原图、参照、芯片、镜像或张量不一致时，工作台会说明原因并停止计算对应差值。', 'hint'),
    ),
    '开始对照',
    () => go('compare/' + choose.value + '/' + initial.id),
  );
}
function jobList(pid) {
  const host = div('stack'),
    rows = div('card flat job-list');
  let query = '',
    filter = 'all',
    page = 0;
  const search = h('input', {
    type: 'search',
    placeholder: '查找项目或编号',
    'aria-label': '查找任务',
    oninput: (e) => {
      query = e.target.value.toLowerCase().trim();
      page = 0;
      draw();
    },
  });
  const controls = select(
    [
      ['all', '全部状态'],
      ['active', '进行中'],
      ['done', '已完成'],
      ['issue', '需关注'],
      ['reports', '有测量结果'],
    ],
    filter,
    (v) => {
      filter = v;
      page = 0;
      draw();
    },
    { 'aria-label': '任务状态' },
  );
  const count = span('', 'hint'),
    pagination = div('row end');
  function draw() {
    const data = app.home.jobs.filter((j) => !pid || j.project === pid);
    const filtered = data.filter((j) => {
      if (![j.id, actions[j.action], j.target, projectName(j)].some((s) => s.toLowerCase().includes(query)))
        return false;
      if (filter === 'active') return active(j);
      if (filter === 'done') return j.status === 'finished';
      if (filter === 'reports') return measured(j);
      if (filter === 'issue')
        return (
          j.field_failed ||
          ['rejected', 'field_rejected', 'no_match', 'interrupted', 'failed'].includes(j.verdict || j.status)
        );
      return true;
    });
    count.textContent = '共 ' + filtered.length + ' 次任务 · ' + data.filter(active).length + ' 次进行中';
    const pages = Math.max(1, Math.ceil(filtered.length / 15));
    page = Math.min(page, pages - 1);
    const visible = filtered.slice(page * 15, page * 15 + 15);
    rows.replaceChildren(
      ...visible.map((j) =>
        div(
          'job-row',
          h(
            'a',
            { href: '#jobs/' + j.id, class: 'job-entry' },
            div(
              'project-main',
              div(
                'tile mini',
                icon(j.action === 'tune' ? 'precision' : j.action === 'plan' ? 'report' : 'chip'),
              ),
              div(
                'min0',
                h('strong', { class: 'crop' }, pid ? jobName(j) : projectName(j)),
                span(pid ? j.target.toUpperCase() + ' · ' + modes[j.mode] : jobName(j), 'hint'),
              ),
            ),
            !pid && span(j.target.toUpperCase() + ' · ' + modes[j.mode], 'chip-cell'),
            badge(j),
            span(date(j.created), 'row-time'),
          ),
          div(
            'row tight',
            active(j) && j.status !== 'cancelling'
              ? smallButton('end', '停止任务', () => cancel(j))
              : measured(j)
                ? smallButton('swap', '对照任务', () => choosePair(data, j))
                : null,
            h(
              'a',
              { href: '#jobs/' + j.id, class: 'icon-button', 'aria-label': '打开任务 ' + j.id.slice(0, 8) },
              icon('right', 17),
            ),
          ),
        ),
      ),
    );
    rows.classList.toggle('project-scope', !!pid);
    if (!visible.length)
      rows.append(
        empty(
          'tasks',
          data.length ? '没有符合条件的任务' : '尚无任务记录',
          data.length ? '请调整搜索条件。' : '生成配方或启动编译后，可在这里查看进度和下载文件。',
          link(
            pid ? '#project/' + pid + '/config' : '#home',
            pid ? '配置任务' : '查看项目',
            'outline',
            'arrow',
          ),
        ),
      );
    pagination.replaceChildren();
    if (pages > 1) {
      const prev = btn(
          '上一页',
          () => {
            page--;
            draw();
          },
          'outline small',
        ),
        next = btn(
          '下一页',
          () => {
            page++;
            draw();
          },
          'outline small',
        );
      prev.disabled = page <= 0;
      next.disabled = page >= pages - 1;
      pagination.append(prev, span(page + 1 + ' / ' + pages), next);
    }
  }
  currentList = { host, draw };
  host.append(div('section-head', count, div('row controls', search, controls)), rows, pagination);
  draw();
  return host;
}
export function projectJobs(p) {
  return jobList(p.id);
}
export function jobsPage() {
  render(head('任务记录', '本机任务按顺序执行。关闭浏览器不会停止仍在运行的本机服务。'), jobList());
}
export async function tick(force = false) {
  if (!app.home || busy || (document.hidden && !force)) return;
  const current = app.home.jobs.some(active);
  if (!force && !current && Date.now() - lastSync < 14000) return;
  busy = true;
  try {
    const rev = app.revision;
    const { jobs } = await api('jobs');
    lastSync = Date.now();
    $('reconnect')?.remove();
    disconnected = false;
    if (rev !== app.revision) return;
    const previous = app.home.jobs;
    const changed = JSON.stringify(previous) !== JSON.stringify(jobs);
    app.home.jobs = jobs;
    if (changed) {
      window.dispatchEvent(new Event('catalog'));
      document.querySelectorAll('[data-last-job]').forEach((el) => {
        const j = jobs.find((row) => row.project === el.dataset.lastJob);
        el.replaceChildren(j ? badge(j) : tag('未运行'));
      });
    }
    if (currentList?.host.isConnected && changed) currentList.draw();
    const [page, id] = app.route;
    if (page === 'jobs' && id) {
      const before = previous.find((s) => s.id === id),
        now = jobs.find((s) => s.id === id);
      const beforeBatch = previous.find((s) => s.parent === id && active(s));
      const nowBatch = jobs.find((s) => s.parent === id && active(s));
      if (now && beforeBatch?.id !== nowBatch?.id) await detailPage(id, rev);
      else if (now && active(now) && $('jobProgress')) {
        progress(now);
        const stream = $('liveTail');
        if (stream?.closest('details')?.open) await showTail(now.id, stream);
      } else if ((!now && before) || (now && (!before || now.status !== before.status || $('jobProgress'))))
        await detailPage(id, rev);
    }
  } catch (e) {
    if (!disconnected) {
      const message = div(
        'notice warn',
        icon('warn'),
        span('连接已中断，正在尝试重新连接。请检查本地服务。'),
        btn('重新连接', () => location.reload(), 'outline small'),
      );
      message.id = 'reconnect';
      $('content').prepend(message);
      disconnected = true;
    }
  } finally {
    busy = false;
  }
}
async function showTail(id, stream) {
  try {
    const { log } = await api('jobs/' + id + '/tail');
    const follow = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 12;
    stream.textContent = log || '暂时没有编译输出。';
    if (follow) stream.scrollTop = stream.scrollHeight;
  } catch (e) {
    stream.textContent = e.message;
  }
}
function progress(j) {
  const block = $('jobProgress');
  if (!block) return;
  const phase = {
    queue: '等待执行',
    inspect: '检查输入',
    samples: '准备数据',
    plan: '准备配方',
    engine: '连接引擎',
    baseline: 'CPU 试跑',
    evaluate: '评估中',
    layers: '读取候选层',
    tune: '分支搜索',
    ingest: '现场回灌',
    compile: '正在编译',
    publish: '核对结果',
  };
  block.replaceChildren(
    div('row', span('', 'spinner'), h('h2', {}, phase[j.phase] || '处理任务'), badge(j)),
    txt(j.note),
    div(
      'row between',
      span('已运行 ' + elapsed(j), 'hint'),
      j.status !== 'cancelling'
        ? btn('停止任务', () => cancel(j), 'outline small', 'end')
        : span('正在清理…'),
    ),
  );
}
function openDraft(j) {
  const change = async () => {
    await useSettings(j);
    go('project/' + j.project + '/config');
  };
  modal(
    '载入任务设置',
    txt('会替换当前项目的设置草稿。可修改后再次提交，原任务记录将保留。'),
    '载入设置',
    change,
  );
}
function retry(j) {
  modal(
    '按原设置重试',
    txt(
      '会新建任务。' +
        (j.action === 'tune' ? '本次最多编译 ' + j.config.budget + ' 次。' : '上一次的日志会保留。'),
    ),
    '重新提交',
    async () => {
      const p = await api('projects/' + j.project),
        latest = await api('jobs/' + j.id);
      if (!latest.current_data) throw Error('项目样本已改变，请先检查数据划分。');
      const next = await api('projects/' + j.project + '/jobs', {
        action: j.action,
        revision: p.revision,
        config: latest.config,
      });
      await refresh();
      go('jobs/' + next.id);
    },
  );
}
function dataInfo(d) {
  if (!d) return null;
  const counts = d.splits;
  return panel(
    '数据划分',
    (d.fixed ? '固定清单 · ' : '') +
      '源文件 ' +
      d.total +
      ' 份 · 张量重复 ' +
      d.duplicates +
      ' 份 · 未使用 ' +
      d.unused +
      ' 份',
    div(
      'stack',
      div(
        'metrics',
        metric('校准', counts.calibration.count),
        metric('验证', counts.validation.count),
        metric('留出', counts.holdout.count),
        metric('张量占用', size(d.bytes)),
      ),
      txt('输入范围 ' + fmt(d.min) + ' 至 ' + fmt(d.max) + '，以进入 SDK 之前的值为准。', 'hint'),
    ),
    tag(d.reused ? '已复用缓存' : '本次生成', d.reused ? 'ok' : 'neutral'),
  );
}
function scores(stats, key, j) {
  const rows = Object.entries(stats.rmse).map(([k, value]) => {
    const max = Object.hasOwn(j.config.rmse, k) ? j.config.rmse[k] : null;
    return [
      h('code', {}, k),
      fmt(value),
      fmt(max),
      max == null ? tag('未设限') : value > max ? tag('超限', 'warn') : tag('达标', 'ok'),
    ];
  });
  const c = stats.classification;
  return panel(
    partNames[key] + '误差',
    stats.samples + ' 个样本 · 相对 ONNX Runtime ' + (j.result.patch ? '补丁图' : '') + '浮点输出',
    div(
      'stack',
      grid(['输出', 'RMSE', '上限', '结果'], rows),
      c &&
        div(
          'stack',
          div(
            'metrics',
            metric('浮点 Top-1', pct(c.top1.reference)),
            metric('候选 Top-1', pct(c.top1.candidate)),
            metric('新增错误', c.new_errors.count, '允许 ' + j.config.max_new_errors + ' 个'),
          ),
          c.new_errors.count > 0 &&
            fold(
              '查看新增错例编号',
              grid(
                ['浮点 → 量化', '样本编号'],
                c.new_errors.pairs.map((r) => [r.float + ' → ' + r.quantized, r.samples.join(', ')]),
              ),
            ),
        ),
      fold('输入张量指纹', code(stats.tensor_sha256)),
    ),
  );
}
function patchResult(p, id) {
  const { proof } = p;
  const trigger = {
    requested: '主动适配',
    cpu_fallback: '预检发现 CPU 回退风险',
    sdk_import_failed: '首次导入失败后重试',
  };
  const details = grid(
    ['原节点', '算子', '替换为'],
    p.nodes.map((row) => [
      h('code', {}, row.node),
      row.type,
      row.replacements.map((n) => n.type).join(' → '),
    ]),
    'patch-table',
  );
  return panel(
    '图适配',
    '原图 → 补丁 → 搜索 · ' + (trigger[p.trigger] || '固定规则'),
    div(
      'stack',
      div(
        'metrics',
        metric('改写节点', p.nodes.length),
        metric('验证输入', proof.rows),
        metric('最大绝对误差', fmt(proof.max_abs_error)),
        metric('浮点上限', fmt(proof.limit)),
      ),
      txt(proof.backend + ' 对照通过。PC 验证与留出误差以补丁图为参照。', 'hint'),
      p.nodes.length <= 5 ? details : fold('查看全部改写节点', details),
      fold(
        '改写前后指纹与逐输出误差',
        div(
          'stack',
          txt('原图'),
          code(p.original_sha256),
          txt('补丁图'),
          code(p.model_sha256),
          grid(
            ['输出', 'RMSE', '最大绝对误差'],
            proof.metrics.map((row) => [row.name, fmt(row.rmse), fmt(row.max_abs)]),
          ),
        ),
      ),
      div('row', download(id, 'patch.json', '补丁记录'), download(id, 'adapted.onnx', '已核对的 ONNX')),
    ),
    tag('已核对', 'ok'),
  );
}
function priority(r) {
  const g = r.guidance;
  if (!g) return null;
  if (g.status === 'fallback') return note('info', g.message + '，使用原搜索顺序。');
  const names = (ids) => ids.map((i) => r.group_names[i]).join(' + ');
  const result =
    g.gain == null
      ? '该次编译未得到有效结果'
      : '最差相对 RMSE ' +
        (g.gain >= 0 ? '降低 ' : '升高 ') +
        pct(Math.abs(g.gain)) +
        (g.benefit ? '，命中 ≥ 20% 的目标' : '，未达 20% 目标');
  return div(
    'priority-note stack',
    div(
      'row between',
      h('strong', {}, (g.model?.style==='deepseek-r1'?'DeepSeek R1':g.model?.architecture||'Qwen3')+' 选择的首个双组 · ' + g.trial),
      link('#learning/' + g.version, '查看版本 ' + g.version.slice(0, 8), 'text-link', 'arrow'),
    ),
    txt('敏感度首选 ' + names(g.default) + '，实际编译 ' + names(g.chosen) + '。'),
    txt('相对 PTQ 和两个单组中的最佳值，' + result + '。'),
    fold(
      '查看每对分支的排序分数',
      grid(
        ['分支组合', g.model && g.model.kind!=='lora'?'独立排序层分数':'A 与 B 的 logit 差'],
        g.scores
          .slice()
          .sort((a, b) => b.logit - a.logit)
          .map((item) => [names(item.pair), fmt(item.logit)]),
      ),
    ),
  );
}
function searchResult(r, j) {
  const s = r.decision;
  const candidates = r.candidates?.map((t) => [
    span(t.id, 'mono'),
    t.groups?.map((i) => r.group_names[i]).join('、') || '全量 PTQ',
    size(t.bytes),
    t.rmse ? Object.entries(t.rmse).map(([k, v]) => div('min0', k + '  ' + fmt(v))) : '—',
    t.id === s.recommended
      ? tag('推荐', 'ok')
      : !t.rmse
        ? tag('编译失败', 'bad')
        : s.feasible.includes(t.id)
          ? tag('初筛通过', 'info')
          : tag('超限', 'warn'),
  ]);
  return panel(
    '分支搜索',
    s.coverage?.exhaustive ? '已遍历本次分组的搜索空间。' : '仅展示预算内已测试的结果。',
    div(
      'stack',
      div(
        'metrics',
        metric('实际编译 / 预算', r.attempts + ' / ' + j.config.budget),
        metric('初筛通过', s.feasible.length + ' / ' + r.trials),
        metric('Pareto 方案', s.frontier.length),
        metric('最终推荐', s.recommended || '无'),
      ),
      priority(r),
      candidates && grid(['方案', '高精度分支', '大小', '验证 RMSE', '状态'], candidates),
      txt('筛选依据为验证集。最终推荐还要通过独立重新编译与留出复核。', 'hint'),
    ),
  );
}
function exportArea(j, denied = false) {
  const result = j.result,
    files = result.files.filter((f) => !denied || f.name !== 'candidate.rknn');
  const get = (name) => files.find((f) => f.name === name);
  const binary = get('candidate.rknn');
  const bundle = btn(
    '下载复现包',
    () => {
      modal(
        '复现包包含模型与数据',
        div(
          'stack',
          txt(
            'ZIP 包含原始模型、预处理张量、设置及本次输出。标注和样本可能含有敏感信息，请仅在有授权的环境中使用。',
          ),
          txt('下载后可使用 verify-bundle 在解压前核对文件。', 'hint'),
        ),
        '下载 ZIP',
        () => {
          const a = download(j.id, 'bundle.zip', '下载');
          a.download = 'rknn-' + j.id.slice(0, 8) + '.zip';
          a.click();
        },
      );
    },
    binary ? 'outline' : 'primary',
    'box',
  );
  return panel(
    '文件与复现',
    '文件在发送前会核对 SHA-256。单独的配方需要同目录下的模型与样本。',
    div(
      'stack',
      denied && note('warn', '设备记录不满足导出条件。此处仅可查看配方与诊断记录。'),
      div(
        'row',
        binary && download(j.id, binary.name, '下载 RKNN · ' + size(binary.bytes), 'primary'),
        !denied && bundle,
        download(j.id, 'recipe.json', '起始配方', 'outline'),
        download(j.id, 'preset.json', '转换模板', 'outline'),
      ),
      txt('转换模板仅含端口与参数，可用于新模型。它不包含样本、标签或验收结论。', 'hint'),
      fold(
        '全部产物（' + files.length + '）',
        grid(
          ['文件', '大小', 'SHA-256'],
          files.map((f) => [
            download(j.id, f.name, f.name),
            size(f.bytes),
            h('code', { title: f.sha256 }, f.sha256.slice(0, 12) + '…'),
          ]),
        ),
      ),
    ),
  );
}
function exportSummary(j) {
  const get = (file, title, cls) =>
    btn(
      title,
      async () => {
        const res = await fetch(base + 'jobs/' + j.id + '/files/' + file, { cache: 'no-store' });
        if (!res.ok) throw Error((await res.json()).error || '未能核实源记录，请刷新后重试。');
        const url = URL.createObjectURL(await res.blob());
        h('a', { href: url, download: 'rknn-' + j.id.slice(0, 8) + '-' + file }).click();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      },
      cls,
      'download',
    );
  modal(
    '导出实验摘要',
    div(
      'stack',
      txt('生成可离线查看、打印的报告，或下载用于自动处理的 JSON。两种格式使用相同的测量证据。'),
      note(
        'info',
        '摘要保留端口名、形状、设备版本、指标和指纹。已省略模型文件、项目名称、本机路径、标签、日志和样本。分享前请核对内容。',
      ),
      div(
        'row',
        get('summary.html', '下载 HTML 报告', 'primary'),
        get('summary.json', '下载 JSON', 'outline'),
      ),
    ),
  );
}
function deliverySteps(state, denied) {
  const check = state?.package?.check;
  const step = (name, ok, bad, label) =>
    div(
      'row between',
      span(name),
      tag(bad ? '未通过' : ok ? label : '待核对', bad ? 'bad' : ok ? 'ok' : 'neutral'),
    );
  const fields = state?.field || [];
  return div(
    'card stack',
    h('h2', {}, '交付进度'),
    step('PC 独立留出', true, false, '通过'),
    step('实机端口', state?.runtime?.passed, state?.runtime && !state.runtime.passed, '一致'),
    step('部署目录', state?.package, false, '已装配'),
    step('板端留出', check?.passed, state?.board_failed, check?.full_holdout ? '全量通过' : '抽样通过'),
    fields.length > 0 && step('现场回灌', true, state.field_failed, fields.length + ' 批通过'),
    state?.profile && div('row between', span('实机 P95'), span(fmt(state.profile.p95_ms) + ' ms', 'mono')),
    denied
      ? note('warn', '已暂停导出。请核对失败记录。')
      : txt(
          check?.passed ? '仅对本次实测样本和设备负责。' : '编译与 PC 验收通过后，仍需在目标设备上复核。',
          'hint',
        ),
  );
}
function cpuResult(j) {
  const b = j.result.baseline,
    c = b.classification;
  const rows = b.outputs.map((v) => [
    div(
      'min0',
      h('strong', {}, v.name),
      txt(
        v.dtype + ' · ' + (v.shape.join(' × ') || '标量') + (v.variable_shape ? ' · 形状有变化' : ''),
        'hint',
      ),
    ),
    fmt(v.min),
    fmt(v.max),
    fmt(v.rms),
    pct(v.zeros / v.elements),
    v.distinct + ' / ' + b.samples,
  ]);
  const flat = b.outputs.filter((v) => v.distinct === 1 && b.samples > 1),
    empty = b.outputs.filter((v) => v.zeros === v.elements);
  const misses = c?.predictions.filter((r) => r.label !== r.top1) || [];
  return panel(
    '浮点输出检查',
    'ONNX Runtime ' + b.runtime + ' · 仅推理验证集，未执行 RKNN 编译。',
    div(
      'stack',
      div(
        'metrics',
        metric('验证样本', b.samples + ' 份'),
        metric('模型输出', b.outputs.length + ' 个'),
        c && metric('浮点 Top-1', pct(c.correct / b.samples), c.correct + ' / ' + b.samples + ' 正确'),
        metric('SDK 编译', '0 次'),
      ),
      grid(['输出与首个形状', '最小值', '最大值', '均方根 RMS', '零值占比', '不同结果'], rows),
      txt(
        'RMS 反映浮点输出的典型幅度，可帮助设定每个输出的量化误差上限。不同结果按完整张量指纹计数。',
        'hint',
      ),
      empty.length > 0 &&
        note('warn', '以下输出全为零，请检查输入范围与预处理。' + empty.map((v) => v.name).join('、')),
      flat.length > 0 &&
        note(
          'warn',
          '多份输入对应完全相同的输出。请核对样本多样性、归一化或模型本身。' +
            flat.map((v) => v.name).join('、'),
        ),
      misses.length > 0 &&
        note('warn', '浮点模型已有 ' + misses.length + ' 个错例。可在下方样本列表筛选「浮点错例」。'),
      fold('核对验证集指纹', code(b.validation_sha256)),
    ),
    download(j.id, 'baseline.json', '试跑数据', 'text-link small'),
  );
}
function outcome(j, status) {
  if (active(j)) {
    const body = div('card stack');
    body.id = 'jobProgress';
    body.setAttribute('aria-live', 'polite');
    if (['plan', 'baseline'].includes(j.action)) return body;
    const output = h('pre', { class: 'log', id: 'liveTail', tabindex: 0 }, '等待编译输出…');
    const log = fold(
      '实时编译日志',
      div('stack', txt('展开后自动刷新，向上滚动可暂停跟随。日志只保留在本机。', 'hint'), output),
    );
    log.addEventListener('toggle', () => {
      if (log.open) showTail(j.id, output);
    });
    return div('stack', body, div('card', log));
  }
  const r = j.result,
    verdict = j.verdict || j.status;
  if (j.action === 'ingest') {
    const page = fieldResult(j);
    if (j.log)
      page.append(
        div('card', fold('编译日志 · 最近片段', h('pre', { class: 'log' }, j.log), j.status === 'failed')),
      );
    return page;
  }
  const info = reasons[verdict] || j.note;
  const message = txt(info, j.status === 'failed' ? 'error-text' : 'muted'),
    device = span('');
  const body = div(
    'stack',
    div(
      'card stack',
      div(
        'row',
        badge(j),
        device,
        h(
          'strong',
          {},
          j.action === 'baseline'
            ? 'ONNX · CPU'
            : j.target.toUpperCase() +
                ' · ' +
                (j.action === 'tune' ? '从 ' + modes[j.mode] + ' 搜索' : modes[j.mode]),
        ),
      ),
      message,
      j.status === 'failed' && link('#environment', '检查环境', 'text-link', 'chip'),
      r?.layers &&
        fold(
          'SDK 候选层 · ' + r.layers.precision,
          div(
            'scroll-list',
            r.layers.layers.map((name) => h('p', { class: 'mono' }, name)),
          ),
          true,
        ),
      !j.current_data && note('warn', '当前项目的样本已发生变化。这里保留的是提交时的结果。'),
      div(
        'row',
        j.current_data &&
          btn(
            verdict === 'listed' ? '选择高精度层' : '载入设置',
            () => openDraft(j),
            'outline small',
            'sliders',
          ),
        measured(j) && btn('对照其他任务', () => choosePair(app.home.jobs, j), 'outline small', 'swap'),
        ['failed', 'interrupted', 'cancelled'].includes(j.status) &&
          j.current_data &&
          btn('重试', () => retry(j), 'primary small', 'refresh'),
        link('#project/' + j.project + '/config', '返回转换设置', 'text-link', 'arrow'),
      ),
    ),
  );
  if (r) {
    if (r.baseline) body.append(cpuResult(j));
    body.append(review(j));
    if (r.patch) body.append(patchResult(r.patch, j.id));
    for (const key of ['validation', 'holdout']) if (r[key]) body.append(scores(r[key], key, j));
    if (r.dataset) body.append(trace(j));
    if (r.decision) body.append(searchResult(r, j));
    if (r.acceptance_sha256) {
      const section = div('stack');
      section.dataset.destination = '文件与复现';
      const pending = app.home.jobs.find((v) => v.parent === j.id && active(v));
      if (pending) {
        message.textContent = '现场回灌队列中，暂停导出至本批次复核结束。';
        body.append(div('card', link('#jobs/' + pending.id, '查看正在进行的回灌', 'text-link', 'arrow')));
        return body;
      }
      const history = div('stack');
      const feed = panel('现场回灌', '追加全新留出集，校准和原验收样本保持不变。', history);
      body.append(
        handoff(j, (denied, s) => {
          const check = s?.package?.check;
          status.replaceChildren(deliverySteps(s, denied));
          device.replaceChildren(
            denied
              ? tag('已暂停导出', 'bad')
              : check
                ? tag(check.full_holdout ? '板端全量复核通过' : '板端抽样通过', 'ok')
                : s?.runtime
                  ? tag('端口已核对', 'ok')
                  : tag('待设备回读'),
          );
          message.textContent = denied
            ? '现场或板端记录未通过核验，已暂停此候选的导出。'
            : check
              ? '已复核 ' +
                check.samples.length +
                ' / ' +
                s.holdout +
                ' 份板端留出样本。仅对本次测量范围负责。'
              : s?.runtime
                ? '设备端口已通过核对。尚无本次部署包在目标板上的数值复核记录。'
                : info;
          section.replaceChildren(exportArea(j, denied));
          history.replaceChildren(
            s ? batches(j, s) : note('warn', '暂时无法核对现场记录，请先重试设备记录核验。'),
          );
        }),
        feed,
        section,
      );
    } else body.append(exportArea(j));
  }
  if (j.log)
    body.append(
      div('card', fold('编译日志 · 最近片段', h('pre', { class: 'log' }, j.log), j.status === 'failed')),
    );
  return body;
}
function navigatorFor(content) {
  if (content.children.length < 5) return null;
  const nodes = Array.from(content.children);
  const labels = nodes.map((el, i) =>
    i === 0 ? '概览' : el.dataset.destination || el.querySelector('h2')?.textContent || '日志',
  );
  const jump = (i) => {
    const section = nodes[i];
    section.setAttribute('tabindex', '-1');
    section.focus({ preventScroll: true });
    section.scrollIntoView({ block: 'start' });
  };
  const picker = select(
    [['', '跳转到任务段落…'], ...labels.map((label, i) => [String(i), label])],
    '',
    (value) => {
      if (value !== '') jump(Number(value));
      picker.value = '';
    },
    { 'aria-label': '跳转到任务段落' },
  );
  return h(
    'nav',
    { class: 'job-jumps', 'aria-label': '任务段落' },
    picker,
    labels.map((name, i) => btn(name, () => jump(i), 'ghost small')),
  );
}
export async function detailPage(id, rev) {
  const j = await api('jobs/' + id);
  if (app.revision !== rev) return;
  const project = projectName(j),
    r = j.result,
    fieldTask = j.action === 'ingest',
    status = div('steps-side');
  const side = div(
    'stack job-side',
    div(
      'card stack',
      h('h2', {}, '运行信息'),
      link('#project/' + j.project, project, 'text-link', 'box'),
      txt('创建于 ' + date(j.created) + (j.done ? ' · 运行 ' + elapsed(j) : '')),
      r &&
        txt(
          (r.baseline
            ? 'ONNX Runtime ' + r.baseline.runtime
            : (r.plan.family === 'toolkit2' ? 'Toolkit2 ' : 'Toolkit ') + r.plan.version) +
            ' · Bridge ' +
            r.version,
        ),
      r &&
        fold(
          '文件与编译指纹',
          div(
            'stack',
            txt('模型 SHA-256'),
            code(r.model_sha256),
            txt('配置 SHA-256'),
            code(j.config_sha256),
            r.image_id && txt('镜像 ID'),
            r.image_id && code(r.image_id),
          ),
        ),
      fold(
        '本次请求参数',
        h(
          'pre',
          { class: 'log' },
          JSON.stringify(
            {
              ...j.config,
              files: fieldTask ? j.config.files.length : undefined,
              fixed: j.config.fixed ? '使用固定清单' : null,
              labels: j.config.labels
                ? { output: j.config.labels.output, count: Object.keys(j.config.labels.values).length }
                : null,
            },
            null,
            2,
          ),
        ),
      ),
    ),
    dataInfo(r?.dataset),
    r?.acceptance_sha256 && status,
  );
  const content = outcome(j, status);
  render(
    head(
      actions[j.action],
      project + '  /  ' + j.id.slice(0, 8),
      r && !fieldTask && btn('导出摘要', () => exportSummary(j), 'outline', 'download'),
      link('#project/' + j.project + '/history', '项目任务', 'outline', 'tasks'),
    ),
    r && navigatorFor(content),
    div('work-layout detail-layout', content, side),
  );
  if (active(j)) progress(app.home.jobs.find((s) => s.id === j.id && s.status === j.status) || j);
}
function deltaTable(part, key) {
  const rows = part.outputs.map((v) => [
    h('code', {}, v.name),
    fmt(v.left),
    fmt(v.right),
    tag(signed(v.delta), v.delta === 0 ? 'neutral' : v.delta < 0 ? 'ok' : 'warn'),
  ]);
  const cls = part.classification;
  return panel(
    partNames[key] + ' · ' + part.samples + ' 个样本',
    '差值按 B − A 计算，RMSE 负值表示误差下降。',
    div(
      'stack',
      grid(['输出', 'A · RMSE', 'B · RMSE', '差值'], rows),
      cls &&
        (cls.reason
          ? note('warn', cls.reason)
          : div(
              'stack',
              div(
                'metrics',
                metric('Top-1 变化', pct(cls.delta)),
                metric('B 纠正', cls.rescued.length),
                metric('B 新增', cls.regressed.length),
              ),
              fold(
                '查看样本编号',
                div(
                  'stack',
                  txt('纠正 ' + (cls.rescued.join(', ') || '无')),
                  txt('新增 ' + (cls.regressed.join(', ') || '无')),
                ),
              ),
            )),
      fold('共同的输入指纹', code(part.tensor_sha256)),
    ),
  );
}
export async function comparePage(a, b, rev) {
  const [r, left, right] = await Promise.all([
    api('compare/' + a + '/' + b),
    api('jobs/' + a),
    api('jobs/' + b),
  ]);
  if (app.revision !== rev) return;
  const slot = (j, label) =>
    div(
      'card stack',
      div('row between', h('h2', {}, label + ' · ' + jobName(j)), badge(j)),
      txt(j.target.toUpperCase() + ' · ' + modes[j.mode] + ' · ' + date(j.created)),
      div(
        'row between',
        span(j.binary_bytes ? '导出 ' + size(j.binary_bytes) : '无导出模型'),
        link('#jobs/' + j.id, '查看任务', 'text-link', 'open'),
      ),
    );
  render(
    head('任务对照', projectName(left), link('#compare/' + b + '/' + a, '交换顺序', 'outline', 'swap')),
    div('columns', slot(left, 'A'), slot(right, 'B')),
    r.reasons.length > 0 && note('warn', '部分或全部指标不可比。' + r.reasons.join('。') + '。'),
    ...Object.entries(r.parts).map(([k, v]) => deltaTable(v, k)),
    link('#project/' + left.project + '/history', '返回项目任务', 'text-link', 'back'),
  );
}

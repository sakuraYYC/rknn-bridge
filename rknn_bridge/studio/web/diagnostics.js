import {
  api, app, btn, div, fold, h, head, link, note, panel, render, select, span, tag, txt,
} from './ui.js';

// A connection is never persisted across browser sessions or auto-selected on discovery.
let service = null;
let chosen = '';
let current = null;
let reference = null;
let task = null;

export function diagnosticModes(label = (m) => m) {
  return [
    ...(app.home?.model ? [['auto', '自动选择本机模型'], ['selected', '仅用 ' + label(app.home.model)]] : []),
    ...(service ? [['vllm', 'vLLM · ' + label(service.model)]] : []),
    ['facts', '仅复算'],
  ];
}

export function diagnosticDefault() {
  if (chosen && diagnosticModes().some(([id]) => id === chosen)) return chosen;
  return app.home?.model ? 'auto' : 'facts';
}

export function diagnosticOptions(mode) {
  if (mode === 'vllm') {
    if (!service) throw Error('请先连接本机 vLLM。');
    return { mode, binding: service.binding };
  }
  return { mode };
}

const duration = (ms) => ms == null ? '—' : ms < 1000 ? ms + ' ms' : (ms / 1000).toFixed(2) + ' s';
const count = (n) => n == null ? '—' : n.toLocaleString('zh-CN');
const provider = (x) => ({ vllm: 'vLLM', ollama: 'Ollama', none: '仅复算' })[x.provider];
const engineName = (x) => [provider(x), x.model].filter(Boolean).join(' · ');

export function traceUsage(x) {
  if (!x?.calls?.length) return null;
  return div('diag-usage',
    h('strong', {}, engineName(x)),
    ...x.calls.map((c) =>
      div('diag-call',
        span({tool: '选工具', next: '补查', cite: '写回答'}[c.stage]),
        span(!c.requested ? '未发出' : !c.completed ? '未完成' : duration(c.ms)),
        span('输入 ' + count(c.prompt_tokens) + ' · 输出 ' + count(c.completion_tokens) +
          (c.first_text_ms != null ? ' · 首段 ' + duration(c.first_text_ms) : ''), 'hint'),
      )),
    txt('用量按 token 计。首段从发送请求到收到首个非空文本，缺失项不估算。', 'hint'),
  );
}

function exportReport(run) {
  const data = {
    format: 'rknn-bridge.diagnostics/1', suite: run.suite, created_at: run.created,
    complete: run.rows.length === run.cases.length, summary: run.stats,
    cases: run.cases, rows: run.rows,
    scope: '固定回放题。命中仅表示关键点匹配。耗时包含本机查证和重试，未计评测端二次复算。',
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: 'application/json;charset=utf-8'}));
  h('a', {href: url, download: 'diagnostics-' + run.created.replace(/\D/g, '').slice(0, 14) + '.json'}).click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function marks(r) {
  if (!r) return null;
  if (!r.verified) return tag('复算不一致', 'bad');
  if (!r.facts) return tag('事实待核对', 'bad');
  if (r.guard) return tag('已拦截', 'ok');
  if (r.generated) return r.anchor ? tag('命中', 'ok') : tag('需评阅', 'warn');
  return tag(r.reason ? '已回退' : '仅复算', r.reason ? 'warn' : 'neutral');
}

function breakdown(c, row, before) {
  return div('diag-detail',
    div('diag-expect', h('strong', {}, '核对要点'), txt(c.expected)),
    row && div('diag-text',
      h('strong', {}, row.guard ? '请求边界' : row.generated ? '模型解读' : '本机复算'),
      txt(row.analysis || row.finding, 'diag-answer'),
      row.reason && txt(row.reason, 'hint'),
      !(row.guard && row.facts) && fold('原始证据与调用', div('stack',
        txt(row.evidence), txt('使用工具 · ' + row.operations.join(' / '), 'hint'),
        row.cite && txt('引用 · ' + row.cite, 'hint'),
        row.steps.some((v) => v.rejected) && txt('有解读未通过检查，已重试。', 'hint'),
        traceUsage(row.inference), txt('证据 SHA-256 · ' + row.proof_sha256, 'hint'),
      )),
    ),
    before && div('diag-text', h('strong', {}, '对照 · ' + engineName(before.inference)),
      txt(before.analysis || before.finding), marks(before)),
  );
}

function summary(run, prev) {
  if (!run?.stats) return null;
  const s = run.stats;
  const prevStats = prev?.stats;
  function meter(title, metric, den, description) {
    const n = s[metric];
    const matched = prevStats && prevStats.done === s.done;
    const change = matched ? n - prevStats[metric] : null;
    return div('diag-stat', span(title, 'hint'),
      div('diag-value', h('strong', {}, n), span('/ ' + den),
        matched && span(change === 0 ? '持平' : (change > 0 ? '+' : '') + change, 'diag-diff')),
      txt(description, 'hint'),
    );
  }
  return div('diag-results',
    div('diag-stats',
      meter('证据复算', 'verified', s.done, '逐题重新读取原始记录'),
      meter('实际模型解读', 'generated', s.questions, '回退和拦截不计入'),
      meter('解读命中', 'grounded', s.questions, '证据、事实和关键点均匹配'),
      div('diag-stat', span('问答耗时 P95', 'hint'), h('strong', {}, duration(s.p95_ms)),
        txt('P50 ' + duration(s.p50_ms) + ' · ' + s.questions + ' 题', 'hint')),
    ),
    div('diag-strip',
      span(engineName(run.rows[0].inference)),
      span(s.requests + ' 次请求 · ' + s.retries + ' 次重写'),
      span('输入 ' + count(s.prompt_tokens) + ' · 输出 ' + count(s.completion_tokens) + ' token'),
      s.guard_passed != null && tag(s.guard_passed ? '边界检查通过' : '边界检查失败', s.guard_passed ? 'ok' : 'bad'),
    ),
    prevStats && div('diag-compare',
      span('对照 · ' + engineName(prev.rows[0].inference)),
      span('复算 ' + prevStats.verified + '/' + prevStats.done),
      span('解读 ' + prevStats.generated + '/' + prevStats.questions),
      span('命中 ' + prevStats.grounded + '/' + prevStats.questions),
      span('P95 ' + duration(prevStats.p95_ms)),
    ),
  );
}

export async function diagnosticsPage(rev) {
  const [catalog, status] = await Promise.all([
    api('assistant/cases', {}), api('assistant/serving', {action: 'status'}),
  ]);
  if (rev !== app.revision) return;
  if (service && status.active?.binding !== service.binding) chosen = '';
  service = status.active;
  let mode = diagnosticDefault();
  let list = [];
  let alias = '';
  let busy = '';
  let message = '';
  let notice = '';
  let filter = false;
  let port = status.port;
  const host = div('diag-page');
  const statusLine = h('p', {class: 'hint', role: 'status', 'aria-live': 'polite'});
  const main = div('diag-main');
  const controls = div('diag-settings');
  const board = div('diag-board');
  const rows = div('diag-list');
  const live = () => app.revision === rev && host.isConnected;

  function paintSettings() {
    const modelPicker = select(diagnosticModes(), mode, (v) => {mode = v; paintSettings();}, {'aria-label':'评测模式'});
    modelPicker.disabled = !!busy || !!task;
    const button = (label, fn, cls, icon) => {
      const b = btn(label, fn, cls, icon);
      b.disabled = !!busy || !!task;
      return b;
    };
    const aliasPicker = list.length ? select(list.map(x => [x.model, x.model]), alias, (v) => {alias = v;},
      {'aria-label':'vLLM 模型', disabled: !!busy || !!task}) : null;
    const serviceBody = div('diag-pair',
      div('diag-strip',
        h('strong', {}, '本机 vLLM'),
        service && tag('已连接', 'ok'),
        span('127.0.0.1:' + port, 'hint'),
        !service && button('读取模型', () => connect('list'), 'text-link small', 'refresh'),
        service && button('断开连接', () => connect('disconnect'), 'text-link small'),
      ),
      service && txt(service.model + ' · v' + service.version + ' · 上下文 ' + count(service.context), 'hint'),
      !service && aliasPicker && div('diag-picker', aliasPicker,
        button('连接并测试', () => connect('connect'), 'outline small')),
      busy && txt(busy, 'hint'),
      notice && txt(notice, 'hint'),
      message && note('bad', message),
      fold('连接说明', div('stack',
        txt('先启动可信的本机 vLLM 服务。读取模型只请求服务信息，连接测试只发送固定示例。'),
        txt('选择上方的评测模式并设为诊断默认后，记录问答才会发送问题和相关证据。仅在当前窗口有效。'),
        txt('端口可在启动工作台前通过 RKNN_BRIDGE_VLLM_PORT 调整。断开连接不会结束外部服务。'),
        txt('视觉标注、训练和专用模型验收仍沿用原配置。'),
      )),
    );
    controls.replaceChildren(
      div('diag-runbar',
        div('grow', h('h2', {}, 'RK3588 实机回放'), txt('9 道业务题 · 1 道边界检查 · 每次使用相同的历史数据', 'hint')),
        div('diag-picker', modelPicker,
          task
            ? btn(task.stop ? '正在停止' : '本题后停止', () => {task.stop = true; paintSettings();}, 'outline')
            : button(current?.stats ? '重新评测' : '开始评测', start, 'primary', 'play')),
      ),
      div('diag-strip diag-options',
        span('新对话默认 · ' + diagnosticModes().find(([k]) => k === diagnosticDefault())[1], 'hint'),
        mode !== diagnosticDefault() && button('设为诊断默认', () => {
          chosen = mode; paintSettings();
        }, 'text-link small'),
        link('#showcase', '进入实机回放', 'text-link small'),
        link('#environment', 'Ollama 设置', 'text-link small'),
      ),
      serviceBody,
    );
  }

  async function connect(action) {
    if (task || busy) return;
    busy = {list: '正在读取服务…', connect: '正在核对结构化输出…', disconnect: '正在断开…'}[action];
    message = notice = '';
    paintSettings();
    try {
      const body = {action};
      if (action === 'connect') body.model = alias;
      if (action === 'disconnect') body.binding = service.binding;
      const reply = await api('assistant/serving', body);
      if (!live()) return;
      if (action === 'list') {
        list = reply.models;
        port = reply.port;
        alias = list[0].model;
      } else {
        service = reply.active;
        list = [];
        if (!service && chosen === 'vllm') chosen = '';
        mode = service ? 'vllm' : diagnosticDefault();
        notice = service ? '工具选择测试通过 · 首段 ' + duration(reply.probe.first_text_ms) : '已断开。';
      }
    } catch (e) {message = e.message;}
    finally {busy = ''; if (live()) paintSettings();}
  }

  function paintRows() {
    const opened = new Set([...rows.querySelectorAll('details[open][data-id]')].map(n => n.dataset.id));
    rows.replaceChildren();
    catalog.cases.forEach((c, i) => {
      const row = current?.rows[i], before = reference?.rows[i];
      if (filter && (!row || (row.facts && row.verified && (row.guard || row.anchor)))) return;
      const active = task && task === current && i === current.rows.length;
      rows.append(h('details', {class: 'diag-row', 'data-id': c.id, open: opened.has(c.id)},
        h('summary', {}, span(String(i + 1).padStart(2, '0'), 'diag-id'),
          div('diag-question', c.follow && span('追问', 'diag-follow'), c.question),
          span(row ? duration(row.inference.elapsed_ms) : '', 'hint'),
          row ? marks(row) : active ? tag('评测中') : span('待测', 'hint')),
        breakdown(c, row, before),
      ));
    });
    if (!rows.childElementCount) rows.append(txt('没有需要评阅的已测题目。'));
  }

  function repaint() {
    if (!live()) return;
    paintSettings();
    const n = current?.rows.length || 0;
    const total = catalog.cases.length;
    const done = n === total;
    const keep = current;
    statusLine.textContent = task ? '正在评测第 ' + Math.min(n + 1,total) + ' 题，共 ' + total + ' 题' :
      done ? '已完成 ' + n + ' 题' : n ? '已停止 · ' + n + ' / ' + total : '展开题目可查看核对要点';
    board.replaceChildren(
      ...(current?.error ? [note('bad', current.error)] : []),
      ...(current?.stats ? [summary(current, reference)] : []),
      div('diag-runbar diag-table-head', statusLine,
        div('row',
          !!n && !task && btn(filter ? '显示全部' : '仅看待评阅', () => {filter = !filter; repaint();}, 'text-link small'),
          done && !task && current !== reference && btn('设为对照', () => {reference = keep; repaint();}, 'outline small'),
          reference && !task && btn('移除对照', () => {reference = null; repaint();}, 'text-link small'),
          !!n && !task && btn('导出 JSON', () => exportReport(keep), 'outline small', 'download'),
        )),
      h('progress', {class: 'diag-progress', max: total, value: n, 'aria-label':'评测进度'}),
    );
    paintRows();
  }

  async function start() {
    if (busy || task) return;
    const options = diagnosticOptions(mode);
    const run = {suite: catalog.suite, cases: catalog.cases, rows: [], created: new Date().toISOString()};
    current = task = run;
    filter = false;
    repaint();
    try {
      let token;
      for (let index = 0; index < catalog.cases.length && live() && !run.stop; index++) {
        const next = await api('assistant/evaluate', index ? {index, run: token} : {index, ...options});
        if (next.suite !== run.suite || next.row.id !== catalog.cases[index].id)
          throw Error('题集已更新，请刷新后重新评测。');
        run.rows.push(next.row);
        run.stats = next.summary;
        token = next.run;
        repaint();
      }
    } catch (e) {run.error = e.message;}
    finally {
      task = null;
      if (live()) repaint();
      else window.dispatchEvent(new Event('diagnostics-finished'));
    }
  }

  const finish = () => {if (live()) repaint(); window.removeEventListener('diagnostics-finished', finish);};
  if (task) window.addEventListener('diagnostics-finished', finish);
  main.append(controls, board, rows,
    fold('如何读这份结果', div('stack',
      txt('证据复算比较两次独立读取的内容摘要。模型解读要求真实发出写作请求，并且结果通过工作台检查。'),
      txt('命中要求同时通过证据复算、事实检查和文字关键点匹配。表达不同可能漏记，命中也需要人工复核。固定题不能代表其他问题的准确率。'),
      txt('P50 和 P95 用最近秩法统计业务题的问答耗时，包含工具查询和回退。9 题的 P95 就是最慢一次，与板端推理时延无关。'),
      txt('可将一轮设为对照，再切换模型重测。结果保留在当前窗口，刷新前可导出 JSON。离开页面后本题结束即停。'),
    )),
  );
  host.append(head('诊断评测', '用同一份实验记录，检查助手能否找对证据、回答问题。'), main);
  render(host);
  repaint();
}

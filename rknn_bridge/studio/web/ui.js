// Shared DOM helpers. Model names, logs and all other imported values are inserted as text.
export const $ = (id) => document.getElementById(id);
export const app = {
  home: null,
  doctor: null,
  route: [],
  revision: 0,
  project: null,
  pending: 0,
  upload: false,
};
export const active = (s) => ['queued', 'running', 'cancelling'].includes(s.status);
export const actions = {
  plan: '生成配方',
  baseline: 'CPU 浮点试跑',
  convert: '直接编译',
  evaluate: '编译并评估',
  tune: '搜索与复核',
  layers: '读取候选层',
  ingest: '现场回灌',
};
export const modes = { none: '不量化', ptq: 'PTQ', hybrid: '手动混合', 'auto-hybrid': '自动混合' };
export const verdicts = {
  baselined: ['浮点试跑完成', 'info'],
  planned: ['已生成配方', 'ok'],
  listed: ['已读取候选层', 'ok'],
  compiled: ['已编译 · 未验收', 'info'],
  measured: ['已评估 · 未设限', 'info'],
  confirmed: ['PC 独立复核通过', 'ok'],
  validation_only: ['验证集通过', 'info'],
  rejected: ['未通过验收', 'warn'],
  no_match: ['未找到达标方案', 'warn'],
  field_passed: ['本批通过', 'ok'],
  field_rejected: ['本批拒绝', 'bad'],
  failed: ['执行失败', 'bad'],
  queued: ['排队中', 'neutral'],
  running: ['运行中', 'info'],
  interrupted: ['已中断', 'warn'],
  cancelled: ['已取消', 'neutral'],
  cancelling: ['停止中', 'warn'],
};
const paths = {
  home: 'M3 5h6l2 3h10v12H3zM3 10h18',
  tasks: 'M9 5h12M9 12h12M9 19h12M3 5h.5M3 12h.5M3 19h.5',
  chip: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  archive: 'M3 4h18v5H3zM5 9v11h14V9m-9 4h4',
  book: 'M3 5q4-2 9 1 5-3 9-1v15q-4-2-9 0-5-2-9 0zM12 6v14',
  precision: 'm3 15 6-6 4 4 8-8m-6 0h6v6M3 20h18',
  report: 'M5 3h10l4 4v14H5zM8 17v-4m4 4V9m4 8v-6',
  audio: 'M3 11v3M7.5 6v12M12 3v18m4.5-14v10M21 10v4',
  plus: 'M12 5v14M5 12h14',
  down: 'M5 9l7 7 7-7',
  right: 'm9 5 7 7-7 7',
  arrow: 'M4 12h16m-7-7 7 7-7 7',
  back: 'M20 12H4m7-7-7 7 7 7',
  open: 'M6 18 18 6M7 6h11v11',
  refresh: 'M3 11a9 9 0 1 1 2 7m-2-7V5m0 6h6',
  upload: 'M12 16V3M6 9l6-6 6 6M4 15v5h16v-5',
  download: 'M12 3v13M6 10l6 6 6-6M4 16v5h16v-5',
  search: 'M17 17l5 5M10.5 3a7.5 7.5 0 1 0 0 15 7.5 7.5 0 0 0 0-15',
  help: 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20M9 9a3 3 0 1 1 5 2.25C13 12 12 12 12 14m0 3h.1',
  menu: 'M3 6h18M3 12h18M3 18h18',
  close: 'M6 6l12 12M18 6 6 18',
  check: 'M4 12l5 5L20 6',
  edit: 'm4 16 13-13 4 4L8 20l-5 1zM14 6l4 4',
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 4v7m4 0v-7',
  box: 'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
  play: 'M7 4v16l13-8z',
  copy: 'M9 9h12v12H9zM15 6V3H3v12h3',
  lock: 'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3',
  image: 'M3 4h18v16H3zM3 17l5-5 4 4 3-3 6 6M14 8a1 1 0 1 0 2 0 1 1 0 0 0-2 0',
  swap: 'M3 7h17l-4-4M21 17H4l4 4',
  warn: 'M12 3 2 21h20zM12 9v5m0 3h.01',
  list: 'M4 4h5v5H4zm11 0h5v5h-5zM4 15h5v5H4zm11 0h5v5h-5z',
  drive: 'm5 4-3 10v6h20v-6L19 4zM2 14h20m-4 3h.01m-4 0h.01',
  terminal: 'M4 5l8 7-8 7m9 0h7',
  clock: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 7v6l3 2',
  layers: 'm2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  sliders: 'M3 6h6m4 0h8M3 18h11m4 0h3M9 3v6m8 6v6M3 12h1m5 0h12M6 9v6',
  end: 'M5 5h14v14H5z',
  spark: 'M12 3l2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5z',
};
export function icon(name, n = 18) {
  const ns = 'http://www.w3.org/2000/svg',
    svg = document.createElementNS(ns, 'svg');
  for (const [k, v] of Object.entries({
    viewBox: '0 0 24 24',
    width: n,
    height: n,
    fill: 'none',
    stroke: 'currentColor',
    'stroke-width': '1.7',
    'stroke-linecap': 'round',
    'stroke-linejoin': 'round',
    'aria-hidden': 'true',
  }))
    svg.setAttribute(k, v);
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', paths[name] || '');
  svg.append(path);
  return svg;
}
export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false || k === 'value') continue;
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (k === 'class') node.className = v;
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat(Infinity)) if (c !== undefined && c !== null && c !== false) node.append(c);
  if (attrs?.value != null) node.value = attrs.value;
  return node;
}
export const div = (cls, ...contents) => h('div', { class: cls }, ...contents);
export const span = (text, cls = '') => h('span', { class: cls }, text);
export const tag = (label, style = 'neutral') => span(label, 'badge ' + style);
export const badge = (item) =>
  item.field_failed
    ? tag('现场拒绝', 'bad')
    : tag(...(verdicts[item.verdict || item.status] || ['待处理', 'neutral']));
export const link = (url, label, cls = '', name) =>
  h('a', { href: url, class: cls }, name && icon(name, 17), label);
export const txt = (label, cls = 'muted') => h('p', { class: cls }, label);
export const metric = (label, value, note) =>
  div('metric', span(label), h('strong', {}, value), note && span(note, 'sub'));
export const fmt = (n) => (n == null ? '—' : Number(n.toPrecision(6)).toString());
export const pct = (n) => (n == null ? '—' : (100 * n).toFixed(2) + '%');
export const date = (n) =>
  new Date(n * 1000).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
export function size(n) {
  if (n == null) return '—';
  if (n < 1024) return n + ' B';
  let i = 0;
  while (n >= 1024 && i < 3) {
    n /= 1024;
    i++;
  }
  return Number(n.toFixed(n >= 10 ? 1 : 2)) + ' ' + ['B', 'KiB', 'MiB', 'GiB'][i];
}
export function go(hash) {
  if (location.hash === '#' + hash) window.dispatchEvent(new Event('hashchange'));
  else location.hash = hash;
}
export function btn(label, onClick, cls = 'outline', name) {
  const b = h('button', { type: 'button', class: cls }, name && icon(name, 17), label);
  b.addEventListener('click', async (event) => {
    if (b.disabled) return;
    try {
      const result = onClick(event, b);
      if (result?.then) {
        b.disabled = true;
        b.setAttribute('aria-busy', 'true');
        try {
          await result;
        } finally {
          b.disabled = false;
          b.removeAttribute('aria-busy');
        }
      }
    } catch (e) {
      fail(e);
    }
  });
  return b;
}
export function smallButton(name, label, act) {
  const b = btn('', act, 'icon-button', name);
  b.title = label;
  b.setAttribute('aria-label', label);
  return b;
}
export function field(label, input, note) {
  return h('label', { class: 'field' }, span(label), input, note && span(note, 'hint'));
}
export function select(opts, value, change, attrs = {}) {
  return h(
    'select',
    { value, onchange: (e) => change(e.target.value), ...attrs },
    opts.map((row) =>
      Array.isArray(row) ? h('option', { value: row[0] }, row[1]) : h('option', { value: row }, row),
    ),
  );
}
export const empty = (name, title, text, ...extra) =>
  div('empty', icon(name, 25), h('h3', {}, title), txt(text), ...extra);
export const fold = (title, body, open = false) => h('details', { open }, h('summary', {}, title), body);
export const note = (tone, ...body) =>
  div('notice ' + tone, icon(tone === 'warn' || tone === 'bad' ? 'warn' : 'help', 17), div('grow', ...body));
export function grid(headers, rows, cls = '') {
  return div(
    'table-wrap',
    h(
      'table',
      { class: cls },
      h(
        'thead',
        {},
        h(
          'tr',
          {},
          headers.map((title) => h('th', { scope: 'col' }, title)),
        ),
      ),
      h(
        'tbody',
        {},
        rows.map((row) =>
          h(
            'tr',
            {},
            row.map((cell, i) =>
              h(
                'td',
                {
                  'data-label': headers[i],
                  class:
                    typeof cell === 'string' && /^-?\d+\.\d+(e[-+]?\d+)?$/i.test(cell) ? 'decimal' : null,
                },
                cell,
              ),
            ),
          ),
        ),
      ),
    ),
  );
}
export function check(title, checked, change) {
  return h(
    'label',
    { class: 'check' },
    h('input', { type: 'checkbox', checked, onchange: (e) => change(e.target.checked) }),
    title,
  );
}
export function number(value, change, min = 0, max = null, step = 1, placeholder = '') {
  return h('input', {
    type: 'number',
    value,
    min,
    max,
    step,
    placeholder,
    oninput: (e) => change(e.target.value),
  });
}
export function head(title, note, ...tools) {
  document.title = title + ' · RKNN Bridge';
  return div('page-head', div('grow', h('h1', {}, title), note && txt(note)), div('row', ...tools));
}
export function panel(title, detail, body, ...actions) {
  return h(
    'section',
    { class: 'card' },
    div('section-head', div('grow', h('h2', {}, title), detail && txt(detail)), actions),
    body,
  );
}
let timer;
export function toast(message, bad = false) {
  clearTimeout(timer);
  $('toast').className = bad ? 'show error' : 'show';
  $('toast').textContent = message;
  timer = setTimeout(
    () => {
      $('toast').className = '';
    },
    bad ? 7500 : 3500,
  );
}
export function fail(e) {
  if ($('modal').open && $('dialogError')) $('dialogError').textContent = e.message;
  else toast(e.message || '操作未完成，请刷新后重试。', true);
}
export function modal(title, content, confirmLabel, onConfirm, destructive = false) {
  const d = $('modal');
  const accept =
    confirmLabel &&
    btn(
      confirmLabel,
      async () => {
        $('dialogError').textContent = '';
        if ((await onConfirm()) !== false) d.close();
      },
      destructive ? 'danger' : 'primary',
    );
  d.setAttribute('aria-labelledby', 'dialogTitle');
  d.replaceChildren(
    div(
      'section-head',
      h('h2', { id: 'dialogTitle' }, title),
      smallButton('close', '关闭', () => d.close()),
    ),
    content,
    h('p', { role: 'alert', id: 'dialogError' }),
    div(
      'row end',
      btn(confirmLabel ? '取消' : '知道了', () => d.close()),
      accept,
    ),
  );
  if (!d.open) d.showModal();
}
export function copy(text) {
  return smallButton('copy', '复制', async () => {
    try {
      await navigator.clipboard.writeText(text);
      toast('已复制');
    } catch {
      modal('请手动复制', h('textarea', { readonly: true, value: text }));
    }
  });
}
export const code = (text) => div('snippet', h('code', {}, text), copy(text));
export const base = '/api/studio/';
export async function api(path, body, file) {
  const options = { cache: 'no-store', headers: {} };
  if (body !== undefined || file) {
    options.method = 'POST';
    options.headers['X-RKNN-Session'] = app.home.session;
    options.headers['Content-Type'] = file ? 'application/octet-stream' : 'application/json';
    if (file) options.headers['X-File-Name'] = encodeURIComponent(file.name);
    options.body = file || JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(base + path, options);
  } catch {
    throw Error('工作台连接中断，请检查本机服务和文件大小，再刷新页面。');
  }
  const data = await res.json();
  if (!res.ok) throw Error(data.error || '请求失败，请刷新后重试。');
  return data;
}
export async function refresh() {
  const home = await api('home');
  app.home = home;
  window.dispatchEvent(new Event('catalog'));
  return home;
}
export function render(...children) {
  $('content').replaceChildren(...children.filter(Boolean));
}
export function asyncAction(fn) {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (error) {
      fail(error);
    }
  };
}
export function restoreDraft(id) {
  try {
    return JSON.parse(localStorage.getItem('studio-v1-' + app.home.workspace_id + id)) || {};
  } catch {
    return {};
  }
}
export function saveDraft(id, draft) {
  try {
    const key = 'studio-v1-' + app.home.workspace_id + id;
    if (!draft) localStorage.removeItem(key);
    else localStorage.setItem(key, JSON.stringify({ ...draft, labels: null, fixed: null }));
  } catch {
    /* In private mode the open tab still works. */
  }
}

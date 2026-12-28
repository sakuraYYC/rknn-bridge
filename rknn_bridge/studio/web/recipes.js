import { $, actions, api, app, btn, date, div, field, fold, go, h, modal, modes, span, tag, toast, txt } from './ui.js';
import { path, settings, useSettings } from './config.js';

const sorted = (obj) => Object.entries(obj || {}).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
const strategy = { sensitivity: '敏感度 · 可用时启用学习排序', sensitivity_only: '仅按敏感度', greedy: '贪心搜索' };
const counts = (v) => v.length + ' 个';
const matrix = (rows) => rows?.map((row) => row.join(', ')).join(' / ');
const parts = { calibration: '校准', validation: '验证', holdout: '留出' };

// A comparison uses effective settings, not the values of disabled controls.
// Compare identities and ordered lists in full even when only a few fit on screen.
function facts(action, c) {
  const tune = action === 'tune', media = c.media?.kind === 'image' ? c.media : null;
  const labelList = sorted(c.labels?.values);
  const shapes = sorted(c.shapes);
  const limits = sorted(c.rmse);
  const rows = new Map();
  function add(name, value, raw = value, primary = false) {
    if (value != null && value !== '') rows.set(name, { value, raw, primary });
  }
  add('操作', actions[action], action, true);
  add('目标芯片', c.target.toUpperCase(), c.target, true);
  add('量化', [modes[c.mode], c.dtype, c.algorithm, c.granularity].filter(Boolean).join(' · '),
    [c.mode, c.dtype, c.algorithm, c.granularity], true);
  add('验证 / 留出', c.validation + ' / ' + c.holdout, [c.validation, c.holdout], true);
  add('样本划分', c.fixed ? '冻结分组' : '自动 · 种子 ' + c.seed, c.fixed ? 'fixed' : c.seed, true);
  add('校准上限', c.mode === 'none' ? '无需校准' : c.limit || '剩余样本', c.limit, true);
  add('分类验收', c.labels ? c.labels.output + ' · 新增错例 ≤ ' + c.max_new_errors : '未启用',
    c.labels ? [c.labels.output, c.max_new_errors] : null, true);
  add('RMSE 上限', limits.map(([k, v]) => k + ' ≤ ' + v).join('，') || '未设置', limits, true);
  if (tune) add('编译预算', c.budget + ' 次', c.budget, true);
  add('动态尺寸', shapes.map(([k, v]) => k + ' · ' + v.join(' × ')).join('，'), shapes);
  add('均值', matrix(c.mean), c.mean);
  add('标准差', matrix(c.std), c.std);
  if (media) {
    add('图像输入', media.layout + ' · ' + media.color);
    add('缩放方式', media.mode === 'letterbox' ? '等比缩放 · 填充 ' + media.pad : '拉伸到目标尺寸');
    add('像素倍率', media.scale);
  }
  for (const [part, name] of Object.entries(parts))
    if (c.fixed) add(name + '清单', c.fixed[part].length + ' 份', c.fixed[part]);
  if (c.labels) add('样本标签', labelList.length + ' 份', labelList);
  if (tune) {
    add('搜索策略', strategy[c.strategy] || c.strategy);
    add('图适配', c.adapt ? '开启' : '关闭');
    add('模型大小上限', c.max_bytes == null ? '不限' : c.max_bytes + ' B');
    add('FP16 组数上限', c.max_fp16 ?? '不限');
  }
  for (const [key, label] of [['keep_layers', '保留高精度'], ['quantize_layers', '指定量化层'], ['groups', '候选分组']]) {
    const names = c[key] || [];
    if (names.length) add(label, counts(names) + ' · ' + names.slice(0, 3).join('，') + (names.length > 3 ? '…' : ''), names);
  }
  return rows;
}

function examples(project, name, before, after) {
  const perSample = name === '样本标签' || name.endsWith('清单');
  if (!perSample && !['保留高精度', '指定量化层', '候选分组'].includes(name)) return null;
  const a = new Map(), b = new Map();
  for (const [data, table] of [[before, a], [after, b]]) {
    (data || []).forEach((item, index) => {
      if (name === '样本标签') table.set(item[0], '类别 ' + item[1]);
      else table.set(item, '#' + (index + 1));
    });
  }
  const changed = [...new Set([...a.keys(), ...b.keys()])].filter((k) => a.get(k) !== b.get(k));
  if (!changed.length) return null;
  const names = new Map(project.samples.map((s) => [s.sha256, s.name]));
  return fold(name + ' · ' + changed.length + ' 处变化' + (changed.length > 8 ? '（前 8 处）' : ''),
    div('rb-samples', changed.slice(0, 8).map((key) => {
      const text = perSample ? (names.get(key) || '样本') + ' · ' + key.slice(0, 10) : key;
      return div('row between', span(text), span((a.get(key) ?? '—') + ' → ' + (b.get(key) ?? '—')));
    })));
}

function compare(project, current, saved, version) {
  const changed = [], primary = [], extra = [], details = [];
  const names = new Set([...saved.keys(), ...(current?.keys() || [])]);
  for (const label of names) {
    const left = current?.get(label), right = saved.get(label);
    const differs = current && JSON.stringify(left?.raw) !== JSON.stringify(right?.raw);
    const target = differs ? changed : left?.primary || right?.primary ? primary : extra;
    target.push(h('tr', { class: differs ? 'rb-diff' : '' },
      h('th', { scope: 'row' }, label), h('td', {}, left?.value ?? '—'), h('td', {}, right?.value ?? '—')));
    if (differs) details.push(examples(project, label, left?.raw, right?.raw));
  }
  const table = (lines) => h('table', { class: 'rb-compare' }, h('thead', {},
    h('tr', {}, ['设置', '当前草稿', 'V' + version].map((v) => h('th', { scope: 'col' }, v)))), h('tbody', {}, lines));
  const rest = changed.length ? [...primary, ...extra] : extra;
  return [
    current ? txt(changed.length ? changed.length + ' 项设置不同' : '当前启用的设置一致。', 'rb-feedback')
      : txt('当前草稿未填完整，仅显示已保存的设置。'),
    table(changed.length ? changed : primary),
    details,
    rest.length > 0 && fold((changed.length ? '其余相同设置' : '更多设置') + ' · ' + rest.length, table(rest)),
  ];
}

const compact = (row) => [row.target.toUpperCase(), modes[row.mode], actions[row.action]].join(' · ');

export async function recipeBook(project, draft) {
  const endpoint = 'projects/' + project.id + '/recipes';
  const dialog = $('modal');
  let book = await api(endpoint);
  if (app.project?.id !== project.id) return;
  const send = (op, body) => api(endpoint, { op, revision: project.revision, book: book.revision, ...body });

  function list(message) {
    const name = h('input', {
      maxlength: 48,
      value: draft.target.toUpperCase() + ' · ' + actions[draft.action],
      autocomplete: 'off',
      required: true,
    });
    const save = btn('保存当前配方', async () => {
      if (app.upload) throw Error('请等样本导入完成。');
      const config = settings(project, draft, draft.action);
      book = await send('save', { name: name.value, action: draft.action, config });
      if (name.isConnected) list('已保存 ' + book.entries[0].name);
    }, 'primary small');
    save.disabled = book.entries.length >= book.limit;
    const rows = book.entries.map((r) => {
      const load = btn('查看并载入', async () => {
        const saved = await send('load', { id: r.id });
        if (load.isConnected && dialog.open && app.project?.id === project.id) preview(r, saved);
      }, 'outline small');
      load.disabled = !r.compatible;
      const remove = btn('移除', () => {
        modal('移除这份配方？', div('stack',
          h('strong', {}, r.name + ' · V' + r.version),
          txt('只移除这份已保存的设置。当前草稿、任务记录和模型文件都会保留。'),
          btn('返回配方列表', () => list(), 'text-link'),
        ), '确认移除', async () => {
          book = await send('delete', { id: r.id, confirm: r.config_sha256 });
          if (dialog.open) list('已移除 ' + r.name);
          return false;
        }, true);
      }, 'text-link small');
      return div('rb-entry',
        div('rb-id', span('V' + r.version, 'rb-number'), h('strong', {}, r.name),
          !r.compatible && tag('数据已变化')),
        txt(compact(r), 'rb-sub'),
        div('rb-tools', span(date(r.created), 'rb-time'), remove, load),
      );
    });
    modal('项目配方', div('rb-book',
      txt('仅保存在本项目中，包含当前分组与验收标签。保存和载入都不会启动编译。'),
      div('rb-form', field('配方名称', name), save),
      message && h('p', { class: 'rb-feedback', role: 'status' }, message),
      div('row between', h('strong', {}, '已保存'), span(book.entries.length + ' / ' + book.limit, 'rb-time')),
      save.disabled && txt('配方已满，请先移除不再使用的版本。'),
      rows.length ? div('rb-entries', rows) : txt('保存后可以在这里查看各版本的差异和验收条件。', 'rb-empty'),
      book.entries.some((r) => !r.compatible) && txt('数据变化的版本保留记录，不能直接载入新样本。', 'hint'),
    ));
    name.focus({ preventScroll: true });
    name.select();
  }

  function preview(row, saved) {
    let current;
    try {
      current = facts(draft.action, settings(project, draft, draft.action));
    } catch {
      current = null;
    }
    const review = div('rb-book',
      div('rb-id', h('strong', {}, row.name), row.fixed && tag('固定清单'), row.labels && tag('含标签')),
      compare(project, current, facts(saved.action, saved.config), row.version),
      txt('载入会替换整个草稿，包括前处理、动态尺寸、分支选择和验收设置。'),
      btn('返回配方列表', () => list(), 'text-link'),
    );
    modal('核对配方', review, '载入到转换设置', async () => {
      // Check again in case another tab edited the project during review.
      const verified = await send('load', { id: row.id });
      if (!review.isConnected || !dialog.open || app.project?.id !== project.id) return false;
      await useSettings(verified);
      go(path(project, 'config'));
      toast('已载入 ' + row.name + '，请核对后运行。');
    });
  }

  list();
}

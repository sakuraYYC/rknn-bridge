import {
  h,
  div,
  span,
  btn,
  txt,
  select,
  panel,
  tag,
  grid,
  fold,
  modal,
  code,
  api,
  fmt,
  pct,
  note,
} from './ui.js';
import { drawImage, drawWave } from './samples.js';

const labels = { holdout: '留出集', validation: '验证集', calibration: '校准集' };
const statuses = {
  same: ['一致'],
  new: ['新增错例', 'bad'],
  rescued: ['纠正', 'ok'],
  changed: ['类别改变', 'warn'],
  float_wrong: ['浮点错例', 'warn'],
  float_ok: ['正确', 'ok'],
};
const votes = (r) =>
  r.prediction
    ? [
        r.prediction.candidate == null
          ? r.prediction.float
          : r.prediction.float + ' → ' + r.prediction.candidate,
        tag(...statuses[r.prediction.status]),
      ]
    : ['—', '—'];
function saveSplits(j, fixed) {
  const blob = new Blob([JSON.stringify(fixed, null, 2)], { type: 'application/json;charset=UTF-8' });
  const url = URL.createObjectURL(blob);
  h('a', { href: url, download: 'split-' + j.id.slice(0, 8) + '.json' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
async function showTensor(endpoint, part, row) {
  const v = await api(endpoint + '/' + part + '/' + row.number);
  if (v.tensor !== row.tensor) throw Error('张量指纹不一致，请刷新后重试。');
  const pred = row.prediction;
  const info = div(
    'stack',
    h('strong', {}, row.name || '项目中已无对应的源文件'),
    v.image ? div('trace-picture', drawImage(v.image, v.caption)) : drawWave(v),
    div(
      'row',
      tag(v.dtype),
      h('code', {}, v.shape.join(' × ')),
      txt('范围 ' + fmt(row.min) + ' 到 ' + fmt(row.max)),
    ),
    pred &&
      grid(
        ['真值', '浮点', '候选', '结果'],
        [[row.label, pred.float, pred.candidate ?? '—', tag(...statuses[pred.status])]],
      ),
    (row.peaks || []).map((pk) =>
      note('info', pk.name + ' 的最大单样本平方误差，约占该输出总量的 ' + pct(pk.share) + '。'),
    ),
    txt(
      '显示本次任务留存的实际输入张量，数值范围以 SDK 归一化前为准。文件名通过内容指纹匹配当前项目。',
      'hint',
    ),
    fold(
      '源文件与张量 SHA-256',
      div('stack', txt('原始文件'), code(row.source), txt('张量内容'), code(row.tensor)),
    ),
  );
  modal(labels[part] + ' · #' + row.number, info);
}
function browse(j, endpoint, record) {
  const { parts, fixed } = record;
  const names = Object.keys(labels).filter((k) => parts[k].length);
  const basic = j.action === 'baseline';
  const first = basic
    ? 'validation'
    : names.find((k) => parts[k].some((r) => r.prediction?.status === 'new')) || names[0];
  const content = div('stack'),
    table = div('stack');
  let part = first,
    filter = 'all',
    page = 0;
  const group = select(
    names.map((k) => [k, labels[k] + ' · ' + parts[k].length]),
    part,
    (value) => {
      part = value;
      filter = 'all';
      view.value = 'all';
      page = 0;
      draw();
    },
    { 'aria-label': '选择样本分组' },
  );
  const view = select(
    basic
      ? [
          ['all', '全部样本'],
          ['float_wrong', '浮点错例'],
        ]
      : [
          ['all', '全部样本'],
          ['peak', '误差峰值'],
          ['new', '新增错例'],
          ['rescued', '已纠正'],
          ['different', '类别变化'],
        ],
    filter,
    (value) => {
      filter = value;
      page = 0;
      draw();
    },
    { 'aria-label': '筛选判定' },
  );
  const search = h('input', {
    type: 'search',
    placeholder: '文件名、#编号或指纹',
    'aria-label': '搜索任务样本',
    oninput: () => {
      page = 0;
      draw();
    },
  });
  function draw() {
    const query = search.value.trim().toLowerCase();
    const matched = parts[part].filter((r) => {
      if (query.startsWith('#') && query !== '#' + r.number) return false;
      if (
        query &&
        !query.startsWith('#') &&
        ![r.name, r.source, r.tensor].some((s) => s?.toLowerCase().includes(query))
      )
        return false;
      if (filter === 'peak') return r.peaks?.length;
      if (filter === 'different') return r.prediction && r.prediction.status !== 'same';
      return filter === 'all' || r.prediction?.status === filter;
    });
    const pages = Math.max(1, Math.ceil(matched.length / 10));
    const rows = matched.slice(page * 10, page * 10 + 10);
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
    prev.disabled = page === 0;
    next.disabled = page === pages - 1;
    const hasPred = rows.some((r) => r.prediction);
    const headers = [
      '编号',
      '当前源文件',
      ...(hasPred ? ['真值', basic ? '浮点' : '浮点 → 候选', '判定'] : ['最小值', '最大值']),
      '',
    ];
    table.replaceChildren(
      matched.length
        ? grid(
            headers,
            rows.map((r) => [
              span('#' + r.number, 'mono'),
              div(
                'sample-name',
                span(r.name || '已移除'),
                h('code', { title: r.source }, r.source.slice(0, 12)),
                (r.peaks || []).map((pk) => tag(pk.name + ' 峰值 ' + pct(pk.share), 'info')),
              ),
              ...(hasPred ? [r.label, ...votes(r)] : [fmt(r.min), fmt(r.max)]),
              btn('看张量', () => showTensor(endpoint, part, r), 'text-link'),
            ]),
            'trace-table',
          )
        : txt('没有符合筛选条件的记录。'),
      div(
        'row between',
        txt('共 ' + matched.length + ' 条记录', 'hint'),
        pages > 1 && div('row', prev, span(page + 1 + ' / ' + pages), next),
      ),
    );
  }
  content.append(
    div('row controls trace-controls', group, view, search),
    table,
    div(
      'row between',
      txt('划分 JSON 只含源文件指纹和分组，可在样本页复用。', 'hint'),
      btn('导出固定划分', () => saveSplits(j, fixed), 'outline small', 'download'),
    ),
  );
  draw();
  return content;
}
export function trace(j) {
  const endpoint = 'jobs/' + j.id + '/trace';
  const area = div('stack');
  const launch = btn(
    '查看样本',
    async () => {
      const record = await api(endpoint);
      area.replaceChildren(browse(j, endpoint, record));
      launch.remove();
    },
    'outline small',
    'search',
  );
  return panel(
    '样本溯源',
    '每组编号从 1 开始。按内容追到原文件，查看当时的张量、错例和误差峰值。',
    area,
    launch,
  );
}

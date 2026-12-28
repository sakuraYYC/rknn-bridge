import {
  app,
  h,
  div,
  span,
  icon,
  btn,
  smallButton,
  txt,
  field,
  check,
  select,
  number,
  empty,
  panel,
  fmt,
  size,
  grid,
  tag,
  fold,
  note,
  modal,
  api,
  refresh,
  go,
  toast,
  asyncAction,
} from './ui.js';
import { path, settings, store } from './config.js';

const kinds = { image: '图像', audio: '音频', tensor: 'NPY 张量' };
const formats = '.jpg,.jpeg,.png,.bmp,.wav,.npy';
const notices = new Map();

function importArea(p, d) {
  const picker = h('input', {
    type: 'file',
    accept: formats,
    multiple: true,
    hidden: true,
    'aria-label': '选择样本文件',
  });
  const directory = h('input', {
    type: 'file',
    webkitdirectory: true,
    multiple: true,
    hidden: true,
    'aria-label': '选择样本文件夹',
  });
  const choose = (input) => {
    input.value = '';
    input.click();
  };
  const area = div(
    'upload-box',
    icon('upload', 24),
    div(
      'grow',
      h('h3', {}, '拖入文件或批量选择'),
      txt('图像、NPY、WAV 三选一。单个文件上限 ' + size(app.home.limits.sample) + '。'),
    ),
    div(
      'row',
      btn('选择文件', () => choose(picker), 'primary small'),
      btn('选择文件夹', () => choose(directory), 'outline small'),
    ),
    picker,
    directory,
  );
  const progress = div('upload-details');
  const show = () => {
    const n = notices.get(p.id);
    if (!n) return;
    const text =
      '新增 ' +
      n.added +
      ' · 重复 ' +
      n.duplicates +
      ' · 跳过 ' +
      n.skipped +
      ' · 失败 ' +
      n.errors.length +
      (n.left ? ' · 未处理 ' + n.left : '');
    progress.replaceChildren(
      div(
        'row between',
        span(text),
        smallButton('close', '关闭导入统计', () => {
          notices.delete(p.id);
          progress.replaceChildren();
        }),
      ),
    );
    if (n.errors.length)
      progress.append(
        fold(
          '查看失败样本',
          div(
            'scroll-list',
            n.errors.map((m) => txt(m, 'error-text')),
          ),
          true,
        ),
      );
  };
  show();
  const upload = asyncAction(async (files) => {
    if (!files.length) return;
    if (app.upload) throw Error('请等待上一次导入完成。');
    const n = { added: 0, duplicates: 0, skipped: 0, errors: [], left: files.length };
    const message = span('检查样本…');
    const track = h('progress', { max: files.length, value: 0, 'aria-label': '文件导入进度' });
    let stop = false;
    const cancel = btn(
      '停止导入',
      (_, b) => {
        stop = true;
        b.disabled = true;
      },
      'outline small',
      'end',
    );
    progress.replaceChildren(div('row between', message, cancel), track);
    app.upload = true;
    area.querySelectorAll('button').forEach((b) => {
      b.disabled = true;
    });
    try {
      for (const f of files) {
        if (stop) break;
        message.textContent = '正在导入 ' + (track.value + 1) + ' / ' + files.length + ' · ' + f.name;
        const suffix = f.name.slice(f.name.lastIndexOf('.')).toLowerCase();
        if (!formats.split(',').includes(suffix)) n.skipped++;
        else if (!f.size || f.size > app.home.limits.sample) n.errors.push(f.name + ' · 文件为空或过大');
        else if (n.added + p.samples.length >= app.home.limits.count) {
          n.errors.push('已达到项目样本数上限。');
          break;
        } else {
          try {
            const r = await api('projects/' + p.id + '/samples', null, f);
            if (r.added) n.added++;
            else n.duplicates++;
          } catch (e) {
            n.errors.push(f.name + ' · ' + e.message);
            if (/连接中断|有待处理|会话已变化|可用空间|项目.*不存在/.test(e.message)) stop = true;
          }
        }
        track.value++;
        n.left--;
      }
      notices.set(p.id, n);
      if (n.added && d.labels) {
        d.labels = null;
        d.requiresLabels = true;
        store(p, d);
      }
      if (n.added && d.fixed) {
        d.fixed = null;
        d.requiresFixed = true;
        store(p, d);
      }
      await refresh();
      if (app.route[1] === p.id) go(path(p, 'data'));
      else toast('导入结束，新增 ' + n.added + ' 个样本。', n.errors.length > 0);
    } finally {
      app.upload = false;
      area.querySelectorAll('button').forEach((b) => {
        b.disabled = false;
      });
      show();
    }
  });
  picker.onchange = (e) => upload([...e.target.files]);
  directory.onchange = picker.onchange;
  area.ondragover = (e) => {
    e.preventDefault();
    area.classList.add('dragging');
  };
  area.ondragleave = (e) => {
    if (!area.contains(e.relatedTarget)) area.classList.remove('dragging');
  };
  area.ondrop = (e) => {
    e.preventDefault();
    area.classList.remove('dragging');
    upload([...e.dataTransfer.files]);
  };
  return div('stack', area, progress);
}
export function drawImage(bitmap, caption) {
  const canvas = h('canvas', { width: bitmap.width, height: bitmap.height, 'aria-label': caption });
  const pixels = Uint8ClampedArray.from(atob(bitmap.rgba), (s) => s.charCodeAt(0));
  canvas.getContext('2d').putImageData(new ImageData(pixels, bitmap.width, bitmap.height), 0, 0);
  return div('frame', div('frame-image', canvas), span(caption, 'hint'));
}
export function drawWave(r) {
  const width = 600,
    height = 164;
  const canvas = h('canvas', { width, height, 'aria-label': '按张量顺序分段的数值范围' });
  const ctx = canvas.getContext('2d'),
    step = width / r.envelope.length;
  const scale = (v) => height - 4 - ((height - 8) * (v - r.min)) / (r.max - r.min || 1);
  ctx.fillStyle = '#f0f6f2';
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = '#9fbdae';
  ctx.fillRect(0, scale(0), width, 1);
  ctx.fillStyle = '#1d754f';
  r.envelope.forEach(([low, high], i) =>
    ctx.fillRect(i * step, scale(high), Math.max(1, step), Math.max(2, scale(low) - scale(high))),
  );
  return div('wave', canvas, txt('从左到右为张量展开后的数值范围，每段显示最小值至最大值。', 'hint'));
}
async function preview(p, d, row) {
  const c = settings(
    p,
    {
      ...d,
      mode: 'ptq',
      limit: 0,
      validation: 0,
      holdout: 0,
      mean: '',
      std: '',
      seed: 0,
      fixed: null,
      requiresFixed: false,
      labels: null,
      requiresLabels: false,
    },
    'plan',
  );
  const r = await api('projects/' + p.id + '/preview', {
    id: row.id,
    target: c.target,
    shapes: c.shapes,
    media: c.media,
    revision: p.revision,
  });
  const t = r.transform;
  const body = div(
    'stack',
    txt(row.name),
    r.source
      ? div(
          'preview-pair',
          drawImage(r.source, '原图 · ' + t.source_wh.join(' × ')),
          drawImage(r.prepared, '变换后 · ' + c.media.color),
        )
      : drawWave(r),
    div(
      'row between',
      h('code', {}, r.shape.join(' × ')),
      tag(r.dtype),
      span('范围  ' + fmt(r.min) + ' — ' + fmt(r.max)),
    ),
    r.channels &&
      grid(
        ['通道顺序', '最小值', '最大值'],
        r.channels.map((ch) => [ch.name, fmt(ch.min), fmt(ch.max)]),
      ),
    r.source &&
      txt(
        '缩放到 ' +
          t.scaled_wh.join(' × ') +
          '，补边（左、上、右、下）为 ' +
          t.padding_ltrb.join('、') +
          ' 像素。',
      ),
    txt('使用当前样本转换设置，显示 SDK 归一化之前的实际输入。预览不会加入数据集或消耗编译预算。', 'hint'),
  );
  modal('单样本预览', body);
}
function mediaBlock(p, d, update) {
  const kind = p.samples[0]?.kind;
  if (!kind) return null;
  const quick = btn('预览首个样本', () => preview(p, d, p.samples[0]), 'outline small', 'play');
  if (kind !== 'image')
    return panel(
      '输入转换',
      null,
      txt(
        kind === 'tensor'
          ? '逐个核对张量的形状、类型和有限值，不额外改变通道和尺度。'
          : '读取 16 kHz 单声道 PCM16 WAV 的首秒，按帧能量示例的输入形状转换。其他语音模型请先生成对应的 NPY 特征。',
      ),
      quick,
    );
  const port = p.info.inputs[0],
    m = d.media;
  const change = (key, v, redraw = false) => {
    m[key] = v;
    store(p, d);
    if (redraw) update();
  };
  return panel(
    '图像预处理',
    '请按训练时的顺序设置。预览和生成数据集使用同一段转换代码。',
    div(
      'stack',
      div(
        'fields',
        field(
          '输入布局',
          select([['', '请确认布局'], 'NCHW', 'NHWC'], m.layout, (v) => change('layout', v), {
            disabled: port.layout !== 'unknown',
          }),
        ),
        field(
          '颜色顺序',
          select(['RGB', 'BGR', ['L', '灰度 L']], m.color, (v) => change('color', v)),
        ),
        field(
          '像素倍率',
          select(
            [
              ['1', '原始 0–255'],
              [String(1 / 255), '除以 255'],
            ],
            m.scale,
            (v) => change('scale', Number(v)),
            { disabled: port.dtype !== 'float32' },
          ),
        ),
      ),
      div(
        'fields',
        field(
          '尺寸处理',
          select(
            [
              ['letterbox', '等比缩放后补边'],
              ['stretch', '拉伸到目标尺寸'],
              ['exact', '仅接受原始尺寸一致'],
            ],
            m.mode,
            (v) => change('mode', v, true),
          ),
        ),
        m.mode === 'letterbox' &&
          field(
            '填充值',
            number(m.pad, (v) => change('pad', v), 0, 255),
          ),
      ),
    ),
    quick,
  );
}
export function splitCounts(p, d) {
  if (d.fixed) {
    const c = d.mode === 'none' ? 0 : d.fixed.calibration.length;
    return {
      n: p.samples.length,
      c,
      v: d.fixed.validation.length,
      h: d.fixed.holdout.length,
      short: d.mode !== 'none' && !c ? 1 : 0,
    };
  }
  const n = p.samples.length,
    v = Number(d.validation) || 0,
    h = Number(d.holdout) || 0;
  const c = d.mode === 'none' ? 0 : Number(d.limit) || Math.max(0, n - v - h);
  return { n, c, v, h, short: v + h + Math.max(c, d.mode === 'none' ? 0 : 1) - n };
}
function partition(p, d, onChange, update) {
  const summary = div('split-summary');
  const paint = () => {
    const { n, c, v, h: held, short } = splitCounts(p, d);
    summary.replaceChildren(
      ...[
        ['校准', c],
        ['验证', v],
        ['留出', held],
        ['未使用', Math.max(0, n - c - v - held)],
      ].map(([label, count]) =>
        div(
          'split-item',
          div('row between', span(label), h('strong', {}, count)),
          h('progress', { value: Math.max(count, 0), max: n || 1, 'aria-label': label }),
        ),
      ),
    );
    if (short > 0) summary.append(txt('至少还需 ' + short + ' 份不同样本。', 'error-text full-row'));
    onChange();
  };
  const control = (key, label, max, hint) =>
    field(
      label,
      number(
        d[key],
        (v) => {
          d[key] = v;
          store(p, d);
          paint();
        },
        0,
        max,
      ),
      hint,
    );
  paint();
  return panel(
    '划分数据',
    d.fixed
      ? '已锁定每组行序，未列出的样本不参与本次任务。'
      : '按种子和文件内容排序。执行时再次按张量去重，实际数量以任务结果为准。',
    div(
      'stack',
      !d.requiresFixed &&
        div(
          'fields',
          d.mode !== 'none' && control('limit', '校准数量', 2048, '0 表示使用剩余样本'),
          control('validation', '验证数量', 2048, '用于评估和选优'),
          control('holdout', '留出数量', 2048, '只用于独立复核'),
          control('seed', '拆分种子', 4294967295, '相同输入可复现'),
        ),
      summary,
      p.samples.length > 0 && splitFile(p, d, update),
    ),
  );
}
async function readManifest(p, d, file, kind) {
  if (!file.size || file.size > 2 * 1024 * 1024) throw Error('请使用非空且不超过 2 MiB 的清单。');
  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
  } catch {
    throw Error('清单需要使用 UTF-8 编码。');
  }
  return api('projects/' + p.id + '/match', { revision: p.revision, kind, text, fixed: d.fixed });
}
function splitFile(p, d, update) {
  const file = h('input', {
    type: 'file',
    accept: '.csv,.json,.txt',
    hidden: true,
    'aria-label': '选择固定划分清单',
  });
  file.onchange = asyncAction(async () => {
    if (!file.files[0]) return;
    const assigned = await readManifest(p, d, file.files[0], 'split');
    d.fixed = assigned.fixed;
    d.requiresFixed = true;
    if (assigned.values) {
      d.labels = { values: assigned.values };
      d.requiresLabels = true;
    }
    update();
    toast('已按文件内的行序锁定样本。');
  });
  const clear = () => {
    d.fixed = null;
    d.requiresFixed = false;
    if (d.labels && Object.keys(d.labels.values).length !== p.samples.length) {
      d.labels = null;
      d.requiresLabels = true;
    }
    update();
  };
  return fold(
    '按清单指定分组' + (d.requiresFixed ? ' · 已启用' : ''),
    div(
      'stack',
      txt('支持 UTF-8 CSV，依次填写文件名或 SHA-256、分组和可选类别。按清单行序编号，同一张量不能重复。'),
      h('pre', { class: 'log' }, 'source,split,label\ntrain.png,校准,\nval.png,验证,3\ntest.png,留出,5'),
      txt('也可使用历史任务中导出的划分 JSON。若有分类标签，至少覆盖全部验证及留出样本。', 'hint'),
      d.fixed &&
        d.mode === 'none' &&
        d.fixed.calibration.length > 0 &&
        note('info', '未启用量化，跳过固定清单中的校准样本。'),
      d.requiresFixed &&
        !d.fixed &&
        note('warn', '样本已变化或页面已重新打开，请重新载入清单。也可在任务记录中载入原设置。'),
      div(
        'row',
        file,
        btn(
          '载入固定清单',
          () => {
            file.value = '';
            file.click();
          },
          'outline small',
          'upload',
        ),
        d.requiresFixed && btn('恢复自动划分', clear, 'ghost small', 'close'),
      ),
    ),
    d.requiresFixed,
  );
}
function labels(p, d, update) {
  const files = h('input', {
    type: 'file',
    accept: '.csv,.json,.txt',
    hidden: true,
    'aria-label': '选择分类标注',
  });
  files.onchange = asyncAction(async () => {
    const file = files.files[0];
    if (!file) return;
    const { values } = await readManifest(p, d, file, 'labels');
    d.labels = { values };
    d.requiresLabels = true;
    update();
    toast('已匹配 ' + Object.keys(values).length + ' 条分类标注。');
  });
  return fold(
    '分类标签与新增错例验收' + (d.requiresLabels ? ' · 已启用' : ''),
    div(
      'stack',
      txt(
        '仅适用于每样本一个类别向量的输出。上传 UTF-8 CSV（无表头，文件名,类别编号）或 JSON 对象，类别从 0 开始。重名可使用 SHA-256。',
      ),
      field(
        '分类输出',
        select(
          p.info.outputs.map((o) => o.name),
          d.output,
          (v) => {
            d.output = v;
            store(p, d);
          },
        ),
      ),
      files,
      div(
        'row',
        btn(
          '载入标签',
          () => {
            files.value = '';
            files.click();
          },
          'outline small',
          'upload',
        ),
        d.labels && tag('已匹配 ' + Object.keys(d.labels.values).length + ' 份', 'ok'),
        d.requiresLabels &&
          btn(
            '取消标签验收',
            () => {
              d.labels = null;
              d.requiresLabels = false;
              store(p, d);
              update();
            },
            'ghost small',
            'close',
          ),
      ),
      d.requiresLabels && !d.labels && note('warn', '样本已变更或页面已重新打开，请重新载入标签。'),
      txt('标签随已保存的项目配方或任务保留，不写入浏览器草稿。', 'hint'),
    ),
    d.requiresLabels,
  );
}
function inventory(p, d) {
  const list = div('sample-table'),
    selected = new Set();
  let page = 0;
  const search = h('input', {
    type: 'search',
    placeholder: '按文件名筛选',
    'aria-label': '按文件名筛选样本',
  });
  const remove = btn(
    '移除所选',
    () => {
      modal(
        '移除 ' + selected.size + ' 份源样本',
        txt('项目中的这些原文件会被移除，历史任务与其已生成的张量缓存仍然保留。'),
        '确认移除',
        async () => {
          await api('projects/' + p.id + '/edit', {
            action: 'remove',
            revision: p.revision,
            ids: [...selected],
          });
          if (d.labels) {
            d.labels = null;
            d.requiresLabels = true;
          }
          if (d.fixed) {
            d.fixed = null;
            d.requiresFixed = true;
          }
          notices.delete(p.id);
          store(p, d);
          await refresh();
          go(path(p, 'data'));
        },
        true,
      );
    },
    'outline small',
    'trash',
  );
  function draw() {
    const matched = p.samples.filter((x) => x.name.toLowerCase().includes(search.value.toLowerCase().trim()));
    const pages = Math.max(1, Math.ceil(matched.length / 12));
    page = Math.min(page, pages - 1);
    const rows = matched.slice(page * 12, page * 12 + 12);
    const counter = span('', 'hint'),
      toggle = h('input', { type: 'checkbox', 'aria-label': '全选本页', disabled: !rows.length });
    const sync = () => {
      counter.textContent = '已选 ' + selected.size + ' / ' + p.samples.length;
      remove.disabled = !selected.size;
      toggle.checked = rows.length > 0 && rows.every((x) => selected.has(x.id));
      toggle.indeterminate = !toggle.checked && rows.some((x) => selected.has(x.id));
    };
    toggle.onchange = () => {
      rows.forEach((x) => (toggle.checked ? selected.add(x.id) : selected.delete(x.id)));
      draw();
    };
    const table = grid(
      [toggle, '文件', '尺寸与类型', '大小', '操作'],
      rows.map((x) => [
        h('input', {
          type: 'checkbox',
          checked: selected.has(x.id),
          'aria-label': '选择 ' + x.name,
          onchange: (e) => {
            if (e.target.checked) selected.add(x.id);
            else selected.delete(x.id);
            sync();
          },
        }),
        div('sample-name', span(x.name), h('code', { title: x.sha256 }, x.sha256.slice(0, 12))),
        x.detail,
        size(x.bytes),
        btn('预览', () => preview(p, d, x), 'text-link'),
      ]),
    );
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
    sync();
    list.replaceChildren(
      table,
      div('row between', counter, div('row', prev, span(page + 1 + ' / ' + pages), next)),
    );
  }
  search.oninput = () => {
    page = 0;
    draw();
  };
  draw();
  return panel('样本清单', null, list, div('row controls', search, remove));
}
export function samples(p, d, update, summary) {
  if (p.info.inputs.length !== 1)
    return empty(
      'layers',
      '多输入模型',
      '网页当前支持多输入模型的检查与非量化编译。多输入校准请用 CLI 的 --dataset 多列清单。',
    );
  const n = p.samples.length;
  return div(
    'stack',
    panel(
      '校准与评估样本',
      '支持 JPG、PNG、BMP、单个 NPY 张量和 PCM16 WAV。相同内容只保留一份。',
      div(
        'stack',
        importArea(p, d),
        n > 0 &&
          div(
            'chips',
            p.distribution.top.map(([name, count]) => tag(name + ' · ' + count + ' 份')),
            p.distribution.kinds > 6 && tag('另有 ' + (p.distribution.kinds - 6) + ' 种规格'),
          ),
      ),
      n > 0 && tag(kinds[p.samples[0].kind] + ' · ' + n + ' 份', 'ok'),
    ),
    mediaBlock(p, d, update),
    partition(p, d, summary, update),
    n > 0 && div('card', labels(p, d, update)),
    n > 0 && inventory(p, d),
  );
}

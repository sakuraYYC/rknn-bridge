import { browserPins, createWorkspace } from './workspace.js';
import { maintenancePage } from './maintenance.js';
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
  head,
  metric,
  empty,
  panel,
  field,
  select,
  note,
  code,
  tag,
  badge,
  date,
  size,
  toast,
  modal,
  api,
  refresh,
  fail,
  asyncAction,
  go,
  render,
  active,
  saveDraft,
} from './ui.js';
import { projectPage } from './project.js';
import { jobsPage, tick, detailPage, comparePage } from './results.js';
import { showcase, spatial } from './showcase.js';
import { schedules } from './fleet.js';
import { learning } from './learning.js';
import { diagnosticsPage } from './diagnostics.js';

const labels = {
  home: '模型项目',
  jobs: '任务记录',
  environment: '运行环境',
  diagnostics: '诊断评测',
  archive: '已归档',
  help: '使用指南',
  showcase: '实机回放',
  schedules: '同芯调度',
  learning: '量化学习',
};
const workspace = createWorkspace({
  closeDrawer: () => drawer(false),
  groups: [
    {
      title: '实验与分析',
      glyph: 'precision',
      items: [
        ['records/mnist', '实验库', 'book', '复查历史记录与错例', 'MNIST', '/lab#records/mnist'],
        ['sweep', '精度实验', 'precision', '比较混合精度方案', '分支 搜索', '/lab#sweep'],
        ['report', '量化报告', 'report', '检查误差和模型大小', '对比 RMSE', '/lab#report'],
        ['audio', '音频对比', 'audio', '比较录音与处理结果', '声音 WAV', '/lab#audio'],
      ],
    },
    {
      title: '部署与评测',
      glyph: 'chip',
      items: [
        ['showcase', labels.showcase, 'play', '试算 RK3588 时延预算', '延迟 P95 性能'],
        ['schedules', labels.schedules, 'layers', '比较多模型的排队时间', 'NPU 核心'],
        ['diagnostics', labels.diagnostics, 'check', '复查问答和证据', 'AI Ollama vLLM'],
        ['records/qwen-confirmation', '语言模型验收', 'spark', '核对困惑度和词元一致率',
          'RKLLM PPL 量化', '/lab#records/qwen-confirmation'],
      ],
    },
  ],
});
workspace.restore(browserPins());
const mainRows = [
  ['home', labels.home, 'home'],
  ['jobs', labels.jobs, 'tasks'],
  ['learning', labels.learning, 'spark'],
];
const bottomRows = [
  ['archive', labels.archive, 'archive'],
  ['help', labels.help, 'help'],
  ['environment', labels.environment, 'sliders'],
];
let query = '',
  archiveQuery = '',
  order = 'time',
  reloading = false;

const narrow = matchMedia('(max-width: 940px)');
function drawer(open) {
  const visible = narrow.matches && open;
  const side = $('side');
  const hadFocus = side.contains(document.activeElement);
  document.body.classList.toggle('drawer', visible);
  document.querySelector('.surface').inert = visible;
  side.inert = narrow.matches && !visible;
  $('scrim').hidden = !visible;
  $('menu')?.setAttribute('aria-expanded', String(visible));
  if (visible) (side.querySelector('[aria-current=page]') || side.querySelector('a')).focus();
  else if (narrow.matches && hadFocus) $('menu')?.focus({ preventScroll: true });
}
narrow.addEventListener('change', () => drawer(false));
function pickModel() {
  if (app.upload) return;
  $('modelFile').value = '';
  $('modelFile').click();
}
function sidebar() {
  if (!app.home) return;
  const current = { project: 'home', compare: 'jobs' }[app.route[0]] || app.route[0];
  const status = app.doctor;
  const ready = status && Object.values(status.images).some((v) => v.ready);
  const dot = span('', 'dot ' + (ready ? 'live' : status ? 'off' : 'checking'));
  dot.title = status ? (ready ? '编译环境可用' : '编译环境待准备') : '正在检查 Docker';
  workspace.mount({
    current,
    primary: mainRows,
    bottom: bottomRows,
    menu: smallButton('close', '关闭导航', () => drawer(false)),
    brand: h('a', { class: 'brand', href: '#home', 'aria-label': 'RKNN Bridge · 模型项目' },
      h('img', { src: '/mark.svg', alt: '', width: 34, height: 34 }),
      div('brand-letter', h('strong', {}, 'RKNN Bridge'), span('STUDIO', 'brand-sub'))),
    counts: { jobs: app.home.jobs.filter(active).length, archive: app.home.archive.length },
    extra: { environment: dot },
    version: div('side-version', span('开源引擎'), span('v' + app.home.version, 'mono')),
  });
}
function header() {
  const [page] = app.route;
  const menu = smallButton('menu', '打开导航', () => drawer(true));
  menu.id = 'menu';
  menu.setAttribute('aria-controls', 'side');
  menu.setAttribute('aria-expanded', 'false');
  const title =
    page === 'project'
      ? app.project?.name || '项目详情'
      : page === 'compare'
        ? '任务对照'
        : page === 'jobs' && app.route[1]
          ? '任务详情'
          : labels[page] || labels.home;
  menu.setAttribute('aria-controls', 'side');
  const prev = page === 'jobs' || page === 'compare' ? 'jobs' : 'home';
  $('bar').replaceChildren(
    menu,
    div(
      'crumbs',
      link(
        '#' + prev,
        prev === 'jobs' && app.route[1] ? '任务记录' : '本地工作区',
        'quiet',
        prev === 'jobs' && app.route[1] ? 'tasks' : 'drive',
      ),
      icon('right', 14),
      span(title, 'crop'),
    ),
    div(
      'row',
      h(
        'button',
        { type: 'button', class: 'quick-search', onclick: searchModal, title: '搜索项目和工具 (Ctrl + K)', 'aria-label': '搜索项目和工具' },
        icon('search', 15),
        span('搜索项目和工具'),
        h('kbd', {}, 'Ctrl K'),
      ),
      buttonRefresh(),
      span('仅本机', 'privacy'),
      icon('lock', 15),
    ),
  );
}
function buttonRefresh() {
  return smallButton('refresh', '刷新数据', async () => {
    await refresh();
    await checkEnvironment();
    await route();
    toast('已刷新本机项目和环境');
  });
}
function searchModal() {
  const list = div('search-results');
  const input = h('input', {
    type: 'search',
    placeholder: '项目名称、模型指纹或工具用途',
    autofocus: true,
    'aria-label': '搜索项目和工具',
  });
  function draw() {
    const matches = filterProjects(app.home.projects, input.value);
    const tools = workspace.find(input.value);
    const links = [...mainRows, ...bottomRows].filter(([key, label]) =>
      (key + ' ' + label).includes(input.value.trim().toLowerCase()));
    list.replaceChildren();
    if (matches.length) {
      list.append(span('模型项目', 'hint'));
      for (const item of matches.slice(0, 40)) {
        list.append(link('#project/' + item.id, item.name, 'link-row', 'box'));
      }
    }
    if (tools.length || links.length) {
      list.append(span('工具与页面', 'hint'));
      for (const { href, label, glyph } of tools) list.append(link(href, label, 'link-row', glyph));
      for (const [key, label, glyph] of links) list.append(link('#' + key, label, 'link-row', glyph));
    }
    if (!list.childElementCount) list.append(txt('没有匹配的项目或工具。'));
  }
  list.onclick = (event) => { if (event.target.closest('a')) $('modal').close(); };
  input.oninput = draw;
  input.onkeydown = (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === 'Enter') list.querySelector('a')?.click();
    if (e.key === 'ArrowDown') { e.preventDefault(); list.querySelector('a')?.focus(); }
  };
  draw();
  modal('搜索项目和工具', div('stack', input, list));
  input.focus();
}
async function checkEnvironment() {
  if (reloading) return;
  reloading = true;
  try {
    app.doctor = await api('doctor', {});
    sidebar();
    document.dispatchEvent(new Event('engine'));
    if (app.route[0] === 'environment') environment();
  } catch (e) {
    fail(e);
  } finally {
    reloading = false;
  }
}
function handleData(file) {
  if (!file || app.upload) return;
  if (!file.name.toLowerCase().endsWith('.onnx')) return toast('请选择单文件 .onnx 模型。', true);
  if (!file.size || file.size > app.home.limits.model)
    return toast('模型应大于 0 且不超过 ' + size(app.home.limits.model) + '。', true);
  return create(file);
}
async function create(file, kind = 'image') {
  if (app.upload) return;
  const revision = app.revision;
  app.upload = true;
  const message = file ? '正在读取模型并计算 SHA-256…' : '正在本机生成模型与样本…';
  const box = div('upload-status', span('', 'spinner'), message);
  box.setAttribute('role', 'status');
  $('content').prepend(box);
  try {
    const item = file ? await api('models', null, file) : await api('demo', { kind });
    try {
      await refresh();
    } catch {
      toast('模型已保存，项目列表刷新失败。请刷新页面查看，无需重新导入。', true);
      return;
    }
    if (revision === app.revision) {
      query = '';
      go('project/' + item.id);
    }
    toast(
      file ? '已导入模型，原文件保持不变。' : '示例项目已就绪，包含 ' + item.samples + ' 份本地生成的样本。',
    );
  } catch (e) {
    if (revision !== app.revision) {
      toast('未能创建项目。' + e.message, true);
      return;
    }
    if (!file) {
      modal('未能创建示例项目', txt(e.message, 'error-text'));
      return;
    }
    modal(
      '导入未完成',
      div(
        'stack',
        txt(e.message, 'error-text'),
        txt('请使用包含权重和输入输出声明的单文件 ONNX。'),
      ),
      '重新选择',
      () => {
        pickModel();
      },
    );
  } finally {
    app.upload = false;
    box.remove();
  }
}
function dropZone() {
  const box = div(
    'dropzone' + (app.home.projects.length ? '' : ' wb-hero'),
    div('tile', icon('upload', 19)),
    div(
      'drop-copy',
      h('h2', {}, '导入 ONNX 模型'),
      txt('拖入包含权重的可信 ONNX 文件，最大 ' + size(app.home.limits.model) + '。'),
    ),
    div(
      'row drop-actions',
      btn('选择模型', pickModel, 'primary', 'upload'),
      btn('创建图像示例', () => create(null), 'outline', 'play'),
    ),
  );
  box.ondragover = (e) => {
    e.preventDefault();
    box.classList.add('dragging');
  };
  box.ondragleave = (e) => {
    if (!box.contains(e.relatedTarget)) box.classList.remove('dragging');
  };
  box.ondrop = (e) => {
    e.preventDefault();
    box.classList.remove('dragging');
    if (e.dataTransfer.files.length !== 1) return toast('每次请选择一个模型。', true);
    handleData(e.dataTransfer.files[0]);
  };
  return box;
}
function filterProjects(rows, text) {
  const q = text.trim().toLowerCase();
  return rows.filter((p) => p.name.toLowerCase().includes(q) || p.model_sha256.startsWith(q));
}
function editProject(p, action) {
  const rename = action === 'rename',
    purge = action === 'purge',
    archive = action === 'archive';
  const title = { rename: '重命名项目', archive: '归档项目', restore: '恢复项目', purge: '永久删除项目' }[
    action
  ];
  const body = div('stack');
  const input = h('input', {
    value: rename ? p.name : '',
    autofocus: true,
    maxlength: 150,
    placeholder: purge ? p.name : '项目名称',
  });
  if (rename) body.append(h('label', { class: 'field' }, '项目名称', input));
  else if (purge)
    body.append(
      txt('将永久移除模型、上传样本、缓存与所有任务产物。此操作无法撤销。', 'error-text'),
      txt('多模型调度日志独立保存，可能含模型首次输出。如需清理，请到「同芯调度」删除关联计划。'),
      h('label', { class: 'field' }, '请输入「' + p.name + '」确认', input),
    );
  else
    body.append(
      txt(
        '「' +
          p.name +
          '」' +
          (archive
            ? '会移入归档，文件和任务均保留，可从「已归档」恢复。'
            : '将回到工作区，恢复此前的任务和文件。'),
      ),
    );
  modal(
    title,
    body,
    title,
    async () => {
      await api('projects/' + p.id + '/edit', {
        action,
        revision: p.revision,
        name: input.value,
        confirm: input.value,
      });
      if (purge) saveDraft(p.id, null);
      await refresh();
      if (archive) go('home');
      else if (action === 'restore') go('project/' + p.id);
      else await route();
      toast('操作已完成');
    },
    purge,
  );
}
function projectRow(p, archived) {
  const job = app.home.jobs.find((j) => j.project === p.id);
  const main = div(
    'project-main',
    div('tile mini', icon('box', 21)),
    div(
      'min0',
      h('strong', { class: 'crop', title: p.name }, p.name),
      span(p.nodes + ' 个节点 · ' + p.ports[0] + ' 输入 / ' + p.ports[1] + ' 输出', 'hint'),
    ),
  );
  const cells = [
    main,
    span(size(p.bytes), 'row-size'),
    span(p.samples + ' 份', 'row-count'),
    archived ? tag('已归档') : h('span', { 'data-last-job': p.id }, job ? badge(job) : tag('未运行')),
    span(date(p.changed), 'row-time'),
  ];
  return div(
    'project-row',
    archived ? div('p-columns', cells) : h('a', { href: '#project/' + p.id, class: 'p-columns' }, cells),
    div(
      'row tight',
      archived
        ? [
            smallButton('refresh', '恢复 ' + p.name, () => editProject(p, 'restore')),
            smallButton('trash', '永久删除 ' + p.name, () => editProject(p, 'purge')),
          ]
        : [
            smallButton('edit', '重命名 ' + p.name, () => editProject(p, 'rename')),
            smallButton('archive', '归档 ' + p.name, () => editProject(p, 'archive')),
          ],
    ),
  );
}
function gallery() {
  const card = (name, heading, desc, label, act) =>
    h(
      'button',
      { class: 'example', type: 'button', onclick: act },
      div('row between', div('tile', icon(name, 21)), icon('open', 18)),
      h('h3', {}, heading),
      txt(desc),
      span(label, 'hint'),
    );
  return div(
    'examples',
    card('image', '图像双分支', '比较亮度和边缘输出的混合精度误差。', '生成模型和 32 张图像', () =>
      create(null),
    ),
    card('audio', '音频帧能量', '从 PCM16 音频生成张量，检查输入和量化误差。', '生成模型和 8 段音频', () =>
      create(null, 'audio'),
    ),
    card(
      'precision',
      '手写数字错例',
      '复查 10,000 张图的板端分类结果，定位新增错误。',
      '打开只读实验库',
      () => location.assign('/lab#records/mnist'),
    ),
    card('chip', 'RK3588 实机回放', '调整时延预算，查看 768 次实测的超时次数。', '无需开发板或 Docker', () =>
      go('showcase'),
    ),
  );
}
function home(archived = false) {
  const rows = archived ? app.home.archive : app.home.projects;
  const area = div('list-holder'),
    search = h('input', { type: 'search', value: archived ? archiveQuery : query, placeholder: '筛选项目', 'aria-label': '筛选项目' });
  const sort = h(
    'select',
    { 'aria-label': '排序', value: order },
    h('option', { value: 'time' }, '最近修改'),
    h('option', { value: 'name' }, '按名称'),
    h('option', { value: 'bytes' }, '模型大小'),
  );
  const draw = () => {
    const items = filterProjects(rows, search.value);
    if (order === 'bytes') items.sort((a, b) => b.bytes - a.bytes);
    if (order === 'name') items.sort((a, b) => a.name.localeCompare(b.name, 'zh-CN'));
    area.replaceChildren();
    if (!items.length) area.append(empty('search', '没有匹配的项目', '请更换名称或模型指纹后重试。'));
    else
      area.append(
        div(
          'card flat',
          div(
            'project-header',
            div('p-columns', ...['模型', '文件大小', '样本', '最近任务', '修改时间'].map((v) => span(v))),
            span('操作'),
          ),
          items.map((p) => projectRow(p, archived)),
        ),
      );
  };
  search.oninput = () => {
    if (archived) archiveQuery = search.value;
    else query = search.value;
    draw();
  };
  sort.onchange = () => {
    order = sort.value;
    draw();
  };
  draw();
  const list = rows.length
    ? div(
        'stack',
        div(
          'section-head',
          h('h2', {}, archived ? '已归档' : '项目列表', span(rows.length, 'count')),
          div('row controls', search, sort),
        ),
        area,
      )
    : archived
      ? empty('archive', '归档为空', '已归档的项目可在此恢复。')
      : null;
  render(
    head(
      archived ? '已归档' : '模型项目',
      archived
        ? '归档保留数据。永久删除才会释放磁盘空间。'
        : null,
      !archived && btn('全部工具', workspace.directory, 'outline small', 'menu'),
    ),
    app.home.unreadable > 0 &&
      link('#environment/workspace', '有 ' + app.home.unreadable + ' 条记录无法读取，检查工作区', 'error-text'),
    !archived && dropZone(),
    list,
    !archived &&
      h(
        'details',
        { class: 'project-examples', open: !rows.length },
        h('summary', {}, '示例与实机记录'),
        gallery(),
        link('#showcase/spatial', '512 × 512 大张量性能复测', 'text-link', 'precision'),
      ),
  );
}
const command = (args) => (app.home.portable ? '.\\rknn-bridge.exe ' : 'rknn-bridge ') + args;
function assistantControls() {
  const active = div('row'),
    box = div('stack'),
    message = h('div', { 'aria-live': 'polite' });
  async function activate(model) {
    const choice = { name: model?.name || '', digest: model?.digest || '', current: app.home.model || '' };
    message.replaceChildren(txt(model ? '正在验证模型。首次加载可能需要一些时间。' : '正在切换…'));
    try {
      const r = await api('assistant/select', choice);
      app.home.model = r.model;
      box.replaceChildren();
      refreshActive();
      message.replaceChildren(
        note(
          'ok',
          r.mode === 'llm'
            ? '已启用 ' +
                r.model +
                '。固定问题「' +
                r.question +
                '」返回了输入合同工具，用时 ' +
                r.elapsed_ms +
                ' ms。'
            : '已切换至本地规则，后续问题不调用 Ollama。',
        ),
      );
    } catch (e) {
      message.replaceChildren(note('warn', e.message));
    }
  }
  function refreshActive() {
    active.replaceChildren(span('当前问答方式'), tag(app.home.model || '内置检索与规则', 'ok'));
    if (app.home.model) active.append(btn('切换到本地规则', () => activate(null), 'outline small'));
  }
  refreshActive();
  const load = btn(
    '读取本机模型',
    async () => {
      message.replaceChildren(txt('正在读取本机 Ollama 清单…'));
      box.replaceChildren();
      try {
        const r = await api('assistant/models', {});
        app.home.model = r.model;
        refreshActive();
        if (!r.models.length) {
          message.replaceChildren(
            note('warn', '没有找到本机文本模型。请在本机 Ollama 中导入文本模型，或继续使用规则分析。'),
          );
          return;
        }
        message.replaceChildren();
        const initial = r.models.find((m) => m.name === r.model) || r.models[0];
        const picker = select(
          r.models.map((m) => [m.name, m.name + ' · ' + size(m.bytes)]),
          initial.name,
          () => {},
        );
        box.replaceChildren(
          div(
            'row',
            field('已下载的模型', picker),
            btn(
              '测试并启用',
              () => activate(r.models.find((m) => m.name === picker.value)),
              'primary',
              'spark',
            ),
          ),
          txt('测试只发送固定问题，不含项目、模型或样本。模型通过结构化工具选择测试后生效。', 'hint'),
        );
      } catch (e) {
        message.replaceChildren(note('warn', e.message));
      }
    },
    'outline small',
    'refresh',
  );
  return panel(
    '本地模型',
    '只连接本机 Ollama，不下载权重。更改对本服务的所有窗口生效，重启后恢复启动设置。',
    div(
      'stack',
      active,
      box,
      message,
      txt(
        '如需固定使用某个模型，请在启动命令中指定 --model。仅使用可信的本机 Ollama，离线环境建议在其启动前设置 OLLAMA_NO_CLOUD=1。',
        'hint',
      ),
    ),
    load,
  );
}
function environment() {
  if (app.route[1] === 'workspace') return maintenancePage();
  const d = app.doctor;
  const check = btn('重新检查', checkEnvironment, 'outline', 'refresh');
  const target = (family, example) => {
    const status = d.images[family],
      chips = app.home.targets.filter((t) => t.sdk === family);
    return div(
      'card stack',
      div(
        'section-head',
        h('h2', {}, family === 'toolkit2' ? 'Toolkit2' : 'Toolkit', span(chips[0].version, 'hint')),
        tag(status.ready ? '镜像可用' : '待准备', status.ready ? 'ok' : 'warn'),
      ),
      txt(status.detail),
      div(
        'chips',
        chips.map((t) => tag(t.chip.toUpperCase())),
      ),
      app.home.portable && txt('在解压目录的 PowerShell 中执行', 'hint'),
      code(command('doctor --prepare ' + example)),
      status.ready
        ? txt('本机镜像  ' + status.image_id.slice(0, 19) + '…', 'hint mono')
        : txt('首次构建需要联网。完成后请重新检查。', 'hint'),
    );
  };
  render(
    head('运行环境', '检查本机依赖，管理工作区和备份。', link('#environment/workspace', '工作区维护', 'outline', 'archive'), check),
    d
      ? div(
          'stack',
          div(
            'card stack',
            div(
              'row',
              icon('chip', 22),
              h('h2', {}, '编译引擎'),
              tag(d.linux_engine ? '已连接' : '未连接', d.linux_engine ? 'ok' : 'warn'),
            ),
            txt(d.note),
            div(
              'metrics',
              metric('系统', d.platform),
              metric('Python', d.python),
              metric('ONNX Runtime', d.onnxruntime ? '已安装' : '未安装'),
              metric('工作区可用空间', size(app.home.free)),
            ),
          ),
          div('columns', target('toolkit2', 'rk3588'), target('toolkit1', 'rk3399pro')),
        )
      : div('waiting', '检查本机环境…'),
    assistantControls(),
    panel(
      '项目目录与音频',
      '音频探针为可选能力，不影响模型检查与配方导出。',
      div(
        'stack',
        div('row between', span('C++ 音频探针'), tag(app.home.probe ? '已配置' : '未配置')),
        txt('项目目录会保留模型、源样本和任务。切换目录可在下次启动时指定 --workspace。'),
        code(app.home.workspace),
      ),
    ),
  );
}
function help() {
  const step = (n, title, desc) => div('learn', span(n, 'num'), div('min0', h('h3', {}, title), txt(desc)));
  render(
    head('使用指南', '导入、转换、验收与常见问题。'),
    panel(
      '一次完整的转换',
      null,
      div(
        'stack',
        step('1', '确认输入', '选择单文件 ONNX。核对 NCHW / NHWC、dtype 和动态尺寸。外部权重需要先合并。'),
        step(
          '2',
          '划分数据',
          '选择图片、NPY 或单声道 WAV。样本会按实际输入张量去重。校准用于确定量化参数，验证用于选优，留出只用于最后复核。',
        ),
        step(
          '3',
          '选择转换方式',
          '无 Docker 时可以生成配方，或使用 CPU 浮点试跑验证输入。普通转换只导出模型，评估会与 ONNX Runtime 比较，搜索会用独立容器复核。',
        ),
        step(
          '4',
          '核对交付条件',
          '查看各输出 RMSE 和标签错例。实际部署仍要核对板端端口、模型指纹和独立验收结果。',
        ),
      ),
      btn('创建图像示例', () => create(null), 'primary', 'play'),
    ),
    panel(
      '复现实验',
      '复现包内含模型和预处理后的样本，可能包含敏感数据。请先确认授权。',
      div(
        'stack',
        txt('在空目录解压前，先检查 ZIP 的文件清单和哈希。哈希只能验证一致性，不能证明文件来源。'),
        app.home.portable && txt('在程序解压目录打开 PowerShell，使用实际 ZIP 路径替换示例文件名。'),
        code(command('verify-bundle your-file.zip --extract replay-inputs')),
        txt('核对文件来源后，使用已准备的 SDK 编译起始配方。'),
        code(command('replay replay-inputs/recipe.json -o replay.rknn')),
      ),
    ),
    panel(
      '复核与性能',
      '查看已记录的 RK3588 实测数据，不需要编译器或开发板。',
      div(
        'stack',
        link('#showcase', '双输出模型的精度和执行时延', 'text-link', 'play'),
        link('#showcase/spatial', '逐元素验证大张量，复算运行器提速', 'text-link', 'precision'),
        link('#schedules/case', '对照同核与分核，单独查看首轮超时', 'text-link', 'layers'),
        txt('修改预算只对历史数据试算。任务页的本地诊断可以导出回答证据，之后可在相同记录上重新核对。'),
      ),
    ),
    panel(
      '常见问题',
      null,
      div(
        'stack',
        step(
          'A',
          '关掉浏览器后会怎样？',
          '任务继续在本机服务上运行。停止服务会中断未完成的任务，重启后可确认并重试，系统不会自动消耗预算。',
        ),
        step(
          'B',
          '为什么评估通过仍不能交付？',
          '验证集用于挑选参数。独立留出通过后，还要在目标设备上回读与核对。直接编译的文件没有部署验收戳。',
        ),
        step(
          'C',
          '如何处理多输入校准？',
          '网页支持多输入模型检查和非量化编译。需要校准时，用 CLI 的 --dataset 指定多列清单，每列对应一个模型输入。',
        ),
        step(
          'D',
          '数据存在哪里？',
          '模型和样本仅进入本机项目目录。可在运行环境查看位置。移除源样本不会改写历史任务，归档后永久删除项目可一并移除缓存。',
        ),
      ),
    ),
  );
}
async function route() {
  if (!app.home) return;
  if (location.hash === '#content') history.replaceState(null, '', '#home');
  const rev = ++app.revision;
  app.route = (location.hash.slice(1) || 'home').split('/');
  const [name, id, sub] = app.route;
  document.body.dataset.page = name;
  drawer(false);
  sidebar();
  header();
  if ($('modal').open) $('modal').close();
  // A slow detail or schedule lookup must not leave the previous job actionable.
  document.title = '正在读取 · RKNN Bridge';
  render(h('div', { class: 'waiting', role: 'status' }, '正在读取本机记录…'));
  window.scrollTo(0, 0);
  try {
    if (name === 'home' || name === 'archive') home(name === 'archive');
    else if (name === 'environment') environment();
    else if (name === 'diagnostics') await diagnosticsPage(rev);
    else if (name === 'showcase' && id === 'spatial') await spatial(rev, () => create(null, 'spatial'));
    else if (name === 'showcase') await showcase(rev);
    else if (name === 'schedules') await schedules(id, rev);
    else if (name === 'learning') await learning(rev, id, true);
    else if (name === 'help') help();
    else if (name === 'project' && id) {
      const p = await api('projects/' + id);
      if (rev !== app.revision) return;
      app.project = p;
      header();
      projectPage(p, sub || 'model', editProject);
    } else if (name === 'jobs' && !id) jobsPage();
    else if (name === 'jobs') await detailPage(id, rev);
    else if (name === 'compare') await comparePage(id, sub, rev);
    else go('home');
  } catch (e) {
    if (rev === app.revision)
      render(
        empty(
          'warn',
          '无法打开此页面',
          e.message,
          btn('重新加载', route),
          link('#home', '返回项目', 'primary'),
        ),
      );
  }
}
async function start() {
  try {
    await refresh();
    await route();
    checkEnvironment();
  } catch (e) {
    render(empty('warn', '无法连接本机工作台', e.message, btn('重新连接', start)));
  }
}
$('modelFile').addEventListener('change', (e) => handleData(e.target.files[0]));
document.querySelector('.skip').addEventListener('click', (e) => {
  e.preventDefault();
  $('content').focus();
});
$('scrim').onclick = () => drawer(false);
$('side').addEventListener('click', (e) => {
  if (e.target.closest('a,button')) drawer(false);
});
window.addEventListener('catalog', sidebar);
window.addEventListener('hashchange', route);
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') drawer(false);
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k' && app.home && !$('modal').open) {
    e.preventDefault();
    drawer(false);
    searchModal();
  }
});
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());
window.addEventListener('beforeunload', (e) => {
  if (app.upload) {
    e.preventDefault();
    e.returnValue = '';
  }
});
window.addEventListener('focus', () => {
  if (app.home && !app.upload) tick(true).catch(() => {});
});
setInterval(
  asyncAction(() => tick(false)),
  1500,
);
start();

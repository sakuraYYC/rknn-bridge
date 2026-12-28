import {
  api, app, btn, code, copy, date, div, fold, h, head, link, modal, note,
  panel, render, size, span, tag, txt, refresh,
} from './ui.js';

const operations = { check: '检查工作区', backup: '创建备份', verify: '校验备份', restore: '恢复副本' };
const scopes = {
  projects: '项目', archive: '归档', training: '训练集', 'training/objects': '标注集',
  schedules: '调度', jobs: '任务', recipes: '配方', samples: '样本', runs: '训练', sets: '数据集',
};
const number = (n) => Number(n).toLocaleString('zh-CN');
const shortId = (id) => id.slice(0, 10);
const stamp = (t) => new Date(t * 1000).getFullYear() + ' / ' + date(t);
const chips = (counts) => div('wm-counts', ...Object.entries(counts).filter(([, n]) => n).map(([k, n]) =>
  span(scopes[k] + ' ' + number(n))));
const busyText = (op) => ({
  check: '正在核对模型、样本和任务文件',
  backup: '正在写入备份，并逐项回读校验',
  verify: '正在复算备份文件的 SHA-256',
  restore: '正在独立目录中恢复并复查数据',
})[op];

function checks(report) {
  return div('wm-report',
    div('row between', h('h3', {}, report.ok ? '工作区检查通过' : '发现 ' + number(report.total) + ' 处异常'),
      tag(report.ok ? '完整' : '需处理', report.ok ? 'ok' : 'bad')),
    chips(report.counts),
    report.total > 50 && txt('以下列出前 50 处异常。'),
    ...report.examples.map((r) => div('wm-problem',
      div('row', h('strong', {}, scopes[r.scope]),
        r.project && span(shortId(r.project), 'mono'), r.record && span(' / ' + shortId(r.record), 'mono'),
        r.project && copy([r.project, r.record].filter(Boolean).join('/')),
        r.project && r.scope === 'projects' && app.home.projects.some((v) => v.id === r.project) &&
          link('#project/' + r.project + '/model', '查看项目', 'text-link')),
      txt(r.message))),
    txt('检查文件和已有回执的完整性。部署前仍需单独验收精度与性能。', 'hint'),
  );
}

function outcome(last, desktop) {
  if (!last) return null;
  const { operation, result } = last;
  if (operation === 'check') return checks(result);
  const restored = operation === 'restore';
  return div('wm-report',
    div('row between', h('h3', {}, restored ? '已恢复到新工作区' :
      operation === 'backup' ? '备份已创建并校验' : '备份校验通过'), tag(number(result.files) + ' 个文件', 'ok')),
    restored ? chips(result.counts) : div('row', span('SHA-256'), span(result.sha256.slice(0, 18) + '…', 'mono'), copy(result.sha256)),
    restored && txt('原工作区保持不变。下次启动时也可以用 --workspace 指向此目录。'),
    restored && code(result.path),
    restored && desktop && btn('在新窗口打开副本', () => desktop('open-copy', { copy: result.copy }), 'outline small', 'open'),
  );
}

export function maintenancePage(desktop = null) {
  const root = div('wm-content stack');
  const actions = div('row');
  const status = h('div', { role: 'status', 'aria-live': 'polite' });
  let inFlight = false;
  let refreshId = 0;
  let error = '';
  const audit = btn('检查工作区', () => operate('check', {}), 'outline', 'check');
  const create = btn('创建备份', () => modal('创建本机备份？', div('stack',
    txt('备份包括模型、原始样本、项目配方、任务产物、训练记录和调度计划。'),
    note('info', '备份未经加密。请存放在受保护的磁盘，不要上传到公共仓库。'),
    txt('保存到工作区下的 backups 目录。完成前请勿修改项目、启动训练或关闭应用。'),
  ), '确认创建', () => { void operate('backup', { confirm: 'include-project-data' }); }), 'primary', 'archive');
  actions.append(audit, create);
  render(
    div('wm-heading', link('#environment', '返回运行环境', 'text-link')),
    head('工作区维护', '检查本机数据，保存可独立恢复的项目副本。', actions),
    status, root,
  );

  function updateBusy(op) {
    audit.disabled = create.disabled = !!op;
    root.querySelectorAll('button').forEach((b) => { b.disabled = !!op; });
    if (op) status.replaceChildren(div('wm-wait', span('', 'wm-pulse'), span(busyText(op) + '…')));
    else if (error) status.replaceChildren(note('bad', error));
    else status.replaceChildren();
  }

  async function operate(op, data) {
    if (inFlight) return;
    inFlight = true;
    error = '';
    updateBusy(op);
    try {
      await api('workspace/' + op, data);
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      inFlight = false;
      if (root.isConnected) await reload();
    }
  }

  function backup(row) {
    const credentials = { id: row.id, sha256: row.sha256 };
    const restore = btn('恢复副本', () => modal('恢复到新工作区？', div('stack',
      txt('将校验 ' + stamp(row.created) + ' 的备份，并在 recovered 目录中新建一份工作区。'),
      txt('当前目录和原有数据不会被替换。恢复后请核对数据和本机运行环境。'),
      code(row.sha256),
    ), '确认恢复', () => { void operate('restore', credentials); }), 'outline small');
    return div('wm-backup',
      div('wm-meta', h('strong', {}, stamp(row.created)), txt('v' + row.version + ' · ' + size(row.bytes) +
        ' · ' + number(row.files) + ' 个文件')),
      div('row', btn('校验', () => operate('verify', credentials), 'text-link small'), restore),
      fold('文件位置和校验值', div('stack', code(row.path), code(row.sha256))),
    );
  }

  async function reload() {
    const id = ++refreshId;
    try {
      const data = await api('workspace');
      if (!root.isConnected || inFlight || refreshId !== id) return;
      const list = data.backups;
      root.replaceChildren(...[
        !error && outcome(data.last, desktop),
        div('wm-layout',
          panel('本机备份', list.length ? number(list.length) + ' 份 · ' +
            size(list.reduce((n, entry) => n + entry.bytes, 0)) : null,
            div('wm-list',
              data.broken > 0 && note('bad', data.broken + ' 份备份缺少文件或回执，请检查磁盘。'),
              list.length ? list.map(backup) : div('wm-blank', h('h3', {}, '还没有本机备份'),
                txt('第一次备份前，建议先检查工作区。备份完成后可以单独校验或恢复。'))),
            desktop && btn('打开目录', () => desktop('workspace'), 'text-link small', 'open')),
          div('wm-guide stack',
            div('card stack', h('h2', {}, '保存范围'),
              txt('包含项目、归档、训练与标注、任务产物和调度计划。'),
              txt('不包含设备账号、同步密钥、学习库、本机服务配置或外部模型权重。'),
              div('wm-capacity', span('磁盘可用'), h('strong', {}, size(app.home.free)))),
            div('card stack', h('h2', {}, '迁移到另一台电脑'),
              txt('单独保存 SHA-256，再将 workspace.zip 复制到目标电脑。请只恢复可信来源的备份。'),
              desktop && btn('从 ZIP 恢复', () => operateNative(), 'outline small'),
              fold('使用命令行迁移', div('stack', txt('替换文件路径、校验值及新目录名。'),
                code((desktop ? "& '.\\RKNN Bridge Studio.exe' --cli " : 'rknn-bridge ') +
                  'workspace restore "workspace.zip" --sha256 <SHA256> --output "Studio-copy"'))))),
        ),
      ].filter(Boolean));
      updateBusy(data.busy);
      if (data.busy) window.setTimeout(() => {
        if (root.isConnected && !inFlight && refreshId === id) void reload();
      }, 1400);
    } catch (e) {
      error = e.message;
      updateBusy('');
      root.replaceChildren(btn('重新读取', reload));
    }
  }

  async function operateNative() {
    const sha = h('input', { placeholder: '64 位十六进制校验值', spellcheck: 'false', maxlength: 64, autocomplete: 'off' });
    modal('从外部备份恢复', div('stack',
      txt('粘贴创建备份时单独保存的 SHA-256，再选择可信的 ZIP 文件。恢复将在新目录中完成。'),
      h('label', { class: 'field' }, span('备份 SHA-256'), sha),
    ), '选择备份文件', async () => {
      const digest = sha.value.trim().toLowerCase();
      if (!/^[0-9a-f]{64}$/.test(digest)) throw Error('请输入完整的 64 位 SHA-256。');
      if (inFlight) return false;
      inFlight = true;
      error = '';
      updateBusy('restore');
      try {
        const result = await desktop('restore-backup', { sha256: digest });
        if (result && root.isConnected) {
          root.querySelector('.wm-report')?.remove();
          root.prepend(outcome({ operation: 'restore', result }, desktop));
        }
      } finally {
        inFlight = false;
        updateBusy('');
      }
    });
  }
  void reload();
}

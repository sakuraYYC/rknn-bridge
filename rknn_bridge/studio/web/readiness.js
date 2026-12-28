import { $, actions, api, app, btn, div, fold, fmt, go, h, modal, size, span, tag, txt } from './ui.js';
import { path, settings, submit } from './config.js';

function download(report) {
  const a = document.createElement('a');
  a.download = 'preflight-' + report.project.slice(0, 12) + '.json';
  a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(a.href), 15000);
}

function details(project, report) {
  const data = report.dataset, q = report.quality;
  if (!data) return null;
  const names = new Map(project.samples.map((s) => [s.id, s.name]));
  const identify = (id) => (names.get(id) || '样本') + ' · ' + id.slice(0, 8);
  const ranges = [['calibration', '校准'], ['validation', '验证']].flatMap(([key, label]) => {
    const group = q[key];
    if (!group) return [];
    return [div('row between', span(label + '值域'), span(fmt(group.min) + ' ～ ' + fmt(group.max), 'mono')),
      group.constant > 0 && fold(label + '集中有 ' + group.constant + ' 份常量张量',
        div('stack', group.examples.map((id) => txt(identify(id)))))];
  });
  const outside = q.validation_outside;
  return div('pf-insights',
    div('row between', h('strong', {}, data.unique + ' 份独立输入'),
      span(size(data.bytes) + (data.reused ? ' · 已核对缓存' : ' · 已缓存'), 'muted')),
    ranges,
    outside && (outside.count ?
      fold(outside.count + ' 份验证样本超出校准值域',
        div('stack', txt('只比较实际输入的最小值和最大值，请结合前处理与场景判断。'),
          outside.examples.map((id) => txt(identify(id)))), true) :
      txt('验证输入的最小值和最大值均在校准范围内。', 'hint')),
    data.duplicates > 0 && fold('查看预处理后的重复项',
      div('stack', q.duplicates.map((r) => txt(identify(r.id) + ' 与 ' + identify(r.same_as) + ' 相同')))),
    txt('每类最多显示 12 个样本。值域分析不使用留出集。', 'hint'),
  );
}

export async function preflight(project, draft) {
  if (app.upload || app.pending) throw Error('请先完成当前导入或提交。');
  const action = draft.action;
  const config = settings(project, draft, action);
  const wait = h('p', { role: 'status' }, '正在核对模型、生成样本张量并检查本机环境。检查不消耗编译预算。');
  modal('运行前检查', wait);
  let report;
  try {
    report = await api('projects/' + project.id + '/preflight', { revision: project.revision, action, config });
  } catch (e) {
    wait.textContent = '检查未完成。';
    throw e;
  }
  if (!wait.isConnected || !$('modal').open || app.project?.id !== project.id) return;
  const issue = report.checks.find((c) => !c.ok);
  const actionName = actions[report.action];
  const targets = { config: ['config', '核对转换设置'], data: ['data', '调整样本与预处理'],
    model: ['workspace', '检查工作区'], plan: ['model', '核对输入'], runtime: ['environment', '查看运行环境'] };
  const target = targets[issue?.key];
  const follow = target && (target[0] === 'workspace' ? 'environment/workspace' :
    target[0] === 'environment' ? 'environment' : path(project, target[0]));
  const budget = report.budget ? ' · 运行最多编译 ' + report.budget + ' 次' : '';
  const summary = div('pf-body',
    div('row between', h('strong', {}, actionName + budget),
      tag(report.ready ? '可以启动' : '需处理', report.ready ? 'ok' : 'bad')),
    div('pf-rows', report.checks.map((c) =>
      div('pf-row' + (c.ok ? '' : ' pf-failed'), span(c.label), txt(c.detail)))),
    report.notes.map((n) => txt(n)),
    details(project, report),
    txt('本次编译 0 次。检查不保证 SDK 编译成功或设备验收通过。', 'hint'),
    div('row between',
      btn('导出检查 JSON', () => download(report), 'text-link small', 'download'),
      issue && btn(target[1], () => { $('modal').close(); go(follow); }, 'outline small', 'arrow')),
  );
  if (report.ready) {
    modal('运行前检查', summary, actionName, async () => {
      if (draft.action !== action || JSON.stringify(settings(project, draft, action)) !== JSON.stringify(config))
        throw Error('设置已变化，请重新检查。');
      await submit(project, draft, action);
    });
  } else modal('运行前检查', summary);
}

import {
  h,
  div,
  span,
  btn,
  link,
  txt,
  field,
  metric,
  panel,
  tag,
  fmt,
  pct,
  grid,
  fold,
  code,
  note,
  modal,
  api,
  base,
  asyncAction,
  toast,
} from './ui.js';

const tablePort = (label, p) => [label, h('code', {}, p.name), p.layout, p.dtype, p.shape.join(' × ')];
function ports(s) {
  const runtime = s.runtime?.runtime;
  const rows = [
    ...s.source.map((v) => tablePort('源张量', v)),
    ...s.ports.inputs.map((v) => tablePort('编译输入', v)),
    ...(runtime?.inputs || []).map((v) => tablePort('设备输入', v)),
    ...s.ports.outputs.map((v) => tablePort('编译输出', v)),
    ...(runtime?.outputs || []).map((v) => tablePort('设备输出', v)),
  ];
  return fold(
    '输入、输出与量化参数',
    div(
      'stack',
      grid(['阶段', '端口', '布局', '类型', '形状'], rows),
      runtime && txt('运行时 ' + runtime.api + ' · 驱动 ' + runtime.driver),
      h('pre', { class: 'log' }, JSON.stringify({ compiler: s.ports, device: runtime || null }, null, 2)),
    ),
    !!runtime && !s.runtime.passed,
  );
}
function checkSummary(s, j) {
  const report = s.package.check,
    all = report.full_holdout;
  return div(
    'stack',
    div(
      'row between',
      h('strong', {}, '板端与浮点模型对照'),
      tag((all ? '全量留出' : '抽样') + (report.passed ? '通过' : '未通过'), report.passed ? 'ok' : 'bad'),
    ),
    txt(
      '实测 ' +
        report.samples.length +
        ' / ' +
        s.holdout +
        ' 个留出样本。' +
        (all ? '两端使用相同的样本编号。' : '仅列抽样误差，不能代表整个留出集。'),
    ),
    j.result.patch &&
      report.reference_sha256 === j.result.model_sha256 &&
      note('info', '模拟器参照补丁图，板端参照原图。两列 RMSE 不能相减来推算模拟器与实机差异。'),
    grid(
      ['输出', ...(all ? ['模拟器 RMSE'] : []), '板端 RMSE', '上限'],
      Object.entries(report.outputs).map(([k, v]) => [
        h('code', {}, k),
        ...(all ? [fmt(j.result.holdout.rmse[k])] : []),
        fmt(v.rmse),
        fmt(j.config.rmse[k]),
      ]),
    ),
    report.classification &&
      txt(
        '分类分歧 ' +
          (report.class_disagreements.join('、') || '无') +
          ' · 板端新增错例 ' +
          (report.new_errors.join('、') || '无'),
      ),
    fold('运行日志 SHA-256', code(report.runtime_sha256)),
  );
}
function assemble(s, send) {
  const n = Math.min(8, s.max_samples);
  const ids = h('input', {
    value: Array.from({ length: n }, (_, i) => i + 1).join(', '),
    placeholder: '1, 2, 3',
  });
  const labels = h('textarea', { placeholder: '每行一个名称，留空使用类别编号' });
  const body = div(
    'stack',
    txt('本次装配会固定样本与标签。模型、验收报告、输入张量和 C++ 运行器会进入部署包。'),
    field(
      '留出样本编号',
      ids,
      '从 1 到 ' + s.holdout + '，用逗号分隔。此任务最多选择 ' + s.max_samples + ' 份。',
    ),
    field('类别名称（可选）', labels, '按类别编号顺序填写，每行一个。'),
    note('warn', '只会为本次任务生成一个部署目录。请先确认样本范围与共享权限。'),
  );
  modal('装配部署目录', body, '确认装配', async () => {
    const samples = ids.value
      .trim()
      .split(/[,，\s]+/)
      .filter(Boolean)
      .map(Number);
    const names = labels.value.trim()
      ? labels.value
          .trim()
          .split(/\r?\n/)
          .map((s) => s.trim())
      : null;
    await send({ action: 'ship', samples, labels: names });
  });
}
export function latency(p) {
  const values = p.times_ms;
  const chart = h('canvas', {
    height: 290,
    width: 1220,
    'aria-label': '按采集轮次顺序绘制单次时延，超出试算预算的点标记为橙色',
  });
  const result = div('stack');
  result.setAttribute('aria-live', 'polite');
  const cap = h('input', { type: 'number', min: 0, max: 600000, step: 'any', value: '1', oninput: draw });
  function draw() {
    const budget = cap.valueAsNumber;
    const valid = budget > 0 && budget <= 600000;
    const over = values.filter((v) => v > budget).length;
    result.replaceChildren(
      valid
        ? note(
            p.p95_ms > budget ? 'warn' : 'ok',
            'P95 ' +
              (p.p95_ms > budget ? '未通过' : '通过') +
              '。单次耗时超过 ' +
              cap.value +
              ' ms 的有 ' +
              over +
              ' / ' +
              p.calls +
              ' 次（' +
              pct(over / p.calls) +
              '）。',
          )
        : note('warn', '请输入大于 0 且不超过 600000 的毫秒数。'),
    );
    const ctx = chart.getContext('2d'),
      w = chart.width,
      h = chart.height;
    const y = (v) => h - 18 - ((h - 42) * v) / p.max_ms,
      x = (i) => 18 + ((w - 36) * i) / (values.length - 1);
    ctx.fillStyle = '#f4f8f6';
    ctx.fillRect(0, 0, w, h);
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 7]);
    const line = (ax, ay, bx, by, color) => {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    };
    let last = 0;
    for (const row of p.runs.slice(0, -1)) {
      last += row.calls;
      line(x(last - 0.5), 0, x(last - 0.5), h, '#8ca89f');
    }
    ctx.setLineDash([]);
    if (valid && budget <= p.max_ms) line(0, y(budget), w, y(budget), '#d9782c');
    const max = Math.max(1, Math.ceil(values.length / (w - 36)));
    for (let i = 0; i < values.length; i += max) {
      const value = Math.max(...values.slice(i, i + max));
      ctx.fillStyle = valid && value > budget ? '#b74e03' : '#248460';
      ctx.fillRect(x(i), y(value), Math.max(1, (w - 36) / values.length - 0.5), h - 18 - y(value));
    }
  }
  draw();
  return div(
    'stack',
    div('metrics', ...[50, 95, 99].map((n) => metric('P' + n + ' · ms', fmt(p['p' + n + '_ms'])))),
    txt(
      '共 ' +
        p.runs.length +
        ' 轮，轮流使用 ' +
        p.samples +
        ' 份输入。每轮先预热 ' +
        p.warmup +
        ' 次，共记录 ' +
        p.calls +
        ' 次单模型执行。',
    ),
    div(
      'profile-plot',
      div('row between', span('最高 ' + fmt(p.max_ms) + ' ms', 'hint'), span('橙色表示超出预算', 'hint')),
      chart,
      txt('按导入顺序排列，竖虚线分隔轮次。密集时按区间最大值绘制。', 'hint'),
    ),
    div('profile-budget', field('试算 P95 上限（ms）', cap), result),
    txt(
      '预算只用于本次查看。时延包含输入布局转换与取回输出，不含采集、文件加载和前处理。不能推算应用 FPS。',
      'hint',
    ),
    fold(
      '逐轮分位数与日志指纹',
      div(
        'stack',
        grid(
          ['轮次', '次数', 'P50', 'P95', 'P99', '最大值'],
          p.runs.map((r, i) => [i + 1, r.calls, ...[r.p50_ms, r.p95_ms, r.p99_ms, r.max_ms].map(fmt)]),
        ),
        txt('单位均为 ms。合并分位数按全部调用升序排列，用向上取整的秩取值。', 'hint'),
        p.runner_sha256
          ? div('stack', span('复核和计时使用同一份运行器', 'hint'), code(p.runner_sha256))
          : txt('历史日志未记录运行器指纹，不能确认两阶段使用相同的可执行文件。', 'hint'),
        p.runs.map((r, i) => div('stack', span('第 ' + (i + 1) + ' 轮', 'hint'), code(r.sha256))),
      ),
    ),
  );
}
function measure(s, upload, download) {
  if (s.profile_issue) return note('warn', s.profile_issue);
  return div(
    'stack',
    s.profile && latency(s.profile),
    fold(
      '采集独立计时',
      div(
        'stack',
        txt(
          '请重新下载已包含 board-check.json 的部署包，解压到板端的 verified 目录。保留复核时的运行器并用它测速，每轮更换输出文件名。',
        ),
        code('build/bridge-runner bench verified profile.json'),
        txt(
          '单任务最多登记 12 轮。所有轮次一起统计，导入时核对验收戳、运行库、样本顺序和调用次数。请仅导入可信设备日志。',
          'hint',
        ),
      ),
      !s.profile,
    ),
    div(
      'row',
      (!s.profile || s.profile.runs.length < 12) && upload('profile', '导入计时日志'),
      s.profile && download('profiles.zip', '下载原始计时与汇总'),
    ),
  );
}
export function handoff(j, updateExports) {
  const area = div('stack'),
    route = 'jobs/' + j.id + '/edge';
  const download = (name, label) =>
    link(base + 'jobs/' + j.id + '/files/' + name, label, 'outline small', 'download');
  function upload(action, title) {
    const input = h('input', { type: 'file', hidden: true, accept: '.json', 'aria-label': title });
    const button = btn(
      title,
      () => {
        input.value = '';
        input.click();
      },
      'outline small',
      'upload',
    );
    input.onchange = asyncAction(async () => {
      const file = input.files[0];
      if (!file) return;
      const max = action === 'profile' ? 1 : action === 'check' ? 64 : 16;
      if (!file.size || file.size > max * 1024 * 1024)
        throw Error('请选择不超过 ' + max + ' MiB 的 JSON 记录。');
      button.disabled = true;
      button.setAttribute('aria-busy', 'true');
      try {
        const data = await api(route + '/' + action, null, file);
        draw(data);
        toast(
          action === 'readback'
            ? '已核对设备端口。'
            : action === 'profile'
              ? '已汇总本次全部计时日志。'
              : '已完成板端复核。',
        );
      } finally {
        button.disabled = false;
        button.removeAttribute('aria-busy');
      }
    });
    return div('row', input, button);
  }
  async function send(data) {
    draw(await api(route, data));
  }
  function draw(s) {
    const observed = s.runtime,
      matched = observed?.passed,
      pkg = s.package;
    const denied = s.blocked || (observed && !matched);
    updateExports(denied, s);
    const step = (n, title, status, body) =>
      div('edge-step', div('row', span(n, 'num'), h('strong', {}, title), status), body);
    const failure =
      observed &&
      !matched &&
      grid(
        ['差异项', '编译值', '设备值'],
        observed.differences.map((v) => [
          h('code', {}, v.field),
          JSON.stringify(v.expected),
          JSON.stringify(v.actual),
        ]),
      );
    const audit = div(
      'stack',
      failure,
      ports(s),
      !s.blocked &&
        div(
          'row',
          download('audit.zip', '下载回读工具包'),
          upload('readback', observed ? '重新核对端口' : '导入 runtime.json'),
        ),
      !s.blocked &&
        fold(
          '如何在开发板上回读',
          div(
            'stack',
            txt('将工具包解压到板端，按 README.txt 设置头文件与运行库路径。工具包包含模型与 C++ 源码。'),
            code(
              'cmake -S native -B build -DCMAKE_BUILD_TYPE=Release -DRKNN_INCLUDE_DIR="$RKNN_INCLUDE_DIR" -DRKNN_LIBRARY="$RKNN_LIBRARY"',
            ),
            code('cmake --build build -j 2'),
            code('build/bridge-audit recommended.rknn runtime.json'),
          ),
        ),
    );
    const packageInfo = pkg
      ? div(
          'stack',
          txt('样本编号 ' + pkg.samples.join('、')),
          fold(
            '验收指纹',
            div(
              'stack',
              txt('部署戳 SHA-256'),
              code(pkg.stamp_sha256),
              txt('留出报告 SHA-256'),
              code(pkg.report_sha256),
            ),
          ),
          !denied &&
            div('row', download('package.zip', '下载部署包'), txt('含选定的留出张量，请妥善保管。', 'hint')),
        )
      : !s.blocked && matched
        ? div(
            'row',
            s.max_samples > 0
              ? btn('选择样本并装配', () => assemble(s, send), 'outline small', 'box')
              : note('warn', '单样本输入或输出超过回传上限，请缩小张量尺寸。'),
            txt('共 ' + s.holdout + ' 个留出样本，本包最多选 ' + s.max_samples + ' 份。', 'hint'),
            s.packed_per_sample > 0 &&
              txt(
                '大张量每份 ' +
                  (s.packed_per_sample / 1048576).toFixed(2) +
                  ' MiB，复核用原始输出总量上限 32 MiB。',
                'hint',
              ),
          )
        : txt('端口、量化参数和模型指纹全部一致后才可装配。');
    const replay = pkg?.check
      ? checkSummary(s, j)
      : !pkg
        ? txt('装配后用包内的留出样本进行实测。')
        : div(
            'stack',
            txt(
              '将部署包解压到板端的 package 目录，使用第一步编译的运行器。大于 1,024 个元素的输出以带 SHA-256 的 float32 数据回传。请保护原始日志。',
            ),
            code('build/bridge-runner run package replay.json'),
            s.ort
              ? upload('check', '导入 replay.json')
              : note('warn', '数值复核需要在主机安装 ONNX Runtime。'),
          );
    area.replaceChildren(
      ...[
        s.blocked &&
          note('bad', '板端或现场数据复核失败。已禁止再次装配和导出该候选，需要修正方案并重新独立验收。'),
        observed &&
          !matched &&
          note('warn', '设备回读与编译记录不一致。请核对实际模型和目标设备，当前不能装配。'),
        step(
          '1',
          '核对设备端口',
          observed ? tag(matched ? '对账通过' : '发现差异', matched ? 'ok' : 'bad') : tag('等待回读'),
          audit,
        ),
        step('2', '装配部署目录', pkg ? tag('已装配', 'ok') : null, packageInfo),
        step('3', '核对留出结果', null, replay),
        pkg?.check?.passed &&
          !denied &&
          step(
            '4',
            '板端单模型时延',
            tag(s.profile ? '已有实测' : '可选', s.profile ? 'ok' : 'neutral'),
            measure(s, upload, download),
          ),
      ].filter(Boolean),
    );
  }
  const refresh = async () => {
    try {
      draw(await api(route));
    } catch (e) {
      updateExports(true);
      area.replaceChildren(
        note('warn', e.message),
        div('row', btn('重试核对', refresh, 'outline small', 'refresh')),
      );
    }
  };
  area.append(txt('正在核对验收戳与模型指纹…'));
  refresh();
  return panel('板端复核', '上传 C++ 工具生成的 JSON 即可，无需在网页填写设备账号。', area);
}

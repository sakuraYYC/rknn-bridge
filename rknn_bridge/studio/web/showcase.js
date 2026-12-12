import {
  app,
  h,
  div,
  span,
  link,
  txt,
  head,
  metric,
  grid,
  panel,
  tag,
  fmt,
  fold,
  api,
  base,
  render,
  size,
  pct,
  field,
  btn,
  note,
  code,
} from './ui.js';
import { latency } from './edge.js';
import { review } from './review.js';

const file = (name, title, cls = 'text-link') =>
  link(base + 'jobs/showcase/files/' + name, title, cls, 'download');
function searchPanel(r) {
  const s = r.search,
    base = s.trials[0],
    chosen = s.trials.find((t) => t.id === s.recommended),
    output = 'luma/result';
  const bar = (label, v) =>
    div(
      'case-bar',
      span(label),
      h('progress', { max: base.rmse[output], value: v, 'aria-label': label }),
      h('code', {}, fmt(v)),
    );
  const rows = s.trials.map((t) => [
    t.id,
    t.groups,
    size(t.bytes),
    fmt(t.rmse[output]),
    fmt(t.rmse.edges),
    t.id === s.recommended ? tag('推荐', 'ok') : t.feasible ? tag('达标', 'info') : tag('超限', 'warn'),
  ]);
  return panel(
    '先看验证集',
    '两组可调分支，四种组合。亮度误差上限 ' +
      fmt(r.limits.rmse[output]) +
      '，边缘误差上限 ' +
      fmt(r.limits.rmse.edges) +
      '。',
    div(
      'stack',
      div(
        'comparison-bars',
        bar('普通 PTQ', base.rmse[output]),
        bar('推荐 ' + s.recommended, chosen.rmse[output]),
      ),
      txt(
        '同一批验证输入上，亮度输出的 RMSE 下降 ' +
          pct(1 - chosen.rmse[output] / base.rmse[output]) +
          '。达标方案中，' +
          s.recommended +
          ' 的模型最小。',
      ),
      grid(['候选', 'FP16 组', '大小', '亮度', '边缘', '结果'], rows),
      txt('亮度与边缘列均为 RMSE。该实验采用合成小图与示例模型，不能外推到其他网络。', 'hint'),
    ),
  );
}
export async function showcase(rev) {
  const { record: r, profile: p } = await api('showcase');
  if (rev !== app.revision) return;
  const d = r.device,
    s = r.search,
    n = r.data;
  const source = r.inputs[0],
    board = d.inputs[0];
  const run = {
    action: 'tune',
    id: 'showcase',
    result: { files: [], validation: r.validation, holdout: r.holdout },
  };
  render(
    head(
      'RK3588 实机回放',
      '只读案例 · 由本地工作台完成的真实测量',
      link('#home', '返回项目', 'outline', 'back'),
      link('#showcase/spatial', '大张量复测', 'outline', 'precision'),
      file('summary.html', '离线报告', 'primary'),
    ),
    div(
      'case-band',
      div(
        'stack',
        div('row', tag('PC 与板端精度通过'), span(d.samples + ' / ' + d.total + ' 份留出样本')),
        h('h2', {}, '精度达标后，时延能否低于 1 ms？'),
        txt(
          '双输出图像模型 · ' +
            n.calibration +
            ' 份校准、' +
            n.validation +
            ' 份验证、' +
            n.holdout +
            ' 份独立留出。共编译 ' +
            s.attempts +
            ' 次。',
        ),
      ),
      div(
        'case-number',
        span('实测 P95'),
        h('strong', {}, p.p95_ms.toFixed(3) + ' ms'),
        span(p.calls + ' 次单模型执行'),
      ),
    ),
    div(
      'case-layout',
      div(
        'stack',
        panel(
          '试算时延预算',
          '修改下方数值，查看实测数据中超出预算的次数。',
          latency(p),
          file('timings.csv', '逐次计时 CSV'),
        ),
        searchPanel(r),
      ),
      div(
        'stack',
        review(run),
        panel(
          '再核对独立留出集',
          '对照同一组输入。所有误差都相对 ONNX Runtime。',
          div(
            'stack',
            grid(
              ['输出', '模拟器', '实机', '上限'],
              Object.entries(d.rmse).map(([k, v]) => [
                k,
                fmt(r.holdout.rmse[k]),
                fmt(v),
                fmt(r.limits.rmse[k]),
              ]),
            ),
            txt(
              '输入从 ' +
                source.layout +
                ' ' +
                source.dtype +
                ' 转为设备要求的 ' +
                board.layout +
                ' ' +
                board.dtype +
                '。',
            ),
            txt('Toolkit2 ' + r.version + ' · Runtime ' + d.api + ' · 驱动 ' + d.driver, 'hint'),
          ),
        ),
        panel(
          '复查数据',
          '历史测量不授予部署权限。运行时无须连接设备，不包含模型权重。',
          div(
            'stack',
            div(
              'row',
              file('summary.json', '实验摘要'),
              file('study.json', '分支搜索'),
              file('board-check.json', '板端复核'),
              file('readback.json', '端口回读'),
            ),
            fold('模型 SHA-256', h('code', {}, r.binary.sha256)),
            link('#schedules/case', '同一模型与另一个模型并行，还会超时吗？', 'text-link', 'layers'),
            link('#home', '回到项目，用图像示例复现', 'text-link', 'arrow'),
          ),
        ),
      ),
    ),
  );
}

function spatialBudget({ results }, times) {
  const box = h('div', { 'aria-live': 'polite', class: 'stack' });
  const cap = h('input', { type: 'number', min: 0, max: 600000, step: 'any', value: '40', oninput: draw });
  function draw() {
    const budget = cap.valueAsNumber;
    if (!(budget > 0 && budget <= 600000)) {
      box.replaceChildren(note('warn', '请输入大于 0 且不超过 600000 的毫秒数。'));
      return;
    }
    const row = (arm, name) => {
      const p = results[arm],
        over = times[arm].filter((v) => v > budget).length;
      return [
        name,
        p.p50_ms.toFixed(3),
        p.p95_ms.toFixed(3),
        p.p99_ms.toFixed(3),
        over + ' / ' + p.calls,
        p.p95_ms <= budget ? tag('通过', 'ok') : tag('超限', 'warn'),
      ];
    };
    box.replaceChildren(
      grid(
        ['运行器', 'P50', 'P95', 'P99', '超时次数', 'P95 门禁'],
        [row('before', '改动前'), row('after', '改动后')],
      ),
    );
  }
  draw();
  return panel(
    '怎样选时延预算？',
    '两版使用同一份 RKNN、同一批输入。修改预算可复算超时次数。',
    div(
      'stack',
      field('试算单次预算 / ms', cap),
      box,
      txt('每版共 1,024 次。P95 按全部单次耗时排序计算，通过门禁时仍然可能出现超时。', 'hint'),
    ),
  );
}

export async function spatial(rev, create) {
  const { pair, times, rebuild } = await api('spatial');
  if (rev !== app.revision) return;
  const { before: a, after: b } = pair.results,
    device = rebuild.device;
  const download = (name, label) =>
    link(base + 'spatial/files/spatial-' + name, label, 'text-link', 'download');
  const max = Math.max(...a.runs.concat(b.runs).map((r) => r.p95_ms));
  const bar = (name, r) =>
    div(
      'case-bar',
      span(name),
      h('progress', { max, value: r.p95_ms, 'aria-label': name + ' P95' }),
      h('code', {}, r.p95_ms.toFixed(3)),
    );
  render(
    head(
      '大张量复测',
      'Orange Pi 5 Plus · RK3588 · 512 × 512 合成图像',
      link('#showcase', '小图实测', 'outline', 'back'),
      btn('创建大图示例', create, 'primary', 'plus'),
    ),
    div(
      'case-band',
      div(
        'stack',
        div('row', tag('两版输出一致'), span('8 张留出图 · 16 个输出张量')),
        h('h2', {}, '换一种检查方式，时延能降多少？'),
        txt(
          '从每个值构造一次报错信息，改为每个张量统一检查。保留所有有限值检查，' +
            pair.output_elements.toLocaleString('zh-CN') +
            ' 个输出值逐位一致。',
        ),
      ),
      div(
        'case-number',
        span('实测 P95 下降'),
        h('strong', {}, pct(1 - b.p95_ms / a.p95_ms)),
        span(a.p95_ms.toFixed(2) + ' → ' + b.p95_ms.toFixed(2) + ' ms'),
      ),
    ),
    div(
      'case-layout',
      div(
        'stack',
        spatialBudget(pair, times),
        panel(
          '交换顺序再测',
          '每组分别运行两版，各预热 32 次、计时 256 次。下图是每组的 P95，单位为 ms。',
          div(
            'stack',
            a.runs.map((r, i) =>
              div(
                'stack compact',
                span('第 ' + (i + 1) + ' 组 · ' + (i % 2 ? '新版先运行' : '旧版先运行'), 'hint'),
                div('comparison-bars', bar('改动前', r), bar('改动后', b.runs[i])),
              ),
            ),
            txt(
              '包含输入布局转换、NPU 执行、输出回读和数值检查。数据采集、图片解码、文件读写和编码不参与计时。',
              'hint',
            ),
          ),
          download('replay.csv', '逐次数据'),
        ),
      ),
      div(
        'stack',
        panel(
          '核对计算结果',
          '对比两版运行器返回的 float32 原始字节指纹。',
          div(
            'stack',
            grid(
              ['张量', '单张元素数', '一致'],
              [
                ['亮度', '262,144', '8 / 8'],
                ['边缘', '260,100', '8 / 8'],
              ],
            ),
            txt('C++ 在输入、权重和运行环境一致的条件下复测。结果只覆盖本次双输出合成模型。', 'hint'),
            fold(
              '运行器与输出指纹',
              div(
                'stack',
                ...['before', 'after'].map((arm) =>
                  div('stack', span(arm === 'before' ? '改动前' : '改动后'), code(pair.binaries[arm])),
                ),
                ...pair.before.map((r) =>
                  div(
                    'stack',
                    span('样本 #' + r.sample + ' · 亮度 / 边缘'),
                    r.outputs.map((o) => code(o.f32le_sha256)),
                  ),
                ),
              ),
            ),
            download('replay.json', '对照记录'),
          ),
        ),
        panel(
          '独立重编后再验收',
          '下列结果来自独立的新部署包，未计入左侧对照。',
          div(
            'stack',
            grid(
              ['输出', '板端 RMSE', '上限'],
              Object.entries(device.rmse).map(([name, v]) => [name, fmt(v), rebuild.limits.rmse[name]]),
            ),
            txt(
              device.profile.calls +
                ' 次实测，P95 为 ' +
                device.profile.p95_ms.toFixed(3) +
                ' ms。复核和计时的运行器指纹相同。',
            ),
            download('verified.json', '独立验收摘要'),
          ),
        ),
        panel(
          '在本机复现',
          '创建项目约需 24 MiB 原图空间。可先生成配方或在 CPU 试跑。',
          div(
            'stack',
            txt('搜索需要 Toolkit2 镜像。重测时延需要 RK3588 及板端运行库，此页面不会自动连接设备。'),
            txt(pair.compiler + ' · Runtime ' + device.api + ' · 驱动 ' + device.driver, 'hint'),
          ),
        ),
      ),
    ),
  );
}

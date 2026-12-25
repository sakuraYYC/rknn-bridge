import { $, h, div, span, icon, txt, modal, smallButton } from './ui.js';

// Each product registers its own routes. Only registered keys can become shortcuts.
const maxPins = 3;
const storageKey = 'rknn-bridge.workspace.pins.1';

function pinIcon() {
  const svg = icon('plus', 16);
  svg.querySelector('path').setAttribute(
    'd', 'M14 3l7 7m-1-1-5 5v4l-1 1-9-9 1-1h4l5-5M10 14l-7 7',
  );
  return svg;
}

export function browserPins() {
  try {
    return JSON.parse(localStorage.getItem(storageKey) || '[]');
  } catch {
    return [];
  }
}

export function searchWords(value) {
  return value.normalize('NFKC').toLowerCase().trim().split(/\s+/).filter(Boolean);
}

export function createWorkspace({ groups, closeDrawer, save = (keys) =>
  localStorage.setItem(storageKey, JSON.stringify(keys)) }) {
  const tools = groups.flatMap(({ title, items }) =>
    items.map(([key, label, glyph, hint, aliases = '', href = '#' + key]) => ({
      key, label, glyph, hint, aliases, href, group: title,
      index: [label, key, title, aliases, hint].join(' ').normalize('NFKC').toLowerCase(),
    })),
  );
  const byKey = new Map(tools.map((entry) => [entry.key, entry]));
  let pins = [];
  let previous = null;
  let expanded = '';
  let render;
  let writing = false;

  function restore(values) {
    pins = [...new Set(Array.isArray(values) ? values : [])]
      .filter((key) => byKey.has(key)).slice(0, maxPins);
  }
  const find = (query) => {
    const words = searchWords(query);
    return tools.filter(({ index }) => words.every((word) => index.includes(word)));
  };

  function directory() {
    closeDrawer();
    const status = h('span', { class: 'wb-feedback', role: 'status' });
    const message = () => '已固定 ' + pins.length + ' / ' + maxPins;
    const input = h('input', { type: 'search', 'aria-label': '筛选工具',
      placeholder: '搜索工具或用途，例如「延迟」', autocomplete: 'off', autofocus: true });
    const results = div('wb-categories');
    const buttons = new Map();
    function updatePins() {
      for (const [key, button] of buttons) {
        const selected = pins.includes(key);
        const name = (selected ? '取消固定' : '固定到侧栏') + ' · ' + byKey.get(key).label;
        button.setAttribute('aria-pressed', String(selected));
        button.setAttribute('aria-label', name);
        button.title = name;
      }
      status.textContent = message();
      status.classList.remove('wb-error');
    }
    async function toggle(key) {
      if (writing) return;
      const next = pins.includes(key) ? pins.filter((v) => v !== key) : [...pins, key];
      if (next.length > maxPins) {
        status.textContent = '最多固定 3 项，请先取消一项。';
        status.classList.add('wb-error');
        return;
      }
      writing = true;
      try {
        await save(next);
        pins = next;
        updatePins();
        render?.();
      } catch {
        status.textContent = '无法保存，请检查本地存储权限。';
        status.classList.add('wb-error');
      } finally {
        writing = false;
      }
    }
    const sections = groups.map(({ title, items }) => {
      const rows = items.map(([key]) => {
        const tool = byKey.get(key);
        const pin = h('button', { type: 'button', class: 'wb-pin', onclick: () => toggle(key) }, pinIcon());
        buttons.set(key, pin);
        const link = h('a', { href: tool.href, class: 'wb-entry', onclick: () => $('modal').close() },
          icon(tool.glyph, 18), div('wb-info', h('strong', {}, tool.label), span(tool.hint)));
        return { tool, row: div('wb-tool-row', link, pin) };
      });
      const section = h('section', {}, h('h3', {}, title), rows.map(({ row }) => row));
      results.append(section);
      return { section, rows };
    });
    const empty = txt('没有找到工具。试试功能名或芯片型号。', 'wb-no-tools');
    empty.hidden = true;
    input.addEventListener('input', () => {
      const hits = new Set(find(input.value));
      for (const { section, rows } of sections) {
        for (const { tool, row } of rows) row.hidden = !hits.has(tool);
        section.hidden = rows.every(({ row }) => row.hidden);
      }
      empty.hidden = Boolean(hits.size);
      results.classList.toggle('wb-filtered', Boolean(input.value.trim()));
    });
    input.addEventListener('keydown', (e) => {
      if (e.isComposing || e.keyCode === 229) return;
      const first = results.querySelector('.wb-tool-row:not([hidden]) a');
      if (e.key === 'Enter' && first) { e.preventDefault(); first.click(); }
      if (e.key === 'ArrowDown' && first) { e.preventDefault(); first.focus(); }
    });
    updatePins();
    modal('全部工具', div('wb-directory',
      div('wb-directory-head', div('wb-filter', icon('search', 17), input), status),
      results, empty));
    input.focus();
  }

  function mount({ current, brand, primary, bottom, version, menu, counts = {}, extra = {} }) {
    const side = $('side');
    const group = byKey.get(current)?.group;
    if (previous !== current) {
      expanded = pins.includes(current) ? '' : group || '';
      previous = current;
    }
    const focus = side.contains(document.activeElement) ? document.activeElement.dataset.wbFocus : '';
    const oldScroll = side.scrollTop;
    const link = ([key, label, glyph], place) => {
      const item = byKey.get(key);
      const selected = key === current && (place !== 'tool' || !pins.includes(key));
      return h('a', { href: item?.href || '#' + key, class: 'nav-item wb-link wb-' + place,
        'data-wb-focus': place + '-' + key, title: label, 'aria-label': label,
        'aria-current': selected ? 'page' : null },
        icon(glyph, 18), span(label, 'nav-label'),
        counts[key] > 0 && span(counts[key], 'count'), extra[key]);
    };
    const parts = groups.map(({ title, glyph, items }, i) => {
      const id = 'wb-group-' + i;
      const list = div('wb-children', items.map((row) => link(row, 'tool')));
      list.id = id;
      const trigger = h('button', { type: 'button', class: 'nav-item wb-toggle',
        title, 'aria-label': title, 'aria-controls': id, 'data-wb-focus': id,
        'data-current': group === title && !pins.includes(current) ? 'yes' : null },
        icon(glyph, 18), span(title, 'nav-label'), icon('right', 15));
      trigger.addEventListener('click', (e) => {
        e.stopPropagation();
        expanded = expanded === title ? '' : title;
        sync();
        if (!list.hidden) {
          const b = list.getBoundingClientRect();
          if (b.bottom > side.getBoundingClientRect().bottom) list.scrollIntoView({ block: 'nearest' });
        }
      });
      return { title, trigger, list };
    });
    function sync() {
      for (const { title, trigger, list } of parts) {
        const open = expanded === title;
        list.hidden = !open;
        trigger.setAttribute('aria-expanded', String(open));
      }
    }
    sync();
    const folders = h('nav', { 'aria-label': '工具箱', class: 'wb-tools' },
      div('wb-section', span('工具箱', 'nav-title'),
        h('button', { type: 'button', title: '全部工具', 'aria-label': '全部工具',
          'data-wb-focus': 'all', class: 'wb-all', onclick: directory },
          span('全部'), icon('right', 13))),
      parts.flatMap(({ trigger, list }) => [trigger, list]));
    const fixed = pins.map((key) => {
      const item = byKey.get(key);
      return link([key, item.label, item.glyph], 'shortcut');
    });
    side.classList.add('wb-side');
    side.replaceChildren(brand, ...(menu ? [menu] : []),
      h('nav', { 'aria-label': '工作区', class: 'wb-primary' }, span('工作区', 'nav-title'),
        primary.map((row) => link(row, 'main')), fixed), folders,
      div('side-bottom wb-bottom', bottom.map((row) => link(row, 'utility')), version));
    side.scrollTop = oldScroll;
    if (focus) [...side.querySelectorAll('[data-wb-focus]')].find((v) => v.dataset.wbFocus === focus)
      ?.focus({ preventScroll: true });
    render = () => mount({ current, brand, primary, bottom, version, menu, counts, extra });
  }
  return { directory, find, mount, restore, tools, get(key) { return byKey.get(key); } };
}

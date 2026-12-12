const element = (id) => document.getElementById(id);
const splitOrder = ['test_light', 'test_joint', 'test_view', 'val_light', 'val_joint', 'val_view', 'train'];
const splitLabels = {
  test_light: '留出光照', test_joint: '留出视角与光照', test_view: '留出视角',
  val_light: '验证光照', val_joint: '验证视角与光照', val_view: '验证视角', train: '训练集',
};
const views = [
  ['prediction', '预测'], ['reference', '真值'], ['error', '误差'],
  ['albedo', 'Albedo'], ['roughness', 'Roughness'],
];
const metrics = [
  ['psnr', 'psnr_peak_1', 2], ['rgb', 'rgb_mae', 5],
  ['albedo', 'albedo_mae', 5], ['roughness', 'roughness_mae', 5],
];
const state = { data: null, scene: '', etag: '', view: 'prediction', request: null };
const number = (value, digits) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const percent = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(2)}%` : '—';
const clock = new Intl.DateTimeFormat('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
const dateTime = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'short', timeStyle: 'short' });

function setOptions(select, options, fallback) {
  const previous = select.value;
  select.replaceChildren(...options.map(([value, text]) => new Option(text, value)));
  select.value = options.some(([value]) => value === previous) ? previous : (fallback || options[0]?.[0] || '');
  select.disabled = options.length === 0;
}

function connection(status, label) {
  element('connection').className = `connection ${status}`;
  element('connection-text').textContent = label;
}

function notice(text) {
  const box = element('notice');
  box.textContent = text;
  box.hidden = !text;
}

function selectedRun() {
  return state.data?.runs.find((run) => run.id === element('run').value);
}

function renderDataset() {
  const { dataset, runs, scenes } = state.data;
  setOptions(element('scene'), scenes.map(({ id, label }) => [id, label]), dataset.id);
  element('scene').value = dataset.id;
  element('dataset-detail').textContent =
    `${dataset.label} · ${dataset.frames} 帧 · ${dataset.cameras} 个机位 · ${dataset.lights} 盏灯`;
  element('resolution').textContent = `${dataset.width} × ${dataset.height}`;
  element('manifest-path').textContent = dataset.manifest;
  element('api-link').href = `/api/dashboard?scene=${encodeURIComponent(dataset.id)}`;
  setOptions(element('run'), runs.map(({ id, label }) => [id, label]));
  renderRun();
}

function renderRun() {
  const run = selectedRun();
  const present = splitOrder.filter((key) => Object.hasOwn(run?.summary || {}, key));
  setOptions(element('split'), present.map((key) => [key, splitLabels[key]]));
  notice(!run ? '这个数据集暂时没有实验产物。' : present.length ? '' : '材质记录已写入，评测结果尚未生成。');
  const source = run?.source;
  element('data-source').textContent = source === 'local' ? '本地评测' : source === 'archive' ? '归档评测' : '—';
  const current = run?.history.at(-1)?.step;
  element('training-steps').textContent = current && run?.steps ? `${current} / ${run.steps} 步` : '—';
  element('data-time').textContent = run?.updated_at ? dateTime.format(run.updated_at) : '—';
  renderSplit();
}

function renderSplit() {
  const run = selectedRun();
  const split = element('split').value;
  const stats = run?.summary[split];
  for (const [id, key, digits] of metrics) {
    element(id).textContent = number(stats?.[key], digits);
  }
  element('coverage').textContent = percent(stats?.material_coverage);
  element('split-detail').textContent = stats ? `${splitLabels[split]} · ${stats.frames} 帧` : '等待评测结果';
  element('comparison-detail').textContent = split ? `${splitLabels[split]} · ${split}` : '等待评测结果';

  const frames = run?.per_frame[split] || [];
  const withPreview = frames.filter((frame) => run?.previews[frame.frame_id]);
  const defaultFrame = withPreview.find((frame) => frame.frame_id === 'c005_l007') || withPreview[0];
  setOptions(
    element('frame'),
    frames.map(({ frame_id: id }) => [id, run?.previews[id] ? id : `${id} · 无预览`]),
    defaultFrame?.frame_id,
  );
  renderPreview();
  renderComparison(split);
}

function renderComparison(split) {
  const selected = element('run').value;
  const rows = state.data.runs.map((run) => {
    const stats = run.summary[split];
    const row = document.createElement('tr');
    row.classList.toggle('selected', run.id === selected);
    const selectRun = document.createElement('button');
    selectRun.type = 'button';
    selectRun.textContent = run.label;
    selectRun.addEventListener('click', () => {
      element('run').value = run.id;
      renderRun();
    });
    row.insertCell().append(selectRun);
    for (const [, key, digits] of metrics) {
      row.insertCell().textContent = number(stats?.[key], digits);
    }
    row.insertCell().textContent = percent(stats?.material_coverage);
    return row;
  });
  element('comparison-rows').replaceChildren(...rows);
}

function renderPreview() {
  const run = selectedRun();
  const frame = element('frame').value;
  const available = run?.previews[frame];
  const frameStats = run?.per_frame[element('split').value]?.find((item) => item.frame_id === frame);
  element('frame-meta').textContent = frameStats
    ? `${frame} · PSNR ${number(frameStats.psnr_peak_1, 2)} dB`
    : '没有选中的评测帧';
  const buttons = [...element('views').querySelectorAll('button')];
  const hasView = (view) => !!(available?.[view] || available?.debug);
  if (!hasView(state.view)) {
    state.view = views.find(([view]) => hasView(view))?.[0] || 'prediction';
  }
  for (const button of buttons) {
    const view = button.dataset.view;
    button.disabled = !hasView(view);
    button.setAttribute('aria-pressed', String(view === state.view));
  }

  const image = element('preview');
  const holder = element('image-square');
  const placeholder = element('image-placeholder');
  const kind = available?.[state.view] ? state.view : available?.debug ? 'debug' : null;
  holder.hidden = !kind;
  placeholder.hidden = !!kind;
  if (!kind) {
    image.removeAttribute('src');
    placeholder.textContent = '这个帧暂无预览图';
    return;
  }

  // 归档拼图从左到右有五格，裁出选中的一格即可。
  image.classList.toggle('is-strip', kind === 'debug');
  image.style.setProperty('--tile', views.findIndex(([view]) => view === state.view));
  image.alt = `${frame} · ${views.find(([view]) => view === state.view)[1]}`;
  const query = new URLSearchParams({
    scene: state.data.dataset.id, run: run.id, frame, kind, source: run.source, v: available[kind],
  });
  const url = `/api/preview?${query}`;
  if (image.getAttribute('src') !== url) image.src = url;
}

async function refreshData(switching = false) {
  if (state.request && !switching) return;
  if (state.request) state.request.abort();
  const request = new AbortController();
  state.request = request;
  const headers = state.etag && state.data?.dataset.id === state.scene
    ? { 'If-None-Match': state.etag } : {};
  const query = state.scene ? `?scene=${encodeURIComponent(state.scene)}` : '';
  try {
    const response = await fetch(`/api/dashboard${query}`, { headers, signal: request.signal, cache: 'no-store' });
    if (response.status !== 304) {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      if (request !== state.request) return;
      state.etag = response.headers.get('ETag');
      state.data = data;
      state.scene = data.dataset.id;
      renderDataset();
    } else if (element('connection').classList.contains('is-offline')) {
      renderRun();
    }
    connection('is-live', '自动刷新');
    element('checked-time').textContent = `最近检查 ${clock.format(new Date())}`;
  } catch (error) {
    if (error.name === 'AbortError') return;
    connection('is-offline', '连接中断');
    notice(state.data ? '暂时读不到数据。页面保留上一次结果，稍后自动重试。' : '无法读取实验数据，正在重试。');
  } finally {
    if (request === state.request) state.request = null;
  }
}

element('scene').addEventListener('change', () => {
  state.scene = element('scene').value;
  refreshData(true);
});
element('run').addEventListener('change', renderRun);
element('split').addEventListener('change', renderSplit);
element('frame').addEventListener('change', renderPreview);
element('refresh').addEventListener('click', () => refreshData());
element('views').addEventListener('click', (event) => {
  const button = event.target.closest('button[data-view]');
  if (!button || button.disabled) return;
  state.view = button.dataset.view;
  renderPreview();
});
element('preview').addEventListener('error', () => {
  element('image-square').hidden = true;
  element('image-placeholder').textContent = '预览图暂时不可读';
  element('image-placeholder').hidden = false;
});

refreshData();
setInterval(refreshData, 2000);
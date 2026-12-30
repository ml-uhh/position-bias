'use strict';

const $ = selector => document.querySelector(selector);
const svgNS = 'http://www.w3.org/2000/svg';

function illustrate() {
  if (!window.POSITION_BIAS_DATA || !window.POSITION_BIAS_DATA.frames) return;
  const threads = $('#threads');
  const frames = window.POSITION_BIAS_DATA.frames.adaptive;
  const norm = Math.log1p(400);
  const samples = 48;
  const x0 = 22;
  const x1 = 578;
  const base = 384;
  const hScale = 480;
  const add = (tag, attrs) => {
    const node = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    threads.append(node);
  };
  const layers = [8, 14, 20, 26, 32, 36];
  const opacities = ['.22', '.30', '.40', '.52', '.68', '.96'];
  const widths = ['1.2', '1.3', '1.4', '1.55', '1.75', '2.6'];
  layers.forEach((layer, idx) => {
    const profile = frames[layer];
    const last = profile.length - 1;
    const pts = [];
    for (let i = 0; i <= samples; i++) {
      const value = Math.log1p(400 * profile[Math.round(i * last / samples)]) / norm;
      const x = x0 + (i / samples) * (x1 - x0);
      const y = base - Math.min(value, .65) * hScale;
      pts.push(x.toFixed(1) + ',' + y.toFixed(1));
    }
    const d = 'M' + pts.join(' L');
    if (layer === 36) {
      add('path', {d: d + ' L' + x1 + ',' + base + ' L' + x0 + ',' + base + ' Z', fill: 'url(#area-fill)'});
    }
    add('path', {
      d,
      fill: 'none',
      stroke: layer === 36 ? '#b8f5d2' : 'url(#tint)',
      'stroke-opacity': opacities[idx],
      'stroke-width': widths[idx],
      'stroke-linejoin': 'round',
      'stroke-linecap': 'round'
    });
  });
}
illustrate();

const methods = [
  ['attention', 'Attention only', 'All weight on attention', 'Baseline'],
  ['fixed', 'Fixed residual', 'Equal weight on both branches', 'Baseline'],
  ['adaptive', 'Adaptive residual', 'Balance measured at each layer', 'Our approach']
];
const series = [...methods, ['measured', 'Measured influence', 'From input gradients', 'Pretrained model']];
const pct = value => Number((100 * value).toFixed(3)) + '%';
const tokenShare = value => value > 0 && value < .00001 ? '<0.001%' : pct(value);
function regionShare(profile, from, to) {
  const start = Math.round(profile.length * from);
  const end = Math.round(profile.length * to);
  const percent = 100 * profile.slice(start, end).reduce((a, b) => a + b, 0);
  if (percent >= 99.95) return '100%';
  if (percent >= 99.5) return 'over 99%';
  if (percent <= .05) return '0%';
  if (percent < .5) return 'under 1%';
  return Math.round(percent) + '%';
}

const fineBounds = [.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100];
const playbackBounds = [4, 20, 100];
const logK = 300;
const logNorm = Math.log1p(logK);
const logTicks = [0, .01, .1, 1];
const scaleLabels = {
  separate: 'Separate linear scales per panel',
  linear: 'Shared linear scale (0–100%)',
  log: 'Shared log scale (0–100%)'
};
function ceiling(value, bounds = fineBounds) {
  return (bounds.find(n => n >= value * 104) || 100) / 100;
}

function comparison(root, n) {
  const id = root.id + '-token';
  root.innerHTML = '<div class="plot-tools"><div class="legend">' +
    '<span><svg class="swatch" viewBox="0 0 22 14" width="22" height="14" aria-hidden="true">' +
    '<path d="M1 2.5h20" stroke="var(--blue)" stroke-width="2.4" stroke-linecap="round"/>' +
    '<path d="M1 7h20" stroke="var(--ochre)" stroke-width="2.4" stroke-linecap="round"/>' +
    '<path d="M1 11.5h20" stroke="var(--green)" stroke-width="2.4" stroke-linecap="round"/></svg>Prediction</span>' +
    '<span><svg class="swatch" viewBox="0 0 22 14" width="22" height="14" aria-hidden="true">' +
    '<path d="M1 4.5h20" stroke="#182726" stroke-width="2.4" stroke-linecap="round"/>' +
    '<path d="M1 9.5h20" stroke="#182726" stroke-width="1.8" stroke-dasharray="4.5 3.25"/></svg>Measured</span></div>' +
    '<div class="scale" role="group" aria-label="Vertical scale">' +
    '<button type="button" data-scale="separate" aria-pressed="true">Per panel</button>' +
    '<button type="button" data-scale="linear" aria-pressed="false">Linear</button>' +
    '<button type="button" data-scale="log" aria-pressed="false">Log</button></div></div>' +
    '<div class="panels"></div><div class="reading"><span></span>' +
    '<span>Agreement ranges from 0 to 1 (exact match).</span></div>' +
    '<details class="inspect"><summary>Inspect a token</summary><div class="inspector">' +
    '<label for="' + id + '">Position <span></span></label>' +
    '<input type="range" min="1" max="' + n + '" value="' + n/2 + '" id="' + id + '">' +
    '</div><div class="inspect-values"></div></details>';
  const scaleButtons = [...root.querySelectorAll('.scale button')];
  let scaleMode = 'separate';
  const inspect = root.querySelector('.inspect');
  const range = inspect.querySelector('input');
  const readout = inspect.querySelector('.inspect-values');
  const rows = series.map(([,label]) => {
    const row = document.createElement('div');
    row.innerHTML = '<span>' + label + '</span><b></b>';
    readout.append(row);
    return row.querySelector('b');
  });
  let profiles, distances, hover = null;
  const panelBounds = root.id === 'falcon' ? playbackBounds : fineBounds;
  const panels = series.map(([key, name, gloss, role]) => {
    const reference = key === 'measured';
    const panel = document.createElement('div');
    panel.className = 'panel ' + key;
    panel.innerHTML = '<div class="panel-head"><span class="role">' + role + '</span><h3>' + name + '</h3></div>' +
      '<p class="gloss">' + gloss + '</p><svg role="img"></svg>' +
      (reference ? '<p class="metric metric-note"><span>Final layer</span></p>' :
        '<div class="metric"><div class="metric-row"><span>Agreement with measured</span><strong></strong></div>' +
        '<div class="meter" aria-hidden="true"><span class="meter-fill"></span></div></div>') +
      '<span class="tip" hidden></span>';
    root.querySelector('.panels').append(panel);
    const svg = panel.querySelector('svg');
    const tip = panel.querySelector('.tip');
    const metricBox = panel.querySelector('.metric');
    const metric = reference ? null : metricBox.querySelector('strong');
    const meterFill = reference ? null : metricBox.querySelector('.meter-fill');
    let left, right, X, Y, bottom, lastScale = null;
    function draw(mode, sharedMax) {
      const profile = profiles[key];
      const overlay = !reference && distances ? profiles.measured : null;
      const isLog = mode === 'log';
      const limit = isLog ? 1 : (sharedMax || ceiling(Math.max(...profile, ...(overlay || [])), panelBounds));
      const w = svg.clientWidth;
      const h = svg.clientHeight;
      if (!w || !h) return;
      const scaleKey = mode + ':' + limit;
      const shifted = lastScale !== null && scaleKey !== lastScale;
      lastScale = scaleKey;
      left = 44;
      right = w - 13;
      bottom = h - 25;
      X = i => left + i / (n - 1) * (right - left);
      Y = isLog
        ? p => bottom - (bottom - 12) * Math.log1p(logK * p) / logNorm
        : p => bottom - (bottom - 12) * p / limit;
      const path = values => 'M' + values.map((p,i) => X(i).toFixed(2) + ',' + Y(p).toFixed(2)).join(' ');
      const text = (x,y,anchor,label,cls) => '<text class="plot-text' + (cls ? ' ' + cls : '') +
        '" x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + label + '</text>';
      const ticks = isLog ? logTicks : [0, limit / 2, limit];
      const grid = ticks.map(p =>
        '<path class="grid" d="M' + left + ' ' + Y(p) + 'H' + right + '"/>' +
        text(left-6,Y(p)+4,'end',pct(p),p > 0 && shifted ? 'shifted' : '')).join('');
      svg.setAttribute('aria-label', `${name}${reference ? ' at the final layer' : ''}. First quarter receives ${regionShare(profile, 0, .25)} of influence and last quarter receives ${regionShare(profile, .75, 1)}.${overlay ? ` Measured share ${regionShare(overlay, 0, .25)} in the first quarter and ${regionShare(overlay, .75, 1)} in the last.` : ''}`);
      svg.innerHTML = grid + text(left,h-5,'middle','First') + text((left+right)/2,h-5,'middle','Middle') +
        text(right,h-5,'middle','Last') + '<path class="' + (reference ? 'actual' : 'pred') +
        '" d="' + path(profile) + '"/>' +
        (overlay ? '<path class="obs" d="' + path(overlay) + '"/>' : '') +
        '<g class="cursor" visibility="hidden"><path class="guide"/><circle class="point" r="4"/></g>';
      if (reference) {
        panel.classList.toggle('waiting', !distances);
        return;
      }
      const a = distances ? Math.min(1, Math.max(0, 1 - distances[key])) : null;
      metricBox.classList.toggle('pending', a === null);
      metric.textContent = a !== null ? a.toFixed(2) : '—';
      if (a === null) metric.setAttribute('aria-label', 'evaluated at final layer');
      else metric.removeAttribute('aria-label');
      meterFill.style.width = a !== null ? (a * 100).toFixed(1) + '%' : '0%';
    }
    function mark(i, hovering) {
      const cursor = svg.querySelector('.cursor');
      if (!cursor) return;
      tip.hidden = !hovering;
      cursor.setAttribute('visibility', i === null ? 'hidden' : 'visible');
      if (i === null) return;
      const x = X(i);
      const value = profiles[key][i];
      cursor.firstElementChild.setAttribute('d', 'M' + x + ' 12V' + bottom);
      cursor.lastElementChild.setAttribute('cx', x);
      cursor.lastElementChild.setAttribute('cy', Y(value));
      if (hovering) {
        tip.classList.toggle('at-left', i > n/2);
        tip.style.top = (svg.offsetTop + 1) + 'px';
        tip.textContent = 'Token ' + (i+1) + ' · ' + tokenShare(value) +
          (!reference && distances ? '\nMeasured ' + tokenShare(profiles.measured[i]) : '');
      }
    }
    function index(e) {
      const x = e.clientX - svg.getBoundingClientRect().left;
      return Math.max(0, Math.min(n-1, Math.round((x-left) * (n-1) / (right-left))));
    }
    svg.onpointermove = e => {
      if (e.pointerType === 'touch') return;
      hover = index(e);
      showPosition();
    };
    svg.onpointerleave = svg.onpointercancel = () => { hover = null; showPosition(); };
    svg.onclick = e => {
      range.value = index(e) + 1;
      inspect.open = true;
      hover = null;
      showPosition();
      if (e.pointerType === 'touch') inspect.scrollIntoView({block: 'nearest'});
    };
    return {draw,mark};
  });
  function showPosition() {
    if (!profiles) return;
    const pinned = Number(range.value) - 1;
    const active = hover !== null ? hover : (inspect.open ? pinned : null);
    panels.forEach(panel => panel.mark(active, hover !== null));
    if (!inspect.open) return;
    inspect.querySelector('label span').textContent = (pinned + 1) + ' / ' + n;
    rows.forEach((row, j) => { row.textContent = tokenShare(profiles[series[j][0]][pinned]); });
    range.setAttribute('aria-valuetext', (pinned + 1) + ' of ' + n + '. ' + rows.map(row => row.previousElementSibling.textContent + ' ' + row.textContent).join(', '));
  }
  function draw() {
    if (!profiles) return;
    // Keep the shared linear axis fixed across Falcon playback, including the initial point mass.
    const sharedLinearLimit = scaleMode === 'linear' ? (root.id === 'falcon' ? 1 : ceiling(Math.max(...Object.values(profiles).flat()))) : null;
    root.querySelector('.reading span').textContent = 'Influence by input position · ' + scaleLabels[scaleMode];
    panels.forEach(panel => panel.draw(scaleMode, sharedLinearLimit));
    showPosition();
  }
  scaleButtons.forEach(button => {
    button.onclick = () => {
      if (scaleMode === button.dataset.scale) return;
      scaleMode = button.dataset.scale;
      scaleButtons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
      draw();
    };
  });
  range.oninput = () => { hover = null; showPosition(); };
  inspect.ontoggle = showPosition;
  new ResizeObserver(draw).observe(root.querySelector('.panels'));
  return (nextProfiles, nextDistances) => {
    profiles = nextProfiles;
    distances = nextDistances;
    draw();
  };
}

function animateFalcon(data) {
  const update = comparison($('#falcon'), data.n);
  const play = $('#play');
  const slider = $('#depth');
  const finalBtn = $('#final');
  const status = $('#announcement');
  const note = $('#frame-note');
  $('#falcon').insertBefore(note, $('#falcon .inspect'));
  let timer = null;
  function show(layer) {
    const final = layer === data.depth;
    slider.value = layer;
    $('#depth-value').textContent = layer + ' / ' + data.depth;
    slider.setAttribute('aria-valuetext', layer + ' of ' + data.depth);
    finalBtn.disabled = final;
    const current = Object.fromEntries(methods.map(([k]) => [k, data.frames[k][layer]]));
    current.measured = data.measured;
    update(current, final ? data.w1 : null);
    note.textContent = layer === 0
      ? 'Before any mixing, all influence starts at the last token.'
      : `The first quarter of the prompt receives ${regionShare(current.attention, 0, .25)} of the influence with attention only, ${regionShare(current.fixed, 0, .25)} with fixed mixing and ${regionShare(current.adaptive, 0, .25)} with adaptive mixing. The last quarter retains ${regionShare(current.attention, .75, 1)}, ${regionShare(current.fixed, .75, 1)} and ${regionShare(current.adaptive, .75, 1)}, respectively.${final ? ` We measured ${regionShare(data.measured, 0, .25)} in the first quarter and ${regionShare(data.measured, .75, 1)} in the last.` : ''}`;
    play.querySelector('span').textContent = timer !== null ? 'Pause' : layer && !final ? 'Resume' : 'Play layers';
    play.querySelector('use').setAttribute('href', timer !== null ? '#pause-icon' : '#play-icon');
  }
  function stop(layer) {
    clearInterval(timer);
    timer = null;
    show(layer);
    status.textContent = 'Layer ' + layer + '. ' + note.textContent;
  }
  play.onclick = () => {
    if (timer !== null) return stop(Number(slider.value));
    let layer = Number(slider.value) % data.depth;
    timer = setInterval(() => {
      layer++;
      if (layer === data.depth) stop(layer);
      else show(layer);
    }, 290);
    show(layer);
    status.textContent = 'Playing from layer ' + layer;
  };
  slider.oninput = () => {
    clearInterval(timer);
    timer = null;
    show(Number(slider.value));
  };
  slider.onchange = () => { status.textContent = note.textContent; };
  finalBtn.onclick = () => stop(data.depth);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer !== null) stop(Number(slider.value));
  });
  show(data.depth);
}

function compareModels(data) {
  const update = comparison($('#rotary'), data.n);
  const select = $('#rope-model');
  const meta = $('#model-meta');
  const groups = new Map();
  data.models.forEach((model, i) => {
    if (!groups.has(model.group)) {
      const optgroup = document.createElement('optgroup');
      optgroup.label = model.group;
      groups.set(model.group, optgroup);
      select.append(optgroup);
    }
    groups.get(model.group).append(new Option(model.name, i));
  });
  select.onchange = () => {
    const model = data.models[Number(select.value)];
    update(model.profiles, model.w1);
    meta.textContent = model.encoding + ' · FineWeb-Edu · ' + data.n + ' tokens';
    $('#model-status').textContent = model.name + ' (' + model.encoding + '). Agreement with measured: ' +
      methods.map(([k,label]) => label + ' ' + (1 - model.w1[k]).toFixed(2)).join(', ');
  };
  select.onchange();
}

function mount(id, init) {
  const section = document.getElementById(id);
  const interactive = section.querySelector('.interactive');
  const fallback = section.querySelector('.fallback');
  try {
    interactive.hidden = false;
    init(window.POSITION_BIAS_DATA);
    fallback.hidden = true;
  } catch (error) {
    interactive.hidden = true;
    console.error('Unable to load figure', error);
  }
}
if (window.POSITION_BIAS_DATA) {
  mount('animation', animateFalcon);
  mount('rope', compareModels);
}

const citeDialog = $('#cite-dialog');
const citeOpens = [...document.querySelectorAll('.cite-open')];
const citeClose = $('#cite-close');
const copyBib = $('#copy-bib');
if (citeDialog && citeOpens.length) {
  let resetTimer = null;
  citeOpens.forEach(btn => { btn.onclick = () => citeDialog.showModal(); });
  if (citeClose) citeClose.onclick = () => citeDialog.close();
  citeDialog.onclick = (e) => { if (e.target === citeDialog) citeDialog.close(); };
  citeDialog.addEventListener('close', () => {
    clearTimeout(resetTimer);
    if (copyBib) copyBib.textContent = 'Copy BibTeX';
  });
  if (copyBib) {
    copyBib.onclick = async () => {
      const bib = $('#bibtex');
      const text = bib.textContent;
      let ok = false;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        try {
          await navigator.clipboard.writeText(text);
          ok = true;
        } catch {}
      }
      if (!ok) {
        const range = document.createRange();
        range.selectNodeContents(bib);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        try { ok = document.execCommand('copy'); } catch {}
      }
      clearTimeout(resetTimer);
      copyBib.textContent = ok ? 'Copied' : 'Select & copy';
      resetTimer = setTimeout(() => { copyBib.textContent = 'Copy BibTeX'; }, 1800);
    };
  }
}

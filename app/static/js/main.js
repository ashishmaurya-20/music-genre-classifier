/* ── PANEL NAVIGATION ─────────────────────────────── */
document.querySelectorAll('.nav-item').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const target = link.dataset.panel;

    document.querySelectorAll('.nav-item').forEach(l => l.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));

    link.classList.add('active');
    document.getElementById('panel-' + target).classList.add('active');
  });
});

/* ── DRAG & DROP ──────────────────────────────────── */
const uploadZone = document.getElementById('uploadZone');
const fileInput  = document.getElementById('fileInput');

uploadZone.addEventListener('dragover', e => {
  e.preventDefault();
  uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

uploadZone.addEventListener('click', e => {
  if (e.target.tagName !== 'BUTTON') fileInput.click();
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

/* ── LOADING MESSAGES ─────────────────────────────── */
const LOADING_MSGS = [
  'Extracting audio features…',
  'Computing MFCCs…',
  'Analysing spectral data…',
  'Running inference…',
  'Almost there…',
];
let loadingTimer;
function startLoadingCycle() {
  let i = 0;
  const el = document.getElementById('loadingText');
  el.textContent = LOADING_MSGS[0];
  loadingTimer = setInterval(() => {
    i = (i + 1) % LOADING_MSGS.length;
    el.textContent = LOADING_MSGS[i];
  }, 1800);
}
function stopLoadingCycle() { clearInterval(loadingTimer); }

/* ── HANDLE FILE ──────────────────────────────────── */
function handleFile(file) {
  const allowed = ['.wav', '.mp3', '.ogg', '.flac'];
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
  if (!allowed.includes(ext)) {
    showError('Unsupported format. Please upload a WAV, MP3, OGG or FLAC file.');
    return;
  }

  const overlay = document.getElementById('loadingOverlay');
  overlay.style.display = 'flex';
  startLoadingCycle();

  const formData = new FormData();
  formData.append('audio', file);

  fetch('/predict', { method: 'POST', body: formData })
    .then(r => {
      if (!r.ok) {
        return r.json().then(d => { throw new Error(d.error || 'Server error ' + r.status); });
      }
      return r.json();
    })
    .then(data => {
      overlay.style.display = 'none';
      stopLoadingCycle();
      if (data.error) { showError(data.error); return; }
      renderResults(data);
    })
    .catch(err => {
      overlay.style.display = 'none';
      stopLoadingCycle();
      showError(err.message);   // now shows the REAL error
    });
}

/* ── RENDER RESULTS ───────────────────────────────── */
function renderResults(data) {
  // Hide upload, show results
  document.getElementById('uploadZone').style.display  = 'none';
  document.getElementById('resultsArea').style.display = 'block';

  // Hero
  document.getElementById('resultGenre').textContent = data.genre;
  document.getElementById('resultDesc').textContent   = data.info.desc;
  document.getElementById('resultEmoji').textContent  = data.info.emoji;
  document.getElementById('metaModel').textContent    = data.model;
  document.getElementById('metaConf').textContent     = data.confidence + '% confidence';

  // Stats row
  const statsData = [
    { val: data.stats.duration + 's',  lbl: 'Duration'  },
    { val: data.stats.tempo + ' BPM',  lbl: 'Tempo'     },
    { val: data.confidence + '%',      lbl: 'Confidence' },
    { val: data.stats.sr / 1000 + 'k', lbl: 'Sample rate' },
  ];
  document.getElementById('statsRow').innerHTML = statsData
    .map(s => `<div class="stat-box"><div class="stat-val">${s.val}</div><div class="stat-lbl">${s.lbl}</div></div>`)
    .join('');

  // Visualisations
  document.getElementById('waveImg').src = 'data:image/png;base64,' + data.waveform;
  document.getElementById('specImg').src = 'data:image/png;base64,' + data.spectrogram;

  // Breakdown bars
  const barsHtml = data.breakdown.map(item => {
    const isTop = item.genre === data.genre;
    return `
      <div class="bar-row">
        <span class="bar-genre${isTop ? ' top' : ''}">${item.genre}</span>
        <div class="bar-track">
          <div class="bar-fill${isTop ? ' top' : ''}" style="width:${item.prob}%"></div>
        </div>
        <span class="bar-pct${isTop ? ' top' : ''}">${item.prob}%</span>
      </div>`;
  }).join('');
  document.getElementById('breakdownBars').innerHTML = barsHtml;

  // Animate bars in
  requestAnimationFrame(() => {
    document.querySelectorAll('.bar-fill').forEach((el, i) => {
      el.style.width = '0%';
      setTimeout(() => {
        const target = el.parentElement.nextElementSibling.textContent;
        el.style.width = target;
      }, 50 + i * 40);
    });
  });

  // Model comparison
  const modelKeys = Object.keys(data.comparisons);
  if (modelKeys.length > 1) {
    document.getElementById('comparisonCard').style.display = 'block';
    const html = modelKeys.map(model => {
      const top = data.comparisons[model][0].genre;
      const bars = data.comparisons[model].slice(0, 5).map(item => `
        <div class="bar-row">
          <span class="bar-genre${item.genre === top ? ' top' : ''}">${item.genre}</span>
          <div class="bar-track">
            <div class="bar-fill${item.genre === top ? ' top' : ''}" style="width:${item.prob}%"></div>
          </div>
          <span class="bar-pct${item.genre === top ? ' top' : ''}">${item.prob}%</span>
        </div>`).join('');
      return `<div class="comp-model"><div class="comp-model-name">${model}</div>${bars}</div>`;
    }).join('');
    document.getElementById('comparisonContent').innerHTML = html;
  }
}

/* ── RESET ────────────────────────────────────────── */
document.getElementById('btnReset').addEventListener('click', () => {
  document.getElementById('uploadZone').style.display  = 'block';
  document.getElementById('resultsArea').style.display = 'none';
  document.getElementById('comparisonCard').style.display = 'none';
  fileInput.value = '';
});

/* ── ERROR TOAST ──────────────────────────────────── */
function showError(msg) {
  const toast = document.createElement('div');
  toast.style.cssText = `
    position:fixed; bottom:28px; left:50%; transform:translateX(-50%);
    background:#2a1010; border:1px solid #a03030; color:#f08080;
    padding:12px 24px; border-radius:8px; font-size:.88rem;
    z-index:9999; white-space:nowrap;
  `;
  toast.textContent = '⚠ ' + msg;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

// EcoSort web demo: model picker -> camera -> ONNX inference in the browser (onnxruntime-web).
// Models are the v3, seed 42 weights, converted once with convert_to_onnx.py.

const IMG_SIZE = 160;                       // v3 training resolution
const MEAN = [0.485, 0.456, 0.406];
const STD  = [0.229, 0.224, 0.225];
const LOW_CONFIDENCE = 0.6;

// Alphabetical, same order as folder.classes in the notebook (class_names.json)
const CLASSES = [
  { id: 'Berbahaya', en: 'Hazardous',  group: 'B3' },
  { id: 'Kaca',      en: 'Glass',      group: 'B3' },
  { id: 'Kardus',    en: 'Cardboard',  group: 'Kertas' },
  { id: 'Kertas',    en: 'Paper',      group: 'Kertas' },
  { id: 'Logam',     en: 'Metal',      group: 'B3' },
  { id: 'Medical',   en: 'Medical',    group: 'B3' },
  { id: 'Organik',   en: 'Organic',    group: 'Organik' },
  { id: 'Plastik',   en: 'Plastic',    group: 'Plastik' },
];
const GROUPS = [
  { id: 'B3',      name: 'B3',      desc: 'hazardous, glass, metal, medical' },
  { id: 'Kertas',  name: 'Kertas',  desc: 'paper and cardboard' },
  { id: 'Organik', name: 'Organik', desc: 'organic' },
  { id: 'Plastik', name: 'Plastik', desc: 'plastic' },
];

// `file` is the notebook's file-name prefix; the converter writes models/<file>.onnx
const MODELS = [
  { name: 'MobileNetV2',            file: 'MobileNetV2',            note: 'torchvision' },
  { name: 'MobileNetV3-Small',      file: 'MobileNetV3-Small',      note: 'torchvision' },
  { name: 'MobileNetV3-Large',      file: 'MobileNetV3-Large',      note: 'torchvision' },
  { name: 'MobileNetV4-Conv-Small', file: 'MobileNetV4_Conv_Small', note: 'timm' },
  { name: 'ShuffleNetV2',           file: 'ShuffleNetV2',           note: 'torchvision' },
  { name: 'EfficientNet-Lite0',     file: 'EfficientNet_Lite0',     note: 'timm' },
  { name: 'RegNetY-400MF',          file: 'RegNetY_400MF',          note: 'torchvision' },
  { name: 'GhostNet-100',           file: 'GhostNet_100',           note: 'timm' },
];

const $ = (id) => document.getElementById(id);
const sessions = new Map();     // model.file -> InferenceSession
let current = null;             // selected model
let stream = null;
let facing = 'environment';
let photo = null;               // canvas holding the captured / uploaded image

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
ort.env.wasm.numThreads = 1;    // GitHub Pages cannot send the headers multithreading needs

// ---------- step 1: model picker ----------
function buildPicker() {
  const box = $('models');
  MODELS.forEach((m) => {
    const b = document.createElement('button');
    b.className = 'model'; b.setAttribute('role', 'radio'); b.setAttribute('aria-checked', 'false');
    b.innerHTML = `<b>${m.name}</b><small>checking…</small>`;
    b.disabled = true; m.el = b;
    b.addEventListener('click', () => selectModel(m));
    box.appendChild(b);
  });
  // find out which .onnx files exist in /models
  MODELS.forEach(async (m) => {
    try {
      const r = await fetch(`models/${m.file}.onnx`, { method: 'HEAD' });
      m.available = r.ok;
    } catch { m.available = false; }
    m.el.disabled = !m.available;
    m.el.querySelector('small').textContent = m.available ? `${m.note} · v3 seed 42` : 'not exported yet';
  });
}

async function fetchWithProgress(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const total = +r.headers.get('Content-Length') || 0;
  if (!r.body || !total) { const buf = await r.arrayBuffer(); onProgress(1); return buf; }
  const reader = r.body.getReader(); const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; onProgress(got / total);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out.buffer;
}

async function selectModel(m) {
  if (current === m) return;
  MODELS.forEach((x) => x.el.setAttribute('aria-checked', String(x === m)));
  const st = $('modelStatus'), bar = $('bar');
  st.classList.remove('err');
  $('step2').classList.add('locked'); $('btnCamera').disabled = true;
  try {
    if (!sessions.has(m.file)) {
      st.textContent = `Loading ${m.name}…`; bar.hidden = false; bar.firstElementChild.style.width = '0%';
      const buf = await fetchWithProgress(`models/${m.file}.onnx`, (p) => { bar.firstElementChild.style.width = `${Math.round(p * 100)}%`; });
      st.textContent = `Preparing ${m.name}…`;
      sessions.set(m.file, await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] }));
    }
    current = m; bar.hidden = true;
    st.textContent = `${m.name} is ready.`;
    $('step2').classList.remove('locked'); $('btnCamera').disabled = false;
    if (photo) predict();          // switching model on an existing photo re-runs it
  } catch (e) {
    current = null; bar.hidden = true;
    st.classList.add('err'); st.textContent = `Could not load ${m.name}: ${e.message}`;
    MODELS.forEach((x) => x.el.setAttribute('aria-checked', 'false'));
  }
}

// ---------- step 2: camera / photo ----------
function setCamStatus(t, err) { const s = $('camStatus'); s.textContent = t || ''; s.classList.toggle('err', !!err); }

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setCamStatus('Camera is not available here (it needs HTTPS or localhost). Use "Upload a photo" instead.', true); return;
  }
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 1280 } }, audio: false });
  } catch (e) {
    setCamStatus('Camera permission was denied or no camera was found. Use "Upload a photo" instead.', true); return;
  }
  const v = $('video'); v.srcObject = stream; await v.play();
  v.hidden = false; $('shot').hidden = true; $('placeholder').hidden = true;
  $('btnCamera').hidden = true; $('btnCapture').hidden = false; $('btnFlip').hidden = false; $('btnRetake').hidden = true;
  setCamStatus('Point the camera at the item and press Capture.');
}

function stopCamera() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  $('video').hidden = true;
}

function showPhoto(source, w, h) {
  const c = $('shot'); c.width = w; c.height = h;
  c.getContext('2d').drawImage(source, 0, 0, w, h);
  c.hidden = false; $('placeholder').hidden = true;
  photo = c;
}

function capture() {
  const v = $('video');
  if (!v.videoWidth) return;
  showPhoto(v, v.videoWidth, v.videoHeight);
  stopCamera();
  $('btnCapture').hidden = true; $('btnFlip').hidden = true; $('btnRetake').hidden = false; $('btnCamera').hidden = true;
  setCamStatus('');
  predict();
}

async function onFile(ev) {
  const f = ev.target.files[0]; ev.target.value = '';
  if (!f) return;
  try {
    const bmp = await createImageBitmap(f, { imageOrientation: 'from-image' });
    stopCamera(); showPhoto(bmp, bmp.width, bmp.height);
    $('btnCapture').hidden = true; $('btnFlip').hidden = true; $('btnCamera').hidden = true; $('btnRetake').hidden = false;
    setCamStatus('');
    predict();
  } catch { setCamStatus('That file could not be read as an image.', true); }
}

function retake() {
  photo = null; $('shot').hidden = true; $('placeholder').hidden = false; $('step3').hidden = true;
  $('btnRetake').hidden = true; $('btnCamera').hidden = false;
  startCamera();
}

// ---------- step 3: inference ----------
function toTensor(src) {
  // Training used PIL bilinear resize of the whole image to a square (aspect ratio not kept). Same here.
  const c = document.createElement('canvas'); c.width = c.height = IMG_SIZE;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, IMG_SIZE, IMG_SIZE);
  const px = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
  const n = IMG_SIZE * IMG_SIZE, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let ch = 0; ch < 3; ch++) data[ch * n + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  }
  return new ort.Tensor('float32', data, [1, 3, IMG_SIZE, IMG_SIZE]);
}

function softmax(a) {
  const mx = Math.max(...a), e = a.map((x) => Math.exp(x - mx)), s = e.reduce((p, q) => p + q, 0);
  return e.map((x) => x / s);
}

async function predict() {
  if (!current || !photo) return;
  const sess = sessions.get(current.file);
  const t0 = performance.now();
  const out = await sess.run({ [sess.inputNames[0]]: toTensor(photo) });
  const logits = Array.from(out[sess.outputNames[0]].data);
  const ms = performance.now() - t0;
  render(softmax(logits), ms);
}

function rowHTML(name, sub, p, top) {
  return `<div class="row${top ? ' top' : ''}"><div class="name">${name}${sub ? ` <span style="color:var(--mute);font-weight:400">${sub}</span>` : ''}</div>` +
         `<div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><div class="v">${(p * 100).toFixed(1)}%</div></div>`;
}

function render(p, ms) {
  const ranked = CLASSES.map((c, i) => ({ ...c, p: p[i] })).sort((a, b) => b.p - a.p);
  const gsum = Object.fromEntries(GROUPS.map((g) => [g.id, 0]));
  ranked.forEach((c) => { gsum[c.group] += c.p; });
  const gr = GROUPS.map((g) => ({ ...g, p: gsum[g.id] })).sort((a, b) => b.p - a.p);

  $('topLabel').textContent = gr[0].name;
  $('topSub').textContent = `${gr[0].desc} · closest subclass: ${ranked[0].id} (${ranked[0].en})`;
  $('topPct').textContent = `${(gr[0].p * 100).toFixed(1)}%`;
  const w = $('warn');
  w.hidden = gr[0].p >= LOW_CONFIDENCE;
  if (!w.hidden) w.textContent = 'Low confidence. Try a closer, brighter photo with the item filling the frame, or another model.';

  $('groupBars').innerHTML = gr.map((g, i) => rowHTML(g.name, g.desc, g.p, i === 0)).join('');
  $('classBars').innerHTML = ranked.map((c, i) => rowHTML(c.id, c.en, c.p, i === 0)).join('');
  $('meta').textContent = `${current.name} · v3 seed 42 · ${IMG_SIZE}×${IMG_SIZE} input · ${ms.toFixed(0)} ms in this browser`;
  $('step3').hidden = false;
  if (hostConn && hostConn.open) hostConn.send({ result: `${gr[0].name} · ${(gr[0].p * 100).toFixed(1)}%  (closest: ${ranked[0].id})` });
  $('step3').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ---------- another device (QR code + peer-to-peer) ----------
// The computer page opens a PeerJS peer and shows its link as a QR code. The phone opens that link
// (?remote=<id>), takes the photo and sends the JPEG over a WebRTC data channel. Only the connection
// setup goes through PeerJS's public server; the photo itself goes directly between the two devices.
let hostPeer = null, hostConn = null;
const base = () => location.href.split('#')[0].split('?')[0];

function qrStatus(t, err) { const s = $('qrStatus'); s.textContent = t; s.classList.toggle('err', !!err); }

function drawQr(text) {
  const qr = qrcode(0, 'M'); qr.addData(text); qr.make();
  const n = qr.getModuleCount(), c = $('qr'), ctx = c.getContext('2d'), px = Math.floor(c.width / (n + 2));
  const off = Math.floor((c.width - px * n) / 2);
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height); ctx.fillStyle = '#000';
  for (let r = 0; r < n; r++) for (let k = 0; k < n; k++) if (qr.isDark(r, k)) ctx.fillRect(off + k * px, off + r * px, px, px);
}

function openPhonePanel() {
  $('qrPanel').hidden = false;
  if (hostPeer) return;
  if (typeof Peer === 'undefined' || typeof qrcode === 'undefined') { qrStatus('Could not load the QR and connection libraries (are you offline?).', true); return; }
  qrStatus('Creating the link…');
  hostPeer = new Peer();
  hostPeer.on('open', (id) => {
    const url = `${base()}?remote=${id}`;
    drawQr(url); $('qrLink').href = url; $('qrLink').textContent = url;
    qrStatus('Waiting for the phone…');
  });
  hostPeer.on('connection', (c) => {
    hostConn = c;
    c.on('open', () => qrStatus('Phone connected. Take the photo on the phone.'));
    c.on('data', onRemotePhoto);
    c.on('close', () => qrStatus('Phone disconnected. Scan the code again to reconnect.'));
  });
  hostPeer.on('error', (e) => { qrStatus(`Connection problem (${e.type}). Reload this page and try again.`, true); hostPeer = null; });
}

async function onRemotePhoto(data) {
  if (!(data instanceof ArrayBuffer) && !ArrayBuffer.isView(data)) return;
  try {
    const bmp = await createImageBitmap(new Blob([data], { type: 'image/jpeg' }));
    stopCamera(); showPhoto(bmp, bmp.width, bmp.height);
    $('btnCapture').hidden = true; $('btnFlip').hidden = true; $('btnCamera').hidden = true; $('btnRetake').hidden = false;
    qrStatus('Photo received from the phone.');
    if (current) predict(); else setCamStatus('Photo received. Choose a model to classify it.');
  } catch { qrStatus('The photo from the phone could not be read.', true); }
}

// ----- phone side -----
function startPhoneMode(id) {
  ['step1', 'step2', 'step3'].forEach((s) => { $(s).hidden = true; });
  $('phone').hidden = false;
  const st = (t, err) => { const s = $('pStatus'); s.textContent = t; s.classList.toggle('err', !!err); };
  if (typeof Peer === 'undefined') { st('Could not load the connection library (are you offline?).', true); return; }
  let conn = null, pstream = null;

  const stopP = () => { if (pstream) { pstream.getTracks().forEach((t) => t.stop()); pstream = null; } $('pVideo').hidden = true; };
  async function startP() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { st('Live camera is not available here. Use "Open camera app".'); return; }
    stopP();
    try { pstream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facing }, width: { ideal: 1280 } }, audio: false }); }
    catch { st('Camera permission denied. Use "Open camera app" instead.', true); return; }
    const v = $('pVideo'); v.srcObject = pstream; await v.play();
    v.hidden = false; $('pShot').hidden = true; $('pPlaceholder').hidden = true;
    $('pCapture').hidden = false; $('pFlip').hidden = false; $('pAgain').hidden = true;
    st('Connected. Point the camera at the item and press Capture.');
  }
  async function send(src, w, h) {
    const k = Math.min(1, 1280 / Math.max(w, h)), W = Math.round(w * k), H = Math.round(h * k);
    const c = $('pShot'); c.width = W; c.height = H; c.getContext('2d').drawImage(src, 0, 0, W, H);
    c.hidden = false; $('pPlaceholder').hidden = true; stopP();
    $('pCapture').hidden = true; $('pFlip').hidden = true; $('pAgain').hidden = false;
    const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.9));
    if (!conn || !conn.open) { st('Not connected to the computer page.', true); return; }
    $('pResult').textContent = '';
    conn.send(await blob.arrayBuffer());
    st('Sent. The result appears on the computer and below.');
  }

  st('Connecting to the computer page…');
  const peer = new Peer();
  peer.on('open', () => {
    conn = peer.connect(id, { reliable: true });
    conn.on('open', startP);
    conn.on('data', (d) => { if (d && d.result) $('pResult').textContent = d.result; });
    conn.on('close', () => st('The computer page was closed.', true));
  });
  peer.on('error', (e) => st(`Could not connect (${e.type}). Keep the computer page open, then scan the code again.`, true));

  $('pCapture').addEventListener('click', () => { const v = $('pVideo'); if (v.videoWidth) send(v, v.videoWidth, v.videoHeight); });
  $('pFlip').addEventListener('click', () => { facing = facing === 'environment' ? 'user' : 'environment'; startP(); });
  $('pAgain').addEventListener('click', () => { $('pResult').textContent = ''; startP(); });
  $('pFile').addEventListener('change', async (ev) => {
    const f = ev.target.files[0]; ev.target.value = '';
    if (!f) return;
    try { const b = await createImageBitmap(f, { imageOrientation: 'from-image' }); await send(b, b.width, b.height); }
    catch { st('That file could not be read as an image.', true); }
  });
}

// ---------- wiring ----------
$('btnCamera').addEventListener('click', startCamera);
$('btnCapture').addEventListener('click', capture);
$('btnRetake').addEventListener('click', retake);
$('btnFlip').addEventListener('click', () => { facing = facing === 'environment' ? 'user' : 'environment'; startCamera(); });
$('file').addEventListener('change', onFile);
$('btnPhone').addEventListener('click', openPhonePanel);
const REMOTE = new URLSearchParams(location.search).get('remote');
if (REMOTE) startPhoneMode(REMOTE); else buildPicker();

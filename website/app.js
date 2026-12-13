// Demo section: stored example results appear at once; the live model runs on the public Hugging Face Space through the
// Gradio JavaScript client, loaded only when someone presses "Run". No keys, no cookies, no trackers.
const SPACE = new URLSearchParams(location.search).get('space') || 'ashik1236/ultrasound-lesion-classification';  // ?space= for local testing
const CLIENT = 'https://cdn.jsdelivr.net/npm/@gradio/client@2.8.0/dist/browser.js';
const NAMES = { B: 'DINOv3 ViT-L/16 (crop)', C: 'ConvNeXt-Tiny (crop)', D: 'DenseNet-121 (crop)', G: 'ConvNeXt-Tiny (whole image)' };

const $ = (id) => document.getElementById(id);
const status = $('status'), run = $('run');
let current = null;      // {blob, name} sent to the live model
let app = null;          // connected Gradio client, reused

function setStatus(text, kind = '') { status.textContent = text; status.className = 'status ' + kind; }

function rejected(reasons) {
  $('placeholder').hidden = true; $('out').hidden = true; $('rejected').hidden = false;
  $('rejected').textContent = 'Not analysed: this does not look like a breast ultrasound image. The demo only accepts B-mode ' +
    'breast ultrasound scans. ' + reasons.join(' ');
}

function show(r, kind) {
  $('placeholder').hidden = true; $('rejected').hidden = true; $('out').hidden = false;
  $('kind').textContent = kind;
  const w = r.input_warnings || [];
  $('inwarn').hidden = !w.length;
  $('inwarn').textContent = w.length ? 'Warning: ' + w.join(' ') + ' This result may be meaningless.' : '';
  const p = r.probability_malignant, t = r.threshold;
  $('verdict').innerHTML = `<span class="${r.prediction}">${r.prediction === 'malignant' ? 'Malignant' : 'Benign'}</span>`;
  $('barfill').style.width = `${(p * 100).toFixed(1)}%`;
  $('barthr').style.left = `${(t * 100).toFixed(1)}%`;
  $('probline').textContent = `Probability of malignancy ${p.toFixed(3)} · decision threshold ${t.toFixed(3)}` +
    (r.reference ? ` · reference label: ${r.reference}` : '');
  $('img-lesion').src = r.lesion; $('img-cam').src = r.gradcam;
  $('members').innerHTML = Object.entries(r.members || {})
    .map(([k, v]) => `<tr><td>${NAMES[k] || k}</td><td>${Number(v).toFixed(3)}</td></tr>`).join('');
}

async function loadExamples() {
  try {
    const rows = await (await fetch('examples/examples.json')).json();
    const box = $('examples');
    rows.forEach((r, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'ex'; b.setAttribute('aria-pressed', 'false');
      b.innerHTML = `<img src="${r.image}" alt="Example ${i + 1}: ${r.source}" loading="lazy"><span>${r.source.split(' (')[0]}, ${r.reference}</span>`;
      b.onclick = async () => {
        box.querySelectorAll('.ex').forEach((x) => x.setAttribute('aria-pressed', 'false'));
        b.setAttribute('aria-pressed', 'true');
        show(r, 'Stored result, published model');
        $('preview').hidden = true; $('file').value = '';
        current = { url: r.original, name: r.id + '.png' };    // original image, fetched only if the live model is run
        run.disabled = false; setStatus('Stored result shown. Press "Run the live model" to compute it again on the Space.');
      };
      box.appendChild(b);
    });
    box.querySelector('.ex')?.click();
  } catch (e) {
    setStatus('Could not load the stored examples.', 'err');
  }
}

$('file').addEventListener('change', (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (f.size > 10 * 1024 * 1024) { setStatus('Please choose an image smaller than 10 MB.', 'err'); return; }
  document.querySelectorAll('.ex').forEach((x) => x.setAttribute('aria-pressed', 'false'));
  const pv = $('preview'); pv.src = URL.createObjectURL(f); pv.hidden = false; pv.alt = 'Uploaded image';
  current = { blob: f, name: f.name };
  run.disabled = false; setStatus('Ready. Press "Run the live model".');
});

run.addEventListener('click', async () => {
  if (!current) return;
  run.disabled = true;
  const t0 = Date.now();
  const tick = setInterval(() => setStatus(`Waiting for the live model… ${Math.round((Date.now() - t0) / 1000)} s (a sleeping Space can take 1 to 2 minutes to wake up)`, 'busy'), 1000);
  setStatus('Connecting to the live model…', 'busy');
  try {
    if (!app) {
      const { Client } = await import(CLIENT);
      app = await Client.connect(SPACE);
    }
    const { handle_file } = await import(CLIENT);
    const blob = current.blob || await (await fetch(current.url)).blob();
    const res = await app.predict('/predict', { image: handle_file(new File([blob], current.name, { type: blob.type || 'image/png' })) });
    const [, lesion, cam, d] = res.data;
    if (d.accepted === false) { rejected(d.rejection_reasons || []); setStatus('The image was not analysed.'); return; }
    show({ ...d, lesion: lesion.url, gradcam: cam.url, members: d.member_probabilities }, 'Live result from the Hugging Face Space');
    setStatus(`Done in ${Math.round((Date.now() - t0) / 1000)} s.`);
  } catch (e) {
    app = null;
    console.error(e);
    const msg = String(e?.message || e);
    const space = `https://huggingface.co/spaces/${SPACE}`;
    if (/quota|runs limit|exceeded/i.test(msg)) {
      setStatus('The free GPU limit for your internet connection is used up for today (Hugging Face allows only a few runs per day for visitors who are not signed in). ', 'err');
    } else {
      setStatus('The live model is not available right now (the Space may be starting or paused). The stored examples show real outputs of the same model. ', 'err');
    }
    const a = document.createElement('a');
    a.href = space; a.target = '_blank'; a.rel = 'noopener';
    a.textContent = 'Open the demo on Hugging Face (signing in there gives more runs)';
    status.appendChild(a);
  } finally {
    clearInterval(tick); run.disabled = false;
  }
});

loadExamples();

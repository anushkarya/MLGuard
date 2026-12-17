const $ = (id) => document.getElementById(id);
let latest = null;
let liveAvailable = false;
let authRequired = false;
let apiClientPromise = null;

async function callGradioApi(name, args = []) {
  if (!apiClientPromise) {
    apiClientPromise = import('https://cdn.jsdelivr.net/npm/@gradio/client@2.7.2/dist/index.min.js')
      .then(({Client}) => Client.connect(window.location.origin, {record_history: false}));
  }
  try {
    const client = await apiClientPromise;
    const data = (await client.predict(`/${name}`, args)).data;
    return Array.isArray(data) && data.length === 1 ? data[0] : data;
  } catch {
    apiClientPromise = null;
    throw new Error('The MLGuard Gradio service could not complete this request.');
  }
}

async function loadMode() {
  try {
    const state = await callGradioApi('status');
    liveAvailable = Boolean(state.available);
    authRequired = Boolean(state.auth_required);
    $('mode-label').textContent = state.mode + (state.model ? ` · ${state.model}` : '') + (liveAvailable ? '' : ` · ${state.error || 'LIVE INFERENCE UNAVAILABLE'}`);
    $('mode-label').parentElement.classList.toggle('adaption', state.mode === 'adaption');
    $('access-panel').classList.toggle('hidden', !authRequired);
    $('live-unavailable').textContent = liveAvailable ? '' : (state.error || 'Live inference is unavailable. The precomputed demo remains available.');
    $('live-unavailable').classList.toggle('hidden', liveAvailable);
    $('run-button').disabled = !liveAvailable;
    if (!liveAvailable) $('run-button').textContent = 'LIVE AUDIT UNAVAILABLE';
  } catch {
    liveAvailable = false;
    $('mode-label').textContent = 'API UNAVAILABLE';
    $('live-unavailable').textContent = 'Live inference status is unavailable. The precomputed demo may still be available.';
    $('live-unavailable').classList.remove('hidden');
    $('run-button').disabled = true;
    $('run-button').textContent = 'LIVE AUDIT UNAVAILABLE';
  }
}

$('description').addEventListener('input', (event) => $('char-count').textContent = `${event.target.value.length.toLocaleString()} / 20,000`);
$('audit-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const description = $('description').value.trim();
  if (!description) { $('description').focus(); return; }
  if (!liveAvailable) { $('live-unavailable').textContent = 'Live inference is unavailable. Use the precomputed demo or contact the Space owner.'; $('live-unavailable').classList.remove('hidden'); return; }
  const accessToken = $('access-token').value;
  if (authRequired && !accessToken) { $('result-body').classList.add('hidden'); $('error-box').textContent = 'Enter the Space reviewer access token to run a live audit.'; $('error-box').classList.remove('hidden'); $('results').classList.remove('hidden'); $('results').scrollIntoView({behavior:'smooth',block:'start'}); return; }
  $('results').classList.add('hidden'); $('error-box').classList.add('hidden'); $('result-body').classList.add('hidden');
  $('progress').classList.remove('hidden'); $('run-button').disabled = true; $('run-button').textContent = 'AUDITING…';
  document.querySelectorAll('.stage').forEach((node, i) => node.classList.toggle('active', i === 0));
  try {
    // The Gradio client forwards Hugging Face's Space auth headers required by ZeroGPU.
    const reply = await callGradioApi('audit', [description, accessToken]);
    if (!reply || typeof reply !== 'object' || !reply.body) throw new Error('The audit service returned an invalid response.');
    if (reply.http_status !== 200) {
      const body = reply.body;
      throw new Error(`${body.code ? `[${body.code}] ` : ''}${body.error || `Request failed (${reply.http_status})`}`);
    }
    // Stages indicate request flow and only advance after the API has returned.
    const payload = reply.body;
    document.querySelectorAll('.stage').forEach(node => node.classList.add('active'));
    render(payload); $('progress-state').textContent = 'AUDIT COMPLETE';
    $('results').classList.remove('hidden'); $('result-body').classList.remove('hidden'); $('results').scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) {
    $('results').classList.remove('hidden'); $('error-box').textContent = error.message; $('error-box').classList.remove('hidden'); $('results').scrollIntoView({behavior:'smooth',block:'start'});
  } finally { $('access-token').value = ''; $('progress').classList.add('hidden'); $('run-button').disabled = !liveAvailable; $('run-button').innerHTML = liveAvailable ? 'RUN AUDIT <span>↗</span>' : 'LIVE AUDIT UNAVAILABLE'; }
});

async function showDemo() {
  $('demo-button').disabled = true;
  try {
    const payload = await callGradioApi('demo');
    render(payload);
    $('error-box').classList.add('hidden');
    $('results').classList.remove('hidden'); $('result-body').classList.remove('hidden');
    $('results').scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) {
    $('results').classList.remove('hidden'); $('error-box').textContent = error.message; $('error-box').classList.remove('hidden');
  } finally { $('demo-button').disabled = false; }
}

function render(payload) {
  latest = payload; const {issues,metric_checks:checks} = payload.result;
  const isDemo = payload.mode === 'demo';
  const status = issues.length ? 'REVIEW REQUIRED' : checks.length ? 'METRIC ISSUES' : 'NO ISSUES DETECTED';
  $('audit-ref').textContent = payload.reference; $('status-text').textContent = status;
  $('status-block').classList.toggle('warning', issues.length > 0 || checks.length > 0);
  $('status-detail').textContent = isDemo ? 'Fixed sample result; no hosted inference request was made.' : issues.length ? 'Methodological findings detected. Review evidence and limitations.' : checks.length ? 'Reported metrics differ from calculations.' : 'No supported concerns identified by this inference mode.';
  $('demo-banner').classList.toggle('hidden', !isDemo);
  $('issue-count').textContent = issues.length.toString().padStart(2,'0'); $('metric-count').textContent = checks.length.toString().padStart(2,'0'); $('inference-mode').textContent = isDemo ? 'PRECOMPUTED DEMO · NO LIVE INFERENCE' : payload.mode === 'adaption' ? `Adaption · ${payload.model || 'configured model'}` : payload.mode === 'rule_based' ? 'Rule-based fallback' : payload.mode;
  const labels = {TARGET_LEAKAGE:['Target leakage','The target or outcome appears to be included in, or used to derive, an input feature.'],PREPROCESSING_LEAKAGE:['Preprocessing leakage','A preprocessing step appears to use information beyond the training partition.'],TEMPORAL_LEAKAGE:['Temporal leakage','A predictor may contain information from after the prediction time.'],DUPLICATE_CONTAMINATION:['Duplicate contamination','Duplicate or closely matching records may cross the evaluation split.'],INVALID_SPLIT:['Invalid split','The split may violate temporal, group, or other independence requirements.']};
  $('issues-list').innerHTML = issues.length ? issues.map(code => `<details class="issue-item" open><summary><strong>${escapeHtml(labels[code]?.[0] || code)} <span class="mono">/ ${escapeHtml(code)}</span></strong></summary><p>${escapeHtml(labels[code]?.[1] || 'Potential methodological issue detected.')}</p><p class="mono muted">Evidence excerpt: ${escapeHtml(evidenceFor(payload.description, code))}</p></details>`).join('') : '<div class="no-issues">✓ NO SUPPORTED LEAKAGE LABELS</div>';
  $('metrics-list').innerHTML = checks.length ? `<table class="metrics-table"><thead><tr><th>METRIC</th><th>REPORTED</th><th>CALCULATED</th><th>STATUS</th></tr></thead><tbody>${checks.map(c => `<tr><td>${escapeHtml(c.field.toUpperCase())}</td><td>${fmt(c.reported)}</td><td>${fmt(c.correct)}</td><td class="bad">✕ INCORRECT</td></tr>`).join('')}</tbody></table>` : '';
  $('metric-empty').classList.toggle('hidden', checks.length > 0);
  $('json-output').textContent = JSON.stringify(payload.result, null, 2);
}
function evidenceFor(text, code) {
  const cues = {TARGET_LEAKAGE:/target|outcome|label|feature/i,PREPROCESSING_LEAKAGE:/scal|standard|normaliz|imput|preprocess|full dataset/i,TEMPORAL_LEAKAGE:/future|next.day|t\s*\+\s*1|after the event|later/i,DUPLICATE_CONTAMINATION:/duplicat|copy|matching|near.identical/i,INVALID_SPLIT:/random|split|patient|device|time.series|temporal/i};
  const sentence = text.split(/(?<=[.!?])\s+/).find(s => cues[code]?.test(s));
  return sentence || text.slice(0,220);
}
function fmt(n) { return Number(n).toFixed(4).replace(/0+$/,'').replace(/\.$/,''); }
function escapeHtml(value) { return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
async function copyJson() { if (!latest) return; await navigator.clipboard.writeText(JSON.stringify(latest.result,null,2)); const b=$('copy-json'); b.textContent='COPIED ✓'; setTimeout(()=>b.textContent='COPY JSON ↗',1200); }
$('copy-json').addEventListener('click', copyJson); $('copy-inline').addEventListener('click', copyJson);
$('demo-button').addEventListener('click', showDemo);

// Procedural particle field, drawn locally without remote visualization services.
(() => {const canvas=$('particle-art'),ctx=canvas.getContext('2d');let w,h,pts=[];function resize(){const r=canvas.getBoundingClientRect(),d=devicePixelRatio||1;w=canvas.width=r.width*d;h=canvas.height=r.height*d;ctx.setTransform(d,0,0,d,0,0);pts=Array.from({length:430},(_,i)=>({a:Math.random()*Math.PI*2,r:.22+Math.random()*.42,s:Math.random()*2.2,c:i%4===0?'#ff632b':i%7===0?'#4ea6ff':'#d6ff00'}));}function draw(t){const cw=w/(devicePixelRatio||1),ch=h/(devicePixelRatio||1);ctx.clearRect(0,0,cw,ch);const cx=cw*.55,cy=ch*.51,R=Math.min(cw,ch)*.45;for(let i=0;i<pts.length;i++){let p=pts[i],a=p.a+t*.00012,rr=R*p.r*(1+.06*Math.sin(a*3+t*.0005));let x=cx+Math.cos(a)*rr*1.15,y=cy+Math.sin(a)*rr*.72;ctx.fillStyle=p.c;ctx.globalAlpha=.28+.55*(.5+.5*Math.sin(a*4));ctx.fillRect(x,y,p.s,p.s);if(i%6===0){let q=pts[(i+17)%pts.length],aa=q.a+t*.00012,rx=cx+Math.cos(aa)*R*q.r*1.15,ry=cy+Math.sin(aa)*R*q.r*.72;if(Math.hypot(x-rx,y-ry)<31){ctx.strokeStyle=p.c;ctx.globalAlpha=.12;ctx.lineWidth=.5;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(rx,ry);ctx.stroke();}}}ctx.globalAlpha=1;requestAnimationFrame(draw);}new ResizeObserver(resize).observe(canvas);resize();requestAnimationFrame(draw);})();
loadMode();
import * as B from "./bench.js";
const S = { view:"overview", runs:[], pick:null, detail:null, comp:null, board:[], busy:false };
const mainCtn = document.querySelector("#mainCtn");
const flashEl = document.querySelector("#flashEl");
const say = (m, bad) => { flashEl.textContent = m || ""; if (bad) flashEl.style.color = "#a00000"; else flashEl.style.color = ""; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));
const fmt = (v) => (v === null || v === undefined || (typeof v === "number" && isNaN(v)) ? "—" : (typeof v === "number" ? (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(4)) : String(v)));

function loadRuns(){ try { S.runs = JSON.parse(localStorage.getItem("acousticbench-runs-v1") || "[]"); } catch { S.runs = []; } }
function saveRuns(){ try { localStorage.setItem("acousticbench-runs-v1", JSON.stringify(S.runs)); } catch {} }

document.body.addEventListener("click", (ev) => {
  const nav = ev.target.closest("nav [data-view]");
  if (nav) { go(nav.dataset.view); return; }
  const act = ev.target.closest("[data-action]");
  if (!act || act.disabled) return;
  handle(act).catch((e) => say(e.message, true));
});
document.body.addEventListener("submit", (ev) => {
  const f = ev.target;
  if (!(f instanceof HTMLFormElement) || !f.dataset.form) return;
  ev.preventDefault();
  send(f).catch((e) => say(e.message, true));
});

function metricRows(s){
  const keys = ["accuracy","macro_f1","weighted_f1","macro_precision","macro_recall","event_f1","precision","recall","mae","rmse","median_ae","r2","ece","mean_latency_ms","p50_latency_ms","n_evaluated","n_errors"];
  return keys.filter((k) => s[k] !== undefined && s[k] !== null).map((k) => `<tr><td>${esc(k)}</td><td>${fmt(s[k])}</td></tr>`).join("");
}
function byCondTable(by){
  if (!by || !Object.keys(by).length) return "";
  const rows = Object.entries(by).map(([g, r]) => `<tr><td>${esc(g)}</td><td>${esc(r.n ?? "")}</td><td>${fmt(r.mae)}</td><td>${fmt(r.rmse)}</td></tr>`).join("");
  return `<h3>By condition</h3><table><tr><th>Group</th><th>n</th><th>MAE</th><th>RMSE</th></tr>${rows}</table>`;
}
function perClassTable(pc){
  if (!pc || !Object.keys(pc).length) return "";
  const rows = Object.entries(pc).map(([c, r]) => `<tr><td>${esc(c)}</td><td>${fmt(r.precision)}</td><td>${fmt(r.recall)}</td><td>${fmt(r.f1)}</td><td>${esc(r.support ?? "")}</td></tr>`).join("");
  return `<h3>Per class</h3><table><tr><th>Class</th><th>P</th><th>R</th><th>F1</th><th>n</th></tr>${rows}</table>`;
}
function warnList(w){
  if (!w || !w.length) return "";
  return `<h3>Warnings</h3><ul>${w.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
}
function renderRunDetail(d){
  if (!d) return '<p class="muted">Select a run on the left.</p>';
  if (d.status !== "completed") return `<h3>${esc(d.id)}</h3><p><b>Status:</b> ${esc(d.status)}</p>` + (d.error ? `<p style="color:#b91c1c">${esc(d.error)}</p>` : "");
  const s = d.summary || {};
  return `<h3>${esc(d.id)}</h3>
  <p><b>${esc(d.model_name || d.model_id || "")}</b> on <b>${esc(d.dataset_name || d.dataset_id || "")}</b></p>
  <table><tr><th>Metric</th><th>Value</th></tr>${metricRows(s)}</table>
  ${byCondTable(s.by_condition)}${perClassTable(s.per_class)}${warnList(s.warnings)}
  <p class="muted">task ${esc(s.task || "")}</p>`;
}
function renderCompare(c){
  if (!c) return '<p class="muted">Choose two runs on the left, then Compare.</p>';
  const mrows = (c.metrics || []).map((m) => `<tr><td>${esc(m.label)}</td><td>${fmt(m.simulated)}</td><td>${fmt(m.real)}</td><td>${fmt(m.gap)}</td></tr>`).join("");
  return `<p class="muted">gap = real − simulated · task ${esc(c.task || "")}</p>
  <table><tr><th>Metric</th><th>Sim</th><th>Real</th><th>Gap</th></tr>${mrows}</table>` + warnList(c.warnings);
}
function boardRows(b){
  const head = (s) => s.macro_f1 !== undefined && s.macro_f1 !== null ? "F1 " + fmt(s.macro_f1) : s.event_f1 !== undefined && s.event_f1 !== null ? "F1 " + fmt(s.event_f1) : s.mae !== undefined && s.mae !== null ? "MAE " + fmt(s.mae) : "";
  return (b || []).map((r) => `<tr><td>${esc(r.task)}</td><td>${esc(r.dataset_id)}</td><td>${esc(r.run_id)}</td><td>${esc(r.model_id || "")}</td><td>${esc(head(r.score))}</td></tr>`).join("");
}
function counts(dsId){ try { return B.getClips(dsId).length; } catch { return "?"; } }

function vOverview(){
  return `<div class="panel" style="margin-top:0"><h2>Inventory</h2>
    <table>
    <tr><td>Datasets</td><td><b>${B.DATASETS.length}</b></td></tr>
    <tr><td>Models</td><td><b>${B.MODELS.length}</b></td></tr>
    <tr><td>Runs</td><td><b>${S.runs.length}</b></td></tr>
    <tr><td>Tasks</td><td>room · classes · t60 · distance · events</td></tr>
    </table>
    <p class="muted">Runs are stored in this browser only.</p></div>`;
}
function vDatasets(){
  const rows = B.DATASETS.map((d) => `<tr><td>${esc(d.id)}</td><td>${esc(d.domain)}</td><td>${counts(d.id)}</td><td>${esc(d.name)}</td></tr>`).join("");
  return `<div class="split"><div class="panel" style="margin-top:0"><h2>Datasets</h2><table><tr><th>ID</th><th>Kind</th><th>Clips</th><th>Title</th></tr>${rows}</table>
  <p class="muted">All sets are synthesized locally on demand. No uploads leave your device.</p></div>
  <div class="panel" style="margin-top:0"><h2>About the sets</h2>
  <p><b>Demo clean / degraded:</b> generated tones, noise and chirps for the <b>classes</b> task.</p>
  <p><b>Demo events:</b> one- and two-knock clips for the <b>events</b> task.</p>
  <p><b>Synth rooms:</b> decaying-noise RIRs with Sabine T60 labels for <b>t60</b>, <b>distance</b> and <b>room</b>.</p></div></div>`;
}
function modelOpts(){ return B.MODELS.map((m) => `<option value="${esc(m.id)}">${esc(m.id)} — ${esc(m.name)}</option>`).join(""); }
function dsOpts(domain){ return B.DATASETS.filter((d) => !domain || d.domain === domain).map((d) => `<option value="${esc(d.id)}">${esc(d.id)} (${esc(d.domain)})</option>`).join(""); }
function vEvaluate(){
  return `<div class="split"><form class="panel form-grid" style="margin-top:0" data-form="evaluate"><h2>Evaluate</h2>
  <label>Model <select name="model_id">${modelOpts()}</select></label>
  <label>Style <select name="mode"><option value="paired">Paired sim + real</option><option value="single">One set only</option></select></label>
  <label>Set <select name="dataset_id">${dsOpts()}</select></label>
  <label>Synthetic <select name="sim_dataset_id">${dsOpts("simulated")}</select></label>
  <label>Measured <select name="real_dataset_id">${dsOpts("real")}</select></label>
  <label>Fixed tag (for fixed-tag model) <input name="tag" value="noise"></label>
  <button class="primary" type="submit" ${S.busy ? "disabled" : ""}>${S.busy ? '<span class="spinner"></span>Running…' : "Launch"}</button></form>
  <div class="panel" style="margin-top:0"><h2>Models</h2><table><tr><th>ID</th><th>Title</th></tr>${B.MODELS.map((m) => `<tr><td>${esc(m.id)}</td><td>${esc(m.name)}</td></tr>`).join("")}</table>
  <p class="muted">Classical baselines. Pick a model whose task matches the set: classes → clean/degraded, events → event clips, t60/distance/room → synth rooms.</p></div></div>`;
}
function vRuns(){
  const rows = S.runs.map((r) => `<tr><td><a href="#" data-action="pick" data-id="${esc(r.id)}">${esc(r.id)}</a></td><td>${esc(r.status)}</td><td>${esc(r.model_id)}</td><td>${esc(r.dataset_id)}</td></tr>`).join("");
  return `<div class="split"><div class="panel" style="margin-top:0"><h2>Runs</h2><table><tr><th>ID</th><th>State</th><th>Model</th><th>Set</th></tr>${rows || `<tr><td colspan=4>Nothing yet</td></tr>`}</table><p class="muted">Click a run to inspect it on the side.</p>
  <p><button data-action="clear">Clear runs</button></p></div>
  <div class="panel" style="margin-top:0"><h2>Run detail</h2>${renderRunDetail(S.detail)}</div></div>`;
}
function vCompare(){
  return `<div class="split"><div class="panel" style="margin-top:0"><h2>Compare</h2>
  <form class="form-grid" data-form="compare"><label>Synthetic run <select name="sim">${S.runs.map((r) => `<option value="${esc(r.id)}">${esc(r.id)}</option>`).join("")}</select></label>
  <label>Measured run <select name="real">${S.runs.map((r) => `<option value="${esc(r.id)}">${esc(r.id)}</option>`).join("")}</select></label>
  <button class="primary" type="submit">Compare</button></form></div>
  <div class="panel" style="margin-top:0"><h2>Result</h2>${renderCompare(S.comp)}</div></div>`;
}
function vLeaderboard(){
  return `<div class="panel" style="margin-top:0"><h2>Leaderboard (best per task × set)</h2><table><tr><th>Task</th><th>Set</th><th>Run</th><th>Model</th><th>Score</th></tr>${boardRows(S.board)}</table></div>`;
}

function draw(){
  document.querySelectorAll("nav [data-view]").forEach((b) => b.setAttribute("aria-current", b.dataset.view === S.view ? "page" : "false"));
  const V = { overview:vOverview, datasets:vDatasets, evaluate:vEvaluate, runs:vRuns, compare:vCompare, leaderboard:vLeaderboard };
  mainCtn.innerHTML = (V[S.view] || vOverview)();
}
function go(view){
  S.view = view; say("");
  if (view === "runs" && S.pick) S.detail = S.runs.find(r => r.id === S.pick) || null;
  if (view === "leaderboard") buildBoard();
  draw();
}
function buildBoard(){
  const best = new Map();
  const keyOf = (task, s) => task === "room" || task === "classes" ? (s.macro_f1 ?? -1) : task === "events" ? (s.event_f1 ?? -1) : (s.mae != null ? -s.mae : null);
  for (const r of S.runs) {
    if (r.status !== "completed" || !r.summary) continue;
    const task = r.summary.task || "room";
    const k = task + "||" + r.dataset_id;
    const score = keyOf(task, r.summary);
    if (score == null) continue;
    if (!best.has(k) || score > best.get(k)._s) best.set(k, { task, dataset_id: r.dataset_id, run_id: r.id, model_id: r.model_id, score: r.summary, _s: score });
  }
  S.board = [...best.values()].sort((a, b) => (a.task + a.dataset_id).localeCompare(b.task + b.dataset_id));
}
async function handle(el){
  const a = el.dataset.action;
  if (a === "pick") { S.pick = el.dataset.id; S.detail = S.runs.find(r => r.id === S.pick) || null; draw(); return; }
  if (a === "clear") { S.runs = []; S.detail = null; S.pick = null; S.comp = null; saveRuns(); draw(); say("Cleared."); return; }
}
function uid(){ return "r" + Math.random().toString(36).slice(2, 8); }
async function send(f){
  const data = Object.fromEntries(new FormData(f).entries());
  if (f.dataset.form === "compare") {
    const sim = S.runs.find(r => r.id === data.sim), real = S.runs.find(r => r.id === data.real);
    if (!sim || !real) throw new Error("Pick two completed runs first.");
    if ((sim.summary?.task || "room") !== (real.summary?.task || "room")) throw new Error("Both runs must use the same task.");
    const metrics = B.compareRuns(sim.summary, real.summary);
    S.comp = { task: sim.summary.task, metrics, warnings: [...(sim.summary.warnings || []), ...(real.summary.warnings || [])] };
    draw();
    return;
  }
  if (f.dataset.form === "evaluate") {
    S.busy = true; draw(); say("Running…");
    await new Promise(r => setTimeout(r, 30));
    const mk = (modelId, datasetId) => {
      const ds = B.DATASETS.find(d => d.id === datasetId);
      const mo = B.MODELS.find(m => m.id === modelId);
      const id = uid();
      try {
        const summary = B.scoreRun(modelId, datasetId, { tag: (data.tag || "noise").toString().trim() || "noise" });
        return { id, status: "completed", model_id: modelId, model_name: mo?.name || modelId, dataset_id: datasetId, dataset_name: ds?.name || datasetId, created_at: new Date().toISOString(), summary };
      } catch (e) {
        return { id, status: "failed", error: e.message, model_id: modelId, dataset_id: datasetId, created_at: new Date().toISOString() };
      }
    };
    if (data.mode === "paired") {
      if (!data.sim_dataset_id || !data.real_dataset_id) throw new Error("Pick a synthetic and a measured set.");
      if (data.sim_dataset_id === data.real_dataset_id) throw new Error("Synthetic and measured sets must differ.");
      S.runs.unshift(mk(data.model_id, data.sim_dataset_id));
      S.runs.unshift(mk(data.model_id, data.real_dataset_id));
    } else {
      S.runs.unshift(mk(data.model_id, data.dataset_id));
    }
    saveRuns();
    S.busy = false;
    say("Run queued — see the Runs tab.");
    go("runs");
  }
}
loadRuns();
buildBoard();
go("overview");
window.acousticBench = { S, B, go };

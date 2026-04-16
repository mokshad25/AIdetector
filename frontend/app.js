// app.js — All frontend logic
// Communicates with the FastAPI backend, renders results.

const API_BASE = "https://mokshadk4175-aidetector.hf.space/api";
const DETECTION_THRESHOLD = 0.63;

// ── Sample text for demo ──
const SAMPLE_TEXT = `The mitochondria is the powerhouse of the cell. It is worth noting that this organelle plays a crucial role in energy production. Furthermore, it is important to note that ATP synthesis occurs within its membrane. In the context of cellular biology, it serves as the primary energy source for most cellular activities. Additionally, the structure of the mitochondria reflects millions of years of evolutionary adaptation. Moreover, it is important to understand that these organelles were once free-living bacteria that were incorporated into eukaryotic cells through a process known as endosymbiosis.`;

// ── DOM refs ──
const textInput     = document.getElementById("text-input");
const charCount     = document.getElementById("char-count");
const btnAnalyze    = document.getElementById("btn-analyze");
const btnText       = document.getElementById("btn-text");
const btnSpinner    = document.getElementById("btn-spinner");
const btnSample     = document.getElementById("btn-sample");
const btnClear      = document.getElementById("btn-clear");
const errorBanner   = document.getElementById("error-banner");
const errorText     = document.getElementById("error-text");
const resultsEl     = document.getElementById("results");

// Score elements
const verdictEl     = document.getElementById("verdict-text");
const metaWords     = document.getElementById("meta-words");
const metaChunks    = document.getElementById("meta-chunks");
const gaugePct      = document.getElementById("gauge-pct");
const gaugeFill     = document.getElementById("gauge-fill");
const scoreCard     = document.getElementById("score-card");

// Breakdown
const barBert       = document.getElementById("bar-bert");
const barStylo      = document.getElementById("bar-stylo");
const barBurst      = document.getElementById("bar-burst");
const barTtr        = document.getElementById("bar-ttr");
const valBert       = document.getElementById("val-bert");
const valStylo      = document.getElementById("val-stylo");
const valBurst      = document.getElementById("val-burst");
const valTtr        = document.getElementById("val-ttr");

// Explanation
const reasonsList   = document.getElementById("reasons-list");
const uncertaintyEl = document.getElementById("uncertainty-note");
const sentenceView  = document.getElementById("sentence-view");

// Batch
const batchInput    = document.getElementById("batch-input");
const btnBatch      = document.getElementById("btn-batch");
const btnBatchText  = document.getElementById("btn-batch-text");
const btnBatchSpinner = document.getElementById("btn-batch-spinner");
const batchResults  = document.getElementById("batch-results");


// ── Tab navigation ──
document.querySelectorAll(".nav-link").forEach(link => {
  link.addEventListener("click", e => {
    e.preventDefault();
    const tab = link.dataset.tab;

    document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));

    link.classList.add("active");
    document.getElementById(`tab-${tab}`).classList.add("active");
  });
});


// ── Character counter ──
textInput.addEventListener("input", () => {
  const len = textInput.value.length;
  charCount.textContent = `${len.toLocaleString()} / 50,000 characters`;
});


// ── Sample / Clear ──
btnSample.addEventListener("click", () => {
  textInput.value = SAMPLE_TEXT;
  textInput.dispatchEvent(new Event("input"));
});

btnClear.addEventListener("click", () => {
  textInput.value = "";
  textInput.dispatchEvent(new Event("input"));
  hideResults();
  hideError();
});


// ── Analyze ──
btnAnalyze.addEventListener("click", async () => {
  const text = textInput.value.trim();
  if (!text) { showError("Please enter some text to analyze."); return; }
  if (text.length < 20) { showError("Text must be at least 20 characters."); return; }

  setLoading(true);
  hideError();
  hideResults();

  try {
    const res = await fetch(`${API_BASE}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      let detail = `Server error ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {
        // Server returned non-JSON (e.g. HTML 500 from a proxy)
      }
      throw new Error(detail);
    }

    const data = await res.json();
    renderResults(data);

  } catch (err) {
    showError(err.message || "Could not connect to the API. Is the server running?");
  } finally {
    setLoading(false);
  }
});


// ── Batch analyze ──
btnBatch.addEventListener("click", async () => {
  // Split on blank lines
  const texts = batchInput.value
    .split(/\n\s*\n/)
    .map(t => t.trim())
    .filter(t => t.length >= 20);

  if (texts.length === 0) {
    batchResults.innerHTML = `<p style="color:var(--text-hint);font-size:14px">
      No valid texts found. Separate texts with a blank line.</p>`;
    return;
  }

  if (texts.length > 20) {
    batchResults.innerHTML = `<p style="color:var(--ai);font-size:14px">
      Maximum 20 texts per batch.</p>`;
    return;
  }

  setBatchLoading(true);
  batchResults.innerHTML = "";

  try {
    const res = await fetch(`${API_BASE}/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts }),
    });

    const data = await res.json();
    renderBatchResults(data.results);

  } catch (err) {
    batchResults.innerHTML = `<p style="color:var(--ai);font-size:14px">
      Error: ${err.message}</p>`;
  } finally {
    setBatchLoading(false);
  }
});


// ── Render full results ──
function renderResults(data) {
  const prob = data.ai_probability;
  const pct  = Math.round(prob * 100);

  // Score card
 verdictEl.textContent = getVerdictWithUncertainty(data.ai_probability);
  verdictEl.style.color        = scoreColor(prob);
  metaWords.textContent        = `${data.word_count} words`;
  metaChunks.textContent       = `${data.chunks_analyzed} chunk${data.chunks_analyzed > 1 ? "s" : ""} analyzed`;

  // Gauge animation
  gaugePct.textContent         = `${pct}%`;
  gaugePct.style.color         = scoreColor(prob);
  animateGauge(prob);

  // Score card border color
  scoreCard.style.borderColor  = scoreColor(prob) + "55";

  // Breakdown bars
  const s = data.scores;
  const f = data.stylometric_features;

  setBar(barBert,  valBert,  s.bert_score,          true);
  setBar(barStylo, valStylo, s.stylometric_score,    true);

  // Burstiness: higher = more human = lower AI signal
  const burstNorm = Math.max(0, Math.min(1, f.burstiness / 0.8));
  setBar(barBurst, valBurst, 1 - burstNorm, false, f.burstiness.toFixed(2));

  // TTR: higher = more human
  const ttrNorm = Math.max(0, Math.min(1, f.type_token_ratio / 0.8));
  setBar(barTtr, valTtr, 1 - ttrNorm, false, f.type_token_ratio.toFixed(2));

  // Explanation
  renderReasons(data.explanation);

  function getVerdictWithUncertainty(prob) {
  if (prob >= 0.75) return "Likely AI-generated";
  if (prob >= 0.68) return "Possibly AI-generated";
  if (prob >= 0.55) return "Uncertain — insufficient signal";
  if (prob >= 0.40) return "Possibly human-written";
  return "Likely human-written";
}

  // Sentences
  renderSentences(data.sentence_scores);

  showResults();
}


// ── Gauge animation ──
function animateGauge(prob) {
  // Arc length of our semicircle path ≈ 173px
  const arcLength = 173;
  const filled    = prob * arcLength;
  gaugeFill.style.strokeDasharray = `${filled} ${arcLength}`;
  gaugeFill.style.stroke = scoreColor(prob);
}


// ── Bar helper ──
function setBar(barEl, valEl, score, isAI, displayOverride) {
  const pct = Math.round(score * 100);
  barEl.style.width = `${pct}%`;
  if (isAI) {
    barEl.style.background = scoreColor(score);
  }
  valEl.textContent = displayOverride || `${pct}%`;
}


// ── Score color ──
function scoreColor(prob) {
  if (prob >= 0.75) return "#ef4444"; // red
  if (prob >= 0.68) return "#f59e0b"; // amber
  if (prob >= 0.55) return "#8b8fa8"; // gray — uncertain
  if (prob >= 0.40) return "#60a5fa"; // blue
  return "#22c55e";                    // green
}


// ── Render reasons ──
function renderReasons(explanation) {
  reasonsList.innerHTML = "";

  if (!explanation.reasons || explanation.reasons.length === 0) {
    reasonsList.innerHTML = `<p style="font-size:13px;color:var(--text-hint)">
      No strong signals detected.</p>`;
  } else {
    explanation.reasons.forEach(r => {
      const item = document.createElement("div");
      item.className = "reason-item";
      item.innerHTML = `
        <div class="reason-dot dot-${r.weight}"></div>
        <div class="reason-body">
          <div class="reason-signal">${escHtml(r.signal)}</div>
          <div class="reason-detail">${escHtml(r.detail)}</div>
        </div>`;
      reasonsList.appendChild(item);
    });
  }

  uncertaintyEl.textContent = explanation.uncertainty_note || "";
}


// ── Render sentence highlighting ──
function renderSentences(sentences) {
  sentenceView.innerHTML = "";

  if (!sentences || sentences.length === 0) {
    sentenceView.innerHTML = `<p style="font-size:13px;color:var(--text-hint)">
      No sentences to display.</p>`;
    return;
  }

  sentences.forEach(s => {
    const prob = s.ai_probability;
    const span = document.createElement("span");
    span.className = "sentence-token";

    // Background intensity based on AI probability
    const alpha = s.reliable ? Math.max(0, (prob - 0.4) * 1.5) : 0;
    const color  = prob >= 0.55 ? `rgba(239,68,68,${alpha.toFixed(2)})`
                                 : `rgba(34,197,94,${(alpha * 0.5).toFixed(2)})`;

    span.style.background    = color;
    span.style.borderRadius  = "3px";
    span.style.padding       = "2px 1px";
    span.innerHTML = `
      ${escHtml(s.sentence)}
      <span class="sentence-tooltip">
        ${s.reliable ? `AI: ${Math.round(prob * 100)}%` : "Too short to score"}
      </span>`;

    sentenceView.appendChild(span);
    sentenceView.appendChild(document.createTextNode(" "));
  });
}


// ── Render batch results ──
function renderBatchResults(results) {
  if (!results || results.length === 0) {
    batchResults.innerHTML = `<p style="color:var(--text-hint);font-size:14px">
      No results returned.</p>`;
    return;
  }

  results.forEach((r, i) => {
    const pct   = Math.round(r.ai_probability * 100);
    const color = scoreColor(r.ai_probability);
    const preview = r.sentence_scores?.[0]?.sentence || "—";

    const item = document.createElement("div");
    item.className = "batch-item";
    item.innerHTML = `
      <span class="batch-index">#${i + 1}</span>
      <span class="batch-text-preview">${escHtml(preview)}</span>
      <span class="batch-score" style="color:${color}">${pct}%</span>
      <span class="batch-verdict">${escHtml(r.verdict)}</span>`;
    batchResults.appendChild(item);
  });
}


// ── UI helpers ──
function setLoading(on) {
  btnAnalyze.disabled  = on;
  btnText.classList.toggle("hidden", on);
  btnSpinner.classList.toggle("hidden", !on);
}

function setBatchLoading(on) {
  btnBatch.disabled = on;
  btnBatchText.classList.toggle("hidden", on);
  btnBatchSpinner.classList.toggle("hidden", !on);
}

function showError(msg) {
  errorText.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}

function showResults() {
  resultsEl.classList.remove("hidden");
  resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

function hideResults() {
  resultsEl.classList.add("hidden");
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
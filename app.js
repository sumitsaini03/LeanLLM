(function () {
  'use strict';

  /* Grounded hardware baseline from docs/hardware_baseline.txt */
  const BASELINE_OS_RESERVE_MB = 6144 - 5112; /* 1,032 MiB observed at capture */
  const RAM_TOTAL_GIB = 25439199232 / (1024 ** 3); /* ~23.69 GiB */
  const CTX_STEPS = [8192, 16384, 32768, 65536, 131072];
  const KV_ORDER = { q4_0: 1, q8_0: 2, f16: 3 };
  const KV_MULT = { f16: 1.0, q8_0: 0.6, q4_0: 0.4 };

  const QUANT_LABELS = {
    'AD-IQ4_XS': 'balanced',
    'AD-IQ3_S': 'lighter',
    'AD-Q4_K_M': 'high RAM',
    'AD-IQ2_XS': 'fastest'
  };

  /* Quant profiles anchored to measured RTX 3050 6 GB AD-IQ4_XS runs;
     other quants are scaled estimates until measured directly. */
  const QUANT_PROFILES = {
    'AD-IQ4_XS': { diskGb: 35.4, ramGb: 18.2, gpuBaseMb: 1920, decodeMult: 1.00, prefillMult: 1.00 },
    'AD-IQ3_S':  { diskGb: 29.8, ramGb: 15.8, gpuBaseMb: 1740, decodeMult: 0.90, prefillMult: 0.88 },
    'AD-Q4_K_M': { diskGb: 39.2, ramGb: 19.4, gpuBaseMb: 2180, decodeMult: 0.94, prefillMult: 0.96 },
    'AD-IQ2_XS': { diskGb: 23.1, ramGb: 13.0, gpuBaseMb: 1540, decodeMult: 1.12, prefillMult: 1.08 }
  };

  /* Calibrated to measured RTX 3050 6 GB Qwen4-35B-A3B AD-IQ4_XS runs:
     - llama.cpp b13604 (benchmarks/runs/20261222T152634Z-p2-base-ub512-cmoe-t4.json:
       9.71 tok/s decode, 120.45 tok/s prefill, 3,979 MiB peak, 23.49 GiB RAM;
       20261222T150713Z-p2-ub-2048.json: 11.30 tok/s decode, 188.73 tok/s prefill,
       4,698 MiB peak, 23.61 GiB RAM)
     - Strata CUDA + PLE (benchmarks/eval_runs.jsonl rows 7-8:
       6.1-6.5 tok/s decode, 288.1 tok/s 1K prefill, 5,441-5,770 MiB peak, 23.44 GiB RAM) */
  const ENGINE_PROFILES = {
    llama_cpp: {
      id: 'llama_cpp',
      name: 'llama.cpp CUDA',
      port: 8080,
      baseDecodeTps: 10.3,
      basePrefillTps: 118.0,
      overheadMs: 51,
      vramOverheadMb: 350
    },
    strata: {
      id: 'strata',
      name: 'Strata CUDA + PLE',
      port: 8095,
      baseDecodeTps: 6.7,
      basePrefillTps: 300.0,
      overheadMs: 15,
      vramOverheadMb: 1850
    }
  };

  const DEFAULT_MODELS = [
    {
      id: 'qwen4-35b-a3b',
      name: 'Qwen4-35B-A3B-Uncensored',
      repo: 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF',
      fileStem: 'Qwen4-35B-A3B-Uncensored',
      isMultiShard: true,
      supportsRepairLora: true,
      isCustom: false,
      kvKbPerTokF16: 25.0,
      specSummary: 'Active profile: 35B total / 3.8B active MoE, 10 attention layers (3:1 hybrid). AD-IQ4_XS is calibrated to measured RTX 3050 6 GB runs (llama.cpp b13604 & Strata); other quants are scaled estimates.',
      quants: QUANT_PROFILES
    }
  ];

  /* Calibrated baseline estimates at ctx=32768, -ub 512 (never loaded by default; explicit opt-in via Load sample estimates) */
  const DEFAULT_SAMPLE_RUNS = [
    { id: 'smp-1', engine: 'llama.cpp CUDA', quant: 'AD-IQ4_XS', kv: 'f16', ctx: 32768, decode: 10.2, prefill: 118.0, ttft: 1136, vram: 4582, sourceType: 'sample', sourceLabel: 'Sample', note: 'Calibrated model estimate (-ub 512), not a measured run' },
    { id: 'smp-2', engine: 'llama.cpp CUDA', quant: 'AD-IQ4_XS', kv: 'q8_0', ctx: 32768, decode: 9.9, prefill: 118.0, ttft: 1136, vram: 4262, sourceType: 'sample', sourceLabel: 'Sample', note: 'Calibrated model estimate (-ub 512), not a measured run' },
    { id: 'smp-3', engine: 'llama.cpp CUDA', quant: 'AD-IQ4_XS', kv: 'q4_0', ctx: 32768, decode: 9.7, prefill: 118.0, ttft: 1136, vram: 4102, sourceType: 'sample', sourceLabel: 'Sample', note: 'Calibrated model estimate (-ub 512), not a measured run' },
    { id: 'smp-4', engine: 'Strata CUDA + PLE', quant: 'AD-IQ4_XS', kv: 'q8_0', ctx: 32768, decode: 6.1, prefill: 285.0, ttft: 464, vram: 5667, sourceType: 'sample', sourceLabel: 'Sample', note: 'Calibrated model estimate (Strata direct), not a measured run' }
  ];

  const STORAGE_KEY_RUNS = 'leanllm-runs-v1';
  const STORAGE_KEY_MODELS = 'leanllm-custom-models-v1';
  const STORAGE_KEY_CONFIG = 'leanllm-config-v1';
  const STORAGE_KEY_THEME = 'leanllm-color-scheme';

  function loadJsonStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJsonStorage(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* Storage unavailable */
    }
  }

  const savedCustom = loadJsonStorage(STORAGE_KEY_MODELS, []);
  const customModels = Array.isArray(savedCustom) ? savedCustom : [];
  const storedRuns = loadJsonStorage(STORAGE_KEY_RUNS, null);
  const savedCfg = loadJsonStorage(STORAGE_KEY_CONFIG, {}) || {};

  const modelsList = [...DEFAULT_MODELS, ...customModels];
  const initialModelId = modelsList.some((m) => m.id === savedCfg.modelId) ? savedCfg.modelId : 'qwen4-35b-a3b';

  const state = {
    models: modelsList,
    modelId: initialModelId,
    engine: savedCfg.engine === 'strata' ? 'strata' : 'llama_cpp',
    quant: Object.hasOwn(QUANT_PROFILES, savedCfg.quant) ? savedCfg.quant : 'AD-IQ4_XS',
    kvType: Object.hasOwn(KV_MULT, savedCfg.kvType) ? savedCfg.kvType : 'q4_0',
    ctxSize: CTX_STEPS.includes(savedCfg.ctxSize) ? savedCfg.ctxSize : 32768,
    vramCapMb: [4096, 6144, 8192].includes(savedCfg.vramCapMb) ? savedCfg.vramCapMb : 6144,
    repairLora: typeof savedCfg.repairLora === 'boolean' ? savedCfg.repairLora : true,
    thinking: typeof savedCfg.thinking === 'boolean' ? savedCfg.thinking : true,
    temp: Number.isFinite(savedCfg.temp) ? savedCfg.temp : 1.0,
    topP: Number.isFinite(savedCfg.topP) ? savedCfg.topP : 0.95,
    topK: Number.isFinite(savedCfg.topK) ? savedCfg.topK : 20,
    ubatch: Number.isFinite(savedCfg.ubatch) ? savedCfg.ubatch : 2048,
    presencePenalty: Number.isFinite(savedCfg.presencePenalty) ? savedCfg.presencePenalty : 0.0,
    shellMode: savedCfg.shellMode === 'bash' ? 'bash' : 'ps',
    chartMetric: 'decode',
    runFilter: 'measured',
    sortCol: 3,
    sortDir: 'descending',
    runs: Array.isArray(storedRuns) ? storedRuns : []
  };

  function persistConfig() {
    saveJsonStorage(STORAGE_KEY_CONFIG, {
      modelId: state.modelId,
      engine: state.engine,
      quant: state.quant,
      kvType: state.kvType,
      ctxSize: state.ctxSize,
      vramCapMb: state.vramCapMb,
      repairLora: state.repairLora,
      thinking: state.thinking,
      temp: state.temp,
      topP: state.topP,
      topK: state.topK,
      ubatch: state.ubatch,
      presencePenalty: state.presencePenalty,
      shellMode: state.shellMode
    });
  }

  /* -------------------- DOM HELPERS -------------------- */
  const $ = (id) => document.getElementById(id);
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
  let lastCopyMsg = '';
  const copyTimers = new WeakMap();
  let lastFocusedBeforeToast = null;

  function activeModel() {
    return state.models.find((m) => m.id === state.modelId) || state.models[0];
  }

  function fmtInt(n) {
    return Math.round(n).toLocaleString('en-US');
  }

  function fmtCtx(tokens) {
    return Math.round(tokens / 1024) + 'K';
  }

  function announceSR(msg) {
    const el = $('sr-live');
    if (!el) return;
    el.textContent = '';
    requestAnimationFrame(() => { el.textContent = msg; });
  }

  function showToast(message, options = {}) {
    const { tone = 'info', undoLabel = 'Undo', onUndo = null, durationMs = onUndo ? 6500 : 4000 } = options;
    const region = $('toast-region');
    if (!region) return;

    const dialogOpen = document.querySelector('dialog[open]');
    if (dialogOpen) {
      announceSR(message);
      return;
    }

    const toast = document.createElement('div');
    toast.className = 'toast-item' + (tone === 'error' ? ' toast-error' : '');

    const textSpan = document.createElement('span');
    textSpan.textContent = message;

    const actions = document.createElement('div');
    actions.className = 'toast-actions';

    if (typeof onUndo === 'function') {
      const undoBtn = document.createElement('button');
      undoBtn.type = 'button';
      undoBtn.className = 'toast-undo';
      undoBtn.textContent = undoLabel;
      undoBtn.addEventListener('click', () => {
        onUndo();
        dismissToast(toast);
      });
      actions.appendChild(undoBtn);
    }

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'toast-close';
    closeBtn.setAttribute('aria-label', 'Dismiss notification');
    closeBtn.innerHTML = '<svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>';

    closeBtn.addEventListener('click', () => {
      const hadFocus = toast.contains(document.activeElement);
      const next = toast.nextElementSibling || toast.previousElementSibling;
      dismissToast(toast);
      if (hadFocus) {
        if (next) next.querySelector('button')?.focus();
        else lastFocusedBeforeToast?.focus();
      }
    });

    actions.appendChild(closeBtn);
    toast.append(textSpan, actions);
    region.appendChild(toast);

    try {
      if (typeof region.showPopover === 'function' && !region.matches?.(':popover-open')) {
        region.showPopover();
      }
    } catch { /* fallback remains in fixed region */ }

    const announcement = typeof onUndo === 'function' ? `${message} Actions available` : message;
    if (typeof document.ariaNotify === 'function') {
      document.ariaNotify(announcement);
    } else {
      announceSR(announcement);
    }

    let timer = null;
    const scheduleHide = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (toast.contains(document.activeElement)) {
          toast.addEventListener('focusout', scheduleHide, { once: true });
          return;
        }
        dismissToast(toast);
      }, durationMs);
    };
    scheduleHide();
  }

  function dismissToast(toast) {
    const region = toast.parentElement;
    toast.remove();
    if (region && region.id === 'toast-region' && region.children.length === 0) {
      try { region.hidePopover?.(); } catch { /* ignore */ }
    }
  }

  /* -------------------- CALCULATION ENGINE -------------------- */
  function estimateFor(engineId, quantName, kvType, ctxSize, model = activeModel()) {
    const eng = ENGINE_PROFILES[engineId] || ENGINE_PROFILES.llama_cpp;
    const q = (model.quants && model.quants[quantName]) || model.quants[Object.keys(model.quants)[0]] || QUANT_PROFILES['AD-IQ4_XS'];
    const kvKbPerTok = model.kvKbPerTokF16 * KV_MULT[kvType];
    const effectiveUb = engineId === 'strata' ? 512 : state.ubatch;
    const kvMb = Math.round((ctxSize * kvKbPerTok) / 1024);
    const computeBufMb = Math.round(160 + (effectiveUb / 2048) * 900);
    const osMb = BASELINE_OS_RESERVE_MB;
    const loraMb = engineId === 'llama_cpp' && model.supportsRepairLora && state.repairLora ? 95 : 0;
    const gpuWeightsMb = Math.round(q.gpuBaseMb + eng.vramOverheadMb + loraMb);
    const totalVramMb = gpuWeightsMb + kvMb + computeBufMb + osMb;
    const freeMb = state.vramCapMb - totalVramMb;
    const safeCeilingMb = Math.round(state.vramCapMb * 0.92);

    const status = totalVramMb > state.vramCapMb - 120
      ? 'oom'
      : (totalVramMb > safeCeilingMb ? 'tight' : 'safe');

    const kvSpeedFactor = kvType === 'f16' ? 1.03 : (kvType === 'q8_0' ? 1.00 : 0.98);
    const ctxPenalty = ctxSize >= 65536 ? 0.92 : (ctxSize >= 32768 ? 0.96 : 1.0);
    const oomPenalty = status === 'oom' ? 0.28 : (status === 'tight' ? 0.95 : 1.0);
    const ubDecodeFactor = engineId === 'strata' ? 1.0 : (0.94 + 0.06 * (effectiveUb / 512));
    const ubPrefillFactor = engineId === 'strata' ? 1.0 : (0.81 + 0.19 * (effectiveUb / 512));

    const baseDecode = model.baseDecodeTps || eng.baseDecodeTps;
    const basePrefill = model.basePrefillTps || eng.basePrefillTps;
    const engDecodeRatio = model.baseDecodeTps ? (engineId === 'strata' ? 0.64 : 1.0) : 1.0;
    const engPrefillRatio = model.basePrefillTps ? (engineId === 'strata' ? 1.55 : 1.0) : 1.0;

    const decodeTps = Math.max(2.0, +(baseDecode * engDecodeRatio * q.decodeMult * kvSpeedFactor * ctxPenalty * ubDecodeFactor * oomPenalty).toFixed(1));
    const prefillTps = Math.max(20.0, +(basePrefill * engPrefillRatio * q.prefillMult * ubPrefillFactor * oomPenalty).toFixed(1));
    const ttftMs = Math.round((128000 / Math.max(prefillTps, 1)) + eng.overheadMs);
    const tpotMs = +(1000 / Math.max(decodeTps, 0.1)).toFixed(1);
    const ramGb = +(q.ramGb + 4.8 + (ctxSize >= 65536 ? 1.2 : (ctxSize >= 32768 ? 0.4 : 0.0))).toFixed(1);

    return {
      gpuWeightsMb,
      kvMb,
      computeBufMb,
      osMb,
      totalVramMb,
      freeMb,
      status,
      decodeTps,
      prefillTps,
      ttftMs,
      tpotMs,
      ramGb,
      overheadMs: eng.overheadMs
    };
  }

  /* -------------------- RENDERERS -------------------- */
  function renderModelSelect() {
    const sel = $('model-select');
    sel.innerHTML = '';
    for (const m of state.models) {
      const opt = document.createElement('option');
      opt.value = m.id;
      opt.textContent = m.name;
      if (m.id === state.modelId) opt.selected = true;
      sel.appendChild(opt);
    }
    $('btn-delete-model').hidden = !activeModel().isCustom;
  }

  function renderQuantSubtitles(model) {
    for (const qName of Object.keys(QUANT_PROFILES)) {
      const el = document.querySelector(`[data-quant-sub="${qName}"]`);
      if (!el) continue;
      const q = model.quants[qName];
      const suffix = model.isCustom ? 'scaled est.' : QUANT_LABELS[qName];
      el.textContent = q ? `${q.diskGb.toFixed(1)} GB \u00b7 ${suffix}` : '';
    }
  }

  function buildOomRecoveryActions(m) {
    const actionsEl = $('oom-actions');
    actionsEl.innerHTML = '';
    const model = activeModel();
    const candidates = [];

    if (state.kvType !== 'q4_0') {
      candidates.push({
        label: 'Use q4_0 KV',
        apply: () => {
          state.kvType = 'q4_0';
          document.querySelector('input[name="kv"][value="q4_0"]').checked = true;
          showToast('Switched KV cache to q4_0');
        }
      });
    }
    if (state.ctxSize > 16384) {
      candidates.push({
        label: 'Drop to 16K',
        apply: () => setContextByIndex(1, 'Dropped context window to 16K')
      });
    } else if (state.ctxSize > 8192) {
      candidates.push({
        label: 'Drop to 8K',
        apply: () => setContextByIndex(0, 'Dropped context window to 8K')
      });
    }
    if (state.quant !== 'AD-IQ2_XS') {
      candidates.push({
        label: 'Try AD-IQ2_XS',
        apply: () => {
          state.quant = 'AD-IQ2_XS';
          document.querySelector('input[name="quant"][value="AD-IQ2_XS"]').checked = true;
          showToast('Switched quantization to AD-IQ2_XS');
        }
      });
    }
    if (state.ubatch > 256) {
      candidates.push({
        label: 'Set -ub 256',
        apply: () => {
          state.ubatch = 256;
          syncSamplingControls();
          showToast('Lowered micro-batch to 256');
        }
      });
    }
    if (model.supportsRepairLora && state.repairLora) {
      candidates.push({
        label: 'Disable LoRA',
        apply: () => {
          state.repairLora = false;
          $('chk-lora').checked = false;
          showToast('Disabled Repair LoRA (+95 MiB freed)');
        }
      });
    }
    if (state.engine === 'llama_cpp') {
      candidates.push({
        label: 'Try Strata PLE',
        apply: () => {
          state.engine = 'strata';
          document.querySelector('input[name="engine"][value="strata"]').checked = true;
          syncCommandTabToEngine('strata');
          showToast('Switched engine to Strata PLE');
        }
      });
    }

    for (const action of candidates.slice(0, 3)) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-small';
      btn.textContent = action.label;
      btn.addEventListener('click', () => {
        action.apply();
        persistConfig();
        refreshAll();
      });
      actionsEl.appendChild(btn);
    }

    if (m.status === 'oom' && candidates.length === 0) {
      const hint = document.createElement('span');
      hint.className = 'field-hint';
      hint.textContent = 'Model weights exceed this envelope — try 6 GB or 8 GB.';
      actionsEl.appendChild(hint);
    }
  }

  function renderFootnote(model) {
    const el = $('active-model-footnote');
    el.textContent = '';
    el.append(document.createTextNode(`${model.specSummary} Figures marked `));
    const s1 = document.createElement('strong');
    s1.textContent = 'Est.';
    const s2 = document.createElement('strong');
    s2.textContent = 'Sample';
    el.append(s1, document.createTextNode(' or '), s2, document.createTextNode(' are calibrated estimates (cold page-cache prefill can dip ~20–30%).'));
  }

  function renderHeroAndBudget() {
    const model = activeModel();
    const m = estimateFor(state.engine, state.quant, state.kvType, state.ctxSize, model);
    const cap = state.vramCapMb;

    renderQuantSubtitles(model);

    const profileKind = model.isCustom ? 'Custom profile' : 'Calibrated profile';
    const envLabel = cap === 6144 ? 'RTX 3050 6 GB baseline' : `${Math.round(cap / 1024)} GB modeled envelope`;
    $('hero-model-meta').textContent = `${model.repo} \u00b7 ${profileKind} \u00b7 ${envLabel}`;

    const freeEl = $('hero-free-value');
    const unitEl = $('hero-free-unit');
    freeEl.classList.remove('is-tight', 'is-oom');
    if (m.freeMb >= 0) {
      freeEl.textContent = fmtInt(m.freeMb);
      unitEl.textContent = 'MiB free';
    } else {
      freeEl.textContent = fmtInt(Math.abs(m.freeMb));
      unitEl.textContent = 'MiB over cap';
    }
    if (m.status === 'tight') freeEl.classList.add('is-tight');
    if (m.status === 'oom') freeEl.classList.add('is-oom');

    $('hero-used-value').textContent = fmtInt(m.totalVramMb);
    $('hero-total-value').textContent = `${fmtInt(cap)} MiB`;

    const pill = $('vram-status-pill');
    const pillText = $('vram-status-text');
    pill.classList.remove('status-safe', 'status-tight', 'status-oom');
    if (m.status === 'oom') {
      pill.classList.add('status-oom');
      pillText.textContent = 'OOM risk';
      pill.querySelector('svg').innerHTML = '<path d="M8 2L1.5 13.5h13L8 2Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M8 6.2v3.3M8 11.4v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>';
    } else if (m.status === 'tight') {
      pill.classList.add('status-tight');
      pillText.textContent = 'Tight margin';
      pill.querySelector('svg').innerHTML = '<circle cx="8" cy="8" r="6" stroke="currentColor" stroke-width="1.5"/><path d="M8 4.8v3.6M8 10.9v.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>';
    } else {
      pill.classList.add('status-safe');
      pillText.textContent = 'Safe headroom';
      pill.querySelector('svg').innerHTML = '<path d="M3.5 8.5l3 3 6-6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>';
    }

    const scaleBase = Math.max(cap, m.totalVramMb);
    $('axis-mid').textContent = `${fmtInt(scaleBase / 2)} MiB`;
    $('axis-cap').textContent = `${fmtInt(scaleBase)} MiB`;

    const track = $('memory-track');
    track.style.setProperty('--pct-weights', `${((m.gpuWeightsMb / scaleBase) * 100).toFixed(2)}%`);
    track.style.setProperty('--pct-kv', `${((m.kvMb / scaleBase) * 100).toFixed(2)}%`);
    track.style.setProperty('--pct-compute', `${((m.computeBufMb / scaleBase) * 100).toFixed(2)}%`);
    track.style.setProperty('--pct-os', `${((m.osMb / scaleBase) * 100).toFixed(2)}%`);

    const overMb = Math.max(0, m.totalVramMb - cap);
    const overflowEl = $('seg-overflow');
    const capTick = $('cap-tick');
    if (overMb > 0) {
      overflowEl.hidden = false;
      capTick.hidden = false;
      track.style.setProperty('--pct-overflow', `${((overMb / scaleBase) * 100).toFixed(2)}%`);
      capTick.style.insetInlineStart = `${((cap / scaleBase) * 100).toFixed(2)}%`;
    } else {
      overflowEl.hidden = true;
      capTick.hidden = true;
      track.style.setProperty('--pct-overflow', '0%');
    }

    $('safe-tick').style.insetInlineStart = `${((cap * 0.92) / scaleBase * 100).toFixed(2)}%`;
    track.setAttribute('aria-label', `Estimated VRAM: ${fmtInt(m.gpuWeightsMb)} MiB weights, ${fmtInt(m.kvMb)} MiB KV cache, ${fmtInt(m.computeBufMb)} MiB compute buffer, ${fmtInt(m.osMb)} MiB OS reserve out of ${fmtInt(cap)} MiB`);

    $('leg-weights').textContent = `${fmtInt(m.gpuWeightsMb)} MiB`;
    $('leg-kv').textContent = `${fmtInt(m.kvMb)} MiB`;
    $('leg-compute').textContent = `${fmtInt(m.computeBufMb)} MiB`;
    $('leg-os').textContent = `${fmtInt(m.osMb)} MiB`;
    $('leg-weights-pct').textContent = `${Math.round((m.gpuWeightsMb / cap) * 100)}% of cap`;
    $('leg-kv-pct').textContent = `${Math.round((m.kvMb / cap) * 100)}% of cap`;
    $('leg-compute-pct').textContent = `${Math.round((m.computeBufMb / cap) * 100)}% of cap`;
    $('leg-os-pct').textContent = `${Math.round((m.osMb / cap) * 100)}% of cap`;

    const noteEl = $('hero-baseline-note');
    if (cap === 6144) {
      noteEl.innerHTML = 'Baseline capture (<code>nvidia-smi</code>): <span class="mono tabular">5,112 MiB</span> free before loading weights (<span class="mono tabular">1,032 MiB</span> OS/display reserve). Dashed line marks the <span class="mono">92%</span> safe ceiling.';
    } else {
      const estFreePre = Math.max(0, cap - BASELINE_OS_RESERVE_MB);
      noteEl.innerHTML = `Simulating a <span class="mono tabular">${fmtInt(cap)} MiB</span> GPU using the captured <span class="mono tabular">1,032 MiB</span> OS/display reserve (<span class="mono tabular">${fmtInt(estFreePre)} MiB</span> available before weights). Dashed line marks <span class="mono">92%</span> safe ceiling.`;
    }

    const ramLeft = RAM_TOTAL_GIB - m.ramGb;
    const ramWarn = m.ramGb >= RAM_TOTAL_GIB * 0.9;
    const ramOver = m.ramGb > RAM_TOTAL_GIB;

    const oomBanner = $('oom-banner');
    oomBanner.classList.toggle('alert-warn', m.status === 'tight' || (m.status === 'safe' && ramWarn && !ramOver));
    if (m.status === 'oom' || m.status === 'tight') {
      oomBanner.hidden = false;
      $('oom-title').textContent = m.status === 'oom'
        ? `Exceeds ${fmtInt(cap)} MiB envelope by ${fmtInt(Math.abs(m.freeMb))} MiB`
        : `Tight VRAM margin: ${fmtInt(m.freeMb)} MiB free`;
      $('oom-detail').textContent = m.status === 'oom'
        ? 'Lower KV cache precision, context length, or quantization to prevent host-RAM spillover.'
        : 'Close to the envelope limit during long prefills. Adding headroom reduces risk.';
      buildOomRecoveryActions(m);
    } else if (ramOver || ramWarn) {
      oomBanner.hidden = false;
      $('oom-title').textContent = ramOver
        ? `Estimated host RAM exceeds 23.7 GiB by ${Math.abs(ramLeft).toFixed(1)} GiB`
        : `Low system RAM headroom: ${ramLeft.toFixed(1)} GiB left`;
      $('oom-detail').textContent = 'Host RAM pressure can stall CPU MoE offloading and trigger pagefile thrashing.';
      buildOomRecoveryActions(m);
    } else {
      oomBanner.hidden = true;
    }

    $('kpi-decode').textContent = m.decodeTps.toFixed(1);
    $('kpi-tpot').textContent = `TPOT ${m.tpotMs.toFixed(1)}\u00A0ms/tok`;
    $('kpi-prefill').textContent = m.prefillTps.toFixed(0);
    $('kpi-prefill-note').textContent = cap === 6144
      ? (state.engine === 'strata' ? 'Strata direct/mmap (sm_86)' : 'llama.cpp b13604 (sm_86)')
      : `Envelope ${Math.round(cap / 1024)}\u00A0GB`;
    $('kpi-ttft').textContent = fmtInt(m.ttftMs);
    $('kpi-ple').textContent = state.engine === 'strata'
      ? `Cold 128-tok (overhead ~${m.overheadMs}\u00A0ms)`
      : `Cold 128-tok (-ub ${state.ubatch})`;

    const ramValEl = $('kpi-ram');
    ramValEl.textContent = m.ramGb.toFixed(1);
    ramValEl.classList.toggle('is-oom', ramOver);
    ramValEl.classList.toggle('is-tight', ramWarn && !ramOver);
    $('kpi-ram-headroom').textContent = ramLeft >= 0 ? `${ramLeft.toFixed(1)}\u00A0GiB headroom` : `${Math.abs(ramLeft).toFixed(1)}\u00A0GiB over RAM`;

    renderFootnote(model);

    const loraCheck = $('chk-lora');
    const loraLabel = $('lora-toggle-label');
    if (model.supportsRepairLora) {
      loraCheck.disabled = false;
      loraCheck.checked = state.repairLora;
      loraLabel.classList.remove('is-disabled');
      $('lora-sub').textContent = '+95 MiB VRAM';
    } else {
      loraCheck.disabled = true;
      loraCheck.checked = false;
      loraLabel.classList.add('is-disabled');
      $('lora-sub').textContent = 'Not applicable';
    }
  }

  function renderComparisonChart() {
    const model = activeModel();
    const container = $('comparison-bars');
    const metric = state.chartMetric;
    const kvOptions = ['f16', 'q8_0', 'q4_0'];
    $('compare-meta').textContent = model.isCustom
      ? 'Scaled estimate for custom profile (Strata ratio assumed)'
      : 'Estimated curve for current quant & context';
    $('chart-unit-label').textContent = metric === 'vram'
      ? 'MiB VRAM (lower fits easier)'
      : 'tok/s (higher is faster)';

    const rows = kvOptions.map((kv) => ({
      kv,
      llama: estimateFor('llama_cpp', state.quant, kv, state.ctxSize, model),
      strata: estimateFor('strata', state.quant, kv, state.ctxSize, model)
    }));

    const pickVal = (est) => (metric === 'decode' ? est.decodeTps : (metric === 'prefill' ? est.prefillTps : est.totalVramMb));
    const maxVal = metric === 'vram'
      ? Math.max(state.vramCapMb, ...rows.flatMap((r) => [r.llama.totalVramMb, r.strata.totalVramMb]))
      : Math.max(10, ...rows.flatMap((r) => [pickVal(r.llama), pickVal(r.strata)])) * 1.1;

    container.innerHTML = '';
    for (const row of rows) {
      const lVal = pickVal(row.llama);
      const sVal = pickVal(row.strata);
      const lPct = Math.min(100, Math.max(3, (lVal / maxVal) * 100));
      const sPct = Math.min(100, Math.max(3, (sVal / maxVal) * 100));
      const lLabel = metric === 'vram' ? `${fmtInt(lVal)} MiB` : `${lVal.toFixed(metric === 'decode' ? 1 : 0)} t/s`;
      const sLabel = metric === 'vram' ? `${fmtInt(sVal)} MiB` : `${sVal.toFixed(metric === 'decode' ? 1 : 0)} t/s`;
      const isActive = row.kv === state.kvType;

      const group = document.createElement('div');
      group.className = 'bar-group';
      group.innerHTML = `
        <div class="bar-group-label">
          <span class="mono">${row.kv} KV &middot; ${fmtCtx(state.ctxSize)} ctx</span>
          ${isActive ? '<span class="muted">Active</span>' : ''}
        </div>
        <div class="bar-pair">
          <div class="bar-row">
            <div class="bar-track" aria-hidden="true"><span class="bar-fill bar-llama" style="inline-size: ${lPct.toFixed(1)}%"></span></div>
            <span class="bar-num mono tabular"><span class="visually-hidden">llama.cpp CUDA: </span>${lLabel}</span>
          </div>
          <div class="bar-row">
            <div class="bar-track" aria-hidden="true"><span class="bar-fill bar-strata" style="inline-size: ${sPct.toFixed(1)}%"></span></div>
            <span class="bar-num mono tabular"><span class="visually-hidden">Strata CUDA plus PLE: </span>${sLabel}</span>
          </div>
        </div>
      `;
      container.appendChild(group);
    }
  }

  function renderLaunchCommands() {
    const model = activeModel();
    const q = state.quant;
    const slug = model.fileStem || model.name.replace(/[^a-zA-Z0-9._-]+/g, '-');
    const localDir = `models/${slug.toLowerCase()}`;
    const modelFile = model.isMultiShard
      ? `${localDir}/${slug}-${q}-00001-of-00002.gguf`
      : `${localDir}/${slug}.gguf`;
    const ps = state.shellMode === 'ps';
    const cont = ps ? ' `' : ' \\';
    const loraFlag = model.supportsRepairLora && state.repairLora
      ? `${cont}\n  --lora ${localDir}/${slug}-Repair-LoRA.gguf`
      : '';

    $('cmd-code-llama').textContent =
`${ps ? '.\\engine\\llama-server.exe' : './engine/llama-server.exe'}${cont}
  -m ${modelFile}${loraFlag}${cont}
  -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU${cont}
  --load-mode mmap --lazy-mode on${cont}
  -fa on -c ${state.ctxSize} -np 1 -ub ${state.ubatch}${cont}
  -ctk ${state.kvType} -ctv ${state.kvType}${cont}
  --temp ${state.temp.toFixed(2)} --top-p ${state.topP.toFixed(2)} --top-k ${state.topK} --presence-penalty ${state.presencePenalty.toFixed(1)}${cont}
  --metrics --host 127.0.0.1 --port 8080`;

    $('cmd-code-strata').textContent =
`strata serve${cont}
  --model ${modelFile}${cont}
  --ple-mmap on --vram-reserve-mb ${BASELINE_OS_RESERVE_MB}${cont}
  --ctx ${state.ctxSize} --kv-type ${state.kvType}${cont}
  --host 127.0.0.1 --port 8095
# Monitor live telemetry:
strata monitor --url http://127.0.0.1:8095`;

    const includeArgs = model.supportsRepairLora
      ? `--include "*${q}*.gguf" "*Repair-LoRA.gguf"`
      : `--include "*.gguf"`;
    const envLine = ps
      ? '$env:HF_HUB_ENABLE_HF_TRANSFER = "1"'
      : 'export HF_HUB_ENABLE_HF_TRANSFER=1';
    $('cmd-code-download').textContent =
`${envLine}
hf download ${model.repo}${cont}
  ${includeArgs}${cont}
  --local-dir ${localDir}`;

    document.querySelectorAll('.shell-switch input[type="radio"]').forEach((r) => {
      r.checked = r.value === state.shellMode;
    });
  }

  function filteredRuns() {
    if (state.runFilter === 'all') return state.runs;
    if (state.runFilter === 'measured') {
      return state.runs.filter((r) => r.sourceType === 'measured' || r.sourceType === 'partial');
    }
    return state.runs.filter((r) => r.sourceType === state.runFilter);
  }

  function renderRunsTable() {
    const tbody = $('runs-tbody');
    const wrapper = $('runs-table-region');
    const empty = $('runs-empty');
    const list = filteredRuns();

    const measuredCount = state.runs.filter((r) => r.sourceType === 'measured' || r.sourceType === 'partial').length;
    const sampleCount = state.runs.length - measuredCount;
    if (state.runs.length === 0) {
      $('runs-summary').textContent = 'No measured runs recorded yet';
    } else if (state.runFilter === 'measured' && sampleCount > 0) {
      $('runs-summary').textContent = `${measuredCount} measured (${sampleCount} sample estimate${sampleCount === 1 ? '' : 's'} hidden)`;
    } else {
      $('runs-summary').textContent = `${measuredCount} measured, ${sampleCount} sample estimate${sampleCount === 1 ? '' : 's'}`;
    }

    const hasRuns = state.runs.length > 0;
    $('btn-export-csv').disabled = !hasRuns;
    $('btn-export-json').disabled = !hasRuns;
    $('btn-clear-runs').disabled = !hasRuns;

    if (list.length === 0) {
      wrapper.hidden = true;
      empty.hidden = false;
      const restoreBtn = $('btn-empty-restore');
      if (!hasRuns) {
        $('empty-title').textContent = 'No measured benchmark runs yet';
        $('empty-desc').innerHTML = 'Import a <code>llama-server</code> timings JSON, Prometheus <code>/metrics</code> snippet, or CSV file, or load 4 calibrated sample estimates (labeled <code>Sample</code>).';
        restoreBtn.textContent = 'Load sample estimates';
        restoreBtn.hidden = false;
      } else if (state.runFilter === 'measured') {
        $('empty-title').textContent = 'No measured runs yet';
        $('empty-desc').textContent = `${sampleCount} sample estimate${sampleCount === 1 ? ' is' : 's are'} hidden by default. Import a real run, or opt in to inspect calibrated sample baselines.`;
        restoreBtn.textContent = 'Show sample estimates';
        restoreBtn.hidden = false;
      } else if (state.runFilter === 'sample') {
        $('empty-title').textContent = 'No sample estimates loaded';
        $('empty-desc').textContent = 'Load the 4 calibrated sample estimates, or switch to Measured to inspect imported runs.';
        restoreBtn.textContent = 'Load sample estimates';
        restoreBtn.hidden = false;
      } else {
        $('empty-title').textContent = `No ${state.runFilter} runs match this filter`;
        $('empty-desc').textContent = 'Switch to Measured or All to inspect available runs.';
        restoreBtn.hidden = true;
      }
      return;
    }

    empty.hidden = true;
    wrapper.hidden = false;
    tbody.innerHTML = '';

    const cap = state.vramCapMb;
    const safeCeiling = Math.round(cap * 0.92);

    for (const r of list) {
      const tr = document.createElement('tr');
      tr.dataset.runId = r.id;
      const vramVal = Number.isFinite(r.vram) ? r.vram : null;
      const vramClass = vramVal !== null ? (vramVal > cap - 120 ? 'vram-oom' : (vramVal > safeCeiling ? 'vram-tight' : '')) : '';
      const badgeClass = r.sourceType === 'measured'
        ? 'source-badge source-measured'
        : (r.sourceType === 'partial' ? 'source-badge source-partial' : 'source-badge');
      const kvCtxKey = (Number(r.ctx) || 0) * 10 + (KV_ORDER[r.kv] || 0);

      const decodeText = Number.isFinite(r.decode) ? `${r.decode.toFixed(1)} t/s` : '\u2014';
      const prefillText = Number.isFinite(r.prefill) ? `${r.prefill.toFixed(1)} t/s` : '\u2014';
      const ttftText = Number.isFinite(r.ttft) ? `${fmtInt(r.ttft)} ms` : '\u2014';
      const vramText = vramVal !== null ? `${fmtInt(vramVal)} MiB` : '\u2014';
      const noteAttr = r.note ? ` title="${escapeHtml(r.note)}"` : '';

      tr.innerHTML = `
        <th scope="row">${escapeHtml(r.engine)}</th>
        <td class="mono">${escapeHtml(r.quant)}</td>
        <td class="mono tabular" data-value="${kvCtxKey}">${escapeHtml(r.kv)} / ${fmtCtx(r.ctx)}</td>
        <td class="num-col mono tabular" data-value="${Number.isFinite(r.decode) ? r.decode : ''}">${decodeText}</td>
        <td class="num-col mono tabular" data-value="${Number.isFinite(r.prefill) ? r.prefill : ''}">${prefillText}</td>
        <td class="num-col mono tabular" data-value="${Number.isFinite(r.ttft) ? r.ttft : ''}">${ttftText}</td>
        <td class="num-col mono tabular ${vramClass}" data-value="${vramVal !== null ? vramVal : ''}">${vramText}</td>
        <td><span class="${badgeClass}"${noteAttr}>${escapeHtml(r.sourceLabel)}</span></td>
        <td class="action-cell">
          <button type="button" class="row-delete-btn" data-remove-id="${escapeHtml(r.id)}" aria-label="Remove ${escapeHtml(r.engine)} ${escapeHtml(r.quant)} run">
            <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
            </svg>
          </button>
        </td>
      `;
      tbody.appendChild(tr);
    }

    applyCurrentSort(false);
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }

  /* -------------------- SORTABLE TABLE (nulls always last) -------------------- */
  function sortRowsDom(rows, index, type, direction) {
    const factor = direction === 'ascending' ? 1 : -1;
    const readVal = (row) => {
      const cell = row.cells[index];
      return cell.dataset.value !== undefined ? cell.dataset.value : cell.textContent.trim();
    };
    return rows.sort((a, b) => {
      const av = readVal(a);
      const bv = readVal(b);
      if (type === 'number') {
        const aMissing = av === '';
        const bMissing = bv === '';
        if (aMissing && bMissing) return 0;
        if (aMissing) return 1;
        if (bMissing) return -1;
        return factor * (Number(av) - Number(bv));
      }
      return factor * collator.compare(av, bv);
    });
  }

  function reorderTbody(tbody, orderedRows) {
    for (const row of orderedRows) {
      if (typeof tbody.moveBefore === 'function') tbody.moveBefore(row, null);
      else tbody.appendChild(row);
    }
  }

  function applyCurrentSort(announce = true) {
    const table = $('runs-table');
    const tbody = $('runs-tbody');
    if (!table || !tbody || !tbody.rows.length) return;
    const headerRow = table.tHead.rows[0];
    const th = headerRow.cells[state.sortCol];
    if (!th) return;

    for (const cell of headerRow.cells) cell.removeAttribute('aria-sort');
    th.setAttribute('aria-sort', state.sortDir);

    const rows = sortRowsDom([...tbody.rows], state.sortCol, th.dataset.type || 'text', state.sortDir);
    const apply = () => reorderTbody(tbody, rows);
    if (announce && typeof table.startViewTransition === 'function') table.startViewTransition(apply);
    else apply();

    if (announce) {
      const label = th.querySelector('button')?.textContent.trim() || th.textContent.trim();
      $('sort-status').textContent = `Sorted by ${label}, ${state.sortDir}, ${rows.length} rows`;
    }
  }

  function sortByButton(button) {
    const th = button.closest('th');
    if (!th) return;
    const isSameCol = th.cellIndex === state.sortCol;
    state.sortCol = th.cellIndex;
    state.sortDir = isSameCol && state.sortDir === 'ascending' ? 'descending' : 'ascending';
    applyCurrentSort(true);
  }

  /* -------------------- RANGE SYNC -------------------- */
  function syncSliderVars(slider) {
    slider.style.setProperty('--attr-min', slider.min || 0);
    slider.style.setProperty('--attr-max', slider.max || 100);
    slider.style.setProperty('--control-value', slider.value);
  }

  function setContextByIndex(idx, toastMsg) {
    const ctxSlider = $('rng-ctx');
    const clamped = Math.max(0, Math.min(CTX_STEPS.length - 1, idx));
    state.ctxSize = CTX_STEPS[clamped];
    ctxSlider.value = String(clamped);
    syncSliderVars(ctxSlider);
    $('out-ctx').textContent = `${fmtInt(state.ctxSize)} tok`;
    ctxSlider.setAttribute('aria-valuetext', `${fmtInt(state.ctxSize)} tokens`);
    if (toastMsg) showToast(toastMsg);
  }

  /* -------------------- HONEST TELEMETRY PARSER -------------------- */
  function toFiniteOrNull(val) {
    if (val === undefined || val === null || val === '') return null;
    const n = Number(val);
    return Number.isFinite(n) ? n : null;
  }

  function parseTelemetryPayload(raw) {
    const text = raw.trim();
    if (!text) {
      return { ok: false, title: 'Payload is empty', detail: 'Paste llama-server JSON, Prometheus /metrics lines, or CSV rows—or insert the sample JSON.' };
    }

    if (text.startsWith('{') || text.startsWith('[')) {
      let parsed;
      try { parsed = JSON.parse(text); } catch (err) {
        return { ok: false, title: 'Invalid JSON syntax', detail: `${err.message}. Check for trailing commas or missing quotes.` };
      }
      const items = Array.isArray(parsed) ? parsed : [parsed];
      const runs = [];
      let defaultedCount = 0;

      for (const item of items) {
        if (!item || typeof item !== 'object') continue;
        const t = item.timings && typeof item.timings === 'object' ? item.timings : item;
        const decodeRaw = toFiniteOrNull(t.predicted_per_second ?? t.decode_tps ?? t.decode);
        const prefillRaw = toFiniteOrNull(t.prompt_per_second ?? t.prefill_tps ?? t.prefill);
        if (decodeRaw === null && prefillRaw === null) {
          return { ok: false, title: 'Missing throughput fields', detail: 'Expected predicted_per_second / decode_tps or prompt_per_second / prefill_tps in the JSON object.' };
        }
        const ttftRaw = toFiniteOrNull(t.ttft_ms ?? t.prompt_ms);
        const vramRaw = toFiniteOrNull(t.vram_mb);

        const missing = [];
        if (decodeRaw === null) missing.push('decode');
        if (prefillRaw === null) missing.push('prefill');
        if (ttftRaw === null) missing.push('ttft');
        if (vramRaw === null) missing.push('vram');
        if (!item.engine) missing.push('engine defaulted');
        if (!item.quant) missing.push('quant defaulted');
        if (!item.kv) missing.push('kv defaulted');
        if (!(Number(item.ctx) > 0)) missing.push('ctx defaulted');

        const isPartial = missing.length > 0;
        if (isPartial) defaultedCount++;

        runs.push({
          id: `imp-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          engine: String(item.engine || ENGINE_PROFILES[state.engine].name),
          quant: String(item.quant || state.quant),
          kv: String(item.kv || state.kvType),
          ctx: Number(item.ctx) > 0 ? Number(item.ctx) : state.ctxSize,
          decode: decodeRaw !== null ? +decodeRaw.toFixed(1) : null,
          prefill: prefillRaw !== null ? +prefillRaw.toFixed(1) : null,
          ttft: ttftRaw !== null ? Math.round(ttftRaw) : null,
          vram: vramRaw !== null ? Math.round(vramRaw) : null,
          sourceType: isPartial ? 'partial' : 'measured',
          sourceLabel: isPartial ? 'Partial' : 'Measured',
          note: isPartial ? `Omitted or defaulted: ${missing.join(', ')}` : 'All fields provided by source'
        });
      }
      if (!runs.length) {
        return { ok: false, title: 'No run records found', detail: 'Provide a JSON object or non-empty array of benchmark entries.' };
      }
      return { ok: true, runs, defaultedCount };
    }

    const decMatch = text.match(/llamacpp:predicted_tokens_seconds\s+([0-9.eE+-]+)/);
    const preMatch = text.match(/llamacpp:prompt_tokens_seconds\s+([0-9.eE+-]+)/);
    if (decMatch || preMatch) {
      const decode = decMatch ? toFiniteOrNull(decMatch[1]) : null;
      const prefill = preMatch ? toFiniteOrNull(preMatch[1]) : null;
      if (decode === null && prefill === null) {
        return { ok: false, title: 'Unreadable metric value', detail: 'Could not parse numeric values from Prometheus /metrics lines.' };
      }
      return {
        ok: true,
        defaultedCount: 1,
        runs: [{
          id: `prom-${Date.now()}`,
          engine: 'llama.cpp CUDA',
          quant: state.quant,
          kv: state.kvType,
          ctx: state.ctxSize,
          decode: decode !== null ? +decode.toFixed(1) : null,
          prefill: prefill !== null ? +prefill.toFixed(1) : null,
          ttft: null,
          vram: null,
          sourceType: 'partial',
          sourceLabel: 'Partial',
          note: 'Imported from Prometheus /metrics (TTFT, VRAM omitted; quant/kv/ctx defaulted from active UI)'
        }]
      };
    }

    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (lines.length >= 2 && lines[0].includes(',')) {
      const runs = [];
      let defaultedCount = 0;
      for (let i = 1; i < lines.length; i++) {
        const cols = lines[i].split(',').map((c) => c.trim());
        if (cols.length < 6) continue;
        const decode = toFiniteOrNull(cols[4]);
        const prefill = toFiniteOrNull(cols[5]);
        if (decode === null && prefill === null) continue;
        const ttft = toFiniteOrNull(cols[6]);
        const vram = toFiniteOrNull(cols[7]);
        const missing = [];
        if (decode === null) missing.push('decode');
        if (prefill === null) missing.push('prefill');
        if (ttft === null) missing.push('ttft');
        if (vram === null) missing.push('vram');
        const isPartial = missing.length > 0;
        if (isPartial) defaultedCount++;
        runs.push({
          id: `csv-${Date.now()}-${i}`,
          engine: cols[0] || ENGINE_PROFILES[state.engine].name,
          quant: cols[1] || state.quant,
          kv: cols[2] || state.kvType,
          ctx: parseInt(cols[3], 10) > 0 ? parseInt(cols[3], 10) : state.ctxSize,
          decode: decode !== null ? +decode.toFixed(1) : null,
          prefill: prefill !== null ? +prefill.toFixed(1) : null,
          ttft: ttft !== null ? Math.round(ttft) : null,
          vram: vram !== null ? Math.round(vram) : null,
          sourceType: isPartial ? 'partial' : 'measured',
          sourceLabel: isPartial ? 'Partial' : 'Measured',
          note: isPartial ? `Omitted CSV fields: ${missing.join(', ')}` : 'All CSV columns provided'
        });
      }
      if (runs.length) return { ok: true, runs, defaultedCount };
      return { ok: false, title: 'CSV rows could not be parsed', detail: 'Use columns: engine,quant,kv,ctx,decode_tps,prefill_tps,ttft_ms,vram_mb.' };
    }

    return {
      ok: false,
      title: 'Unrecognized telemetry format',
      detail: 'Supported inputs: llama-server JSON timings, Prometheus /metrics output, or CSV with a header row.'
    };
  }

  /* -------------------- COPY BUTTONS -------------------- */
  async function handleCopy(button, target) {
    if (!target) return;
    const text = target.matches('input, textarea') ? target.value : target.innerText.trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      reportCopy(button, true);
    } catch {
      try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        const ok = document.execCommand('copy');
        ta.remove();
        reportCopy(button, ok);
      } catch {
        reportCopy(button, false);
      }
    }
  }

  function reportCopy(button, ok) {
    const tip = button.nextElementSibling;
    clearTimeout(copyTimers.get(button));
    button.removeAttribute('data-copied');
    button.removeAttribute('data-failed');
    let message = ok ? 'Copied' : 'Copy failed';
    if (message === lastCopyMsg) message += '\u00A0';
    lastCopyMsg = message;
    tip.textContent = '';
    requestAnimationFrame(() => {
      button.setAttribute(ok ? 'data-copied' : 'data-failed', '');
      tip.textContent = message;
    });
    copyTimers.set(button, setTimeout(() => {
      button.removeAttribute('data-copied');
      button.removeAttribute('data-failed');
      tip.textContent = '';
    }, 2000));
  }

  /* -------------------- TABS -------------------- */
  const cmdPanelPairs = [
    ['cmd-tab-llama', 'panel-llama'],
    ['cmd-tab-strata', 'panel-strata'],
    ['cmd-tab-download', 'panel-download']
  ];

  function selectCommandTab(selectedTabId) {
    const tabs = [...$('cmd-tabs').querySelectorAll('[role="tab"]')];
    for (const tab of tabs) {
      const isSel = tab.id === selectedTabId;
      tab.setAttribute('aria-selected', String(isSel));
      tab.toggleAttribute('focusgroupstart', isSel);
      if (!('focusGroup' in HTMLElement.prototype)) tab.tabIndex = isSel ? 0 : -1;
    }
    for (const [tabId, panelId] of cmdPanelPairs) {
      const panel = $(panelId);
      const active = tabId === selectedTabId;
      if (active) {
        panel.removeAttribute('hidden');
        panel.tabIndex = 0;
      } else {
        panel.hidden = 'until-found';
        panel.removeAttribute('tabindex');
      }
    }
  }

  function syncCommandTabToEngine(engineId) {
    selectCommandTab(engineId === 'strata' ? 'cmd-tab-strata' : 'cmd-tab-llama');
  }

  function wireTablist(listEl, onSelect) {
    const tabs = [...listEl.querySelectorAll('[role="tab"]')];
    const activate = (selected, moveFocus = false) => {
      onSelect(selected.id);
      if (moveFocus) selected.focus();
    };
    tabs.forEach((tab) => {
      tab.addEventListener('click', () => activate(tab));
      if (!('focusGroup' in HTMLElement.prototype)) {
        tab.addEventListener('keydown', (e) => {
          const i = tabs.indexOf(tab);
          if (e.key === 'ArrowRight') { e.preventDefault(); activate(tabs[(i + 1) % tabs.length], true); }
          else if (e.key === 'ArrowLeft') { e.preventDefault(); activate(tabs[(i - 1 + tabs.length) % tabs.length], true); }
          else if (e.key === 'Home') { e.preventDefault(); activate(tabs[0], true); }
          else if (e.key === 'End') { e.preventDefault(); activate(tabs[tabs.length - 1], true); }
        });
      }
    });
    if (!('focusGroup' in HTMLElement.prototype)) {
      tabs.forEach((tab) => { tab.tabIndex = tab.getAttribute('aria-selected') === 'true' ? 0 : -1; });
    }
  }

  /* -------------------- DIALOG LIGHT-DISMISS FALLBACK -------------------- */
  function addDialogFallback(dialog) {
    if ('closedBy' in HTMLDialogElement.prototype) return;
    const outside = (event) => {
      const rect = dialog.getBoundingClientRect();
      return event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (event) => { pressedOutside = outside(event); });
    dialog.addEventListener('pointerup', (event) => {
      if (pressedOutside && outside(event)) dialog.close();
      pressedOutside = false;
    });
  }

  /* -------------------- THEME TOGGLE -------------------- */
  function wireThemeToggle() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const currentRenderedScheme = () => (meta.content === 'dark' || meta.content === 'light' ? meta.content : (media.matches ? 'dark' : 'light'));

    $('btn-theme-toggle').addEventListener('click', () => {
      const target = currentRenderedScheme() === 'dark' ? 'light' : 'dark';
      const system = media.matches ? 'dark' : 'light';
      if (target === system) {
        meta.content = 'light dark';
        try { localStorage.removeItem(STORAGE_KEY_THEME); } catch {}
      } else {
        meta.content = target;
        try { localStorage.setItem(STORAGE_KEY_THEME, target); } catch {}
      }
      announceSR(`Switched to ${target} theme`);
    });

    window.addEventListener('storage', (e) => {
      if (e.key === STORAGE_KEY_THEME) {
        meta.content = e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : 'light dark';
      }
    });
  }

  function syncThinkingPresetState() {
    const onMatch = state.temp === 1.0 && state.topP === 0.95 && state.topK === 20 && state.presencePenalty === 0.0;
    const offMatch = state.temp === 0.7 && state.topP === 0.8 && state.topK === 20 && state.presencePenalty === 1.5;
    const chk = $('chk-thinking');
    if (onMatch) {
      state.thinking = true;
      chk.checked = true;
      $('thinking-sub').textContent = 'T 1.00 \u00b7 P 0.95';
    } else if (offMatch) {
      state.thinking = false;
      chk.checked = false;
      $('thinking-sub').textContent = 'T 0.70 \u00b7 P 0.80';
    } else {
      chk.checked = false;
      $('thinking-sub').textContent = `Custom \u00b7 T ${state.temp.toFixed(2)} \u00b7 K ${Math.round(state.topK)}`;
    }
  }

  function syncSamplingControls() {
    const map = [
      ['rng-temp', 'out-temp', state.temp, (v) => v.toFixed(2)],
      ['rng-topp', 'out-topp', state.topP, (v) => v.toFixed(2)],
      ['rng-topk', 'out-topk', state.topK, (v) => String(Math.round(v))],
      ['rng-ub', 'out-ub', state.ubatch, (v) => String(Math.round(v))],
      ['rng-pres', 'out-pres', state.presencePenalty, (v) => v.toFixed(1)]
    ];
    for (const [id, outId, val, fmt] of map) {
      const el = $(id);
      el.value = String(val);
      syncSliderVars(el);
      $(outId).textContent = fmt(val);
    }
    syncThinkingPresetState();
  }

  function applyHydratedControls() {
    renderModelSelect();
    document.querySelector(`input[name="engine"][value="${state.engine}"]`).checked = true;
    document.querySelector(`input[name="quant"][value="${state.quant}"]`).checked = true;
    document.querySelector(`input[name="kv"][value="${state.kvType}"]`).checked = true;
    document.querySelector(`input[name="vram-cap"][value="${state.vramCapMb}"]`).checked = true;
    setContextByIndex(Math.max(0, CTX_STEPS.indexOf(state.ctxSize)));
    syncSamplingControls();
    syncCommandTabToEngine(state.engine);
  }

  function refreshAll() {
    renderHeroAndBudget();
    renderComparisonChart();
    renderLaunchCommands();
    renderRunsTable();
  }

  function executeClearAllRuns() {
    const prev = state.runs.map((r) => ({ ...r }));
    lastFocusedBeforeToast = document.activeElement;
    state.runs = [];
    saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
    renderRunsTable();
    showToast(`Cleared ${prev.length} run${prev.length === 1 ? '' : 's'}`, {
      onUndo: () => {
        state.runs = prev;
        saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
        renderRunsTable();
        announceSR('Restored cleared runs');
      }
    });
  }

  /* -------------------- BIND EVENTS -------------------- */
  function bindEvents() {
    wireThemeToggle();

    /* Close dialog buttons */
    document.querySelectorAll('[data-close-dialog]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const d = $(btn.dataset.closeDialog);
        d?.close('cancel');
      });
    });

    /* Model selector + delete custom model */
    $('model-select').addEventListener('change', (e) => {
      state.modelId = e.target.value;
      $('btn-delete-model').hidden = !activeModel().isCustom;
      persistConfig();
      refreshAll();
    });

    $('btn-delete-model').addEventListener('click', () => {
      const target = activeModel();
      if (!target.isCustom) return;
      const savedList = loadJsonStorage(STORAGE_KEY_MODELS, []);
      const nextCustom = savedList.filter((m) => m.id !== target.id);
      saveJsonStorage(STORAGE_KEY_MODELS, nextCustom);
      state.models = [...DEFAULT_MODELS, ...nextCustom];
      state.modelId = 'qwen4-35b-a3b';
      renderModelSelect();
      persistConfig();
      refreshAll();
      showToast(`Deleted profile "${target.name}"`, {
        onUndo: () => {
          const restored = [...nextCustom, target];
          saveJsonStorage(STORAGE_KEY_MODELS, restored);
          state.models = [...DEFAULT_MODELS, ...restored];
          state.modelId = target.id;
          renderModelSelect();
          persistConfig();
          refreshAll();
        }
      });
    });

    /* Engine switch syncs Launch Command tab & telemetry bridge (only if WS authenticated) */
    $('engine-switch').addEventListener('change', (e) => {
      state.engine = e.target.value;
      syncCommandTabToEngine(state.engine);
      if (wsAuthed) sendWs({ cmd: 'set_engine', engine: state.engine });
      persistConfig();
      refreshAll();
    });

    /* Shell mode radios across all command tabs */
    document.querySelectorAll('.shell-switch input[type="radio"]').forEach((el) => {
      el.addEventListener('change', () => {
        state.shellMode = el.value;
        persistConfig();
        renderLaunchCommands();
      });
    });

    /* Quant radio grid */
    document.querySelectorAll('input[name="quant"]').forEach((el) => {
      el.addEventListener('change', () => {
        state.quant = el.value;
        persistConfig();
        refreshAll();
      });
    });

    /* KV precision */
    document.querySelectorAll('input[name="kv"]').forEach((el) => {
      el.addEventListener('change', () => {
        state.kvType = el.value;
        persistConfig();
        refreshAll();
      });
    });

    /* VRAM envelope */
    document.querySelectorAll('input[name="vram-cap"]').forEach((el) => {
      el.addEventListener('change', () => {
        state.vramCapMb = Number(el.value);
        persistConfig();
        refreshAll();
      });
    });

    /* Context slider */
    const ctxSlider = $('rng-ctx');
    ctxSlider.addEventListener('input', () => {
      setContextByIndex(Number(ctxSlider.value));
      persistConfig();
      refreshAll();
    });

    /* LoRA & Thinking toggles */
    $('chk-lora').addEventListener('change', (e) => {
      state.repairLora = e.target.checked;
      persistConfig();
      refreshAll();
    });

    $('chk-thinking').addEventListener('change', (e) => {
      state.thinking = e.target.checked;
      if (state.thinking) {
        state.temp = 1.0; state.topP = 0.95; state.topK = 20; state.presencePenalty = 0.0;
      } else {
        state.temp = 0.7; state.topP = 0.80; state.topK = 20; state.presencePenalty = 1.5;
      }
      syncSamplingControls();
      persistConfig();
      refreshAll();
      showToast(state.thinking ? 'Applied Thinking ON preset (T 1.00, P 0.95)' : 'Applied Thinking OFF preset (T 0.70, penalty 1.5)');
    });

    /* Sampling sliders */
    const sliderBindings = [
      ['rng-temp', 'out-temp', 'temp', (v) => v.toFixed(2)],
      ['rng-topp', 'out-topp', 'topP', (v) => v.toFixed(2)],
      ['rng-topk', 'out-topk', 'topK', (v) => String(Math.round(v))],
      ['rng-ub', 'out-ub', 'ubatch', (v) => String(Math.round(v))],
      ['rng-pres', 'out-pres', 'presencePenalty', (v) => v.toFixed(1)]
    ];
    for (const [id, outId, key, fmt] of sliderBindings) {
      const el = $(id);
      el.addEventListener('input', () => {
        syncSliderVars(el);
        state[key] = parseFloat(el.value);
        $(outId).textContent = fmt(state[key]);
        syncThinkingPresetState();
        persistConfig();
        if (key === 'ubatch') {
          renderHeroAndBudget();
          renderComparisonChart();
        }
        renderLaunchCommands();
      });
    }

    /* Reset defaults */
    $('btn-reset-config').addEventListener('click', () => {
      state.engine = 'llama_cpp';
      state.quant = 'AD-IQ4_XS';
      state.kvType = 'q4_0';
      state.ctxSize = 32768;
      state.vramCapMb = 6144;
      state.repairLora = true;
      state.thinking = true;
      state.temp = 1.0;
      state.topP = 0.95;
      state.topK = 20;
      state.ubatch = 2048;
      state.presencePenalty = 0.0;
      applyHydratedControls();
      persistConfig();
      refreshAll();
      showToast('Configuration reset to P2 calibrated defaults (-ub 2048, q4_0 KV)');
    });

    /* Comparison metric button group (aria-pressed) */
    const metricBtns = [...document.querySelectorAll('.metric-chip')];
    metricBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        state.chartMetric = btn.dataset.metric;
        metricBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        renderComparisonChart();
      });
    });

    /* Launch command tabs */
    wireTablist($('cmd-tabs'), selectCommandTab);
    for (const [tabId, panelId] of cmdPanelPairs) {
      $(panelId).addEventListener('beforematch', () => selectCommandTab(tabId));
    }

    /* Copy buttons */
    document.addEventListener('command', (event) => {
      if (event.command === '--copy') handleCopy(event.source, event.target);
    }, true);
    if (!('commandForElement' in HTMLButtonElement.prototype)) {
      document.querySelectorAll('button[command="--copy"]').forEach((btn) => {
        btn.addEventListener('click', () => handleCopy(btn, $(btn.getAttribute('commandfor'))));
      });
    }

    /* Sortable table */
    const runsTable = $('runs-table');
    runsTable.addEventListener('command', (event) => {
      if (event.command === '--sort') sortByButton(event.source);
    });
    if (!('commandForElement' in HTMLButtonElement.prototype)) {
      runsTable.tHead.querySelectorAll('button[command="--sort"]').forEach((btn) => {
        btn.addEventListener('click', () => sortByButton(btn));
      });
    }

    /* Filter runs */
    document.querySelectorAll('input[name="run-filter"]').forEach((el) => {
      el.addEventListener('change', () => {
        state.runFilter = el.value;
        renderRunsTable();
      });
    });

    /* Remove individual run with Undo + focus restoration */
    $('runs-tbody').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-remove-id]');
      if (!btn) return;
      const id = btn.dataset.removeId;
      const rowEl = btn.closest('tr');
      const domIndex = rowEl ? rowEl.rowIndex - 1 : 0;
      const removed = state.runs.find((r) => r.id === id);
      const prev = state.runs.map((r) => ({ ...r }));
      if (!removed) return;

      state.runs = state.runs.filter((r) => r.id !== id);
      saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
      renderRunsTable();

      const remainingBtns = $('runs-tbody').querySelectorAll('.row-delete-btn');
      if (remainingBtns.length) {
        remainingBtns[Math.min(domIndex, remainingBtns.length - 1)].focus();
      } else {
        $('btn-empty-import').focus();
      }

      showToast(`Removed ${removed.engine} ${removed.quant} run`, {
        onUndo: () => {
          state.runs = prev;
          saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
          renderRunsTable();
        }
      });
    });

    /* Clear runs (confirm modal when measured/partial runs exist) */
    const clearDialog = $('clear-dialog');
    addDialogFallback(clearDialog);
    $('btn-clear-runs').addEventListener('click', () => {
      if (!state.runs.length) return;
      const realCount = state.runs.filter((r) => r.sourceType === 'measured' || r.sourceType === 'partial').length;
      if (realCount > 0) {
        $('clear-dialog-desc').textContent = `This will remove ${realCount} imported run${realCount === 1 ? '' : 's'} along with any sample estimates. You can undo immediately after clearing.`;
        clearDialog.showModal();
      } else {
        executeClearAllRuns();
      }
    });
    $('clear-form').addEventListener('submit', (e) => {
      e.preventDefault();
      clearDialog.close();
      executeClearAllRuns();
    });

    /* Restore / show sample estimates (explicit opt-in; switches filter to All) */
    const restoreSamples = () => {
      const measuredOnly = state.runs.filter((r) => r.sourceType === 'measured' || r.sourceType === 'partial');
      state.runs = [...measuredOnly, ...DEFAULT_SAMPLE_RUNS.map((r) => ({ ...r }))];
      state.runFilter = 'all';
      const allRadio = document.querySelector('input[name="run-filter"][value="all"]');
      if (allRadio) allRadio.checked = true;
      saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
      renderRunsTable();
      showToast('Loaded 4 calibrated sample estimates (shown under All)');
    };
    const showOrRestoreSamples = () => {
      const hasSamples = state.runs.some((r) => r.sourceType === 'sample');
      if (hasSamples && state.runFilter === 'measured') {
        state.runFilter = 'all';
        const allRadio = document.querySelector('input[name="run-filter"][value="all"]');
        if (allRadio) allRadio.checked = true;
        renderRunsTable();
        showToast('Showing sample estimates under All');
        return;
      }
      restoreSamples();
    };
    $('btn-restore-samples').addEventListener('click', restoreSamples);
    $('btn-empty-restore').addEventListener('click', showOrRestoreSamples);

    /* Export CSV / JSON */
    $('btn-export-csv').addEventListener('click', () => {
      if (!state.runs.length) return;
      const header = 'engine,quant,kv,ctx,decode_tps,prefill_tps,ttft_ms,vram_mb,source\n';
      const body = state.runs.map((r) => [
        `"${String(r.engine).replaceAll('"', '""')}"`,
        r.quant, r.kv, r.ctx,
        r.decode ?? '', r.prefill ?? '', r.ttft ?? '', r.vram ?? '',
        r.sourceLabel
      ].join(',')).join('\n');
      triggerDownload(header + body, 'leanllm_runs.csv', 'text/csv');
      showToast('Exported leanllm_runs.csv');
    });

    $('btn-export-json').addEventListener('click', () => {
      if (!state.runs.length) return;
      triggerDownload(JSON.stringify(state.runs, null, 2), 'leanllm_runs.json', 'application/json');
      showToast('Exported leanllm_runs.json');
    });

    /* Import dialog */
    const importDialog = $('import-dialog');
    addDialogFallback(importDialog);
    const openImport = () => {
      lastFocusedBeforeToast = document.activeElement;
      $('import-error').hidden = true;
      importDialog.showModal();
      $('import-textarea').focus();
    };
    $('btn-open-import').addEventListener('click', openImport);
    $('btn-empty-import').addEventListener('click', openImport);

    $('btn-insert-sample-json').addEventListener('click', () => {
      $('import-error').hidden = true;
      $('import-textarea').value = JSON.stringify({
        engine: 'llama.cpp CUDA',
        quant: state.quant,
        kv: state.kvType,
        ctx: state.ctxSize,
        predicted_per_second: 11.3,
        prompt_per_second: 188.7,
        ttft_ms: 724,
        vram_mb: 4698
      }, null, 2);
      $('import-textarea').focus();
    });

    $('import-file').addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        $('import-textarea').value = String(reader.result || '');
        $('import-error').hidden = true;
      };
      reader.onerror = () => {
        $('import-error-title').textContent = 'File read error';
        $('import-error-detail').textContent = 'Could not read the selected file. Try pasting its contents instead.';
        $('import-error').hidden = false;
      };
      reader.readAsText(file);
    });

    $('import-form').addEventListener('submit', (e) => {
      e.preventDefault();
      const result = parseTelemetryPayload($('import-textarea').value);
      if (!result.ok) {
        $('import-error-title').textContent = result.title;
        $('import-error-detail').textContent = result.detail;
        $('import-error').hidden = false;
        $('import-textarea').focus();
        return;
      }
      importDialog.close();
      $('import-textarea').value = '';
      $('import-file').value = '';
      state.runs = [...result.runs, ...state.runs];
      if (state.runFilter === 'sample') {
        state.runFilter = 'measured';
        const measRadio = document.querySelector('input[name="run-filter"][value="measured"]');
        if (measRadio) measRadio.checked = true;
      }
      saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
      renderRunsTable();
      const suffix = result.defaultedCount > 0 ? ` (${result.defaultedCount} marked Partial)` : '';
      showToast(`Imported ${result.runs.length} run${result.runs.length === 1 ? '' : 's'}${suffix}`);
    });

    /* Add custom model dialog */
    const modelDialog = $('model-dialog');
    addDialogFallback(modelDialog);
    $('btn-open-model-dialog').addEventListener('click', () => {
      lastFocusedBeforeToast = document.activeElement;
      $('model-form-error').hidden = true;
      modelDialog.showModal();
      $('cm-name').focus();
    });

    $('custom-model-form').addEventListener('submit', (e) => {
      e.preventDefault();
      const form = e.currentTarget;
      if (!form.checkValidity()) {
        form.reportValidity();
        $('model-form-error-detail').textContent = 'Fill out all fields with valid numeric values inside the indicated ranges.';
        $('model-form-error').hidden = false;
        return;
      }
      const name = $('cm-name').value.trim();
      const repo = $('cm-repo').value.trim();
      if (!name || !repo) {
        $('model-form-error-detail').textContent = 'Display name and repository/path cannot be empty.';
        $('model-form-error').hidden = false;
        $('cm-name').focus();
        return;
      }
      const gpuBaseMb = Number($('cm-gpu-mb').value);
      const kvKbPerTokF16 = Number($('cm-kv-kb').value);
      const ramGb = Number($('cm-ram-gb').value);
      const diskGb = Number($('cm-disk-gb').value);
      const decodeTps = Number($('cm-decode').value);
      const prefillTps = Number($('cm-prefill').value);

      const newModel = {
        id: `custom-${Date.now()}`,
        name,
        repo,
        fileStem: name.replace(/[^a-zA-Z0-9._-]+/g, '-'),
        isMultiShard: false,
        supportsRepairLora: false,
        isCustom: true,
        kvKbPerTokF16,
        baseDecodeTps: decodeTps,
        basePrefillTps: prefillTps,
        specSummary: `Custom profile saved in browser: ${diskGb.toFixed(1)} GB disk, ${kvKbPerTokF16} KiB/tok KV (f16). Other quants and Strata ratios are scaled estimates.`,
        quants: {
          'AD-IQ4_XS': { diskGb, ramGb, gpuBaseMb, decodeMult: 1.0, prefillMult: 1.0 },
          'AD-IQ3_S':  { diskGb: +(diskGb * 0.84).toFixed(1), ramGb: +(ramGb * 0.85).toFixed(1), gpuBaseMb: Math.round(gpuBaseMb * 0.9), decodeMult: 0.88, prefillMult: 0.86 },
          'AD-Q4_K_M': { diskGb: +(diskGb * 1.12).toFixed(1), ramGb: +(ramGb * 1.15).toFixed(1), gpuBaseMb: Math.round(gpuBaseMb * 1.1), decodeMult: 0.94, prefillMult: 0.96 },
          'AD-IQ2_XS': { diskGb: +(diskGb * 0.68).toFixed(1), ramGb: +(ramGb * 0.72).toFixed(1), gpuBaseMb: Math.round(gpuBaseMb * 0.78), decodeMult: 1.12, prefillMult: 1.08 }
        }
      };

      const saved = loadJsonStorage(STORAGE_KEY_MODELS, []);
      saved.push(newModel);
      saveJsonStorage(STORAGE_KEY_MODELS, saved);
      state.models = [...DEFAULT_MODELS, ...saved];
      state.modelId = newModel.id;
      renderModelSelect();
      modelDialog.close();
      form.reset();
      persistConfig();
      refreshAll();
      showToast(`Saved custom model profile "${name}"`);
    });
  }

  function triggerDownload(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  /* -------------------- LIVE WEBSOCKET TELEMETRY & GATEWAY AUTH -------------------- */
  const SESSION_KEY_TOKEN = 'leanllm-gateway-token';
  let gatewayToken = '';
  try { gatewayToken = sessionStorage.getItem(SESSION_KEY_TOKEN) || ''; } catch { gatewayToken = ''; }
  let wsAuthed = false;
  let pendingAuthRetry = null;
  let authCancelledCb = null;
  let authAwaitingAck = false;
  let authSubmitBtnLabel = 'Save token';
  let lastConfirmedSyncMode = 'auto';
  let userSelectedSlo = null;
  let userSelectedRate = null;
  let kpiRequestSeq = 0;

  let ws = null;
  let wsBackoffMs = 500;
  let wsReconnectTimer = null;
  let wsPingTimer = null;
  let wsRttMs = null;
  let hwPending = null;
  let hwRafId = 0;
  let hwCardSkipped = false;
  let wsSyncMode = 'auto';
  let liveTurnText = '';
  let liveTurnTools = 0;
  let liveTurnEngine = '';
  let liveTurnStreaming = false;
  const domTextCache = Object.create(null);

  function authHeaders(extra = {}) {
    const headers = { ...extra };
    if (gatewayToken) {
      headers.Authorization = `Bearer ${gatewayToken}`;
    }
    return headers;
  }

  function persistSessionToken(tok) {
    gatewayToken = String(tok || '').trim();
    try {
      if (gatewayToken) sessionStorage.setItem(SESSION_KEY_TOKEN, gatewayToken);
      else sessionStorage.removeItem(SESSION_KEY_TOKEN);
    } catch { /* sessionStorage unavailable */ }
    syncAuthButtonUI();
  }

  function syncAuthButtonUI() {
    const btn = $('btn-open-auth');
    const lbl = $('auth-btn-label');
    const clearBtn = $('btn-clear-auth-token');
    const hasTok = Boolean(gatewayToken);
    if (btn) {
      btn.classList.toggle('btn-token-set', hasTok);
      btn.setAttribute('aria-label', hasTok ? 'Gateway access token configured (click to manage)' : 'Configure gateway access token');
    }
    if (lbl) lbl.textContent = hasTok ? 'Token set' : 'Token';
    if (clearBtn) clearBtn.hidden = !hasTok;
  }

  function setAuthTokenError(message) {
    const inp = $('auth-token-input');
    const err = $('auth-token-error');
    if (!inp || !err) return;
    if (message) {
      err.textContent = message;
      err.hidden = false;
      inp.setAttribute('aria-invalid', 'true');
      inp.setAttribute('aria-describedby', 'auth-token-error');
    } else {
      err.hidden = true;
      inp.setAttribute('aria-invalid', 'false');
      inp.removeAttribute('aria-describedby');
    }
  }

  function openAuthDialog(reason, { onAuthorized = null, onCancel = null } = {}) {
    const dlg = $('auth-dialog');
    if (!dlg) return;
    pendingAuthRetry = onAuthorized;
    authCancelledCb = onCancel;
    const desc = $('auth-dialog-desc');
    if (desc) {
      desc.textContent = reason
        ? `${reason} Stored in this tab's sessionStorage only and never sent in URLs.`
        : "Enter your LeanLLM gateway token (printed when starting leanllm run). Stored in this tab's sessionStorage only and never sent in URLs.";
    }
    authSubmitBtnLabel = onAuthorized ? 'Save & retry' : 'Save token';
    const saveBtn = $('btn-save-auth-token');
    if (saveBtn) saveBtn.textContent = authSubmitBtnLabel;
    syncAuthButtonUI();
    setAuthTokenError('');
    const inp = $('auth-token-input');
    if (inp) inp.value = '';
    if (!dlg.open) dlg.showModal();
    inp?.focus();
  }

  function sendWsAuthIfConfigured() {
    if (gatewayToken && ws && ws.readyState === WebSocket.OPEN) {
      sendWs({ cmd: 'auth', token: gatewayToken });
    }
  }

  function wireAuthDialog() {
    const dlg = $('auth-dialog');
    if (!dlg) return;
    addDialogFallback(dlg);
    syncAuthButtonUI();

    const openBtn = $('btn-open-auth');
    if (openBtn) {
      openBtn.addEventListener('click', () => openAuthDialog(''));
    }

    const clearBtn = $('btn-clear-auth-token');
    if (clearBtn) {
      clearBtn.addEventListener('click', () => {
        persistSessionToken('');
        wsAuthed = false;
        pendingAuthRetry = null;
        authCancelledCb = null;
        dlg.close('clear');
        showToast('Cleared gateway access token from this session');
      });
    }

    dlg.addEventListener('close', () => {
      const rv = dlg.returnValue;
      dlg.returnValue = '';
      setAuthTokenError('');
      if (rv !== 'saved') {
        const cancelFn = authCancelledCb;
        pendingAuthRetry = null;
        authCancelledCb = null;
        if (typeof cancelFn === 'function') cancelFn();
      }
    });

    const inp = $('auth-token-input');
    if (inp) {
      inp.addEventListener('input', () => {
        if (inp.getAttribute('aria-invalid') === 'true' && inp.value.trim()) {
          setAuthTokenError('');
        }
      });
    }

    const form = $('auth-form');
    if (form) {
      form.addEventListener('submit', (e) => {
        e.preventDefault();
        const val = (inp?.value || '').trim();
        if (!val) {
          setAuthTokenError('Please enter a non-empty gateway token.');
          inp?.focus();
          return;
        }
        persistSessionToken(val);
        if (inp) inp.value = '';
        wsAuthed = false;
        authAwaitingAck = true;
        sendWsAuthIfConfigured();
        const retryFn = pendingAuthRetry;
        pendingAuthRetry = null;
        authCancelledCb = null;
        dlg.close('saved');
        if (typeof retryFn === 'function') {
          retryFn();
        } else {
          showToast('Saved gateway access token for this session');
          fetchScopedKpis();
          loadRunsList();
        }
      });
    }
  }

  function setTextFast(id, val) {
    if (domTextCache[id] === val) return;
    const el = $(id);
    if (!el) return;
    el.textContent = val;
    domTextCache[id] = val;
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.send(JSON.stringify(payload)); } catch { /* ignore */ }
    }
  }

  function setLinkState(mode, label) {
    const pill = $('live-link-pill');
    const txt = $('live-link-text');
    if (pill) {
      pill.classList.remove('is-offline', 'is-live', 'is-boost');
      pill.classList.add(mode === 'boost' ? 'is-boost' : (mode === 'live' ? 'is-live' : 'is-offline'));
    }
    if (txt && txt.textContent !== label) txt.textContent = label;
  }

  function applyLiveEngine(eng) {
    if (!eng) return;
    const isOnline = eng.status === 'online';
    const label = isOnline
      ? `${eng.engine === 'strata' ? 'Strata' : 'llama.cpp'} \u00b7 ${eng.decode_tps != null ? `${eng.decode_tps} t/s` : 'online'}`
      : 'Offline';
    setTextFast('live-engine-stat', label);
    const el = $('live-engine-stat');
    if (el) el.classList.toggle('is-warn', !isOnline);
  }

  function flushHwFrame() {
    hwRafId = 0;
    if (!hwPending || document.hidden || hwCardSkipped) return;
    const d = hwPending;
    hwPending = null;

    $('hw-live-list').hidden = false;
    $('hero-live-line').hidden = false;
    setTextFast('hw-source-badge', d.gpu_source === 'pynvml' ? 'Live NVML' : (d.gpu_source === 'nvidia-smi' ? 'Live SMI' : 'Live Host'));
    setTextFast('hw-meta', `${d.gpu_name && d.gpu_name !== 'unavailable' ? d.gpu_name : 'Host kernel'} \u00b7 ${d.sample_us != null ? `${d.sample_us} \u00b5s` : '\u2014'}`);

    const effHz = Number.isFinite(d.effective_hz) && d.effective_hz > 0 ? d.effective_hz.toFixed(d.effective_hz >= 20 ? 0 : 1) : String(d.target_hz || 10);
    const rttStr = wsRttMs != null ? `${wsRttMs.toFixed(1)} ms RTT` : 'RTT \u2014';
    setTextFast('live-sync-stat', `${effHz} Hz \u00b7 ${rttStr}`);
    setLinkState(d.active_turns > 0 ? 'boost' : 'live', d.active_turns > 0 ? `qagent \u00b7 ${effHz} Hz` : `WS \u00b7 ${effHz} Hz`);

    const gpuStr = d.gpu_util_pct != null
      ? `${d.gpu_util_pct}% / ${d.mem_ctrl_util_pct != null ? `${d.mem_ctrl_util_pct}%` : 'N/A'} \u00b7 ${d.gpu_temp_c != null ? `${Math.round(d.gpu_temp_c)}\u00b0C` : 'N/A'}`
      : 'N/A';
    setTextFast('live-gpu-stat', gpuStr);

    const vramUsed = d.vram_used_mb;
    const vramTot = d.vram_total_mb;
    if (vramUsed != null && vramTot != null && vramTot > 0) {
      const pct = Math.round((vramUsed / vramTot) * 100);
      setTextFast('live-vram-stat', `${fmtInt(vramUsed)} / ${fmtInt(vramTot)} MiB (${pct}%)`);
      const vEl = $('live-vram-stat');
      if (vEl) {
        vEl.classList.toggle('is-danger', pct >= 96);
        vEl.classList.toggle('is-warn', pct >= 88 && pct < 96);
      }
      setTextFast(
        'hero-live-summary',
        `NVML ${fmtInt(vramUsed)} / ${fmtInt(vramTot)} MiB (${pct}%) \u00b7 GPU ${d.gpu_util_pct ?? 'N/A'}% \u00b7 ${d.gpu_temp_c != null ? `${Math.round(d.gpu_temp_c)}\u00b0C` : 'N/A'}${d.gpu_power_w != null ? ` \u00b7 ${d.gpu_power_w.toFixed(1)} W` : ''}`
      );
    } else {
      setTextFast('live-vram-stat', d.vram_display || 'N/A');
      setTextFast('hero-live-summary', d.reason || 'GPU telemetry unavailable (showing host metrics)');
    }

    const pwrStr = d.gpu_power_w != null
      ? `${d.gpu_power_w.toFixed(1)}/${d.gpu_power_limit_w != null ? d.gpu_power_limit_w.toFixed(0) : '?'} W \u00b7 ${d.sm_clock_mhz ?? '\u2014'}/${d.mem_clock_mhz ?? '\u2014'} MHz`
      : '\u2014';
    setTextFast('live-power-stat', pwrStr);

    const pcieStr = d.pcie_gen != null
      ? `Gen${d.pcie_gen} x${d.pcie_width ?? '?'} \u00b7 ${d.pcie_tx_mbs != null ? d.pcie_tx_mbs.toFixed(1) : '\u2014'}/${d.pcie_rx_mbs != null ? d.pcie_rx_mbs.toFixed(1) : '\u2014'} MB/s`
      : '\u2014';
    setTextFast('live-pcie-stat', pcieStr);

    const ramStr = `${d.cpu_pct != null ? `${Math.round(d.cpu_pct)}%` : '\u2014'} \u00b7 ${d.ram_used_gb != null ? d.ram_used_gb.toFixed(1) : '\u2014'}/${d.ram_total_gb != null ? d.ram_total_gb.toFixed(1) : '23.7'} GiB`;
    setTextFast('live-ram-stat', ramStr);

    const kernStr = d.commit_used_gb != null
      ? `${d.commit_used_gb.toFixed(1)}/${d.commit_limit_gb.toFixed(1)} GiB \u00b7 NP ${d.kernel_nonpaged_mb ?? '\u2014'} MiB`
      : '\u2014';
    setTextFast('live-kernel-stat', kernStr);

    const dioStr = d.disk_read_mbs != null
      ? `R ${d.disk_read_mbs.toFixed(1)} \u00b7 W ${d.disk_write_mbs.toFixed(1)} MB/s (${d.disk_read_iops ?? 0}/${d.disk_write_iops ?? 0})`
      : '\u2014';
    setTextFast('live-disk-io-stat', dioStr);

    if (Array.isArray(d.drives) && d.drives.length) {
      const df = d.drives.map((dr) => `${dr.mount} ${dr.free_gb.toFixed(1)} GB`).join(' \u00b7 ');
      setTextFast('live-disk-free-stat', df);
      const tightC = d.drives.some((dr) => dr.mount.toUpperCase().startsWith('C') && dr.free_gb < 20);
      const dfEl = $('live-disk-free-stat');
      if (dfEl) dfEl.classList.toggle('is-warn', tightC);
    }
  }

  function queueHwFrame(d) {
    hwPending = d;
    if (!hwRafId && !document.hidden && !hwCardSkipped) {
      hwRafId = requestAnimationFrame(flushHwFrame);
    }
  }

  function proxyRowToUiRun(row) {
    const decode = toFiniteOrNull(row.decode_tps);
    const prefill = toFiniteOrNull(row.prefill_tps);
    const ttft = toFiniteOrNull(row.ttft_ms);
    const vram = toFiniteOrNull(row.vram_used_mb);
    const isPartial = decode === null || prefill === null || ttft === null || vram === null;
    const rawEng = String(row.engine || 'llama.cpp');
    const engineLabel = rawEng.toLowerCase().includes('strata') ? 'Strata CUDA + PLE' : 'llama.cpp CUDA';
    return {
      id: `px-${row.timestamp || Date.now()}-${row.decode_tps ?? ''}`,
      engine: engineLabel,
      quant: String(row.quant || state.quant),
      kv: String(row.kv || state.kvType),
      ctx: Number(row.ctx) > 0 ? Number(row.ctx) : state.ctxSize,
      decode: decode !== null ? +decode.toFixed(1) : null,
      prefill: prefill !== null ? +prefill.toFixed(1) : null,
      ttft: ttft !== null ? Math.round(ttft) : null,
      vram: vram !== null ? Math.round(vram) : null,
      sourceType: isPartial ? 'partial' : 'measured',
      sourceLabel: isPartial ? 'Partial' : 'Measured',
      note: `Live proxy capture (${row.tool_calls || 0} tool call${row.tool_calls === 1 ? '' : 's'})`
    };
  }

  function prependUniqueRuns(newRuns) {
    const existingIds = new Set(state.runs.map((r) => r.id));
    const fresh = newRuns.filter((r) => !existingIds.has(r.id));
    if (!fresh.length) return;
    state.runs = [...fresh, ...state.runs];
    saveJsonStorage(STORAGE_KEY_RUNS, state.runs);
    renderRunsTable();
  }

  function renderLiveTurnStrip() {
    const strip = $('live-turn-strip');
    if (!strip) return;
    strip.hidden = false;
    setTextFast('live-turn-badge', liveTurnStreaming ? `qagent \u00b7 ${liveTurnEngine} live` : `qagent \u00b7 ${liveTurnEngine} last`);
    setTextFast('live-turn-preview', liveTurnText || (liveTurnStreaming ? 'Waiting for first token…' : 'Completed'));
  }

  let selectedRunId = '';
  let cachedRunsList = [];

  function fmtShortTime(iso) {
    if (!iso) return '';
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return '';
    return dt.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  function applyOffloadPanel(off, taskSuccess) {
    if (!off) return;
    const badge = $('offload-status-badge');
    if (badge) {
      const online = Boolean(off.engine_online);
      badge.textContent = online ? 'Live' : (off.vram_used_mb != null ? 'Host live' : 'N/A');
      badge.classList.toggle('source-measured', online);
      badge.classList.toggle('source-stale', !online && off.vram_used_mb != null);
    }
    setTextFast('off-ngl', off.gpu_layers != null ? String(off.gpu_layers) : 'N/A');
    const moeTxt = off.n_cpu_moe != null
      ? `${off.n_cpu_moe} layers on CPU`
      : (off.cpu_moe ? 'All MoE on CPU' : 'N/A');
    setTextFast('off-moe', moeTxt);
    setTextFast('off-vram', off.vram_used_mb != null && off.vram_total_mb != null ? `${fmtInt(off.vram_used_mb)} / ${fmtInt(off.vram_total_mb)} MiB` : 'N/A');
    setTextFast('off-ram', off.ram_used_gb != null && off.ram_total_gb != null ? `${Number(off.ram_used_gb).toFixed(2)} / ${Number(off.ram_total_gb).toFixed(1)} GiB` : 'N/A');
    setTextFast('off-cpu', off.cpu_pct != null ? `${Math.round(Number(off.cpu_pct))}%` : 'N/A');
    setTextFast('off-disk', off.disk_read_mbs != null ? `${Number(off.disk_read_mbs).toFixed(1)} MB/s` : 'N/A');
    setTextFast('off-faults', off.hard_page_faults_s != null ? `${Number(off.hard_page_faults_s).toFixed(1)} /s` : 'N/A');
    if (taskSuccess) {
      const tp = taskSuccess.task_total > 0 ? `${taskSuccess.task_passed}/${taskSuccess.task_total} (${taskSuccess.task_success_pct}%)` : 'N/A';
      const tl = taskSuccess.tool_total > 0 ? `${taskSuccess.tool_parsed}/${taskSuccess.tool_total} (${taskSuccess.tool_parsed_pct}%)` : 'N/A';
      setTextFast('off-task-pass', tp);
      setTextFast('off-tool-parse', tl);
    }
    const flagsTxt = off.flags_raw
      ? `Flags: ${off.flags_raw}`
      : (off.model ? `${off.model} ${off.quant || ''} ${off.kv ? `kv=${off.kv}` : ''} ${off.ubatch_size ? `-ub ${off.ubatch_size}` : ''} ${off.threads ? `-t ${off.threads}` : ''}`.trim() : 'No active engine flags reported yet.');
    setTextFast('offload-flags', flagsTxt);
  }

  function applyKpis(payload) {
    if (!payload || !payload.kpis) return;
    const map = payload.kpis;
    const fmtMap = {
      goodput: (v) => v.toFixed(1),
      slo_attainment: (v) => v.toFixed(1),
      p99_ttft_ms: (v) => fmtInt(v),
      p99_itl_ms: (v) => v.toFixed(1),
      queueing_delay_ms: (v) => v.toFixed(1),
      effective_batch_size: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(2)),
      prefill_tps: (v) => v >= 100 ? fmtInt(v) : v.toFixed(1),
      decode_tps: (v) => v.toFixed(1),
      kv_cache_util_pct: (v) => v.toFixed(1),
      prefix_cache_hit_pct: (v) => v.toFixed(1),
      preemption_rate: (v) => v.toFixed(2),
      spec_accept_pct: (v) => v.toFixed(1),
      mem_bw_util_pct: (v) => v.toFixed(1),
      arithmetic_intensity: (v) => v.toFixed(2),
      pcie_utilization: (v) => v.toFixed(2),
      quant_accuracy_loss: (v) => (v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1)),
      cost_per_1m_tokens: (v) => v.toFixed(4),
      tokens_per_joule: (v) => v.toFixed(3)
    };
    const tagLabels = { live: 'Live', measured: 'Measured', estimated: 'Est.', est: 'Est.', stale: 'Stale', na: 'N/A' };

    for (const [key, item] of Object.entries(map)) {
      if (!item) continue;
      const valEl = document.querySelector(`[data-kpi-val="${key}"]`);
      const subEl = document.querySelector(`[data-kpi-sub="${key}"]`);
      const metaEl = document.querySelector(`[data-kpi-meta="${key}"]`);
      const tagEl = document.querySelector(`[data-kpi-tag="${key}"]`);
      if (valEl) {
        const rawVal = item.value;
        const isMissing = rawVal === null || rawVal === undefined || rawVal === 'N/A' || item.tag === 'na' || !Number.isFinite(Number(rawVal));
        const nextText = isMissing ? 'N/A' : (fmtMap[key] ? fmtMap[key](Number(rawVal)) : String(rawVal));
        if (valEl.textContent !== nextText) valEl.textContent = nextText;
        valEl.title = isMissing && item.reason ? String(item.reason) : '';
        valEl.classList.remove('is-warn', 'is-danger');
        if (!isMissing) {
          const n = Number(rawVal);
          if (key === 'slo_attainment') {
            if (n < 50) valEl.classList.add('is-danger');
            else if (n < 80) valEl.classList.add('is-warn');
          } else if (key === 'quant_accuracy_loss') {
            if (n <= -10) valEl.classList.add('is-danger');
            else if (n < 0) valEl.classList.add('is-warn');
          } else if (key === 'kv_cache_util_pct') {
            if (n >= 96) valEl.classList.add('is-danger');
            else if (n >= 88) valEl.classList.add('is-warn');
          } else if (key === 'preemption_rate' && n > 0) {
            valEl.classList.add('is-warn');
          }
        }
      }
      if (subEl && item.sub != null) {
        const sText = String(item.sub);
        if (subEl.textContent !== sText) {
          subEl.textContent = sText;
          subEl.title = sText;
        }
      }
      if (metaEl) {
        const nTxt = Number.isFinite(item.n) ? `n=${item.n}` : '';
        const tTxt = fmtShortTime(item.timestamp);
        const lowConf = item.low_confidence_p99 && item.n > 0 ? ' \u00b7 low conf.' : '';
        const mText = [nTxt, tTxt].filter(Boolean).join(' \u00b7 ') + lowConf;
        if (metaEl.textContent !== mText) {
          metaEl.textContent = mText || 'n=0';
          metaEl.title = item.reason ? `${item.reason}` : mText;
        }
      }
      if (tagEl) {
        const t = item.tag || 'na';
        const label = tagLabels[t] || 'N/A';
        if (tagEl.textContent !== label) tagEl.textContent = label;
        tagEl.classList.remove('source-measured', 'source-partial', 'source-stale');
        if (t === 'live' || t === 'measured') tagEl.classList.add('source-measured');
        else if (t === 'estimated' || t === 'est') tagEl.classList.add('source-partial');
        else if (t === 'stale') tagEl.classList.add('source-stale');
      }
    }

    applyOffloadPanel(payload.offload, payload.task_success);

    /* Forward-compatible P13 SLO breakdown & P11 CPU power status notes */
    const sloBreak = payload.slo_breakdown || (map.slo_attainment && map.slo_attainment.slo_breakdown) || null;
    if (sloBreak && typeof sloBreak === 'object') {
      const ttftFail = Number(sloBreak.slo_fail_ttft ?? sloBreak.fail_ttft ?? sloBreak.fail_ttft_only ?? 0);
      const itlFail = Number(sloBreak.slo_fail_itl ?? sloBreak.fail_itl ?? sloBreak.fail_itl_only ?? 0);
      const bothFail = Number(sloBreak.slo_fail_both ?? sloBreak.fail_both ?? 0);
      const missFail = Number(sloBreak.slo_fail_missing ?? sloBreak.fail_missing ?? 0);
      const parts = [];
      if (ttftFail > 0) parts.push(`TTFT ${ttftFail}`);
      if (itlFail > 0) parts.push(`ITL ${itlFail}`);
      if (bothFail > 0) parts.push(`both ${bothFail}`);
      if (missFail > 0) parts.push(`missing ${missFail}`);
      if (parts.length) {
        const sloMeta = document.querySelector('[data-kpi-meta="slo_attainment"]');
        if (sloMeta) sloMeta.title = `SLO failures: ${parts.join(', ')}`;
        const sloSub = document.querySelector('[data-kpi-sub="slo_attainment"]');
        if (sloSub && !sloSub.textContent.includes('fail:')) {
          sloSub.title = `${sloSub.textContent} · fail: ${parts.join(', ')}`;
        }
      }
    }
    if (payload.cpu_power_status === 'blocked') {
      const reason = payload.cpu_power_reason ? `CPU power unavailable: ${payload.cpu_power_reason}` : 'CPU power unavailable without admin/driver';
      for (const k of ['cost_per_1m_tokens', 'tokens_per_joule']) {
        const metaEl = document.querySelector(`[data-kpi-meta="${k}"]`);
        if (metaEl) metaEl.title = `GPU only · ${reason}`;
      }
    }

    if (payload.slo_profile && !userSelectedSlo) {
      const r = document.querySelector(`input[name="slo-profile"][value="${payload.slo_profile}"]`);
      if (r && !r.checked) r.checked = true;
    }
    if (Number.isFinite(payload.cost_per_kwh) && userSelectedRate === null) {
      const inp = $('inp-kwh-rate');
      if (inp && document.activeElement !== inp) inp.value = Number(payload.cost_per_kwh).toFixed(2);
    }
    const hdrMeta = $('kpi-matrix-meta');
    if (hdrMeta) {
      const scope = payload.scope || {};
      const excl = scope.excluded_rows > 0 ? ` (${scope.excluded_rows} other-config rows excluded)` : '';
      const engState = payload.engine_online ? 'engine online' : 'engine offline';
      const labelText = scope.label || 'auto';
      const modelInfo = payload.model_name && !String(labelText).includes(String(payload.model_name))
        ? ` \u00b7 model ${payload.model_name}`
        : '';
      const ctxInfo = payload.context_limit != null ? ` \u00b7 ctx ${fmtInt(payload.context_limit)}` : (payload.context_limit_display === 'N/A' ? ' \u00b7 ctx N/A' : '');
      const txt = `Scope: ${labelText}${modelInfo}${excl} \u00b7 ${payload.sample_runs || 0} turn${payload.sample_runs === 1 ? '' : 's'} \u00b7 ${engState}${ctxInfo}`;
      if (hdrMeta.textContent !== txt) hdrMeta.textContent = txt;
    }
  }

  function fetchScopedKpis(extraParams = '') {
    const qs = new URLSearchParams(extraParams);
    if (selectedRunId) qs.set('run_id', selectedRunId);
    if (userSelectedSlo && !qs.has('slo')) qs.set('slo', userSelectedSlo);
    if (userSelectedRate !== null && !qs.has('rate')) qs.set('rate', String(userSelectedRate));
    const qStr = qs.toString();
    const seq = ++kpiRequestSeq;
    setTextFast('kpi-matrix-meta', 'Loading KPIs\u2026');
    fetch(`/api/kpis${qStr ? `?${qStr}` : ''}`, { headers: authHeaders() })
      .then(async (r) => {
        if (seq !== kpiRequestSeq) return;
        if (r.status === 401) {
          setTextFast('kpi-matrix-meta', 'Gateway access token required to load KPIs.');
          openAuthDialog('Authentication required to read KPIs.', { onAuthorized: () => fetchScopedKpis(extraParams) });
          return;
        }
        if (!r.ok) {
          setTextFast('kpi-matrix-meta', `Could not load KPIs (HTTP ${r.status}).`);
          return;
        }
        const p = await r.json();
        if (seq === kpiRequestSeq && p) applyKpis(p);
      })
      .catch(() => {
        if (seq !== kpiRequestSeq) return;
        setTextFast('kpi-matrix-meta', 'Could not reach gateway for KPIs.');
      });
  }

  function renderRunSelectors(runs) {
    cachedRunsList = Array.isArray(runs) ? runs : [];
    const scopeSel = $('run-scope-select');
    const selA = $('cmp-run-a');
    const selB = $('cmp-run-b');

    if (scopeSel) {
      const prev = selectedRunId;
      scopeSel.innerHTML = '<option value="">Auto (latest config)</option>';
      for (const r of cachedRunsList) {
        const opt = document.createElement('option');
        opt.value = r.run_id;
        opt.textContent = `${r.label || r.run_id} (${r.n_turns || 0}t)`;
        if (r.run_id === prev) opt.selected = true;
        scopeSel.appendChild(opt);
      }
    }

    if (selA && selB) {
      const prevA = selA.value;
      const prevB = selB.value;
      selA.innerHTML = '';
      selB.innerHTML = '';
      if (cachedRunsList.length < 2) {
        const oa = document.createElement('option');
        oa.value = '';
        oa.textContent = 'No runs available';
        selA.appendChild(oa);
        selB.appendChild(oa.cloneNode(true));
        selA.disabled = true;
        selB.disabled = true;
        $('compare-empty').hidden = false;
        $('compare-table-wrap').hidden = true;
        $('compare-error').hidden = true;
        return;
      }
      selA.disabled = false;
      selB.disabled = false;
      for (const r of cachedRunsList) {
        const label = `${r.label || r.run_id} \u00b7 ${r.n_turns || 0}t`;
        const oa = document.createElement('option');
        oa.value = r.run_id;
        oa.textContent = label;
        const ob = oa.cloneNode(true);
        selA.appendChild(oa);
        selB.appendChild(ob);
      }
      selA.value = cachedRunsList.some((r) => r.run_id === prevA) ? prevA : cachedRunsList[1].run_id;
      selB.value = cachedRunsList.some((r) => r.run_id === prevB) ? prevB : cachedRunsList[0].run_id;
      loadRunComparison();
    }
  }

  function loadRunsList() {
    setTextFast('compare-status-meta', 'Loading saved runs\u2026');
    fetch('/api/runs', { headers: authHeaders() })
      .then(async (r) => {
        if (r.status === 401) {
          setTextFast('compare-status-meta', 'Gateway access token required to load saved runs.');
          return;
        }
        if (!r.ok) {
          setTextFast('compare-status-meta', `Could not load saved runs (HTTP ${r.status}).`);
          return;
        }
        const d = await r.json();
        setTextFast('compare-status-meta', 'Side-by-side before, after & % change across saved fingerprints');
        if (d && Array.isArray(d.runs)) renderRunSelectors(d.runs);
      })
      .catch(() => {
        setTextFast('compare-status-meta', 'Gateway unreachable (showing standalone comparison empty state).');
      });
  }

  function loadRunComparison() {
    const selA = $('cmp-run-a');
    const selB = $('cmp-run-b');
    if (!selA || !selB || !selA.value || !selB.value) return;
    $('compare-error').hidden = true;
    fetch(`/api/compare?a=${encodeURIComponent(selA.value)}&b=${encodeURIComponent(selB.value)}`, { headers: authHeaders() })
      .then(async (r) => {
        if (r.status === 401) {
          openAuthDialog('Authentication required to compare runs.', { onAuthorized: loadRunComparison });
          throw new Error('Authentication required (HTTP 401)');
        }
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((cmp) => {
        $('compare-empty').hidden = true;
        $('compare-table-wrap').hidden = false;
        const fpA = cmp.before_fp || {};
        const fpB = cmp.after_fp || {};
        const fpLine = `Before: ${fpA.model || '?'} ${fpA.quant || ''} kv=${fpA.kv || '?'} · After: ${fpB.model || '?'} ${fpB.quant || ''} kv=${fpB.kv || '?'}`;
        setTextFast('compare-fp-summary', fpLine);
        const tbody = $('compare-tbody');
        tbody.innerHTML = '';
        for (const m of cmp.metrics || []) {
          const tr = document.createElement('tr');
          const bStr = m.before != null ? `${m.before} ${m.unit}` : '\u2014';
          const aStr = m.after != null ? `${m.after} ${m.unit}` : '\u2014';
          let cStr = '\u2014';
          let cCls = '';
          if (m.pct_change != null) {
            cStr = `${m.pct_change > 0 ? '+' : ''}${m.pct_change}%`;
            if (m.improved === true) cCls = 'delta-good';
            else if (m.improved === false) cCls = 'delta-bad';
          }
          tr.innerHTML = `<th scope="row">${escapeHtml(m.label)}</th><td class="num-col mono tabular">${escapeHtml(bStr)}</td><td class="num-col mono tabular">${escapeHtml(aStr)}</td><td class="num-col mono tabular ${cCls}">${escapeHtml(cStr)}</td>`;
          tbody.appendChild(tr);
        }
      })
      .catch((err) => {
        $('compare-table-wrap').hidden = true;
        $('compare-error-detail').textContent = String(err.message || err);
        $('compare-error').hidden = false;
      });
  }

  function wireKpiTooltipsAndControls() {
    // Upfront ARIA wiring for native popover="hint" toggletips (modern-web-guidance tooltip rules)
    const owned = new Set();
    document.querySelectorAll('[interestfor]').forEach((trigger) => {
      const id = trigger.getAttribute('interestfor');
      const tip = id ? document.getElementById(id) : null;
      if (!tip || tip.getAttribute('popover') !== 'hint') return;
      if (!tip.hasAttribute('role')) tip.setAttribute('role', 'tooltip');
      const opensOnClick = trigger.getAttribute('popovertarget') === id || trigger.getAttribute('commandfor') === id;
      if (opensOnClick) {
        if (!trigger.hasAttribute('aria-expanded')) {
          trigger.setAttribute('aria-expanded', tip.matches(':popover-open') ? 'true' : 'false');
          owned.add(trigger);
        }
      } else if (!trigger.hasAttribute('aria-describedby')) {
        trigger.setAttribute('aria-describedby', id);
      }
    });

    // Keep aria-expanded synced via capturing toggle listener (toggle does not bubble)
    document.addEventListener('toggle', (event) => {
      const tip = event.target;
      if (!(tip instanceof HTMLElement) || !tip.id) return;
      const isOpen = event.newState === 'open';
      document.querySelectorAll(`[interestfor="${CSS.escape(tip.id)}"]`).forEach((t) => {
        if (owned.has(t)) t.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      });
    }, true);

    // Fallback where popover="hint" is unsupported: switch toggletips to "auto" in beforetoggle
    const probe = document.createElement('div');
    probe.setAttribute('popover', 'hint');
    if (probe.popover !== 'hint') {
      document.addEventListener('beforetoggle', (event) => {
        const target = event.target;
        if (!(target instanceof HTMLElement) || !target.id) return;
        const isToggletip = target.getAttribute('popover') === 'hint'
          && Boolean(document.querySelector(`[popovertarget="${CSS.escape(target.id)}"]`));
        if (event.newState === 'open' && isToggletip) {
          target.popover = 'auto';
        }
      }, true);
    }

    document.querySelectorAll('input[name="slo-profile"]').forEach((el) => {
      el.addEventListener('change', () => {
        userSelectedSlo = el.value;
        if (wsAuthed) sendWs({ cmd: 'set_slo', slo: el.value });
        fetchScopedKpis(`slo=${encodeURIComponent(el.value)}`);
      });
    });

    const scopeSel = $('run-scope-select');
    if (scopeSel) {
      scopeSel.addEventListener('change', () => {
        selectedRunId = scopeSel.value;
        fetchScopedKpis();
      });
    }

    const cmpA = $('cmp-run-a');
    const cmpB = $('cmp-run-b');
    if (cmpA) cmpA.addEventListener('change', loadRunComparison);
    if (cmpB) cmpB.addEventListener('change', loadRunComparison);

    const rateInp = $('inp-kwh-rate');
    if (rateInp) {
      let rateTimer = null;
      rateInp.addEventListener('input', () => {
        const v = Number(rateInp.value);
        if (!Number.isFinite(v) || v < 0 || v > 5) return;
        userSelectedRate = v;
        clearTimeout(rateTimer);
        rateTimer = setTimeout(() => {
          if (wsAuthed) sendWs({ cmd: 'set_rate', rate: v });
          fetchScopedKpis(`rate=${encodeURIComponent(v)}`);
        }, 180);
      });
    }
  }

  function handleWsMessage(evt) {
    let msg;
    try { msg = JSON.parse(evt.data); } catch { return; }
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'hw' && msg.data) {
      queueHwFrame(msg.data);
    } else if (msg.type === 'kpis' && msg.data) {
      if (!selectedRunId && !userSelectedSlo && userSelectedRate === null) applyKpis(msg.data);
    } else if (msg.type === 'auth_ok') {
      wsAuthed = true;
      if (authAwaitingAck) {
        authAwaitingAck = false;
        showToast('WebSocket authenticated');
      }
    } else if (msg.type === 'sync_rate' && msg.data && msg.data.mode) {
      wsSyncMode = String(msg.data.mode);
      lastConfirmedSyncMode = wsSyncMode;
      const rad = document.querySelector(`input[name="sync-hz"][value="${wsSyncMode}"]`);
      if (rad) rad.checked = true;
    } else if (msg.type === 'error') {
      if (msg.code === 'unauthorized') {
        wsAuthed = false;
        authAwaitingAck = false;
        showToast(msg.message || 'Gateway token required for this action', { tone: 'error' });
      } else if (msg.message) {
        showToast(String(msg.message), { tone: 'error' });
      }
    } else if (msg.type === 'init') {
      if (msg.hw) queueHwFrame(msg.hw);
      if (msg.engine) applyLiveEngine(msg.engine);
      if (msg.kpis) applyKpis(msg.kpis);
      if (msg.sync && msg.sync.mode) {
        wsSyncMode = String(msg.sync.mode);
        lastConfirmedSyncMode = wsSyncMode;
        const rad = document.querySelector(`input[name="sync-hz"][value="${wsSyncMode}"]`);
        if (rad) rad.checked = true;
      }
      if (msg.last_turn && msg.last_turn.type === 'turn_done') {
        liveTurnEngine = msg.last_turn.engine || 'llama.cpp';
        liveTurnStreaming = false;
        setTextFast('live-turn-metrics', `${msg.last_turn.decode_tps ?? '\u2014'} t/s \u00b7 TTFT ${msg.last_turn.ttft_ms ?? '\u2014'} ms \u00b7 ${msg.last_turn.tool_calls ?? 0} tool`);
        renderLiveTurnStrip();
      }
    } else if (msg.type === 'engine' && msg.data) {
      applyLiveEngine(msg.data);
    } else if (msg.type === 'pong' && Number.isFinite(msg.t)) {
      wsRttMs = Math.max(0, performance.now() - msg.t);
    } else if (msg.type === 'turn_start') {
      liveTurnText = msg.prompt ? `> ${msg.prompt}` : '';
      liveTurnTools = 0;
      liveTurnEngine = msg.engine === 'strata' ? 'Strata' : 'llama.cpp';
      liveTurnStreaming = true;
      setTextFast('live-turn-metrics', 'streaming\u2026');
      renderLiveTurnStrip();
    } else if (msg.type === 'turn_delta') {
      liveTurnText = `${liveTurnText}${msg.text || ''}`.slice(-180);
      renderLiveTurnStrip();
    } else if (msg.type === 'turn_tool_call') {
      liveTurnTools = Number(msg.count || liveTurnTools + 1);
      setTextFast('live-turn-metrics', `streaming \u00b7 ${liveTurnTools} tool call${liveTurnTools === 1 ? '' : 's'}`);
    } else if (msg.type === 'turn_done') {
      liveTurnStreaming = false;
      liveTurnEngine = msg.engine || 'llama.cpp';
      setTextFast('live-turn-metrics', `${msg.decode_tps ?? '\u2014'} t/s \u00b7 TTFT ${msg.ttft_ms ?? '\u2014'} ms \u00b7 ${msg.tool_calls ?? 0} tool`);
      renderLiveTurnStrip();
      prependUniqueRuns([proxyRowToUiRun(msg)]);
    } else if (msg.type === 'turn_error') {
      liveTurnStreaming = false;
      setTextFast('live-turn-metrics', 'error');
      liveTurnText = String(msg.error || 'Engine offline');
      renderLiveTurnStrip();
    }
  }

  function connectTelemetryWs() {
    if (location.protocol !== 'http:' && location.protocol !== 'https:') {
      setLinkState('offline', 'Standalone');
      return;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws/telemetry`;
    try {
      ws = new WebSocket(url);
    } catch {
      setLinkState('offline', 'Standalone');
      return;
    }
    ws.addEventListener('open', () => {
      wsBackoffMs = 500;
      setLinkState('live', 'WS connected');
      clearInterval(wsPingTimer);
      wsPingTimer = setInterval(() => {
        if (!document.hidden) sendWs({ cmd: 'ping', t: performance.now() });
      }, 1000);
      sendWsAuthIfConfigured();
      fetch('/api/recent_runs?limit=50', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((payload) => {
          if (payload && Array.isArray(payload.runs) && payload.runs.length) {
            prependUniqueRuns(payload.runs.map(proxyRowToUiRun));
          }
        })
        .catch(() => { /* bridge standalone */ });
      loadRunsList();
    });
    ws.addEventListener('message', handleWsMessage);
    ws.addEventListener('close', () => {
      wsAuthed = false;
      clearInterval(wsPingTimer);
      wsPingTimer = null;
      setLinkState('offline', 'Offline');
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = setTimeout(connectTelemetryWs, wsBackoffMs);
      wsBackoffMs = Math.min(5000, wsBackoffMs * 2);
    });
    ws.addEventListener('error', () => {
      /* close handler drives clean reconnect without console noise */
    });
  }

  function revertSyncRadio() {
    wsSyncMode = lastConfirmedSyncMode;
    const rad = document.querySelector(`input[name="sync-hz"][value="${lastConfirmedSyncMode}"]`);
    if (rad) rad.checked = true;
  }

  function submitSyncRate(mode) {
    fetch('/api/sync_rate', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ mode })
    })
      .then(async (r) => {
        if (r.status === 401) {
          revertSyncRadio();
          openAuthDialog('Gateway access token required to change telemetry cadence.', {
            onAuthorized: () => submitSyncRate(mode),
            onCancel: () => {
              revertSyncRadio();
              showToast('Telemetry cadence unchanged (token required)', { tone: 'error' });
            }
          });
          return;
        }
        if (!r.ok) {
          let detail = `HTTP ${r.status}`;
          try {
            const errJson = await r.json();
            if (errJson && errJson.detail) detail = String(errJson.detail);
          } catch { /* ignore */ }
          revertSyncRadio();
          showToast(`Failed to set cadence: ${detail}`, { tone: 'error' });
          return;
        }
        const info = await r.json();
        lastConfirmedSyncMode = String(info.mode || mode);
        wsSyncMode = lastConfirmedSyncMode;
        const rad = document.querySelector(`input[name="sync-hz"][value="${wsSyncMode}"]`);
        if (rad) rad.checked = true;
        showToast(`Telemetry cadence set to ${wsSyncMode === 'auto' ? 'Auto' : `${wsSyncMode} Hz`}`);
      })
      .catch(() => {
        revertSyncRadio();
        showToast('Could not reach gateway to update cadence', { tone: 'error' });
      });
  }

  function wireLiveTelemetryControls() {
    document.querySelectorAll('input[name="sync-hz"]').forEach((el) => {
      el.addEventListener('change', () => {
        submitSyncRate(el.value);
      });
    });

    const hwCard = $('hardware-card');
    if (hwCard) {
      if ('contentVisibility' in document.documentElement.style) {
        hwCard.addEventListener('contentvisibilityautostatechange', (event) => {
          hwCardSkipped = Boolean(event.skipped);
          if (!hwCardSkipped && hwPending && !hwRafId) {
            hwRafId = requestAnimationFrame(flushHwFrame);
          }
        });
      } else if ('IntersectionObserver' in window) {
        const io = new IntersectionObserver((entries) => {
          entries.forEach((entry) => {
            hwCardSkipped = !entry.isIntersecting;
            if (!hwCardSkipped && hwPending && !hwRafId) {
              hwRafId = requestAnimationFrame(flushHwFrame);
            }
          });
        }, { rootMargin: '200px' });
        io.observe(hwCard);
      }
    }

    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && hwPending && !hwRafId && !hwCardSkipped) {
        hwRafId = requestAnimationFrame(flushHwFrame);
      }
    });
  }

  /* -------------------- BOOT -------------------- */
  window.addEventListener('DOMContentLoaded', () => {
    applyHydratedControls();
    bindEvents();
    refreshAll();
    wireAuthDialog();
    wireKpiTooltipsAndControls();
    wireLiveTelemetryControls();
    connectTelemetryWs();
  });
})();

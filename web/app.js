(() => {
  "use strict";

  const state = {
    patients: [],
    activePid: null,
    patientDetail: null,
    meshPayload: null,
    modality: 0,
    overlay: "pred",
    alpha: 0.55,
    crosshair: true,
    meshSource: "pred",
    slices: { axial: 0, coronal: 0, sagittal: 0 },
    shape: [240, 240, 155],
    layers: { brain: true, ed: true, ncr: true, et: true, bbox: true },
    cameraPreset: "iso",
    sliceTimer: null,
    selectedFile: null,
  };

  const $ = (id) => document.getElementById(id);

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function renderSliceImage(plane) {
    if (!state.activePid) return;
    const idx = state.slices[plane];
    const qs = new URLSearchParams({
      plane,
      index: idx,
      modality: state.modality,
      overlay: state.overlay,
      alpha: state.alpha.toFixed(2),
      crosshair: state.crosshair ? "1" : "0",
      cx: state.slices.sagittal,
      cy: state.slices.coronal,
      cz: state.slices.axial,
      t: Date.now().toString(36),
    });
    const imgEl = $(`img-${plane}`);
    imgEl.src = `/api/patient/${encodeURIComponent(state.activePid)}/slice?${qs.toString()}`;
  }

  function renderAllSlices() {
    $("lbl-axial-idx").textContent = `z = ${state.slices.axial} / ${state.shape[2] - 1}`;
    $("lbl-coronal-idx").textContent = `y = ${state.slices.coronal} / ${state.shape[1] - 1}`;
    $("lbl-sagittal-idx").textContent = `x = ${state.slices.sagittal} / ${state.shape[0] - 1}`;
    renderSliceImage("axial");
    renderSliceImage("coronal");
    renderSliceImage("sagittal");
  }

  function scheduleSliceRender() {
    if (state.sliceTimer) clearTimeout(state.sliceTimer);
    state.sliceTimer = setTimeout(renderAllSlices, 25);
  }

  function getCameraEye(preset) {
    switch (preset) {
      case "front": return { x: 0, y: 2.1, z: 0.15 };
      case "top": return { x: 0.01, y: 0.01, z: 2.2 };
      case "side": return { x: 2.1, y: 0.05, z: 0.2 };
      default: return { x: 1.45, y: 1.45, z: 1.1 };
    }
  }

  function render3DScene() {
    const el = $("plotly3d-canvas");
    const payload = state.meshPayload;
    if (!payload || typeof Plotly === "undefined") return;

    const traces = [];
    const L = payload.layers || {};

    if (state.layers.brain && L.brain) {
      traces.push({
        type: "mesh3d",
        x: L.brain.x, y: L.brain.y, z: L.brain.z,
        i: L.brain.i, j: L.brain.j, k: L.brain.k,
        color: "#94A3B8",
        opacity: 0.11,
        name: "Beyin Yüzeyi",
        hoverinfo: "skip",
        showlegend: true,
      });
    }

    const regionCfg = [
      ["ed", "Peritümöral Ödem (ED)", "#10B981", 0.34],
      ["ncr", "Nekrotik Çekirdek (NCR/NET)", "#F59E0B", 0.72],
      ["et", "Kontrast Tutan Tümör (ET)", "#F43F5E", 0.94],
    ];
    for (const [key, name, color, opacity] of regionCfg) {
      if (!state.layers[key] || !L[key]) continue;
      const m = L[key];
      traces.push({
        type: "mesh3d",
        x: m.x, y: m.y, z: m.z,
        i: m.i, j: m.j, k: m.k,
        color,
        opacity,
        name,
        showlegend: true,
        lighting: { ambient: 0.52, diffuse: 0.85, specular: 0.45, roughness: 0.35 },
      });
    }

    if (state.layers.bbox && Array.isArray(payload.bbox_mm)) {
      const [x0, y0, z0, x1, y1, z1] = payload.bbox_mm;
      traces.push({
        type: "scatter3d",
        mode: "lines",
        x: [x0, x1, x1, x0, x0, null, x0, x1, x1, x0, x0, null, x0, x0, null, x1, x1, null, x1, x1, null, x0, x0],
        y: [y0, y0, y1, y1, y0, null, y0, y0, y1, y1, y0, null, y0, y0, null, y0, y0, null, y1, y1, null, y1, y1],
        z: [z0, z0, z0, z0, z0, null, z1, z1, z1, z1, z1, null, z0, z1, null, z0, z1, null, z0, z1, null, z0, z1],
        line: { color: "#38BDF8", width: 3.5, dash: "dash" },
        name: `3B Kutu (${(x1 - x0).toFixed(0)}×${(y1 - y0).toFixed(0)}×${(z1 - z0).toFixed(0)} mm)`,
        showlegend: true,
      });
    }

    const layout = {
      paper_bgcolor: "#080d1a",
      plot_bgcolor: "#080d1a",
      font: { color: "#e2e8f0", size: 11 },
      margin: { l: 0, r: 0, t: 8, b: 0 },
      legend: { x: 0.01, y: 0.99, bgcolor: "rgba(15, 23, 42, 0.78)" },
      scene: {
        bgcolor: "#080d1a",
        aspectmode: "data",
        camera: { eye: getCameraEye(state.cameraPreset) },
        xaxis: { title: "X / Mediolateral (mm)", color: "#94a3b8", gridcolor: "rgba(148,163,184,0.18)" },
        yaxis: { title: "Y / Anteroposterior (mm)", color: "#94a3b8", gridcolor: "rgba(148,163,184,0.18)" },
        zaxis: { title: "Z / Kraniokaudal (mm)", color: "#94a3b8", gridcolor: "rgba(148,163,184,0.18)" },
      },
    };
    Plotly.react(el, traces, layout, { responsive: true, displaylogo: false });
  }

  function updatePatientUI(detail) {
    state.patientDetail = detail;
    state.shape = detail.shape || [240, 240, 155];
    const [nx, ny, nz] = state.shape;
    const [cx, cy, cz] = detail.center || [Math.floor(nx / 2), Math.floor(ny / 2), Math.floor(nz / 2)];
    state.slices = { axial: cz, coronal: cy, sagittal: cx };

    $("slider-axial").max = nz - 1;
    $("slider-axial").value = cz;
    $("slider-coronal").max = ny - 1;
    $("slider-coronal").value = cy;
    $("slider-sagittal").max = nx - 1;
    $("slider-sagittal").value = cx;

    const gtBtn = document.querySelector('#overlay-group button[data-ov="gt"]');
    const errBtn = document.querySelector('#overlay-group button[data-ov="error"]');
    const meshSelect = $("mesh-source-select");
    if (!detail.has_gt) {
      gtBtn.disabled = true;
      errBtn.disabled = true;
      if (state.overlay === "gt" || state.overlay === "error") {
        state.overlay = "pred";
        document.querySelectorAll("#overlay-group .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.ov === "pred");
        });
      }
      meshSelect.value = "pred";
      meshSelect.disabled = true;
      state.meshSource = "pred";
    } else {
      gtBtn.disabled = false;
      errBtn.disabled = false;
      meshSelect.disabled = false;
    }

    const m = detail.morphometry;
    const wt = m.WT;
    const tc = m.TC;
    const et = m.ET;

    $("kpi-wt-vol").textContent = `${wt.vol_cm3.toFixed(2)} cm³`;
    $("kpi-tc-vol").textContent = `${tc.vol_cm3.toFixed(2)} cm³`;
    $("kpi-et-vol").textContent = `${et.vol_cm3.toFixed(2)} cm³`;
    $("kpi-bbox").textContent = `${wt.bbox_lx_mm.toFixed(0)}×${wt.bbox_ly_mm.toFixed(0)}×${wt.bbox_lz_mm.toFixed(0)} mm`;
    $("kpi-feret").textContent = `${wt.feret_max_3d_mm.toFixed(1)} mm`;
    $("kpi-sphericity").textContent = `${wt.sphericity.toFixed(3)} | %${wt.tumor_brain_pct.toFixed(2)}`;

    const banner = $("patient-banner");
    if (detail.seg_metrics) {
      const s = detail.seg_metrics;
      banner.innerHTML =
        `<strong>${detail.patient_id}</strong> Doğal Uzay Test Metrikleri — ` +
        `WT Dice: <strong>${s.wt_dice.toFixed(4)}</strong> • ` +
        `TC Dice: <strong>${s.tc_dice.toFixed(4)}</strong> • ` +
        `ET Dice: <strong>${s.et_dice.toFixed(4)}</strong> • ` +
        `Ort. Dice: <strong>${s.mean_dice.toFixed(4)}</strong> • ` +
        `HD95: <strong>${s.mean_hd95_mm.toFixed(2)} mm</strong> • ` +
        `Konum: <strong>${wt.localization_tr}</strong>`;
    } else {
      banner.innerHTML =
        `<strong>${detail.patient_id}</strong> Canlı 3B SegResNet Analizi — ` +
        `Anatomik Konum: <strong>${wt.localization_tr}</strong>`;
    }

    const tbody = $("morph-table").querySelector("tbody");
    const rowsCfg = [
      ["WT", "Tüm Tümör (WT)"],
      ["TC", "Çekirdek (TC)"],
      ["ET", "Kontrast (ET)"],
      ["Edema", "Ödem (ED)"],
      ["NCR_NET", "Nekroz (NCR)"],
    ];
    tbody.innerHTML = rowsCfg
      .map(([k, label]) => {
        const r = m[k];
        return `<tr>
          <td><strong>${label}</strong></td>
          <td>${r.vol_cm3.toFixed(2)}</td>
          <td>${r.bbox_lx_mm.toFixed(0)}×${r.bbox_ly_mm.toFixed(0)}×${r.bbox_lz_mm.toFixed(0)}</td>
          <td>${r.feret_max_3d_mm.toFixed(1)}</td>
          <td>${r.rano_d1_mm.toFixed(1)}×${r.rano_d2_mm.toFixed(1)}</td>
          <td>${r.sphericity.toFixed(3)}</td>
        </tr>`;
      })
      .join("");

    $("morph-extras").innerHTML = `
      <div class="extra-pill"><span>Eşdeğer Küre Çapı (WT)</span><strong>${wt.equiv_diameter_mm.toFixed(2)} mm</strong></div>
      <div class="extra-pill"><span>RANO Maks. Aksiyal Alan</span><strong>${wt.rano_area_mm2.toFixed(0)} mm² (z=${wt.rano_slice_idx})</strong></div>
      <div class="extra-pill"><span>Yüzey Alanı &amp; SVR</span><strong>${wt.surface_area_mm2.toFixed(0)} mm² (${wt.svr_per_mm.toFixed(3)} mm⁻¹)</strong></div>
      <div class="extra-pill"><span>Toplam Beyin Hacmi</span><strong>${m.brain_vol_cm3.toFixed(1)} cm³</strong></div>
    `;

    const pidEnc = encodeURIComponent(detail.patient_id);
    $("dl-stl-wt").href = `/api/patient/${pidEnc}/download/stl?region=wt`;
    $("dl-stl-edema").href = `/api/patient/${pidEnc}/download/stl?region=edema`;
    $("dl-stl-ncr").href = `/api/patient/${pidEnc}/download/stl?region=ncr_net`;
    $("dl-stl-et").href = `/api/patient/${pidEnc}/download/stl?region=et`;
    $("dl-report-json").href = `/api/patient/${pidEnc}/download/report?format=json`;
    $("dl-report-csv").href = `/api/patient/${pidEnc}/download/report?format=csv`;

    renderAllSlices();
  }

  async function loadPatientMesh(pid) {
    $("mesh-loading").classList.remove("hidden");
    try {
      const payload = await fetchJson(`/api/patient/${encodeURIComponent(pid)}/mesh3d?source=${state.meshSource}`);
      if (state.activePid === pid) {
        state.meshPayload = payload;
        render3DScene();
      }
    } finally {
      $("mesh-loading").classList.add("hidden");
    }
  }

  async function selectPatient(pid) {
    state.activePid = pid;
    document.querySelectorAll(".patient-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.pid === pid);
    });
    const detail = await fetchJson(`/api/patient/${encodeURIComponent(pid)}`);
    if (state.activePid !== pid) return;
    updatePatientUI(detail);
    await loadPatientMesh(pid);
  }

  function renderPatientList(filterStr = "") {
    const q = filterStr.trim().toLowerCase();
    const listEl = $("patient-list");
    const filtered = state.patients.filter((p) => p.patient_id.toLowerCase().includes(q));
    $("patient-count-badge").textContent = `${state.patients.length} Hasta`;
    listEl.innerHTML = filtered
      .map((p) => {
        const badge = p.is_live
          ? `<span class="pi-dice pi-live">CANLI</span>`
          : `<span class="pi-dice">${p.mean_dice.toFixed(3)}</span>`;
        return `<button type="button" class="patient-item ${p.patient_id === state.activePid ? "active" : ""}" data-pid="${p.patient_id}">
          <span>
            <span class="pi-id">${p.patient_id}</span>
            <span class="pi-sub">WT: ${p.pred_wt_vol_cm3.toFixed(1)} cm³ • ET: ${p.pred_et_vol_cm3.toFixed(1)} cm³</span>
          </span>
          ${badge}
        </button>`;
      })
      .join("");

    listEl.querySelectorAll(".patient-item").forEach((btn) => {
      btn.addEventListener("click", () => selectPatient(btn.dataset.pid));
    });
  }

  function renderBenchmarks(overview) {
    const sys = overview.system || {};
    $("gpu-pill-text").textContent = sys.cuda_available
      ? `GPU Hazır: ${sys.gpu_name.replace("NVIDIA GeForce ", "")}`
      : "CPU Çıkarım Modu";

    const summary = overview.summary || [];
    const ens = summary.find((x) => x.model === "ensemble_segresnet_attunet") || summary[0];
    const ag = overview.agreement || {};
    if (ens && ag.regions) {
      $("hero-kpi-patients").textContent = overview.eda?.n_total ?? 150;
      $("hero-kpi-wt").textContent = Number(ens.wt_dice_mean).toFixed(4);
      $("hero-kpi-icc").textContent = Number(ag.regions.ET.icc_2_1).toFixed(4);
      $("hero-kpi-hd95").textContent = `${Number(ens.mean_hd95_mm_mean).toFixed(2)} mm`;
    }

    // Chart 1: Model Comparison Grouped Bar
    if (typeof Plotly !== "undefined" && summary.length) {
      const names = summary.map((r) => r.display_name);
      const metricsCfg = [
        ["wt_dice_mean", "WT Dice", "#38BDF8"],
        ["tc_dice_mean", "TC Dice", "#F59E0B"],
        ["et_dice_mean", "ET Dice", "#F43F5E"],
        ["mean_dice_mean", "Ort. Dice", "#10B981"],
        ["mean_dice_median", "Medyan Dice", "#818CF8"],
      ];
      const barTraces = metricsCfg.map(([k, lbl, col]) => ({
        type: "bar",
        name: lbl,
        x: names,
        y: summary.map((r) => Number(r[k].toFixed(4))),
        marker: { color: col },
      }));
      Plotly.newPlot("chart-model-comp", barTraces, {
        barmode: "group",
        paper_bgcolor: "transparent",
        plot_bgcolor: "rgba(6,10,19,0.5)",
        font: { color: "#e2e8f0", size: 11 },
        margin: { l: 45, r: 15, t: 10, b: 60 },
        yaxis: { range: [0.5, 0.95], title: "Dice Skoru", gridcolor: "rgba(148,163,184,0.16)" },
        xaxis: { tickangle: -10 },
        legend: { orientation: "h", y: 1.14 },
      }, { responsive: true, displaylogo: false });

      // Chart 2: Training Validation Convergence
      const h = overview.train_histories || {};
      const curveCfg = [
        ["unet3d", "3B U-Net (Temel)", "#94A3B8"],
        ["attention_unet3d", "3B Attention U-Net", "#38BDF8"],
        ["segresnet3d", "3B SegResNet (Önerilen)", "#F43F5E"],
      ];
      const lineTraces = curveCfg
        .filter(([k]) => h[k])
        .map(([k, lbl, col]) => ({
          type: "scatter",
          mode: "lines",
          name: lbl,
          x: h[k].epochs,
          y: h[k].val_mean_dice,
          line: { color: col, width: k === "segresnet3d" ? 3.2 : 2.2 },
        }));
      Plotly.newPlot("chart-train-curves", lineTraces, {
        paper_bgcolor: "transparent",
        plot_bgcolor: "rgba(6,10,19,0.5)",
        font: { color: "#e2e8f0", size: 11 },
        margin: { l: 48, r: 15, t: 10, b: 44 },
        xaxis: { title: "Eğitim Dönemi (Epoch)", gridcolor: "rgba(148,163,184,0.16)" },
        yaxis: { title: "Doğrulama Ort. Dice", range: [0.25, 0.86], gridcolor: "rgba(148,163,184,0.16)" },
        legend: { orientation: "h", y: 1.14 },
      }, { responsive: true, displaylogo: false });
    }

    // Agreement Cards
    if (ag.regions) {
      const regMeta = [
        ["WT", "Tüm Tümör (WT)", "#38BDF8"],
        ["TC", "Tümör Çekirdeği (TC)", "#F59E0B"],
        ["ET", "Kontrast Tutan (ET)", "#F43F5E"],
      ];
      $("agreement-cards").innerHTML = regMeta
        .map(([k, lbl, col]) => {
          const r = ag.regions[k];
          return `<div class="glass-panel ag-card" style="border-top: 3px solid ${col};">
            <div class="ag-head"><strong>${lbl}</strong><span class="badge badge-sky">ICC: ${r.icc_2_1.toFixed(4)}</span></div>
            <div class="ag-metrics">
              <div><span>MAE</span><strong>${r.mae_cm3.toFixed(2)} cm³</strong></div>
              <div><span>Pearson r / R²</span><strong>${r.pearson_r.toFixed(3)} / ${r.r2.toFixed(3)}</strong></div>
              <div><span>Sapma (Bias)</span><strong>${r.bias_cm3 >= 0 ? "+" : ""}${r.bias_cm3.toFixed(2)} cm³</strong></div>
            </div>
          </div>`;
        })
        .join("");
    }

    // Summary Table
    $("bench-summary-table").querySelector("tbody").innerHTML = summary
      .map((r) => `<tr>
        <td><strong>${r.display_name}</strong></td>
        <td>${Number(r.params).toLocaleString("tr-TR")}</td>
        <td>${r.wt_dice_mean.toFixed(4)} ± ${r.wt_dice_std.toFixed(3)}</td>
        <td>${r.tc_dice_mean.toFixed(4)} ± ${r.tc_dice_std.toFixed(3)}</td>
        <td>${r.et_dice_mean.toFixed(4)} ± ${r.et_dice_std.toFixed(3)}</td>
        <td>${r.mean_dice_mean.toFixed(4)} ± ${r.mean_dice_std.toFixed(3)}</td>
        <td><strong>${r.mean_dice_median.toFixed(4)}</strong></td>
        <td>${r.mean_hd95_mm_mean.toFixed(2)} ± ${r.mean_hd95_mm_std.toFixed(2)}</td>
        <td>${r.inference_sec.toFixed(2)} sn</td>
      </tr>`)
      .join("");

    // Wilcoxon Table
    const keepMetrics = new Set(["mean_dice", "wt_dice", "tc_dice", "et_dice", "mean_hd95_mm"]);
    $("bench-wilcoxon-table").querySelector("tbody").innerHTML = (overview.wilcoxon || [])
      .filter((w) => keepMetrics.has(w.metric))
      .map((w) => `<tr>
        <td>${w.model_a} vs. ${w.model_b}</td>
        <td><code>${w.metric.toUpperCase()}</code></td>
        <td>${w.mean_diff_a_minus_b >= 0 ? "+" : ""}${Number(w.mean_diff_a_minus_b).toFixed(4)}</td>
        <td>${Number(w.p_value).toFixed(4)}</td>
        <td class="${w.significant_0_05 ? "sig-yes" : ""}">${w.significant_0_05 ? "Evet (p < 0.05)" : "Hayır"}</td>
      </tr>`)
      .join("");

    // VRAM & Training Summary Table
    const vramBench = overview.vram?.benchmarks?.["128x128x128"] || {};
    const h = overview.train_histories || {};
    const normMap = { unet3d: "InstanceNorm3d", attention_unet3d: "InstanceNorm3d", segresnet3d: "GroupNorm (G=8)" };
    $("bench-vram-table").querySelector("tbody").innerHTML = ["unet3d", "attention_unet3d", "segresnet3d"]
      .filter((k) => h[k])
      .map((k) => {
        const s = h[k].summary;
        const vb = vramBench[k] || {};
        return `<tr>
          <td><strong>${s.display_name}</strong></td>
          <td>${Number(s.params).toLocaleString("tr-TR")}</td>
          <td>${normMap[k] || "-"}</td>
          <td>${s.epochs_completed} / En iyi Ep ${s.best_epoch}</td>
          <td><strong>${Number(s.best_val_mean_dice).toFixed(4)}</strong></td>
          <td>${Number(s.peak_vram_mb || vb.peak_vram_mb || 0).toFixed(1)} MB</td>
          <td>${(Number(s.train_time_sec) / 60).toFixed(1)} dk</td>
        </tr>`;
      })
      .join("");

    // Gallery
    $("figure-gallery").innerHTML = (overview.figures || [])
      .map((f) => `<article class="glass-panel fig-card" data-url="${f.url}" data-title="${f.title}">
        <img src="${f.url}" alt="${f.title}" loading="lazy" />
        <strong>${f.title}</strong>
        <small>${f.desc}</small>
      </article>`)
      .join("");

    document.querySelectorAll(".fig-card").forEach((card) => {
      card.addEventListener("click", () => {
        $("lightbox-img").src = card.dataset.url;
        $("lightbox-caption").textContent = card.dataset.title;
        $("lightbox").classList.remove("hidden");
      });
    });

    // Thesis & Standalone 3D viewers
    const tf = overview.thesis_files || {};
    if (tf.pdf) {
      $("dl-thesis-pdf").href = tf.pdf.url;
      $("dl-thesis-pdf").textContent = `PDF Tezi Aç / İndir (${tf.pdf.size_mb} MB)`;
      $("nav-thesis-btn").href = tf.pdf.url;
      $("thesis-pdf-frame").src = tf.pdf.url;
    }
    if (tf.docx) {
      $("dl-thesis-docx").href = tf.docx.url;
      $("dl-thesis-docx").textContent = `Word (.DOCX) İndir (${tf.docx.size_mb} MB)`;
    }

    $("standalone-3d-links").innerHTML = (overview.viewers_3d || [])
      .map((v) => `<a class="viewer-chip" href="${v.url}" target="_blank">${v.patient_id} 3B HTML ↗</a>`)
      .join("");
  }

  function bindControls() {
    // Scroll-spy active navbar highlight
    const navLinks = Array.from(document.querySelectorAll(".nav-link"));
    const sectionIds = navLinks.map((a) => a.getAttribute("href")?.replace("#", "")).filter(Boolean);
    if ("IntersectionObserver" in window && sectionIds.length) {
      const obs = new IntersectionObserver((entries) => {
        for (const ent of entries) {
          if (ent.isIntersecting) {
            navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${ent.target.id}`));
          }
        }
      }, { rootMargin: "-35% 0px -55% 0px" });
      sectionIds.forEach((id) => { const s = $(id); if (s) obs.observe(s); });
    }

    $("patient-search").addEventListener("input", (e) => renderPatientList(e.target.value));

    document.querySelectorAll("#modality-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.modality = Number(btn.dataset.mod);
        document.querySelectorAll("#modality-group .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderAllSlices();
      });
    });

    document.querySelectorAll("#overlay-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.overlay = btn.dataset.ov;
        document.querySelectorAll("#overlay-group .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("slice-legend-note").textContent =
          state.overlay === "error"
            ? "Hata Haritası Renk Kodları: Yeşil = Doğru Pozitif (TP) • Kırmızı = Yanlış Pozitif (FP) • Amber = Kaçırılan Bölge (FN)"
            : "Renk Kodları: Yeşil = Peritümöral Ödem (ED) • Amber = Nekrotik Çekirdek (NCR/NET) • Kırmızı = Kontrast Tutan Tümör (ET)";
        renderAllSlices();
      });
    });

    $("alpha-slider").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      $("alpha-val").textContent = `%${val}`;
      state.alpha = val / 100.0;
      scheduleSliceRender();
    });

    $("toggle-crosshair").addEventListener("change", (e) => {
      state.crosshair = e.target.checked;
      renderAllSlices();
    });

    $("mesh-source-select").addEventListener("change", (e) => {
      state.meshSource = e.target.value;
      if (state.activePid) loadPatientMesh(state.activePid);
    });

    [
      ["layer-brain", "brain"],
      ["layer-ed", "ed"],
      ["layer-ncr", "ncr"],
      ["layer-et", "et"],
      ["layer-bbox", "bbox"],
    ].forEach(([elId, key]) => {
      $(elId).addEventListener("change", (e) => {
        state.layers[key] = e.target.checked;
        render3DScene();
      });
    });

    document.querySelectorAll(".cam-presets .btn-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.cameraPreset = btn.dataset.cam;
        document.querySelectorAll(".cam-presets .btn-chip").forEach((b) => b.classList.toggle("active", b === btn));
        render3DScene();
      });
    });

    [
      ["slider-axial", "axial"],
      ["slider-coronal", "coronal"],
      ["slider-sagittal", "sagittal"],
    ].forEach(([elId, plane]) => {
      $(elId).addEventListener("input", (e) => {
        state.slices[plane] = Number(e.target.value);
        scheduleSliceRender();
      });
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === btn.dataset.tab));
      });
    });

    // Lightbox close
    $("lightbox-close").addEventListener("click", () => $("lightbox").classList.add("hidden"));
    $("lightbox").addEventListener("click", (e) => {
      if (e.target === $("lightbox")) $("lightbox").classList.add("hidden");
    });

    // Upload & Live Prediction
    const fileInput = $("nifti-file-input");
    const dropzone = $("dropzone");
    const runBtn = $("btn-run-predict");
    const setSelectedFile = (file) => {
      state.selectedFile = file || null;
      if (file) {
        $("dz-filename").textContent = `Seçilen Dosya: ${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
        runBtn.disabled = false;
      } else {
        $("dz-filename").textContent = "4B NIfTI (.nii / .nii.gz) dosyasını buraya sürükleyin veya seçin";
        runBtn.disabled = true;
      }
    };

    fileInput.addEventListener("change", (e) => setSelectedFile(e.target.files?.[0]));
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) setSelectedFile(e.dataTransfer.files[0]);
    });

    $("predict-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!state.selectedFile) return;
      const statusEl = $("predict-status");
      statusEl.className = "predict-status";
      statusEl.textContent = "3B SegResNet modeli MRG hacmini GPU üzerinde bölütleme ve 3B ölçüm için işliyor...";
      statusEl.classList.remove("hidden");
      runBtn.disabled = true;

      try {
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        fd.append("use_tta", $("live-tta-checkbox").checked ? "true" : "false");
        const res = await fetch("/api/predict", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

        statusEl.textContent = `Tamamlandı (${data.inference_sec} sn, ${data.device}) — ${data.patient_id} 3B MRG Stüdyosu'na yükleniyor...`;
        const pResp = await fetchJson("/api/patients");
        state.patients = pResp.patients || [];
        renderPatientList($("patient-search").value);
        await selectPatient(data.patient_id);
        $("studio").scrollIntoView({ behavior: "smooth" });
      } catch (err) {
        statusEl.className = "predict-status error";
        statusEl.textContent = `Hata: ${err.message}`;
      } finally {
        runBtn.disabled = !state.selectedFile;
      }
    });
  }

  async function init() {
    bindControls();
    const [overview, pResp] = await Promise.all([fetchJson("/api/overview"), fetchJson("/api/patients")]);
    renderBenchmarks(overview);
    state.patients = pResp.patients || [];
    renderPatientList("");
    const def = state.patients.find((p) => p.patient_id === "BRATS_251") || state.patients[0];
    if (def) await selectPatient(def.patient_id);
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => {
      console.error("NeuroVol 3D init hatası:", err);
      $("patient-banner").textContent = `Başlatma hatası: ${err.message}`;
    });
  });
})();

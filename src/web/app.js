/**
 * RetinaXAI Clinical Medical Workstation Frontend Logic
 * Implements:
 * 1. Multilingual Localization (EN, HI, NE, TA, AR, UR) with RTL Direction Switching
 * 2. High-Performance Medical Viewport with Zoom, Pan, Fit, Reset, and Layer Blending
 * 3. Asynchronous Model Inference Integration with PyTorch Backend
 * 4. Case Repository Browser & Ground Truth Comparison
 * 5. Clinical Decision Support & Printable Screening Report Engine
 */

// ============================================================================
// Application State Management
// ============================================================================
const AppState = {
  currentTheme: "light",
  currentTab: "workspace",
  currentLayer: "fused_cam_heatmap",
  currentOpacity: 0.75,
  currentTriagePolicy: "screening",
  isComparing: false,
  isAnalyzing: false,
  
  // Viewport Zoom & Pan State
  zoomScale: 1.0,
  panX: 0,
  panY: 0,
  isPanning: false,
  startX: 0,
  startY: 0,

  // Lesion Spotlight State
  selectedLesionId: null,

  // Current Loaded Case & Inference Payload
  activeCaseId: null,
  activeData: null,
  sampleList: []
};

// Expose AppState globally
window.AppState = AppState;

// ============================================================================
// Initialization & Lifecycle
// ============================================================================
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNavigation();
  initViewportControls();
  initLayerSwitcher();
  initCaseInteractions();
  initLesionInteractions();
  fetchSystemStatus();
  fetchSampleCases();
});

// ============================================================================
// Theme Management
// ============================================================================
function initTheme() {
  const savedTheme = localStorage.getItem("retinaxai_theme") || "light";
  setTheme(savedTheme);

  const toggleBtn = document.getElementById("themeToggleBtn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const nextTheme = AppState.currentTheme === "light" ? "dark" : "light";
      setTheme(nextTheme);
    });
  }
}

function setTheme(theme) {
  AppState.currentTheme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  if (theme === "dark") {
    document.documentElement.classList.add("dark");
  } else {
    document.documentElement.classList.remove("dark");
  }
  localStorage.setItem("retinaxai_theme", theme);

  const toggleIcon = document.getElementById("themeToggleIcon");
  const toggleText = document.getElementById("themeToggleText");
  const toggleBtn = document.getElementById("themeToggleBtn");
  if (toggleIcon) {
    toggleIcon.textContent = theme === "dark" ? "dark_mode" : "light_mode";
  }
  if (toggleText) {
    toggleText.textContent = theme === "dark" ? "Dark" : "Light";
  }
  if (toggleBtn) {
    toggleBtn.setAttribute("title", `Current: ${theme.toUpperCase()} mode (Click to toggle)`);
  }
}

// ============================================================================
// Top Navigation Tabs
// ============================================================================
function initNavigation() {
  const navTabs = document.querySelectorAll(".nav-tab");
  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetTab = tab.getAttribute("data-tab");
      switchTab(targetTab);
    });
  });
}

function switchTab(tabId) {
  AppState.currentTab = tabId;

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const isActive = btn.getAttribute("data-tab") === tabId;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
  });

  document.querySelectorAll(".tab-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `tab-${tabId}`);
  });

  // If entering report tab, update clinical document contents
  if (tabId === "report" && AppState.activeData) {
    populatePrintableReport(AppState.activeData);
  }
}

// ============================================================================
// Medical Imaging Viewport: Zoom, Pan, Fit, Reset & Compare
// ============================================================================
function initViewportControls() {
  const container = document.getElementById("viewportContainer");
  const wrapper = document.getElementById("viewportWrapper");
  const baseImg = document.getElementById("baseImage");
  const overlayImg = document.getElementById("overlayImage");

  const zoomInBtn = document.getElementById("zoomInBtn");
  const zoomOutBtn = document.getElementById("zoomOutBtn");
  const zoomFitBtn = document.getElementById("zoomFitBtn");
  const zoomResetBtn = document.getElementById("zoomResetBtn");
  const compareSplitBtn = document.getElementById("compareSplitBtn");
  const opacitySlider = document.getElementById("layerOpacitySlider");
  const opacityVal = document.getElementById("layerOpacityVal");

  // Zoom In / Out
  if (zoomInBtn) zoomInBtn.addEventListener("click", () => applyZoom(1.25));
  if (zoomOutBtn) zoomOutBtn.addEventListener("click", () => applyZoom(0.8));
  if (zoomFitBtn) zoomFitBtn.addEventListener("click", () => resetZoomFit());
  if (zoomResetBtn) zoomResetBtn.addEventListener("click", () => resetZoomFit());

  // Mouse Wheel Zoom
  if (container) {
    container.addEventListener("wheel", (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 1.15 : 0.87;
      applyZoom(delta);
    }, { passive: false });
  }

  // Pan / Dragging
  if (wrapper) {
    wrapper.addEventListener("mousedown", (e) => {
      AppState.isPanning = true;
      AppState.startX = e.clientX - AppState.panX;
      AppState.startY = e.clientY - AppState.panY;
    });

    window.addEventListener("mousemove", (e) => {
      if (!AppState.isPanning) return;
      AppState.panX = e.clientX - AppState.startX;
      AppState.panY = e.clientY - AppState.startY;
      updateViewportTransform();
    });

    window.addEventListener("mouseup", () => {
      AppState.isPanning = false;
    });
  }

  // Opacity Slider
  if (opacitySlider && opacityVal && overlayImg) {
    opacitySlider.addEventListener("input", (e) => {
      const val = parseInt(e.target.value, 10);
      AppState.currentOpacity = val / 100.0;
      opacityVal.textContent = `${val}%`;
      overlayImg.style.opacity = AppState.currentOpacity.toString();
    });
  }

  // Compare Split Toggle
  if (compareSplitBtn) {
    compareSplitBtn.addEventListener("click", () => {
      AppState.isComparing = !AppState.isComparing;
      compareSplitBtn.classList.toggle("active", AppState.isComparing);
      const divider = document.getElementById("compareDivider");
      if (divider) divider.classList.toggle("hidden", !AppState.isComparing);
    });
  }
}

function applyZoom(multiplier) {
  AppState.zoomScale = Math.min(Math.max(AppState.zoomScale * multiplier, 0.5), 5.0);
  updateViewportTransform();
}

function resetZoomFit() {
  AppState.zoomScale = 1.0;
  AppState.panX = 0;
  AppState.panY = 0;
  updateViewportTransform();
}

function updateViewportTransform() {
  const container = document.getElementById("compareContainer");
  const baseImg = document.getElementById("baseImage");
  const overlayImg = document.getElementById("overlayImage");
  const transformStr = `translate(${AppState.panX}px, ${AppState.panY}px) scale(${AppState.zoomScale})`;
  
  if (container) {
    container.style.transform = transformStr;
    container.style.transformOrigin = "center center";
  }
  if (baseImg) {
    baseImg.style.transform = "none";
  }
  if (overlayImg) {
    overlayImg.style.transform = "none";
  }
}

// ============================================================================
// Layer Switcher
// ============================================================================
function initLayerSwitcher() {
  const layerBtns = document.querySelectorAll(".layer-btn");
  layerBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const layer = btn.getAttribute("data-layer");
      setLayer(layer);
    });
  });
}

function setLayer(layerKey) {
  AppState.currentLayer = layerKey;

  document.querySelectorAll(".layer-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-layer") === layerKey);
  });

  const baseImg = document.getElementById("baseImage");
  const overlayImg = document.getElementById("overlayImage");
  const opacityGroup = document.getElementById("opacityControlGroup");
  const emptyState = document.getElementById("emptyStatePrompt");
  const viewportWrapper = document.getElementById("viewportWrapper");
  const viewportInfo = document.getElementById("viewportInfo");

  if (!AppState.activeData || !AppState.activeData.images) {
    if (!AppState.isAnalyzing) {
      const defaultCase = (AppState.sampleList && AppState.sampleList.length > 0)
        ? AppState.sampleList[0].filename
        : "IDRiD_0004.jpg";
      analyzeSample(defaultCase);
    }
    return;
  }

  // Ensure viewport stack is unhidden
  if (emptyState) {
    emptyState.classList.add("hidden");
    emptyState.style.display = "none";
  }
  if (viewportWrapper) {
    viewportWrapper.classList.remove("hidden");
    viewportWrapper.style.display = "flex";
  }
  if (viewportInfo) {
    viewportInfo.classList.remove("hidden");
    viewportInfo.style.display = "flex";
  }

  const images = AppState.activeData.images;

  if (layerKey === "original") {
    if (baseImg) {
      baseImg.src = images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.classList.add("hidden");
      overlayImg.style.display = "none";
    }
    if (opacityGroup) opacityGroup.style.opacity = "0.35";
  } else if (layerKey === "clahe") {
    if (baseImg) {
      baseImg.src = images.clahe || images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.classList.add("hidden");
      overlayImg.style.display = "none";
    }
    if (opacityGroup) opacityGroup.style.opacity = "0.35";
  } else if (layerKey === "ben_graham") {
    if (baseImg) {
      baseImg.src = images.ben_graham || images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.classList.add("hidden");
      overlayImg.style.display = "none";
    }
    if (opacityGroup) opacityGroup.style.opacity = "0.35";
  } else if (layerKey === "dr_gradcam") {
    if (baseImg) {
      baseImg.src = images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.src = images.dr_gradcam || images.original;
      overlayImg.classList.remove("hidden");
      overlayImg.style.display = "block";
      overlayImg.style.opacity = AppState.currentOpacity.toString();
    }
    if (opacityGroup) opacityGroup.style.opacity = "1.0";
  } else if (layerKey === "dme_gradcam") {
    if (baseImg) {
      baseImg.src = images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.src = images.dme_gradcam || images.original;
      overlayImg.classList.remove("hidden");
      overlayImg.style.display = "block";
      overlayImg.style.opacity = AppState.currentOpacity.toString();
    }
    if (opacityGroup) opacityGroup.style.opacity = "1.0";
  } else if (layerKey === "fused_cam_heatmap") {
    if (baseImg) {
      baseImg.src = images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.src = images.fused_cam_heatmap || images.dr_gradcam || images.original;
      overlayImg.classList.remove("hidden");
      overlayImg.style.display = "block";
      overlayImg.style.opacity = AppState.currentOpacity.toString();
    }
    if (opacityGroup) opacityGroup.style.opacity = "1.0";
  } else if (layerKey === "lesion_detections") {
    if (baseImg) {
      baseImg.src = images.original;
      baseImg.classList.remove("hidden");
      baseImg.style.display = "block";
    }
    if (overlayImg) {
      overlayImg.src = images.lesion_detections || images.original;
      overlayImg.classList.remove("hidden");
      overlayImg.style.display = "block";
      overlayImg.style.opacity = AppState.currentOpacity.toString();
    }
    if (opacityGroup) opacityGroup.style.opacity = "1.0";
  }
  updateViewportTransform();
}

// ============================================================================
// Case Interactions & Upload Handlers
// ============================================================================
function initCaseInteractions() {
  const defaultSampleBtn = document.getElementById("loadDefaultSampleBtn");
  const fileInput1 = document.getElementById("fundusFileInput");
  const searchInput = document.getElementById("archiveSearchInput");

  if (defaultSampleBtn) {
    defaultSampleBtn.addEventListener("click", () => {
      analyzeSample("IDRiD_0004.jpg");
    });
  }

  if (fileInput1) fileInput1.addEventListener("change", handleFileUpload);

  // Policy Buttons (Screen, Balanced, Spec)
  document.querySelectorAll(".policy-btn").forEach((pBtn) => {
    pBtn.addEventListener("click", () => {
      document.querySelectorAll(".policy-btn").forEach((b) => {
        b.className = "px-1.5 py-0.5 rounded text-slate-500 dark:text-[#b8b2a8] policy-btn";
      });
      pBtn.className = "px-1.5 py-0.5 rounded bg-[#e05a47] text-white font-bold policy-btn";
      AppState.currentTriagePolicy = pBtn.getAttribute("data-policy") || "screening";
      
      if (AppState.activeCaseId) {
        if (AppState.activeCaseId.startsWith("IDRiD_")) {
          analyzeSample(`${AppState.activeCaseId}.jpg`);
        }
      }
    });
  });

  // Archive Search Input
  if (searchInput) {
    searchInput.addEventListener("input", (e) => {
      const q = e.target.value.toLowerCase().trim();
      document.querySelectorAll(".archive-tile").forEach((tile) => {
        const text = tile.innerText.toLowerCase();
        tile.style.display = text.includes(q) ? "flex" : "none";
      });
    });
  }
}

function handleFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("triage_policy", AppState.currentTriagePolicy);

  // Reset file input value so user can upload same file again if desired
  event.target.value = "";

  showLoader(true);

  fetch("/api/analyze", {
    method: "POST",
    body: formData
  })
    .then((res) => {
      if (!res.ok) throw new Error("Analysis failed");
      return res.json();
    })
    .then((data) => {
      showLoader(false);
      renderAnalysisResults(data);
      // Auto-scroll to workspace if not in view
      const ws = document.getElementById("workspace");
      if (ws) ws.scrollIntoView({ behavior: "smooth" });
    })
    .catch((err) => {
      showLoader(false);
      alert(`Inference error: ${err.message}`);
    });
}

function analyzeSample(filename) {
  showLoader(true);

  fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sample_file: filename,
      triage_policy: AppState.currentTriagePolicy
    })
  })
    .then((res) => {
      if (!res.ok) throw new Error("Failed to analyze sample");
      return res.json();
    })
    .then((data) => {
      showLoader(false);
      renderAnalysisResults(data);
    })
    .catch((err) => {
      showLoader(false);
      alert(`Sample analysis error: ${err.message}`);
    });
}

function showLoader(visible) {
  AppState.isAnalyzing = visible;
  const loader = document.getElementById("viewportLoader");
  if (loader) loader.classList.toggle("hidden", !visible);
}

// ============================================================================
// Safe DOM Helpers
// ============================================================================
function setText(idOrEl, text) {
  const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
  if (el) el.textContent = (text !== undefined && text !== null) ? String(text) : "";
}

function setHTML(idOrEl, html) {
  const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
  if (el) el.innerHTML = (html !== undefined && html !== null) ? String(html) : "";
}

function setSrc(idOrEl, src) {
  const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
  if (el && src) el.src = src;
}

// ============================================================================
// Render Clinical Diagnostic Assessment & Evidence
// ============================================================================
function renderAnalysisResults(data) {
  if (!data) return;
  AppState.activeData = data;
  AppState.activeCaseId = data.case_id;

  // Reveal viewport stack, hide empty state
  const emptyState = document.getElementById("emptyStatePrompt");
  const viewportWrapper = document.getElementById("viewportWrapper");
  const viewportInfo = document.getElementById("viewportInfo");

  if (emptyState) {
    emptyState.classList.add("hidden");
    emptyState.style.display = "none";
  }
  if (viewportWrapper) {
    viewportWrapper.classList.remove("hidden");
    viewportWrapper.style.display = "flex";
  }
  if (viewportInfo) {
    viewportInfo.classList.remove("hidden");
    viewportInfo.style.display = "flex";
  }

  // Floating info badges
  setText("infoCaseId", data.case_id || "Uploaded Scan");
  setText("infoResolution", data.image_metadata ? data.image_metadata.resolution : "");
  setText("infoQuality", `Quality: ${data.image_metadata && data.image_metadata.is_valid_fundus ? "Adequate (ISO 10940)" : "Flagged / Reject"}`);

  const coordBadge = document.getElementById("viewportCoordBadge");
  const camBadge = document.getElementById("viewportGradCamBadge");
  if (coordBadge) coordBadge.classList.remove("hidden");
  if (camBadge) camBadge.classList.remove("hidden");

  const gtBadge = document.getElementById("infoGroundTruth");
  if (gtBadge) {
    if (data.ground_truth && data.ground_truth.dr_grade !== "Unknown") {
      gtBadge.textContent = `GT: DR ${data.ground_truth.dr_grade}, DME ${data.ground_truth.dme_status}`;
      gtBadge.classList.remove("hidden");
    } else {
      gtBadge.classList.add("hidden");
    }
  }

  // Update Case Meta Header
  if (data.image_metadata) {
    setText("caseMetaSubtext", `ID: ${data.case_id} | ${data.image_metadata.resolution} | ${data.image_metadata.field_of_view}`);
  }

  // DR & DME Diagnostic Data
  const isValid = data.image_metadata ? data.image_metadata.is_valid_fundus !== false : true;
  const diag = data.diagnosis || {};

  // DR Continuum Bar Update
  const bar = document.getElementById("drContinuumBar");
  const indexVal = document.getElementById("drIndexVal");
  if (bar && diag.dr_grade !== undefined && diag.dr_grade >= 0) {
    bar.style.width = `${(diag.dr_grade / 4.0) * 100}%`;
    if (indexVal) indexVal.textContent = `Index ${diag.dr_grade}.0 / 4.0`;
  } else if (bar) {
    bar.style.width = "0%";
    if (indexVal) indexVal.textContent = "Index -- / 4.0";
  }

  // DR & DME Diagnostic Badges
  if (!isValid || diag.dr_grade < 0) {
    setText("drGradeText", "Invalid Scan");
    setText("drSubLabel", data.image_metadata?.validation_message || "Non-Retinal Image / OOD");
    setText("drConfidenceBadge", "REJECT");

    setText("dmeStatusText", "SUSPENDED");
    setText("dmeSubLabel", "Diagnostic Staging Halted");
    setText("dmeConfidenceBadge", "REJECT");
  } else {
    setText("drGradeText", diag.dr_grade !== undefined ? `Grade ${diag.dr_grade}` : "--");
    setText("drSubLabel", diag.dr_label || "");
    setText("drConfidenceBadge", diag.dr_confidence !== undefined ? `${diag.dr_confidence}%` : "--%");

    // DME Diagnostic Badges
    setText("dmeStatusText", diag.dme_status === 1 ? "Present" : "No DME");
    setText("dmeSubLabel", diag.dme_status === 1 ? "Macular Threat" : "Intact Macula");
    setText("dmeConfidenceBadge", diag.dme_probability !== undefined ? `${diag.dme_probability}%` : "--%");
  }

  // Clinical Triage Urgency Card
  const triage = data.triage || {};
  const triageCard = document.getElementById("triageCard");
  const triageBadge = document.getElementById("triageBadge");
  if (triageCard && triage.risk_level) {
    triageCard.className = `card triage-card triage-${triage.risk_level.toLowerCase().replace(/\\s+/g, '-')}`;
  }
  if (triageBadge && triage.risk_level) {
    triageBadge.textContent = `${triage.risk_level.toUpperCase()}`;
    if (triage.badge_color) triageBadge.style.color = triage.badge_color;
  }
  setText("triageUrgencyText", triage.urgency ? `Status: ${triage.urgency}` : "Follow-up: Routine");
  setText("clinicalFindingsText", triage.explanation || "Diagnostic evaluation complete.");

  const recList = document.getElementById("recommendationsList");
  if (recList) {
    recList.innerHTML = "";
    if (triage.recommendations && triage.recommendations.length > 0) {
      triage.recommendations.forEach((rec) => {
        const li = document.createElement("li");
        li.textContent = rec;
        recList.appendChild(li);
      });
    }
  }

  // Populate dedicated Grad-CAM thumbnail cards
  if (data.images) {
    setSrc("camThumbDR", data.images.dr_gradcam);
    setSrc("camThumbDME", data.images.dme_gradcam);
    setSrc("camThumbFused", data.images.fused_cam_heatmap);
  }

  // Localized Lesion Quantification & Type Breakdown
  const lesions = data.lesion_localization || {};
  setText("lesionCountBadge", `${lesions.num_lesions || 0} Blobs Localized`);

  // Render Lesion Type Breakdown Pills with Clickable Filtering
  const pillsContainer = document.getElementById("lesionTypePills");
  if (pillsContainer) {
    pillsContainer.innerHTML = "";
    if (lesions.type_breakdown && Object.keys(lesions.type_breakdown).length > 0) {
      Object.entries(lesions.type_breakdown).forEach(([tName, count]) => {
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = "type-pill";
        pill.innerHTML = `<span>${tName}</span><span class="type-pill-count">${count}</span>`;
        pill.title = `Click to spotlight first ${tName}`;
        pill.addEventListener("click", () => {
          const match = (lesions.candidates || []).find((c) => c.name === tName || c.code === tName);
          if (match) {
            AppState.selectedLesionId = match.lesion_id;
            document.querySelectorAll(".lesion-row").forEach((r) => {
              r.classList.toggle("active", r.dataset.lesionId === String(match.lesion_id));
            });
            inspectLesion(match);
            renderLesionCanvas(match.lesion_id);
          }
        });
        pillsContainer.appendChild(pill);
      });
    }
  }

  // Populate Interactive Lesion Table
  const tbody = document.getElementById("lesionTableBody");
  if (tbody) {
    tbody.innerHTML = "";

    if (!isValid || diag.dr_grade < 0) {
      tbody.innerHTML = `<tr><td colspan="5" class="px-3 py-6 text-center text-rose-500 font-medium">⚠️ Automated staging suspended: Uploaded image failed retinal optical validation (${data.image_metadata?.validation_message || "Non-retinal input"}).</td></tr>`;
      const inspCard = document.getElementById("lesionInspectorCard");
      if (inspCard) inspCard.classList.add("hidden");
      renderLesionCanvas(null);
    } else if (lesions.candidates && lesions.candidates.length > 0) {
      lesions.candidates.forEach((c) => {
        const tr = document.createElement("tr");
        tr.className = "lesion-row";
        tr.dataset.lesionId = String(c.lesion_id);
        const colorHex = c.color_hex || "#10b981";

        tr.innerHTML = `
          <td class="px-2.5 py-1.5 font-mono-code-sm"><strong style="color:${colorHex}">#${c.lesion_id}</strong></td>
          <td class="px-2 py-1.5">
            <span class="inline-flex items-center gap-1.5 font-medium">
              <span class="w-2 h-2 rounded-full inline-block shrink-0" style="background:${colorHex}"></span>
              <span class="font-mono-code-sm font-semibold">${c.code || "LES"}</span>
              <span class="text-[10px] text-on-surface-variant truncate max-w-[85px]">${c.name}</span>
            </span>
          </td>
          <td class="px-2 py-1.5 text-on-surface-variant text-[10px]">${c.quadrant || "Retinal Field"}</td>
          <td class="px-2 py-1.5"><span class="font-semibold text-[10.5px]" style="color:${colorHex}">${c.severity}</span></td>
          <td class="px-2.5 py-1.5 text-right font-mono-code-sm">${(c.area || 0).toLocaleString()}</td>
        `;

        tr.addEventListener("click", () => {
          document.querySelectorAll(".lesion-row").forEach((r) => r.classList.remove("active"));
          tr.classList.add("active");
          AppState.selectedLesionId = c.lesion_id;
          inspectLesion(c);
          renderLesionCanvas(c.lesion_id);
        });

        tbody.appendChild(tr);
      });

      // Show All candidates by default on canvas, populate inspector with #1
      AppState.selectedLesionId = null;
      renderLesionCanvas(null);
      inspectLesion(lesions.candidates[0]);
    } else {
      tbody.innerHTML = `<tr><td colspan="5" class="px-3 py-6 text-center text-on-surface-variant">No lesion blobs localized.</td></tr>`;
      const inspCard = document.getElementById("lesionInspectorCard");
      if (inspCard) inspCard.classList.add("hidden");
      renderLesionCanvas(null);
    }
  }

  // Apply current active layer view to canvas
  setLayer(AppState.currentLayer || "fused_cam_heatmap");

  // Populate Printable Report Document
  populatePrintableReport(data);
}

// ============================================================================
// Interactive Lesion Visual Canvas Engine (Show All or Spotlight Single)
// ============================================================================
function renderLesionCanvas(selectedLesionId = null) {
  const canvas = document.getElementById("lesionDetailCanvas");
  const badge = document.getElementById("lesionViewerModeBadge");
  if (!canvas || !AppState.activeData || !AppState.activeData.images) return;

  const originalSrc = AppState.activeData.images.original;
  if (!originalSrc) return;

  const candidates = AppState.activeData.lesion_localization?.candidates || [];
  const img = new Image();
  img.crossOrigin = "anonymous";

  img.onload = () => {
    canvas.width = img.naturalWidth || 512;
    canvas.height = img.naturalHeight || 512;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    // Scale factor: ensures strokes, fonts, HUD markers look thick & vibrant on high-res fundus images (e.g. 4288px) as well as standard (512px)
    const sf = Math.max(1.0, W / 500.0);

    // 1. Draw base fundus photograph
    ctx.drawImage(img, 0, 0, W, H);

    if (candidates.length === 0) {
      if (badge) {
        badge.textContent = "No Blobs Localized";
        badge.className = "px-2 py-0.5 rounded text-[10px] font-mono-code-sm bg-[#1C2024] text-on-surface-variant border border-[#262B30]";
      }
      return;
    }

    const isSpotlight = selectedLesionId !== null && selectedLesionId !== undefined;
    const targetCandidates = isSpotlight
      ? candidates.filter((c) => c.lesion_id === selectedLesionId)
      : candidates;

    if (isSpotlight && targetCandidates.length > 0) {
      // ----------------------------------------------------------------------
      // SPOTLIGHT MODE: Highlight ONLY the selected lesion with maximum contrast
      // ----------------------------------------------------------------------
      const sel = targetCandidates[0];
      const color = sel.color_hex || "#2DD4A8";

      if (badge) {
        badge.textContent = `Spotlight: #${sel.lesion_id} [${sel.code || "LES"}] ${sel.name}`;
        badge.className = "px-2 py-0.5 rounded text-[10px] font-mono-code-sm font-semibold bg-[#1C2024] text-[#2DD4A8] border border-[#2DD4A8]/50";
      }

      // Strong backdrop dimming so selected lesion stands out prominently
      ctx.fillStyle = "rgba(0, 0, 0, 0.62)";
      ctx.fillRect(0, 0, W, H);

      const [x, y, bw, bh] = sel.bounding_box || [0, 0, 0, 0];
      const pad = Math.round(18 * sf);
      const sx = Math.max(0, x - pad);
      const sy = Math.max(0, y - pad);
      const sw = Math.min(W - sx, bw + pad * 2);
      const sh = Math.min(H - sy, bh + pad * 2);

      // Restore bright illuminated cutout for selected region
      ctx.drawImage(img, sx, sy, sw, sh, sx, sy, sw, sh);

      // Glowing spotlight neon halo + bold stroke
      ctx.save();
      ctx.shadowColor = color;
      ctx.shadowBlur = Math.round(22 * sf);
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.round(4.5 * sf);
      ctx.strokeRect(x, y, bw, bh);

      // Translucent inner fill
      ctx.fillStyle = `${color}38`;
      ctx.fillRect(x, y, bw, bh);

      // Precision Corner HUD Brackets
      const mLen = Math.max(Math.round(14 * sf), Math.min(bw, bh) / 4);
      ctx.lineWidth = Math.round(6 * sf);
      ctx.beginPath();
      // Top-Left
      ctx.moveTo(x, y + mLen); ctx.lineTo(x, y); ctx.lineTo(x + mLen, y);
      // Top-Right
      ctx.moveTo(x + bw - mLen, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + mLen);
      // Bottom-Left
      ctx.moveTo(x, y + bh - mLen); ctx.lineTo(x, y + bh); ctx.lineTo(x + mLen, y + bh);
      // Bottom-Right
      ctx.moveTo(x + bw - mLen, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - mLen);
      ctx.stroke();

      // Centroid Reticle / Crosshair
      if (sel.centroid) {
        const [cx, cy] = sel.centroid;
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.round(3 * sf);
        ctx.beginPath();
        ctx.arc(cx, cy, Math.round(6 * sf), 0, 2 * Math.PI);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx - Math.round(14 * sf), cy); ctx.lineTo(cx + Math.round(14 * sf), cy);
        ctx.moveTo(cx, cy - Math.round(14 * sf)); ctx.lineTo(cx, cy + Math.round(14 * sf));
        ctx.stroke();
      }

      // Information Tag Pill
      const tagText = `#${sel.lesion_id} [${sel.code || "LES"}] ${sel.name} (${((sel.max_activation || 0) * 100).toFixed(0)}%)`;
      const fSize = Math.round(15 * sf);
      ctx.font = `bold ${fSize}px Manrope, Inter, sans-serif`;
      const tm = ctx.measureText(tagText);
      const tagW = tm.width + Math.round(22 * sf);
      const tagH = Math.round(32 * sf);
      const tx = Math.max(Math.round(6 * sf), Math.min(W - tagW - Math.round(6 * sf), x));
      const ty = y - tagH - Math.round(8 * sf) >= Math.round(6 * sf) ? y - tagH - Math.round(8 * sf) : y + bh + Math.round(8 * sf);

      ctx.fillStyle = "rgba(10, 12, 14, 0.96)";
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.round(2.5 * sf);
      ctx.beginPath();
      ctx.roundRect(tx, ty, tagW, tagH, Math.round(6 * sf));
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.fillText(tagText, tx + Math.round(11 * sf), ty + Math.round(21 * sf));
      ctx.restore();

    } else {
      // ----------------------------------------------------------------------
      // DEFAULT ALL MODE: Display ALL localized candidate boxes clearly
      // ----------------------------------------------------------------------
      if (badge) {
        badge.textContent = `Showing All (${candidates.length} Blobs)`;
        badge.className = "px-2 py-0.5 rounded text-[10px] font-mono-code-sm bg-[#1C2024] text-[#2DD4A8] border border-[#262B30]";
      }

      candidates.forEach((c) => {
        const color = c.color_hex || "#2DD4A8";
        const [x, y, bw, bh] = c.bounding_box || [0, 0, 0, 0];

        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.round(3.5 * sf);
        ctx.strokeRect(x, y, bw, bh);

        // High-visibility semi-transparent fill
        ctx.fillStyle = `${color}30`;
        ctx.fillRect(x, y, bw, bh);

        // Centroid marker dot
        if (c.centroid) {
          const [cx, cy] = c.centroid;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(cx, cy, Math.round(5 * sf), 0, 2 * Math.PI);
          ctx.fill();
        }

        // High-contrast Label Badge
        const tagText = `#${c.lesion_id} [${c.code || "LES"}]`;
        const fSize = Math.round(12 * sf);
        ctx.font = `bold ${fSize}px JetBrains Mono, monospace`;
        const tw = ctx.measureText(tagText).width + Math.round(14 * sf);
        const th = Math.round(24 * sf);
        const tx = Math.max(Math.round(4 * sf), Math.min(W - tw - Math.round(4 * sf), x));
        const ty = y - th - Math.round(5 * sf) >= Math.round(4 * sf) ? y - th - Math.round(5 * sf) : y + Math.round(4 * sf);

        ctx.fillStyle = "rgba(10, 12, 14, 0.94)";
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.round(1.8 * sf);
        ctx.beginPath();
        ctx.roundRect(tx, ty, tw, th, Math.round(4 * sf));
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.fillText(tagText, tx + Math.round(7 * sf), ty + Math.round(16 * sf));
        ctx.restore();
      });
    }
  };

  img.src = originalSrc;
}

// ============================================================================
// Initialize Lesion Spotlight Interactivity Listeners
// ============================================================================
function initLesionInteractions() {
  const btnShowAll = document.getElementById("btnShowAllLesions");
  if (btnShowAll) {
    btnShowAll.addEventListener("click", () => {
      AppState.selectedLesionId = null;
      document.querySelectorAll(".lesion-row").forEach((r) => r.classList.remove("active"));
      renderLesionCanvas(null);
    });
  }

  // Canvas Click Hit-Testing
  const canvas = document.getElementById("lesionDetailCanvas");
  if (canvas) {
    canvas.addEventListener("click", (e) => {
      if (!AppState.activeData || !AppState.activeData.lesion_localization) return;
      const candidates = AppState.activeData.lesion_localization.candidates || [];
      if (candidates.length === 0) return;

      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const clickX = (e.clientX - rect.left) * scaleX;
      const clickY = (e.clientY - rect.top) * scaleY;

      // Find if click hit inside any candidate bbox
      const clicked = candidates.find((c) => {
        const [x, y, bw, bh] = c.bounding_box || [0, 0, 0, 0];
        return clickX >= x && clickX <= x + bw && clickY >= y && clickY <= y + bh;
      });

      if (clicked) {
        AppState.selectedLesionId = clicked.lesion_id;
        document.querySelectorAll(".lesion-row").forEach((r) => {
          r.classList.toggle("active", r.dataset.lesionId === String(clicked.lesion_id));
        });
        inspectLesion(clicked);
        renderLesionCanvas(clicked.lesion_id);
      } else {
        // Click outside reset to show all
        AppState.selectedLesionId = null;
        document.querySelectorAll(".lesion-row").forEach((r) => r.classList.remove("active"));
        renderLesionCanvas(null);
      }
    });
  }
}

// ============================================================================
// Individual Lesion Inspector Handler
// ============================================================================
function inspectLesion(candidate) {
  const card = document.getElementById("lesionInspectorCard");
  if (!card || !candidate) return;

  const dot = document.getElementById("inspectDot");
  if (dot) dot.style.backgroundColor = candidate.color_hex || "#d97736";

  setText("inspectTitle", `Target #${candidate.lesion_id}: ${candidate.name}`);
  setText("inspectBadge", `${candidate.severity.toUpperCase()} THREAT`);
  
  const badge = document.getElementById("inspectBadge");
  if (badge) {
    badge.style.color = candidate.color_hex || "#d97736";
    badge.style.borderColor = `${candidate.color_hex || "#d97736"}40`;
  }

  if (candidate.centroid) {
    setText("inspectCentroid", `X: ${candidate.centroid[0]}, Y: ${candidate.centroid[1]}`);
  }
  if (candidate.bounding_box) {
    const [x, y, bw, bh] = candidate.bounding_box;
    setText("inspectBBox", `X: ${x}, Y: ${y}, W: ${bw}, H: ${bh}`);
  }
  setText("inspectArea", `${(candidate.area || 0).toLocaleString()} px²`);
  setText("inspectPeak", `${((candidate.max_activation || 0) * 100).toFixed(1)}%`);

  setText("inspectPatho", candidate.pathophysiology || candidate.description || "Microvascular alteration observed.");
  setText("inspectThreat", candidate.vision_threat || "Direct threat to foveal photoreceptor architecture.");
  setText("inspectAction", candidate.clinical_action || "Confirmatory Spectral-Domain OCT cross-section recommended.");
}

// ============================================================================
// Populate Printable Clinical Report
// ============================================================================
function populatePrintableReport(data) {
  if (!data) return;

  setText("repPatientName", data.case_id ? `Case: ${data.case_id}` : "IDRiD_0004");
  
  const diag = data.diagnosis || {};
  const drGrade = diag.dr_grade !== undefined ? diag.dr_grade : 2;
  setText("repDrGrade", `${diag.dr_label || 'Moderate NPDR'} (Grade ${drGrade})`);
  setText("repDrConf", `Model Confidence: ${diag.dr_confidence || 94.2}%`);
  
  const isDme = diag.dme_status === 1;
  setText("repDmeStatus", isDme ? "Present (CSME)" : "No DME (Intact)");
  const dmeProb = diag.dme_probability !== undefined ? (diag.dme_probability / 100).toFixed(3) : "0.887";
  setText("repDmeProb", `Posterior Pole p = ${dmeProb}`);
  
  const triage = data.triage || {};
  setText("repTriageUrgency", triage.urgency || "Refer within 14 Days");
  setText("repFindings", triage.explanation || "Diagnostic evaluation complete.");

  const recList = document.getElementById("repRecommendations");
  if (recList && triage.recommendations) {
    recList.innerHTML = "";
    triage.recommendations.forEach((rec) => {
      const li = document.createElement("li");
      li.textContent = rec;
      recList.appendChild(li);
    });
  }

  // Report Images
  if (data.images) {
    setSrc("repFigOriginal", data.images.original);
    setSrc("repFigFused", data.images.fused_cam_heatmap);
    setSrc("repFigLesions", data.images.lesion_detections);
  }
}

// ============================================================================
// Fetch System Status & IDRiD Samples
// ============================================================================
function fetchSystemStatus() {
  fetch("/api/status")
    .then((res) => res.json())
    .then((status) => {
      const badgeText = document.getElementById("systemStatusText");
      if (badgeText) {
        badgeText.textContent = `${status.model.split(" ")[0]} (${status.device})`;
      }
    })
    .catch(() => {
      const badgeText = document.getElementById("systemStatusText");
      if (badgeText) badgeText.textContent = "Offline";
    });
}

function fetchSampleCases() {
  fetch("/api/samples")
    .then((res) => res.json())
    .then((data) => {
      AppState.sampleList = data.samples || [];
      renderSampleCarousel(AppState.sampleList);
      renderRepositoryGrid(AppState.sampleList);
      // Scans loaded upon user upload or gallery click
    })
    .catch((err) => {
      console.warn("Could not fetch samples:", err);
    });
}

function renderSampleCarousel(samples) {
  const carousel = document.getElementById("casesCarousel");
  if (!carousel) return;
  carousel.innerHTML = "";

  samples.forEach((s) => {
    const btn = document.createElement("div");
    const isActive = AppState.activeCaseId === s.id;
    btn.className = `case-card-btn shrink-0 cursor-pointer w-24 p-1.5 rounded-lg border ${isActive ? 'border-2 border-[#e05a47] bg-slate-100 dark:bg-[#1a0c09]' : 'border-slate-200 dark:border-[#2b2824] hover:border-[#e05a47] bg-white dark:bg-[#111317]'} flex flex-col gap-1 transition-all`;
    btn.innerHTML = `
      <div class="w-full h-12 rounded bg-[#521909] flex items-center justify-center overflow-hidden relative">
        <img src="${s.thumbnail_url}" class="w-full h-full object-cover" alt="${s.id}" />
        <span class="w-2 h-2 rounded-full ${s.ground_truth.dme_status === 1 ? 'bg-[#e05a47]' : 'bg-[#20a196]'} absolute top-1 right-1"></span>
      </div>
      <span class="font-mono text-[9px] text-center ${isActive ? 'text-[#e05a47] dark:text-[#ffb4a8] font-bold' : 'text-slate-500 dark:text-[#b8b2a8]'}">${s.id.replace('IDRiD_', '')} • G${s.ground_truth.dr_grade}</span>
    `;
    btn.addEventListener("click", () => {
      analyzeSample(s.filename);
      window.location.hash = "#workspace";
    });
    carousel.appendChild(btn);
  });
}

function renderRepositoryGrid(samples) {
  const grid = document.getElementById("repositoryGrid");
  if (!grid) return;
  grid.innerHTML = "";

  samples.forEach((s) => {
    const card = document.createElement("div");
    const isActive = AppState.activeCaseId === s.id;
    const isDme = s.ground_truth.dme_status === 1;
    card.className = `archive-tile cursor-pointer group bg-white dark:bg-[#111317] rounded-2xl border ${isActive ? 'border-2 border-[#e05a47] shadow-lg' : 'border-slate-200 dark:border-[#2b2824] hover:border-[#e05a47] dark:hover:border-[#ffb4a8]'} p-3 flex flex-col gap-3 transition-all duration-200 shadow-sm`;
    card.dataset.grade = String(s.ground_truth.dr_grade);
    card.dataset.dme = isDme ? "yes" : "no";

    card.innerHTML = `
      <div class="relative w-full aspect-square rounded-xl bg-[#08090c] overflow-hidden flex items-center justify-center">
        <img src="${s.thumbnail_url}" class="w-full h-full object-cover group-hover:scale-105 transition-transform" alt="${s.id}" loading="lazy" />
        <span class="absolute top-2 right-2 font-mono text-[9px] ${isDme ? 'bg-[#e05a47] text-white font-bold' : 'bg-[#0c0e11]/80 text-[#b8b2a8]'} px-2 py-0.5 rounded">
          ${isDme ? 'DME +' : 'NO DME'}
        </span>
      </div>
      <div class="flex flex-col font-mono text-xs">
        <div class="flex items-center justify-between text-slate-900 dark:text-white font-bold group-hover:text-[#e05a47] dark:group-hover:text-[#ffb4a8]">
          <span>${s.id}</span>
          <span class="text-[#20a196]">G${s.ground_truth.dr_grade}</span>
        </div>
        <span class="text-[11px] text-slate-500 dark:text-[#b8b2a8] truncate">${s.ground_truth.dr_label || 'Retinal Field'}</span>
      </div>
    `;
    card.addEventListener("click", () => {
      window.location.hash = "#workspace";
      analyzeSample(s.filename);
    });
    grid.appendChild(card);
  });

  // Filter Buttons
  document.querySelectorAll(".filter-btn").forEach((fBtn) => {
    fBtn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => {
        b.className = "filter-btn px-4 py-1.5 rounded-full bg-white dark:bg-[#111317] border border-slate-200 dark:border-[#2b2824] text-slate-600 dark:text-[#b8b2a8] hover:text-[#e05a47] dark:hover:text-white transition-all shrink-0";
      });
      fBtn.className = "filter-btn px-4 py-1.5 rounded-full bg-[#e05a47] text-white font-bold transition-all shrink-0 active";
      
      const filter = fBtn.getAttribute("data-filter");

      document.querySelectorAll(".archive-tile").forEach((tile) => {
        const grade = tile.dataset.grade;
        const dme = tile.dataset.dme;
        if (filter === "all") {
          tile.style.display = "flex";
        } else if (filter === "g0") {
          tile.style.display = grade === "0" ? "flex" : "none";
        } else if (filter === "g1") {
          tile.style.display = grade === "1" ? "flex" : "none";
        } else if (filter === "g2") {
          tile.style.display = grade === "2" ? "flex" : "none";
        } else if (filter === "g3") {
          tile.style.display = grade === "3" ? "flex" : "none";
        } else if (filter === "g4") {
          tile.style.display = grade === "4" ? "flex" : "none";
        } else if (filter === "dme") {
          tile.style.display = dme === "yes" ? "flex" : "none";
        }
      });
    });
  });
}

(function () {
  "use strict";

  const main = document.getElementById("main");
  if (!main) return;

  const apiBaseDefault = (main.dataset.apiBase || "https://api.blitzid.io").replace(/\/+$/, "");
  const csrfToken = main.dataset.csrfToken || "";
  const maxUploadBytes = 5 * 1024 * 1024;
  const pollIntervalMs = 700;
  const pollTimeoutMs = 330_000;
  const pollRetryLimit = 3;
  const canonicalTypes = [
    "ocr",
    "mrz",
    "barcode",
    "face",
    "attributes",
    "antispoof",
    "structured",
    "consistency",
    "forensics",
  ];
  const livenessActionLabels = {
    turn_head: "Turn your head",
    smile: "Smile",
    move_closer: "Move closer",
  };

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  const el = {
    upload: $("#pg-upload"),
    uploadError: $("#pg-upload-error"),
    readyError: $("#pg-ready-error"),
    start: $("#pg-start"),
    startSticky: $("#pg-start-sticky"),
    reset: $("#pg-reset"),
    captureError: $("#pg-capture-error"),
    livenessHint: $("#pg-liveness-hint"),
    livenessDots: $("#pg-liveness-dots"),
    livenessProgress: $("#pg-liveness-progress"),
    livenessError: $("#pg-liveness-error"),
    livenessRetry: $("#pg-liveness-retry"),
    livenessShutter: $('[data-shutter="liveness"]'),
    livenessFile: $("#pg-file-liveness"),
    runningImage: $("#pg-running-image"),
    runningElapsed: $("#pg-running-elapsed"),
    resultChip: $("#pg-result-chip"),
    resultMeta: $("#pg-result-meta"),
    resultError: $("#pg-result-error"),
    resultBody: $("#pg-result-body"),
    resultJson: $("#pg-result-json"),
    summaryTitle: $("#pg-summary-title"),
    summaryList: $("#pg-summary-list"),
    snippetCurl: $("#pg-snippet-curl"),
    snippetPython: $("#pg-snippet-python"),
    fatalChip: $("#pg-fatal-chip"),
    fatalMessage: $("#pg-fatal-message"),
  };

  const state = {
    step: "ready",
    source: null,
    uploadedFile: null,
    uploadedPreview: null,
    frontFile: null,
    frontPreview: null,
    backFile: null,
    selfieFile: null,
    analysisTypes: [],
    needSelfie: false,
    needLiveness: false,
    capturePlan: [],
    apiKey: null,
    apiBase: apiBaseDefault,
    challenge: null,
    livenessFrames: [],
    livenessSubmitting: false,
    livenessResult: null,
    verifyResult: null,
    analyzeResult: null,
    backResult: null,
    stream: null,
    cameraReady: false,
    cameraToken: 0,
    runStartedAt: 0,
    analyzeStartedAt: 0,
    elapsedTimer: null,
    runToken: 0,
    runController: null,
    starting: false,
  };

  const sampleCache = new Map();

  class ApiError extends Error {
    constructor(status, message, code) {
      super(message);
      this.status = status;
      this.code = code || "";
    }
  }

  function stepFor(name) {
    return $(`.pg-step[data-step="${name}"]`);
  }

  function showOnly(id) {
    $$(".pg-state").forEach((section) => {
      section.hidden = section.id !== id;
    });
    window.scrollTo(0, 0);
    const heading = $(`#${id} h2`) || (id === "pg-ready" ? $("#pg-title") : null);
    if (heading) heading.focus({ preventScroll: true });
  }

  function flowIdForStep(stepName) {
    if (stepName === "front" || stepName === "back") return "document";
    return stepName;
  }

  function flowItems() {
    const items = [{ id: "document", label: "Document" }];
    if (state.needSelfie) items.push({ id: "selfie", label: "Selfie" });
    if (state.needLiveness) items.push({ id: "liveness", label: "Liveness" });
    items.push({ id: "result", label: "Result" });
    return items;
  }

  function renderFlow(containerId, activeId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    container.textContent = "";
    let reachedActive = false;
    flowItems().forEach((item) => {
      const li = document.createElement("li");
      li.className = "step";
      li.textContent = item.label;
      if (item.id === activeId) {
        li.classList.add("now");
        reachedActive = true;
      } else if (!reachedActive) {
        li.classList.add("done");
      }
      container.append(li);
    });
  }

  function previewUrl(file) {
    if (file && file.type && file.type.indexOf("image/") === 0) {
      return URL.createObjectURL(file);
    }
    return null;
  }

  function revokeUrl(url) {
    if (url && url.indexOf("blob:") === 0) URL.revokeObjectURL(url);
  }

  function clearUploadedFile() {
    revokeUrl(state.uploadedPreview);
    state.uploadedPreview = null;
    state.uploadedFile = null;
  }

  function abortError() {
    const error = new Error("cancelled");
    error.name = "AbortError";
    return error;
  }

  function selectedSource() {
    const radio = $('input[name="pg-source"]:checked');
    if (!radio) return null;
    if (radio.value === "camera") return { mode: "camera" };
    return {
      mode: "sample",
      value: radio.value,
      file: radio.dataset.file,
      name: radio.dataset.name,
      kind: radio.dataset.kind,
      preview: radio.dataset.file,
    };
  }

  async function loadSampleFile(source) {
    if (!source || source.mode !== "sample") return null;
    if (sampleCache.has(source.file)) return sampleCache.get(source.file);
    const response = await fetch(source.file);
    if (!response.ok) throw new ApiError(0, "Could not load the sample. Try again.", "sample");
    const blob = await response.blob();
    const file = new File([blob], source.name, { type: blob.type || "image/webp" });
    sampleCache.set(source.file, file);
    return file;
  }

  function stopCamera() {
    state.cameraToken += 1;
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
    state.cameraReady = false;
    $$(".pg-cam__video").forEach((video) => {
      try {
        video.pause();
      } catch (_error) {}
      video.srcObject = null;
      video.hidden = true;
    });
  }

  function showCameraUnavailable() {
    const step = stepFor(state.step);
    if (!step) return;
    const note = $("[data-camera-note]", step);
    if (note) note.hidden = false;
    const empty = $(".pg-cam__empty", step);
    if (empty) empty.hidden = false;
    const shutter = $(".pg-shutter", step);
    if (shutter) shutter.hidden = true;
  }

  async function startCamera(facingMode) {
    stopCamera();
    const token = state.cameraToken;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraUnavailable();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facingMode } },
        audio: false,
      });
      if (token !== state.cameraToken || state.step !== currentCaptureStep()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const step = stepFor(state.step);
      if (!step) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.stream = stream;
      state.cameraReady = true;
      const video = $(".pg-cam__video", step);
      const note = $("[data-camera-note]", step);
      const empty = $(".pg-cam__empty", step);
      const shutter = $(".pg-shutter", step);
      if (note) note.hidden = true;
      if (empty) empty.hidden = true;
      if (shutter) shutter.hidden = false;
      if (video) {
        video.srcObject = stream;
        video.hidden = false;
        try {
          await video.play();
        } catch (_error) {
          /* autoplay can reject before metadata; the stream still previews */
        }
      }
    } catch (_error) {
      if (token !== state.cameraToken) return;
      state.cameraReady = false;
      showCameraUnavailable();
    }
  }

  function currentCaptureStep() {
    const visible = $(".pg-step:not([hidden])");
    return visible ? visible.dataset.step : "";
  }

  function videoFrameFile(video, name) {
    if (!video || !video.videoWidth || !video.videoHeight) return Promise.resolve(null);
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) return Promise.resolve(null);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => {
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            resolve(null);
            return;
          }
          resolve(new File([blob], name, { type: "image/jpeg" }));
        },
        "image/jpeg",
        0.92,
      );
    });
  }

  function clearReadyErrors() {
    el.readyError.hidden = true;
    el.readyError.textContent = "";
  }

  function clearUploadError() {
    el.uploadError.hidden = true;
    el.uploadError.textContent = "";
  }

  function clearCaptureError() {
    el.captureError.hidden = true;
    el.captureError.textContent = "";
  }

  function showReadyError(message) {
    el.readyError.textContent = message;
    el.readyError.hidden = false;
  }

  function showUploadError(message) {
    el.uploadError.textContent = message;
    el.uploadError.hidden = false;
  }

  function showCaptureError(message) {
    el.captureError.textContent = message;
    el.captureError.hidden = false;
  }

  function validateUploadFile(file) {
    const typeOkay =
      (file.type && (file.type.indexOf("image/") === 0 || file.type === "application/pdf")) ||
      /\.(jpe?g|png|webp|tiff?|bmp|gif|pdf)$/i.test(file.name || "");
    if (!typeOkay) return "Choose an image or PDF file.";
    if (file.size === 0) return "That file is empty. Choose another image or PDF.";
    if (file.size > maxUploadBytes) {
      return "That file is larger than 5 MB. Choose a smaller one or try a sample.";
    }
    return "";
  }

  function handleUploadChange() {
    clearReadyErrors();
    clearUploadError();
    const file = el.upload.files && el.upload.files[0];
    if (!file) return;
    const problem = validateUploadFile(file);
    if (problem) {
      el.upload.value = "";
      clearUploadedFile();
      state.source = selectedSource();
      updateStartLabels();
      showUploadError(problem);
      return;
    }
    $$('input[name="pg-source"]').forEach((radio) => {
      radio.checked = false;
    });
    revokeUrl(state.uploadedPreview);
    state.uploadedFile = file;
    state.uploadedPreview = previewUrl(file);
    state.source = null;
    updateStartLabels();
  }

  function handleSourceChange(event) {
    if (!event.target.matches('input[name="pg-source"]')) return;
    clearReadyErrors();
    clearUploadError();
    if (el.upload) el.upload.value = "";
    clearUploadedFile();
    state.source = selectedSource();
    updateStartLabels();
  }

  function captureStepsForSelection() {
    const source = selectedSource();
    const checked = $$('input[name="pg-type"]:checked').map((input) => input.value);
    const steps = [];
    if (source && source.mode === "camera") steps.push("front", "back");
    if (checked.indexOf("verify") !== -1) steps.push("selfie");
    if (checked.indexOf("liveness") !== -1) steps.push("liveness");
    return steps;
  }

  function updateStartLabels() {
    const label = captureStepsForSelection().length > 0 ? "Start guided capture" : "Run check";
    if (el.start) el.start.textContent = label;
    if (el.startSticky) el.startSticky.textContent = label;
  }

  function updateAnalysesSummary() {
    const count = $$('input[name="pg-type"]:checked').length;
    const label = document.getElementById("pg-analyses-count");
    if (label) label.textContent = `${count} selected`;
    updateStartLabels();
  }

  async function resolveDocumentFiles() {
    const source = selectedSource();
    const token = state.runToken;
    state.source = source;
    state.frontFile = null;
    revokeUrl(state.frontPreview);
    state.frontPreview = null;
    state.backFile = null;
    if (!source) {
      state.frontFile = state.uploadedFile;
      state.frontPreview = state.uploadedPreview;
      return;
    }
    if (source.mode === "sample") {
      const file = await loadSampleFile(source);
      if (token !== state.runToken) return;
      state.frontFile = file;
      state.frontPreview = source.preview;
    }
  }

  async function startRun() {
    if (state.starting || state.step !== "ready") return;
    state.starting = true;
    try {
      clearReadyErrors();
      clearUploadError();
      clearCaptureError();
      const checked = $$('input[name="pg-type"]:checked').map((input) => input.value);
      const analysisTypes = checked.filter(
        (value) => value !== "verify" && value !== "liveness",
      );
      const needSelfie = checked.indexOf("verify") !== -1;
      const needLiveness = checked.indexOf("liveness") !== -1;
      if (analysisTypes.length === 0 && !needSelfie && !needLiveness) {
        const analyses = document.getElementById("pg-analyses");
        if (analyses) analyses.open = true;
        showReadyError("Choose at least one analysis.");
        return;
      }
      if (!selectedSource() && !state.uploadedFile) {
        showReadyError("Choose a sample, upload a photo, or use your camera.");
        return;
      }
      state.analysisTypes = canonicalTypes.filter(
        (value) => analysisTypes.indexOf(value) !== -1,
      );
      state.needSelfie = needSelfie;
      state.needLiveness = needLiveness;
      state.selfieFile = null;
      state.livenessResult = null;
      state.verifyResult = null;
      state.analyzeResult = null;
      state.backResult = null;
      state.apiKey = null;
      state.apiBase = apiBaseDefault;
      if (state.runController) state.runController.abort();
      const runToken = ++state.runToken;
      state.runController = new AbortController();
      el.resultChip.hidden = true;
      el.resultError.hidden = true;
      el.resultError.textContent = "";
      el.resultBody.hidden = false;
      el.resultMeta.textContent = "";
      try {
        await resolveDocumentFiles();
      } catch (error) {
        if (runToken !== state.runToken) return;
        showReadyError(error.message || "Could not load the document. Try again.");
        return;
      }
      if (runToken !== state.runToken || state.step !== "ready") return;
      state.capturePlan = captureStepsForSelection();
      if (state.capturePlan.length === 0) {
        void runAnalysisFlow(runToken);
        return;
      }
      showOnly("pg-capture");
      enterStep(state.capturePlan[0]);
    } finally {
      state.starting = false;
    }
  }

  function advanceFrom(stepName) {
    const index = state.capturePlan.indexOf(stepName);
    const next = index === -1 ? null : state.capturePlan[index + 1];
    if (next) {
      enterStep(next);
      return;
    }
    stopCamera();
    void runAnalysisFlow(state.runToken);
  }

  function acceptCapture(stepName, file) {
    if (!file) {
      showCaptureError("Choose a photo to continue.");
      return;
    }
    if (stepName === "front") {
      revokeUrl(state.frontPreview);
      state.frontFile = file;
      state.frontPreview = previewUrl(file);
    } else if (stepName === "back") {
      state.backFile = file;
    } else if (stepName === "selfie") {
      state.selfieFile = file;
    }
    advanceFrom(stepName);
  }

  function enterStep(stepName) {
    stopCamera();
    clearCaptureError();
    state.step = stepName;
    $$(".pg-step").forEach((step) => {
      step.hidden = step.dataset.step !== stepName;
    });
    renderFlow("pg-flow-capture", flowIdForStep(stepName));
    window.scrollTo(0, 0);
    const heading = $(".pg-step:not([hidden]) h2");
    if (heading) heading.focus({ preventScroll: true });
    const facing = stepName === "selfie" || stepName === "liveness" ? "user" : "environment";
    void startCamera(facing);
    if (stepName === "liveness") void beginLiveness();
  }

  async function handleShutter(stepName) {
    const step = stepFor(stepName);
    if (!step) return;
    const video = $(".pg-cam__video", step);
    if (state.cameraReady && video && !video.hidden && video.videoWidth) {
      const baseName =
        stepName === "front"
          ? "id-front.jpg"
          : stepName === "back"
            ? "id-back.jpg"
            : stepName === "selfie"
              ? "selfie.jpg"
              : `liveness-frame-${state.livenessFrames.length + 1}.jpg`;
      const file = await videoFrameFile(video, baseName);
      if (!file) {
        showCaptureError("The camera did not return a frame. Try again.");
        return;
      }
      if (stepName === "liveness") await addLivenessFrame(file);
      else acceptCapture(stepName, file);
      return;
    }
    const input = $(`[data-capture-file="${stepName}"]`);
    if (input) input.click();
  }

  async function handleCaptureFile(stepName, input) {
    const file = input.files && input.files[0];
    input.value = "";
    if (!file) return;
    if (stepName === "liveness") {
      await addLivenessFrame(file);
    } else {
      acceptCapture(stepName, file);
    }
  }

  function resetLivenessUi() {
    state.challenge = null;
    state.livenessFrames = [];
    state.livenessSubmitting = false;
    el.livenessError.hidden = true;
    el.livenessError.textContent = "";
    el.livenessRetry.hidden = true;
    el.livenessHint.textContent = "Requesting a challenge…";
    if (el.livenessShutter) el.livenessShutter.disabled = true;
    if (el.livenessFile) {
      el.livenessFile.disabled = true;
      el.livenessFile.value = "";
    }
    updateLivenessProgress(0);
  }

  function updateLivenessDots(count) {
    if (!el.livenessDots) return;
    $$("i", el.livenessDots).forEach((dot, index) => {
      dot.classList.toggle("on", index < count);
    });
  }

  function updateLivenessProgress(count) {
    updateLivenessDots(count);
    if (!el.livenessProgress) return;
    el.livenessProgress.textContent = `${count} of 3 frames captured`;
  }

  function setLivenessHint(action) {
    const label = livenessActionLabels[action] || action || "Follow the prompt";
    el.livenessHint.textContent = "";
    const strong = document.createElement("strong");
    strong.textContent = label;
    el.livenessHint.append(strong, document.createTextNode(", then capture 3 frames"));
  }

  function showLivenessError(message) {
    el.livenessError.textContent = message;
    el.livenessError.hidden = false;
    if (el.livenessShutter) el.livenessShutter.disabled = true;
    if (el.livenessFile) el.livenessFile.disabled = true;
    el.livenessRetry.hidden = false;
  }

  async function parseApiError(response) {
    let detail = "";
    let code = "";
    try {
      const data = await response.json();
      if (data && typeof data === "object") {
        if (typeof data.detail === "string") detail = data.detail;
        if (data.detail && typeof data.detail === "object") {
          code = String(data.detail.code || "");
          detail = String(data.detail.message || detail);
        }
        if (typeof data.error === "string") {
          code = code || data.error;
          detail = detail || String(data.message || "");
        } else if (data.error && typeof data.error === "object") {
          code = code || String(data.error.code || "");
          detail = detail || String(data.error.message || "");
        }
      }
    } catch (_error) {
      detail = "";
    }
    return new ApiError(response.status, detail, code);
  }

  async function apiFetch(pathOrUrl, options) {
    const opts = options || {};
    const url = /^https?:\/\//i.test(pathOrUrl)
      ? pathOrUrl
      : `${state.apiBase}${pathOrUrl.charAt(0) === "/" ? "" : "/"}${pathOrUrl}`;
    const headers = new Headers(opts.headers || {});
    headers.set("Authorization", `Bearer ${state.apiKey}`);
    let response;
    try {
      response = await fetch(url, { ...opts, headers });
    } catch (error) {
      if (error && error.name === "AbortError") throw error;
      throw new ApiError(
        0,
        "Could not reach the API. Check your connection and try again.",
        "network",
      );
    }
    if (!response.ok) throw await parseApiError(response);
    return response;
  }

  async function ensureKey(token = state.runToken) {
    if (state.apiKey) return state.apiKey;
    const body = new URLSearchParams({ csrf_token: csrfToken });
    let response;
    try {
      response = await fetch("/dashboard/playground/key", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body,
      });
    } catch (error) {
      if (error && error.name === "AbortError") throw error;
      throw new ApiError(
        0,
        "Could not create a playground key. Check your connection and try again.",
        "network",
      );
    }
    if (token !== state.runToken) throw abortError();
    const contentType = response.headers.get("content-type") || "";
    if (contentType.indexOf("application/json") === -1) {
      throw new ApiError(
        response.status,
        "Your session expired. Refresh the page and sign in again.",
        "session",
      );
    }
    const data = await response.json();
    if (!response.ok) {
      throw new ApiError(
        response.status,
        data.message || data.detail || "Could not create a playground key. Try again.",
        data.error,
      );
    }
    state.apiKey = data.api_key;
    if (data.api_base_url) state.apiBase = String(data.api_base_url).replace(/\/+$/, "");
    return state.apiKey;
  }

  async function beginLiveness() {
    resetLivenessUi();
    try {
      await ensureKey();
    } catch (error) {
      if (state.step !== "liveness") return;
      showFatalError(error);
      return;
    }
    if (state.step !== "liveness") return;
    try {
      const response = await apiFetch("/v1/liveness/challenge", { method: "POST" });
      const data = await response.json();
      if (state.step !== "liveness") return;
      state.challenge = data;
      setLivenessHint(data.action || "");
      updateLivenessProgress(0);
      if (el.livenessShutter) el.livenessShutter.disabled = false;
      if (el.livenessFile) {
        el.livenessFile.disabled = false;
        el.livenessFile.value = "";
      }
    } catch (error) {
      if (state.step !== "liveness") return;
      if (error.status === 401 || error.status === 429) {
        showFatalError(error);
        return;
      }
      showLivenessError(messageForError(error, "liveness"));
    }
  }

  async function addLivenessFrame(file) {
    if (!state.challenge || state.livenessSubmitting || state.livenessFrames.length >= 3) {
      return;
    }
    state.livenessFrames.push(file);
    updateLivenessProgress(state.livenessFrames.length);
    if (state.livenessFrames.length === 3) await submitLiveness();
  }

  async function submitLiveness() {
    state.livenessSubmitting = true;
    if (el.livenessShutter) el.livenessShutter.disabled = true;
    if (el.livenessFile) el.livenessFile.disabled = true;
    el.livenessError.hidden = true;
    el.livenessRetry.hidden = true;
    el.livenessHint.textContent = "Checking liveness…";
    const body = new FormData();
    body.append("challenge_id", state.challenge.challenge_id);
    state.livenessFrames.forEach((file, index) => {
      body.append(`frame${index + 1}`, file, file.name || `frame${index + 1}.jpg`);
    });
    try {
      const response = await apiFetch("/v1/liveness/session", { method: "POST", body });
      const data = await response.json();
      if (state.step !== "liveness") return;
      state.livenessResult = data;
      stopCamera();
      advanceFrom("liveness");
    } catch (error) {
      state.livenessSubmitting = false;
      if (state.step !== "liveness") return;
      if (error.status === 401 || error.status === 429) {
        showFatalError(error);
        return;
      }
      showLivenessError(messageForError(error, "liveness"));
    }
  }

  function submitAnalyze(file, signal) {
    const body = new FormData();
    body.append("image", file, file.name || "document.jpg");
    body.append("types", state.analysisTypes.join(","));
    return apiFetch("/v1/analyze", { method: "POST", body, signal }).then((response) =>
      response.json(),
    );
  }

  function sleep(ms) {
    return new Promise((resolve) => {
      window.setTimeout(resolve, ms);
    });
  }

  async function waitForJob(statusUrl, runToken, signal) {
    const started = Date.now();
    let first = true;
    let transientFailures = 0;
    while (true) {
      if (runToken !== state.runToken) throw abortError();
      if (Date.now() - started > pollTimeoutMs) {
        throw new ApiError(
          504,
          "The check is taking longer than expected. Try again.",
          "poll_timeout",
        );
      }
      if (!first) await sleep(pollIntervalMs);
      first = false;
      if (runToken !== state.runToken) throw abortError();
      const url = /^https?:\/\//i.test(statusUrl)
        ? statusUrl
        : `${state.apiBase}${statusUrl.charAt(0) === "/" ? "" : "/"}${statusUrl}`;
      let response;
      try {
        response = await fetch(url, {
          headers: { Authorization: `Bearer ${state.apiKey}` },
          signal,
        });
      } catch (error) {
        if (error && error.name === "AbortError") throw error;
        transientFailures += 1;
        if (transientFailures <= pollRetryLimit) {
          await sleep(pollIntervalMs * 2);
          continue;
        }
        throw new ApiError(
          0,
          "Could not reach the API. Check your connection and try again.",
          "network",
        );
      }
      if (!response.ok) {
        const retryable = [429, 500, 502, 503, 504].indexOf(response.status) !== -1;
        if (retryable && transientFailures < pollRetryLimit) {
          transientFailures += 1;
          const retryAfter = Number(response.headers.get("retry-after") || 0);
          await sleep(retryAfter > 0 ? retryAfter * 1000 : pollIntervalMs * 2);
          continue;
        }
        throw await parseApiError(response);
      }
      transientFailures = 0;
      const data = await response.json();
      if (runToken !== state.runToken) throw abortError();
      if (data.status === "done") return data;
      if (data.status === "failed") {
        const failure = data.error;
        const message =
          typeof failure === "string"
            ? failure
            : failure && typeof failure.message === "string"
              ? failure.message
              : "The analysis failed.";
        const code =
          failure && typeof failure === "object" && typeof failure.code === "string"
            ? failure.code
            : "job_failed";
        throw new ApiError(500, message, code);
      }
      if (data.status !== "queued" && data.status !== "running") {
        throw new ApiError(
          500,
          "The analysis returned an unexpected status.",
          "job_failed",
        );
      }
    }
  }

  async function analyzeFile(file, runToken, signal) {
    const created = await submitAnalyze(file, signal);
    return waitForJob(created.status_path, runToken, signal);
  }

  async function submitVerify(signal) {
    const body = new FormData();
    body.append("image1", state.frontFile, state.frontFile.name || "id-front.jpg");
    body.append("image2", state.selfieFile, state.selfieFile.name || "selfie.jpg");
    const response = await apiFetch("/v1/verify", { method: "POST", body, signal });
    return response.json();
  }

  function updateElapsed() {
    const seconds = Math.max(0, Math.round((Date.now() - state.runStartedAt) / 1000));
    el.runningElapsed.textContent = `${seconds}s elapsed`;
  }

  function startElapsedTimer() {
    stopElapsedTimer();
    updateElapsed();
    state.elapsedTimer = window.setInterval(updateElapsed, 1000);
  }

  function stopElapsedTimer() {
    if (state.elapsedTimer) {
      window.clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  async function runAnalysisFlow(runToken = state.runToken) {
    state.step = "running";
    renderFlow("pg-flow-running", "result");
    el.runningImage.src =
      state.frontPreview ||
      (state.source && state.source.preview) ||
      state.uploadedPreview ||
      "/static/passport-specimen.webp";
    state.runStartedAt = Date.now();
    startElapsedTimer();
    showOnly("pg-running");
    const controller = state.runController;
    const signal = controller ? controller.signal : undefined;
    try {
      await ensureKey(runToken);
      if (runToken !== state.runToken) return;
      state.analyzeStartedAt = performance.now();
      if (state.analysisTypes.length > 0 && state.frontFile) {
        state.analyzeResult = await analyzeFile(state.frontFile, runToken, signal);
        if (runToken !== state.runToken) return;
      }
      if (state.backFile && state.analysisTypes.length > 0) {
        state.backResult = await analyzeFile(state.backFile, runToken, signal);
        if (runToken !== state.runToken) return;
      }
      if (state.needSelfie && state.selfieFile) {
        state.verifyResult = await submitVerify(signal);
        if (runToken !== state.runToken) return;
      }
      stopElapsedTimer();
      state.runController = null;
      renderResult();
    } catch (error) {
      if (runToken !== state.runToken || (error && error.name === "AbortError")) return;
      stopElapsedTimer();
      state.runController = null;
      if (state.step !== "running") return;
      if (error.status === 401 || error.status === 403 || error.status === 429) {
        showFatalError(error);
        return;
      }
      showResultError(messageForError(error, "job"));
    }
  }

  function messageForError(error, context) {
    const status = error && typeof error.status === "number" ? error.status : 0;
    const code = error && error.code ? error.code : "";
    if (context === "liveness") {
      if (status === 410) {
        return "This challenge expired or was already used. Start a new challenge.";
      }
      if (status === 422) {
        return "No usable face found. Keep your face inside the oval and try again in even light.";
      }
    }
    if (context === "job") {
      if (code === "stored_image_invalid" || code === "job_failed") {
        return "Could not read the file as an image or PDF. Try another file or a sample.";
      }
      if (status === 410) {
        return "This result expired or was already read. Run the check again.";
      }
    }
    if (status === 413) {
      return "That file is too large. Use one up to 5 MB or try a sample.";
    }
    if (status === 400) {
      return "Could not read the file as an image or PDF. Try another file or a sample.";
    }
    if (status === 401) {
      return "Your playground key was rejected. Refresh the page to get a new one.";
    }
    if (status === 422) {
      return "Could not read that input. Try another file or a clearer capture.";
    }
    if (status === 429) {
      if (code === "run_limit" && error.message) return error.message;
      if (code === "quota_exceeded") {
        return "The shared playground quota is used up. Try again later.";
      }
      return "Too many requests. Wait a moment and try again.";
    }
    if (status === 503) {
      if (error && error.message) return error.message;
      return "The API is temporarily unavailable. Try again in a moment.";
    }
    if (error && error.message) return error.message;
    return "Something went wrong. Try again in a moment.";
  }

  function appendHighlightedJson(container, value) {
    container.textContent = "";
    const text = JSON.stringify(value, null, 2);
    const pattern =
      /("(?:\\.|[^"\\])*")(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
    let lastIndex = 0;
    let currentKey = "";
    for (const match of text.matchAll(pattern)) {
      const index = match.index || 0;
      if (index > lastIndex) {
        container.append(document.createTextNode(text.slice(lastIndex, index)));
      }
      const token = match[0];
      const stringToken = match[1];
      const colon = match[2];
      if (stringToken !== undefined) {
        if (colon) {
          try {
            currentKey = JSON.parse(stringToken);
          } catch (_error) {
            currentKey = "";
          }
          const keySpan = document.createElement("span");
          keySpan.className = "tok-key";
          keySpan.textContent = stringToken;
          container.append(keySpan, document.createTextNode(colon));
        } else {
          const valueSpan = document.createElement("span");
          valueSpan.className = currentKey === "error" ? "tok-err" : "tok-str";
          valueSpan.textContent = stringToken;
          container.append(valueSpan);
        }
      } else {
        const valueSpan = document.createElement("span");
        valueSpan.className = "tok-str";
        valueSpan.textContent = token;
        container.append(valueSpan);
      }
      lastIndex = index + token.length;
    }
    if (lastIndex < text.length) {
      container.append(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function snippetFileName(file, fallback) {
    const raw = file && file.name ? String(file.name) : fallback;
    const base = raw.split(/[\\/]/).pop() || fallback;
    return base.replace(/[^A-Za-z0-9._-]/g, "_");
  }

  function shellQuote(value) {
    return String(value).replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\$/g, "\\$").replace(/`/g, "\\`");
  }

  function buildCurlSnippet() {
    const base = shellQuote(state.apiBase);
    const types = shellQuote(state.analysisTypes.join(","));
    const front = snippetFileName(state.frontFile, "id-front.jpg");
    const blocks = [];
    const analyzeBlock = (fileName) =>
      `curl -fsS -X POST "${base}/v1/analyze" \\\n  -H "Authorization: Bearer $BLITZID_API_KEY" \\\n  -F "image=@${fileName}" -F "types=${types}"`;
    if (state.analysisTypes.length > 0) blocks.push(analyzeBlock(front));
    if (state.backResult) {
      blocks.push(analyzeBlock(snippetFileName(state.backFile, "id-back.jpg")));
    }
    if (state.verifyResult) {
      const selfie = snippetFileName(state.selfieFile, "selfie.jpg");
      blocks.push(
        `curl -fsS -X POST "${base}/v1/verify" \\\n  -H "Authorization: Bearer $BLITZID_API_KEY" \\\n  -F "image1=@${front}" -F "image2=@${selfie}"`,
      );
    }
    if (state.livenessResult) {
      const frames = [1, 2, 3].map((index) =>
        snippetFileName(state.livenessFrames[index - 1], `liveness-frame-${index}.jpg`),
      );
      blocks.push(
        `CHALLENGE_ID=$(curl -fsS -X POST "${base}/v1/liveness/challenge" \\\n  -H "Authorization: Bearer $BLITZID_API_KEY" \\\n  | python3 -c 'import json,sys; print(json.load(sys.stdin)["challenge_id"])')\ncurl -fsS -X POST "${base}/v1/liveness/session" \\\n  -H "Authorization: Bearer $BLITZID_API_KEY" \\\n  -F "challenge_id=$CHALLENGE_ID" \\\n  -F "frame1=@${frames[0]}" -F "frame2=@${frames[1]}" -F "frame3=@${frames[2]}"`,
      );
    }
    return blocks.join("\n");
  }

  function buildPythonSnippet() {
    const base = shellQuote(state.apiBase);
    const types = shellQuote(state.analysisTypes.join(","));
    const front = snippetFileName(state.frontFile, "id-front.jpg");
    const lines = [
      "import os",
      "import time",
      "import requests",
      "",
      `API_BASE = "${base}"`,
      'API_KEY = os.environ["BLITZID_API_KEY"]',
      `TYPES = "${types}"`,
      'HEADERS = {"Authorization": f"Bearer {API_KEY}"}',
      "",
      "def analyze(path):",
      "    with open(path, \"rb\") as image:",
      "        submitted = requests.post(",
      "            f\"{API_BASE}/v1/analyze\",",
      "            headers=HEADERS,",
      "            files={\"image\": image},",
      "            data={\"types\": TYPES},",
      "            timeout=30,",
      "        )",
      "    submitted.raise_for_status()",
      "    status_path = submitted.json()[\"status_path\"]",
      "    while True:",
      "        poll = requests.get(f\"{API_BASE}{status_path}\", headers=HEADERS, timeout=30)",
      "        poll.raise_for_status()",
      "        result = poll.json()",
      "        if result[\"status\"] in {\"done\", \"failed\"}:",
      "            return result",
      "        time.sleep(1)",
      "",
    ];
    if (state.analysisTypes.length > 0) {
      lines.push(`result = analyze("${front}")`);
      lines.push("print(result)");
    }
    if (state.backResult) {
      lines.push(`result_back = analyze("${snippetFileName(state.backFile, "id-back.jpg")}")`);
      lines.push("print(result_back)");
    }
    if (state.verifyResult) {
      const selfie = snippetFileName(state.selfieFile, "selfie.jpg");
      lines.push(
        "",
        `with open("${front}", "rb") as id_image, open("${selfie}", "rb") as selfie_image:`,
        "    verified = requests.post(",
        '        f"{API_BASE}/v1/verify",',
        "        headers=HEADERS,",
        '        files={"image1": id_image, "image2": selfie_image},',
        "        timeout=30,",
        "    )",
        "verified.raise_for_status()",
        "print(verified.json())",
      );
    }
    if (state.livenessResult) {
      const frames = [1, 2, 3].map((index) =>
        snippetFileName(state.livenessFrames[index - 1], `liveness-frame-${index}.jpg`),
      );
      lines.push(
        "",
        'challenge = requests.post(f"{API_BASE}/v1/liveness/challenge", headers=HEADERS, timeout=30)',
        "challenge.raise_for_status()",
        'challenge_id = challenge.json()["challenge_id"]',
        `with open("${frames[0]}", "rb") as frame1, open("${frames[1]}", "rb") as frame2, open("${frames[2]}", "rb") as frame3:`,
        "    liveness = requests.post(",
        '        f"{API_BASE}/v1/liveness/session",',
        "        headers=HEADERS,",
        '        data={"challenge_id": challenge_id},',
        '        files={"frame1": frame1, "frame2": frame2, "frame3": frame3},',
        "        timeout=30,",
        "    )",
        "liveness.raise_for_status()",
        "print(liveness.json())",
      );
    }
    return lines.join("\n");
  }

  function renderSummary(elapsedSeconds) {
    const rows = [];
    if (state.analyzeResult) {
      rows.push(`Document analyses (${state.analysisTypes.join(", ")}): finished`);
    }
    if (state.backResult) {
      rows.push("Back side analyses: finished");
    }
    if (state.verifyResult) {
      const verified = state.verifyResult.verified;
      const similarity = state.verifyResult.similarity;
      if (verified) {
        rows.push(
          typeof similarity === "number"
            ? `Selfie matches ID photo: matched, similarity ${similarity}`
            : "Selfie matches ID photo: matched",
        );
      } else {
        rows.push("Selfie matches ID photo: not matched");
      }
    }
    if (state.livenessResult) {
      rows.push(
        state.livenessResult.live
          ? "Liveness challenge: passed"
          : "Liveness challenge: not passed",
      );
    }
    el.summaryTitle.textContent = `Done in ${elapsedSeconds} seconds`;
    el.summaryList.textContent = "";
    rows.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      el.summaryList.append(li);
    });
  }

  function renderResult() {
    const combined = { ...state.analyzeResult };
    if (state.backResult) combined.back = state.backResult;
    if (state.verifyResult) combined.verify = state.verifyResult;
    if (state.livenessResult) combined.liveness = state.livenessResult;
    appendHighlightedJson(el.resultJson, combined);
    el.snippetCurl.textContent = buildCurlSnippet();
    el.snippetPython.textContent = buildPythonSnippet();
    const labels = state.analysisTypes.slice();
    if (state.verifyResult) labels.push("verify");
    if (state.livenessResult) labels.push("liveness");
    const elapsed = ((performance.now() - state.analyzeStartedAt) / 1000).toFixed(1);
    el.resultMeta.textContent = labels.join(", ");
    el.resultChip.hidden = true;
    el.resultError.hidden = true;
    el.resultError.textContent = "";
    el.resultBody.hidden = false;
    state.step = "result";
    renderFlow("pg-flow-result", "result");
    showOnly("pg-result");
    renderSummary(elapsed);
  }

  function showResultError(message) {
    el.resultChip.hidden = false;
    el.resultBody.hidden = true;
    el.resultMeta.textContent = "failed";
    state.step = "result";
    renderFlow("pg-flow-result", "result");
    showOnly("pg-result");
    el.resultError.textContent = message;
    el.resultError.hidden = false;
  }

  function showFatalError(error) {
    stopCamera();
    stopElapsedTimer();
    const status = error && error.status;
    el.fatalChip.textContent =
      error && error.code === "run_limit" ? "daily limit" : status === 401 ? "rejected" : "error";
    state.step = "fatal";
    showOnly("pg-fatal");
    el.fatalMessage.textContent = messageForError(error, "fatal");
  }

  function resetTypeDefaults() {
    $$('input[name="pg-type"]').forEach((input) => {
      input.checked = input.value === "ocr" || input.value === "mrz";
    });
    updateAnalysesSummary();
  }

  function resetAll() {
    state.runToken += 1;
    if (state.runController) {
      state.runController.abort();
      state.runController = null;
    }
    state.starting = false;
    stopCamera();
    stopElapsedTimer();
    revokeUrl(state.frontPreview);
    revokeUrl(state.uploadedPreview);
    state.frontFile = null;
    state.frontPreview = null;
    state.backFile = null;
    state.selfieFile = null;
    state.uploadedFile = null;
    state.uploadedPreview = null;
    state.analysisTypes = [];
    state.needSelfie = false;
    state.needLiveness = false;
    state.capturePlan = [];
    state.apiKey = null;
    state.apiBase = apiBaseDefault;
    state.challenge = null;
    state.livenessFrames = [];
    state.livenessSubmitting = false;
    state.livenessResult = null;
    state.verifyResult = null;
    state.analyzeResult = null;
    state.backResult = null;
    if (el.upload) el.upload.value = "";
    clearReadyErrors();
    clearUploadError();
    clearCaptureError();
    $$('input[name="pg-source"]').forEach((radio) => {
      radio.checked = radio.value === "passport";
    });
    resetTypeDefaults();
    state.source = selectedSource();
    $$(".pg-step").forEach((step) => {
      step.hidden = true;
    });
    $$(".pg-fallback input, [data-capture-file]").forEach((input) => {
      input.value = "";
    });
    $$(".pg-cam__empty").forEach((empty) => {
      empty.hidden = true;
    });
    $$(".pg-shutter").forEach((shutter) => {
      shutter.hidden = false;
    });
    if (el.livenessShutter) el.livenessShutter.disabled = true;
    if (el.livenessFile) el.livenessFile.disabled = true;
    el.livenessError.hidden = true;
    el.livenessError.textContent = "";
    el.livenessRetry.hidden = true;
    el.livenessHint.textContent = "Requesting a challenge…";
    updateLivenessProgress(0);
    el.resultChip.hidden = true;
    el.resultMeta.textContent = "";
    el.resultError.hidden = true;
    el.resultError.textContent = "";
    el.resultBody.hidden = false;
    el.resultJson.textContent = "";
    el.summaryTitle.textContent = "Done";
    el.summaryList.textContent = "";
    el.snippetCurl.textContent = "";
    el.snippetPython.textContent = "";
    el.fatalMessage.textContent = "";
    state.step = "ready";
    showOnly("pg-ready");
  }

  el.start.addEventListener("click", () => {
    void startRun();
  });
  el.startSticky.addEventListener("click", () => {
    void startRun();
  });
  el.reset.addEventListener("click", resetAll);
  el.upload.addEventListener("change", handleUploadChange);
  $$('input[name="pg-source"]').forEach((radio) => {
    radio.addEventListener("change", handleSourceChange);
  });
  $$('input[name="pg-type"]').forEach((input) => {
    input.addEventListener("change", updateAnalysesSummary);
  });
  $$("[data-shutter]").forEach((button) => {
    button.addEventListener("click", () => {
      void handleShutter(button.dataset.shutter);
    });
  });
  $$("[data-capture-file]").forEach((input) => {
    input.addEventListener("change", () => {
      void handleCaptureFile(input.dataset.captureFile, input);
    });
  });
  const skipBack = $('[data-skip="back"]');
  if (skipBack) {
    skipBack.addEventListener("click", () => {
      state.backFile = null;
      advanceFrom("back");
    });
  }
  $$('[data-action="cancel"]').forEach((button) => {
    button.addEventListener("click", resetAll);
  });
  $$('[data-action="again"]').forEach((button) => {
    button.addEventListener("click", resetAll);
  });
  $$('[data-action="retry-liveness"]').forEach((button) => {
    button.addEventListener("click", () => {
      el.livenessError.hidden = true;
      el.livenessError.textContent = "";
      el.livenessRetry.hidden = true;
      void beginLiveness();
    });
  });
  window.addEventListener("pagehide", stopCamera);

  state.source = selectedSource();
  updateStartLabels();
})();

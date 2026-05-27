const statusEl = document.getElementById("status");
const metaEl = document.getElementById("meta");
const tooltipEl = document.getElementById("tooltip");

export function setStatus(text, tone = "info") {
  statusEl.textContent = text;
  statusEl.classList.remove("warn", "error");
  if (tone === "warn") {
    statusEl.classList.add("warn");
  }
  if (tone === "error") {
    statusEl.classList.add("error");
  }
}

export function setMeta(meta) {
  if (!meta || !metaEl) {
    return;
  }
  const parser = metaEl.querySelector('[data-meta="parser"]');
  const depth = metaEl.querySelector('[data-meta="depth"]');
  const params = metaEl.querySelector('[data-meta="params"]');
  if (parser) {
    parser.textContent = meta.parser_tier_used || "--";
  }
  if (depth) {
    depth.textContent = meta.depth ?? "--";
  }
  if (params) {
    params.textContent = meta.total_params != null ? meta.total_params.toLocaleString() : "--";
  }
}

export function showTooltip(node, x, y) {
  if (!tooltipEl) {
    return;
  }
  const label = tooltipEl.querySelector('[data-field="label"]');
  const weights = tooltipEl.querySelector('[data-field="weights"]');
  const shape = tooltipEl.querySelector('[data-field="shape"]');

  if (label) {
    label.textContent = node.label || node.id || "Layer";
  }
  if (weights) {
    weights.textContent = node.params != null ? node.params.toLocaleString() : "--";
  }
  if (shape) {
    shape.textContent = node.shape || "--";
  }

  tooltipEl.style.left = `${x}px`;
  tooltipEl.style.top = `${y}px`;
  tooltipEl.dataset.visible = "true";
  tooltipEl.setAttribute("aria-hidden", "false");
}

export function hideTooltip() {
  if (!tooltipEl) {
    return;
  }
  tooltipEl.dataset.visible = "false";
  tooltipEl.setAttribute("aria-hidden", "true");
}

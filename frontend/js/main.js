import { buildGraph } from "./graph.js";
import { setupInteraction } from "./interaction.js";
import { applyLayeredLayout } from "./layout.js";
import { initScene } from "./scene.js";
import { hideTooltip, setMeta, setStatus, showTooltip } from "./ui.js";

const viewport = document.getElementById("viewport");
const form = document.getElementById("upload-form");
const fileInput = document.getElementById("model-file");
const inputShape = document.getElementById("input-shape");
const demoButton = document.getElementById("demo-btn");

const sceneBundle = initScene(viewport);
let graphState = null;
let disposeInteraction = null;

sceneBundle.setTick((delta) => {
  if (graphState && graphState.tick) {
    graphState.tick(delta);
  }
});

function clearGraph() {
  if (graphState) {
    graphState.dispose();
    sceneBundle.scene.remove(graphState.group);
    graphState = null;
  }
  if (disposeInteraction) {
    disposeInteraction();
    disposeInteraction = null;
  }
  hideTooltip();
}

async function handleGraphResponse(response) {
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || "Request failed");
  }
  const data = await response.json();
  if (!data || !Array.isArray(data.nodes) || !Array.isArray(data.edges)) {
    throw new Error("Invalid graph response");
  }

  applyLayeredLayout(data.nodes, data.edges);
  clearGraph();
  graphState = buildGraph(sceneBundle.scene, data);
  disposeInteraction = setupInteraction({
    renderer: sceneBundle.renderer,
    camera: sceneBundle.camera,
    graphState,
    showTooltip,
    hideTooltip,
  });

  setMeta(data.meta || null);
  setStatus(`Parsed with ${data.meta?.parser_tier_used || "unknown"} tier`, "ok");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files.length) {
    setStatus("Select a model file first", "warn");
    return;
  }

  setStatus("Tracing model...", "info");
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  if (inputShape.value.trim()) {
    formData.append("input_shape", inputShape.value.trim());
  }

  try {
    const response = await fetch("/api/upload", { method: "POST", body: formData });
    await handleGraphResponse(response);
  } catch (error) {
    setStatus(error.message || "Upload failed", "error");
  }
});

demoButton.addEventListener("click", async () => {
  setStatus("Loading demo model...", "info");
  try {
    const response = await fetch("/api/demo");
    await handleGraphResponse(response);
  } catch (error) {
    setStatus(error.message || "Demo failed", "error");
  }
});

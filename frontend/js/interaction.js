import * as THREE from "three";

export function setupInteraction({ renderer, camera, graphState, showTooltip, hideTooltip }) {
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  function updatePointer(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  }

  function handleMove(event) {
    updatePointer(event);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(graphState.pickTargets, true);
    if (!hits.length) {
      graphState.clearHover();
      hideTooltip();
      return;
    }

    const hit = hits[0];
    const node = graphState.getNodeFromIntersect(hit);
    if (!node) {
      graphState.clearHover();
      hideTooltip();
      return;
    }

    graphState.setHover(node.id);
    showTooltip(node, event.clientX, event.clientY);
  }

  function handleLeave() {
    graphState.clearHover();
    hideTooltip();
  }

  function handleClick(event) {
    updatePointer(event);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(graphState.pickTargets, true);
    if (!hits.length) {
      graphState.clearSelection();
      return;
    }
    const node = graphState.getNodeFromIntersect(hits[0]);
    if (!node) {
      graphState.clearSelection();
      return;
    }
    if (graphState.selectedId === node.id) {
      graphState.clearSelection();
      return;
    }
    graphState.setSelection(node.id);
  }

  const dom = renderer.domElement;
  dom.addEventListener("pointermove", handleMove);
  dom.addEventListener("pointerleave", handleLeave);
  dom.addEventListener("click", handleClick);

  return () => {
    dom.removeEventListener("pointermove", handleMove);
    dom.removeEventListener("pointerleave", handleLeave);
    dom.removeEventListener("click", handleClick);
  };
}

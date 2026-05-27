import * as THREE from "three";

const TYPE_COLORS = {
  conv: "#2f7cff",
  linear: "#22c55e",
  activation: "#f59e0b",
  norm: "#f43f5e",
  placeholder: "#cbd5f5",
  output: "#ffffff",
  other: "#94a3b8",
};

const DIM_COLOR = new THREE.Color("#1a2236");

export function buildGraph(scene, data) {
  const group = new THREE.Group();
  const nodesGroup = new THREE.Group();
  const edgesGroup = new THREE.Group();

  edgesGroup.renderOrder = 0;
  nodesGroup.renderOrder = 1;

  group.add(edgesGroup);
  group.add(nodesGroup);
  scene.add(group);

  const nodes = data.nodes || [];
  const edges = data.edges || [];

  const adjacency = buildAdjacency(nodes, edges);
  const nodeMap = new Map();
  const nodeGeometry = new THREE.IcosahedronGeometry(0.7, 0);

  const instanced = nodes.length > 200;
  let instancedMesh = null;
  let instanceIndexToId = [];

  if (instanced) {
    const material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.35,
      metalness: 0.2,
      transparent: true,
    });
    instancedMesh = new THREE.InstancedMesh(nodeGeometry, material, nodes.length);
    instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    instancedMesh.instanceColor = new THREE.InstancedBufferAttribute(
      new Float32Array(nodes.length * 3),
      3
    );

    nodes.forEach((node, index) => {
      const color = new THREE.Color(getNodeColor(node.type));
      const scale = sizeFromParams(node.params);
      const position = new THREE.Vector3(node.x, node.y, node.z);
      const matrix = new THREE.Matrix4().compose(
        position,
        new THREE.Quaternion(),
        new THREE.Vector3(scale, scale, scale)
      );
      instancedMesh.setMatrixAt(index, matrix);
      instancedMesh.setColorAt(index, color);
      nodeMap.set(node.id, {
        ...node,
        position,
        color,
        instanceId: index,
      });
      instanceIndexToId[index] = node.id;
    });

    instancedMesh.instanceMatrix.needsUpdate = true;
    instancedMesh.instanceColor.needsUpdate = true;
    nodesGroup.add(instancedMesh);
  } else {
    nodes.forEach((node) => {
      const color = new THREE.Color(getNodeColor(node.type));
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.35,
        metalness: 0.2,
        transparent: true,
      });
      const mesh = new THREE.Mesh(nodeGeometry, material);
      mesh.position.set(node.x, node.y, node.z);
      mesh.scale.setScalar(sizeFromParams(node.params));
      mesh.userData.nodeId = node.id;
      nodesGroup.add(mesh);
      nodeMap.set(node.id, { ...node, mesh, position: mesh.position, color });
    });
  }

  const flowTexture = createFlowTexture();
  const edgeItems = [];

  edges.forEach((edge) => {
    const source = nodeMap.get(edge.source);
    const target = nodeMap.get(edge.target);
    if (!source || !target) {
      return;
    }

    const start = source.position.clone();
    const end = target.position.clone();
    const mid = start.clone().lerp(end, 0.5);
    const lift = Math.max(0.6, start.distanceTo(end) * 0.12);
    mid.y += lift;

    const curve = new THREE.CatmullRomCurve3([start, mid, end]);
    const geometry = new THREE.TubeGeometry(curve, 18, 0.08, 6, false);
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#3b82f6"),
      emissive: new THREE.Color("#5dd6ff"),
      emissiveIntensity: 0.6,
      transparent: true,
      opacity: 0.75,
      map: flowTexture,
      emissiveMap: flowTexture,
      depthWrite: false,
    });
    material.map.wrapS = THREE.RepeatWrapping;
    material.map.wrapT = THREE.RepeatWrapping;
    material.map.repeat.set(1, 6);

    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData = { source: edge.source, target: edge.target };
    edgesGroup.add(mesh);

    edgeItems.push({
      mesh,
      material,
      source: edge.source,
      target: edge.target,
      baseOpacity: material.opacity,
      baseEmissive: material.emissiveIntensity,
    });
  });

  const state = {
    group,
    pickTargets: instanced ? [instancedMesh] : nodesGroup.children,
    hoveredId: null,
    selectedId: null,
    nodeMap,
    edgeItems,
    instanced,
    instancedMesh,
    flowTexture,
    getNodeFromIntersect(hit) {
      if (!hit) {
        return null;
      }
      if (instanced && typeof hit.instanceId === "number") {
        const nodeId = instanceIndexToId[hit.instanceId];
        return nodeMap.get(nodeId) || null;
      }
      const nodeId = hit.object.userData.nodeId;
      return nodeMap.get(nodeId) || null;
    },
    setHover(nodeId) {
      if (state.selectedId) {
        return;
      }
      if (state.hoveredId === nodeId) {
        return;
      }
      state.hoveredId = nodeId;
      applyHoverHighlight(state, nodeId);
    },
    clearHover() {
      if (state.selectedId) {
        return;
      }
      state.hoveredId = null;
      applyHoverHighlight(state, null);
    },
    setSelection(nodeId) {
      state.selectedId = nodeId;
      applySelectionHighlight(state, nodeId, adjacency);
    },
    clearSelection() {
      state.selectedId = null;
      applySelectionHighlight(state, null, adjacency);
    },
    tick(delta) {
      const offset = (flowTexture.offset.y - delta * 0.9) % 1;
      flowTexture.offset.y = offset;
      flowTexture.needsUpdate = true;
    },
    dispose() {
      nodeGeometry.dispose();
      flowTexture.dispose();
      edgeItems.forEach((edge) => {
        edge.mesh.geometry.dispose();
        edge.material.dispose();
      });
      if (instanced && instancedMesh) {
        instancedMesh.material.dispose();
      } else {
        nodesGroup.children.forEach((mesh) => mesh.material.dispose());
      }
    },
  };

  return state;
}

function buildAdjacency(nodes, edges) {
  const adjacency = new Map();
  nodes.forEach((node) => adjacency.set(node.id, new Set()));
  edges.forEach((edge) => {
    if (adjacency.has(edge.source)) {
      adjacency.get(edge.source).add(edge.target);
    }
    if (adjacency.has(edge.target)) {
      adjacency.get(edge.target).add(edge.source);
    }
  });
  return adjacency;
}

function collectNeighborhood(nodeId, adjacency, maxHops = 2) {
  const visited = new Set([nodeId]);
  let frontier = [nodeId];

  for (let hop = 0; hop < maxHops; hop += 1) {
    const next = [];
    frontier.forEach((current) => {
      const neighbors = adjacency.get(current);
      if (!neighbors) {
        return;
      }
      neighbors.forEach((neighbor) => {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          next.push(neighbor);
        }
      });
    });
    frontier = next;
    if (!frontier.length) {
      break;
    }
  }

  return visited;
}

function applyHoverHighlight(state, nodeId) {
  state.edgeItems.forEach((edge) => {
    const isHot = nodeId && (edge.source === nodeId || edge.target === nodeId);
    edge.material.emissiveIntensity = isHot ? 0.9 : edge.baseEmissive;
    edge.material.opacity = isHot ? 0.9 : edge.baseOpacity;
  });
}

function applySelectionHighlight(state, nodeId, adjacency) {
  if (!nodeId) {
    resetNodes(state);
    resetEdges(state);
    return;
  }

  const focus = collectNeighborhood(nodeId, adjacency, 2);
  state.nodeMap.forEach((node) => {
    const keep = focus.has(node.id);
    setNodeOpacity(state, node, keep ? 1 : 0.15);
  });

  state.edgeItems.forEach((edge) => {
    const keep = focus.has(edge.source) && focus.has(edge.target);
    edge.material.opacity = keep ? edge.baseOpacity : 0.05;
    edge.material.emissiveIntensity = keep ? edge.baseEmissive : 0.05;
  });
}

function resetNodes(state) {
  state.nodeMap.forEach((node) => {
    setNodeOpacity(state, node, 1);
  });
}

function resetEdges(state) {
  state.edgeItems.forEach((edge) => {
    edge.material.opacity = edge.baseOpacity;
    edge.material.emissiveIntensity = edge.baseEmissive;
  });
}

function setNodeOpacity(state, node, opacity) {
  if (state.instanced) {
    const color = node.color.clone();
    if (opacity < 1) {
      color.lerp(DIM_COLOR, 1 - opacity);
    }
    state.instancedMesh.setColorAt(node.instanceId, color);
    state.instancedMesh.instanceColor.needsUpdate = true;
    return;
  }
  node.mesh.material.opacity = opacity;
  node.mesh.material.emissiveIntensity = opacity < 1 ? 0.1 : 0.35;
}

function sizeFromParams(params) {
  const count = typeof params === "number" ? params : 0;
  const scale = 0.7 + Math.log10(count + 10) * 0.25;
  return Math.min(Math.max(scale, 0.65), 2.2);
}

function getNodeColor(type) {
  return TYPE_COLORS[type] || TYPE_COLORS.other;
}

function createFlowTexture() {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "rgba(0, 0, 0, 0)";
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = "rgba(255, 255, 255, 0.9)";
  ctx.lineWidth = 4;
  for (let y = 0; y < size; y += 14) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size, y + 10);
    ctx.stroke();
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.magFilter = THREE.NearestFilter;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(1, 6);
  texture.offset.y = Math.random();
  return texture;
}

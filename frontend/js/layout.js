export function applyLayeredLayout(nodes, edges) {
  const needsLayout = nodes.some((node) => node.x == null || node.y == null || node.z == null);
  if (!needsLayout) {
    return nodes;
  }

  const incoming = new Map();
  const outgoing = new Map();
  nodes.forEach((node) => {
    incoming.set(node.id, 0);
    outgoing.set(node.id, []);
  });

  edges.forEach((edge) => {
    if (!outgoing.has(edge.source) || !incoming.has(edge.target)) {
      return;
    }
    outgoing.get(edge.source).push(edge.target);
    incoming.set(edge.target, incoming.get(edge.target) + 1);
  });

  const queue = [];
  const depth = new Map();
  incoming.forEach((count, nodeId) => {
    if (count === 0) {
      queue.push(nodeId);
      depth.set(nodeId, 0);
    }
  });

  while (queue.length) {
    const current = queue.shift();
    const currentDepth = depth.get(current) || 0;
    const neighbors = outgoing.get(current) || [];
    neighbors.forEach((neighbor) => {
      incoming.set(neighbor, incoming.get(neighbor) - 1);
      depth.set(neighbor, Math.max(depth.get(neighbor) || 0, currentDepth + 1));
      if (incoming.get(neighbor) === 0) {
        queue.push(neighbor);
      }
    });
  }

  const layers = new Map();
  nodes.forEach((node) => {
    const layer = depth.get(node.id) || 0;
    if (!layers.has(layer)) {
      layers.set(layer, []);
    }
    layers.get(layer).push(node);
  });

  layers.forEach((layerNodes, layer) => {
    const cols = Math.max(1, Math.ceil(Math.sqrt(layerNodes.length)));
    const rows = Math.max(1, Math.ceil(layerNodes.length / cols));
    const depthCenter = (layers.size - 1) / 2;
    const depthAxis = (layer - depthCenter) * 6;
    const shear = (layer - depthCenter) * 1.6;
    const angle = layer * 0.28;
    const cosAngle = Math.cos(angle);
    const sinAngle = Math.sin(angle);
    layerNodes.forEach((node, index) => {
      const row = Math.floor(index / cols);
      const col = index % cols;
      const x = (col - (cols - 1) / 2) * 3.2;
      const y = (row - (rows - 1) / 2) * 3.2;
      const jitter = jitterFor(node.id);
      const rotX = x * cosAngle - y * sinAngle;
      const rotY = x * sinAngle + y * cosAngle;
      node.x = rotX + jitter[0] + shear;
      node.y = rotY + jitter[1];
      node.z = depthAxis + jitter[2];
    });
  });

  return nodes;
}

function jitterFor(id) {
  const seed = Math.abs(hashString(id));
  const jitterX = ((seed % 1000) / 1000 - 0.5) * 0.5;
  const jitterY = (((seed / 1000) % 1000) / 1000 - 0.5) * 0.5;
  const jitterZ = (((seed / 1000000) % 1000) / 1000 - 0.5) * 0.5;
  return [jitterX, jitterY, jitterZ];
}

function hashString(text) {
  let hash = 0;
  for (let i = 0; i < text.length; i += 1) {
    hash = (hash << 5) - hash + text.charCodeAt(i);
    hash |= 0;
  }
  return hash;
}

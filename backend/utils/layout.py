from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

from ..parser.schema import GraphEdge, GraphNode


def assign_layout(
    nodes: List[GraphNode],
    edges: List[GraphEdge],
    layer_spacing: float = 6.0,
    grid_spacing: float = 3.2,
    depth_spread: float = 1.6,
    twist_radians: float = 0.28,
) -> tuple[List[GraphNode], int]:
    depth_by_id = _compute_depths(nodes, edges)
    layers: Dict[int, List[GraphNode]] = {}

    for node in nodes:
        depth = depth_by_id.get(node.id, 0)
        layers.setdefault(depth, []).append(node)

    max_depth = max(layers.keys()) if layers else 0
    depth_center = max_depth / 2 if max_depth else 0

    for depth, layer_nodes in layers.items():
        cols = max(1, math.ceil(math.sqrt(len(layer_nodes))))
        rows = max(1, math.ceil(len(layer_nodes) / cols))
        angle = depth * twist_radians
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        depth_axis = (depth - depth_center) * layer_spacing
        shear = (depth - depth_center) * depth_spread
        for index, node in enumerate(layer_nodes):
            row = index // cols
            col = index % cols
            x = (col - (cols - 1) / 2) * grid_spacing
            y = (row - (rows - 1) / 2) * grid_spacing
            jitter_x, jitter_y, jitter_z = _jitter(node.id)
            rot_x = x * cos_angle - y * sin_angle
            rot_y = x * sin_angle + y * cos_angle
            node.x = rot_x + jitter_x + shear
            node.y = rot_y + jitter_y
            node.z = depth_axis + jitter_z
    return nodes, max_depth


def _compute_depths(nodes: List[GraphNode], edges: List[GraphEdge]) -> Dict[str, int]:
    incoming: Dict[str, int] = {node.id: 0 for node in nodes}
    outgoing: Dict[str, List[str]] = {node.id: [] for node in nodes}

    for edge in edges:
        if edge.source in outgoing and edge.target in incoming:
            outgoing[edge.source].append(edge.target)
            incoming[edge.target] += 1

    queue = [node_id for node_id, count in incoming.items() if count == 0]
    depth: Dict[str, int] = {node_id: 0 for node_id in queue}

    while queue:
        current = queue.pop(0)
        current_depth = depth.get(current, 0)
        for neighbor in outgoing.get(current, []):
            incoming[neighbor] -= 1
            depth[neighbor] = max(depth.get(neighbor, 0), current_depth + 1)
            if incoming[neighbor] == 0:
                queue.append(neighbor)

    return depth


def _jitter(node_id: str) -> Tuple[float, float, float]:
    seed = abs(hash(node_id))
    jitter_x = ((seed % 1000) / 1000.0 - 0.5) * 0.5
    jitter_y = (((seed // 1000) % 1000) / 1000.0 - 0.5) * 0.5
    jitter_z = (((seed // 1000000) % 1000) / 1000.0 - 0.5) * 0.5
    return jitter_x, jitter_y, jitter_z

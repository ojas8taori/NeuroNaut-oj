from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch.fx.passes.shape_prop import ShapeProp

from .schema import GraphEdge, GraphNode


def parse(model: torch.nn.Module, example_inputs: Optional[tuple]) -> tuple[List[GraphNode], List[GraphEdge]]:
    graph_module = torch.fx.symbolic_trace(model)

    if example_inputs:
        try:
            ShapeProp(graph_module).propagate(*example_inputs)
        except Exception:
            pass

    module_map = dict(graph_module.named_modules())
    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []

    for node in graph_module.graph.nodes:
        label, node_type, params = _node_details(node, module_map)
        shape = _shape_from_meta(node.meta.get("tensor_meta"))
        nodes.append(
            GraphNode(
                id=node.name,
                label=label,
                type=node_type,
                shape=shape,
                params=params,
            )
        )

    for node in graph_module.graph.nodes:
        for src in node.all_input_nodes:
            edges.append(GraphEdge(source=src.name, target=node.name))

    return nodes, edges


def _node_details(node, module_map: Dict[str, torch.nn.Module]) -> tuple[str, str, int]:
    if node.op == "placeholder":
        return node.name, "placeholder", 0
    if node.op == "output":
        return "output", "output", 0
    if node.op == "call_module":
        module = module_map.get(node.target)
        label = node.target
        return label, _classify_module(module), _param_count(module)
    if node.op in {"call_function", "call_method"}:
        target = node.target
        label = getattr(target, "__name__", str(target))
        return label, _classify_op(label), 0
    return str(node.target), "other", 0


def _classify_module(module: Optional[torch.nn.Module]) -> str:
    if module is None:
        return "other"
    name = module.__class__.__name__.lower()
    if "conv" in name:
        return "conv"
    if "linear" in name or "embedding" in name:
        return "linear"
    if "norm" in name:
        return "norm"
    if any(key in name for key in ["relu", "gelu", "silu", "sigmoid", "tanh", "elu", "leakyrelu"]):
        return "activation"
    return "other"


def _classify_op(name: str) -> str:
    lowered = name.lower()
    if "conv" in lowered:
        return "conv"
    if "linear" in lowered or "matmul" in lowered:
        return "linear"
    if "norm" in lowered:
        return "norm"
    if any(key in lowered for key in ["relu", "gelu", "silu", "sigmoid", "tanh", "elu", "leakyrelu"]):
        return "activation"
    return "other"


def _param_count(module: Optional[torch.nn.Module]) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters(recurse=False))


def _shape_from_meta(meta) -> Optional[str]:
    if meta is None:
        return None
    if isinstance(meta, (list, tuple)):
        meta = meta[0] if meta else None
    if meta is None:
        return None
    if hasattr(meta, "shape"):
        return str(tuple(meta.shape))
    return None

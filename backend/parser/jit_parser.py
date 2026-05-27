from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .schema import GraphEdge, GraphNode


def parse(model: torch.nn.Module, example_inputs: Optional[tuple]) -> tuple[List[GraphNode], List[GraphEdge]]:
    if isinstance(model, (torch.jit.ScriptModule, torch.jit.RecursiveScriptModule)):
        try:
            graph = _get_graph_from_script_module(model)
            return _parse_graph(graph)
        except Exception as exc:
            if not example_inputs:
                raise RuntimeError(
                    "TorchScript graph parse failed. Re-export with the same PyTorch version."
                ) from exc
            traced = torch.jit.trace(model, example_inputs)
            graph = _get_graph_from_traced(traced)
            try:
                return _parse_graph(graph)
            except Exception as trace_exc:
                raise RuntimeError(
                    "TorchScript graph parse failed. Try re-exporting with torch.jit.trace."
                ) from trace_exc
    else:
        if not example_inputs:
            raise ValueError("JIT parsing requires example inputs")
        traced = torch.jit.trace(model, example_inputs)
        graph = _get_graph_from_traced(traced)
    return _parse_graph(graph)


def _parse_graph(graph) -> tuple[List[GraphNode], List[GraphEdge]]:
    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []
    value_to_node: Dict[str, str] = {}

    for index, value in enumerate(graph.inputs()):
        if value.debugName() == "self":
            continue
        node_id = f"input_{index}"
        nodes.append(
            GraphNode(
                id=node_id,
                label=node_id,
                type="placeholder",
                shape=_shape_from_value(value),
                params=0,
            )
        )
        value_to_node[value.debugName()] = node_id

    for index, node in enumerate(graph.nodes()):
        node_id = f"n{index}"
        kind = node.kind()
        label = kind.split("::")[-1]
        nodes.append(
            GraphNode(
                id=node_id,
                label=label,
                type=_classify_kind(kind),
                shape=_shape_from_outputs(list(node.outputs())),
                params=0,
            )
        )
        for output in node.outputs():
            value_to_node[output.debugName()] = node_id
        for input_value in node.inputs():
            source = value_to_node.get(input_value.debugName())
            if source:
                edges.append(GraphEdge(source=source, target=node_id))

    output_id = "output"
    nodes.append(GraphNode(id=output_id, label="output", type="output"))
    for output in graph.outputs():
        source = value_to_node.get(output.debugName())
        if source:
            edges.append(GraphEdge(source=source, target=output_id))

    return nodes, edges


def _shape_from_outputs(outputs: List[torch._C.Value]) -> Optional[str]:
    if not outputs:
        return None
    return _shape_from_value(outputs[0])


def _shape_from_value(value: torch._C.Value) -> Optional[str]:
    try:
        value_type = value.type()
        if hasattr(value_type, "sizes"):
            sizes = value_type.sizes()
            if sizes:
                clean = tuple(-1 if size is None else int(size) for size in sizes)
                return str(clean)
    except Exception:
        return None
    return None


def _get_graph_from_script_module(model: torch.jit.ScriptModule):
    for attr_name in ("graph", "inlined_graph"):
        if hasattr(model, attr_name):
            try:
                return getattr(model, attr_name)
            except Exception:
                continue
    if hasattr(model, "forward") and hasattr(model.forward, "graph"):
        return model.forward.graph
    raise RuntimeError("TorchScript graph not available")


def _get_graph_from_traced(traced: torch.jit.ScriptModule):
    for attr_name in ("graph", "inlined_graph"):
        if hasattr(traced, attr_name):
            try:
                return getattr(traced, attr_name)
            except Exception:
                continue
    if hasattr(traced, "forward") and hasattr(traced.forward, "graph"):
        return traced.forward.graph
    raise RuntimeError("Traced graph not available")


def _classify_kind(kind: str) -> str:
    lowered = kind.lower()
    if "conv" in lowered:
        return "conv"
    if any(key in lowered for key in ["linear", "matmul", "mm", "gemm"]):
        return "linear"
    if "norm" in lowered or "batch_norm" in lowered:
        return "norm"
    if any(key in lowered for key in ["relu", "gelu", "silu", "sigmoid", "tanh", "elu", "leakyrelu"]):
        return "activation"
    return "other"

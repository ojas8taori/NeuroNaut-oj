from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import torch

from .schema import GraphEdge, GraphNode


def parse(model: torch.nn.Module, example_inputs: Optional[tuple]) -> tuple[List[GraphNode], List[GraphEdge]]:
    if not example_inputs:
        raise ValueError("Hook parsing requires example inputs")

    model.eval()
    name_map = {module: name for name, module in model.named_modules()}
    call_counts: Dict[str, int] = {}
    tensor_producers: Dict[int, str] = {}
    nodes: List[GraphNode] = []
    edges: Set[Tuple[str, str]] = set()
    hooks = []

    def hook_fn(module: torch.nn.Module, inputs, outputs) -> None:
        module_name = name_map.get(module, module.__class__.__name__)
        if module_name == "":
            return
        call_counts[module_name] = call_counts.get(module_name, 0) + 1
        call_id = f"{module_name}:{call_counts[module_name]}"

        input_tensors = _extract_tensors(inputs)
        for tensor in input_tensors:
            source = tensor_producers.get(id(tensor))
            if source:
                edges.add((source, call_id))

        output_tensors = _extract_tensors(outputs)
        for tensor in output_tensors:
            tensor_producers[id(tensor)] = call_id

        nodes.append(
            GraphNode(
                id=call_id,
                label=module_name,
                type=_classify_module(module),
                shape=_shape_from_tensors(output_tensors),
                params=_param_count(module),
            )
        )

    for module, name in name_map.items():
        if name == "":
            continue
        hooks.append(module.register_forward_hook(hook_fn))

    try:
        with torch.no_grad():
            model(*example_inputs)
    finally:
        for hook in hooks:
            hook.remove()

    edge_list = [GraphEdge(source=source, target=target) for source, target in edges]
    return nodes, edge_list


def _extract_tensors(obj) -> List[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (list, tuple)):
        tensors: List[torch.Tensor] = []
        for item in obj:
            tensors.extend(_extract_tensors(item))
        return tensors
    if isinstance(obj, dict):
        tensors = []
        for value in obj.values():
            tensors.extend(_extract_tensors(value))
        return tensors
    return []


def _shape_from_tensors(tensors: List[torch.Tensor]) -> Optional[str]:
    if not tensors:
        return None
    return str(tuple(tensors[0].shape))


def _param_count(module: torch.nn.Module) -> int:
    return sum(param.numel() for param in module.parameters(recurse=False))


def _classify_module(module: torch.nn.Module) -> str:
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

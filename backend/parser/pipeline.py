from __future__ import annotations

from typing import Optional

import torch

from .fx_parser import parse as parse_fx
from .hook_parser import parse as parse_hooks
from .jit_parser import parse as parse_jit
from .schema import GraphMeta, GraphResponse
from ..utils.layout import assign_layout


def run_pipeline(
    model: torch.nn.Module,
    example_inputs: Optional[tuple],
) -> GraphResponse:
    is_script_module = isinstance(
        model, (torch.jit.ScriptModule, torch.jit.RecursiveScriptModule)
    )

    if is_script_module:
        parsers = [("jit", parse_jit)]
    else:
        parsers = [("fx", parse_fx)]
        if example_inputs:
            parsers.append(("jit", parse_jit))
            parsers.append(("hooks", parse_hooks))

    last_error: Optional[Exception] = None
    for tier_name, parser in parsers:
        try:
            nodes, edges = parser(model, example_inputs)
            nodes, depth = assign_layout(nodes, edges)
            total_params = sum(node.params for node in nodes)
            meta = GraphMeta(
                total_params=total_params,
                depth=depth,
                parser_tier_used=tier_name,
            )
            return GraphResponse(nodes=nodes, edges=edges, meta=meta)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"All parsers failed. Last error: {last_error}")

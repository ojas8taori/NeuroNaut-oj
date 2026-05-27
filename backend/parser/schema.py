from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    shape: Optional[str] = None
    params: int = 0
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None


class GraphEdge(BaseModel):
    source: str
    target: str


class GraphMeta(BaseModel):
    total_params: int
    depth: int
    parser_tier_used: str


class GraphResponse(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    meta: GraphMeta

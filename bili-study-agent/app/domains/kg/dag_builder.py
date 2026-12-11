"""Deterministic prerequisite DAG builder (T11).

Pure domain logic with zero database or LLM I/O:
- Deduplicates and sorts nodes and edges deterministically at entry.
- Respects `teacher_verified=True` edges (never deleted or downgraded;
  cycles consisting solely of locked edges fail closed with HTTP 409
  `KG_PREREQUISITE_CYCLE`).
- Breaks ordinary cycles deterministically via NetworkX SCC iteration.
- Applies conservative transitive reduction (`nx.transitive_reduction`)
  without touching `teacher_verified=True` edges.
- Computes deterministic `topo_levels`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Sequence

import networkx as nx

from app.common.error_codes import KG_PREREQUISITE_CYCLE
from app.common.exceptions import AppException
from app.domains.kg.graph import find_cycle

EdgeStatus = Literal[
    "active",
    "pruned_cycle",
    "redundant_transitive",
    "teacher_rejected",
]


@dataclass(frozen=True)
class KnowledgePointNode:
    """Canonical KnowledgePoint node participating in the prerequisite DAG."""

    kp_code: str
    name: str
    aliases: tuple[str, ...] = ()
    primary_video_id: int = 0
    primary_start_ms: int = 0
    primary_end_ms: int = 0


@dataclass(frozen=True)
class PrereqEdgeCandidate:
    """Directed prerequisite dependency `(from_kp_code -> to_kp_code)`."""

    from_kp_code: str
    to_kp_code: str
    weight: float
    llm_conf: float
    temporal_bonus: float = 0.0
    violates_temporal: bool = False
    teacher_verified: bool = False
    edge_status: EdgeStatus = "active"


@dataclass(frozen=True)
class DagBuildResult:
    """Deterministic clean DAG output."""

    nodes: tuple[KnowledgePointNode, ...]
    active_edges: tuple[PrereqEdgeCandidate, ...]
    pruned_edges: tuple[PrereqEdgeCandidate, ...]
    rejected_edges: tuple[PrereqEdgeCandidate, ...]
    topo_levels: dict[str, int]


class PrerequisiteCycleError(AppException):
    """Fail-closed error raised when `teacher_verified=True` edges form a cycle."""

    def __init__(self, cycle_path: Sequence[str], detail: str | None = None) -> None:
        self.cycle_path = list(cycle_path)
        cycle_text = " -> ".join(self.cycle_path)
        super().__init__(
            code=KG_PREREQUISITE_CYCLE,
            message=f"教师锁定的先修边构成环路，无法构建 DAG：{cycle_text}",
            detail=detail or cycle_text,
            http_status=409,
        )


def _edge_sort_key(edge: PrereqEdgeCandidate) -> tuple[str, str]:
    return (edge.from_kp_code, edge.to_kp_code)


def _prune_priority_key(edge: PrereqEdgeCandidate) -> tuple[int, float, str, str]:
    """Lower key is pruned first: violates_temporal -> lowest weight -> lexicographical."""
    return (
        0 if edge.violates_temporal else 1,
        round(float(edge.weight), 6),
        edge.from_kp_code,
        edge.to_kp_code,
    )


def _dedupe_nodes(nodes: Sequence[KnowledgePointNode]) -> tuple[KnowledgePointNode, ...]:
    by_code: dict[str, KnowledgePointNode] = {}
    for node in nodes:
        if node.kp_code not in by_code:
            by_code[node.kp_code] = node
    return tuple(by_code[k] for k in sorted(by_code))


def _dedupe_edges(
    edges: Sequence[PrereqEdgeCandidate],
) -> tuple[list[PrereqEdgeCandidate], list[PrereqEdgeCandidate]]:
    """Deduplicate edges deterministically and split out `teacher_rejected` edges."""
    by_pair: dict[tuple[str, str], PrereqEdgeCandidate] = {}
    for edge in edges:
        pair = (edge.from_kp_code, edge.to_kp_code)
        prev = by_pair.get(pair)
        if prev is None:
            by_pair[pair] = edge
            continue
        prev_rank = (
            1 if prev.edge_status == "teacher_rejected" else 0,
            1 if prev.teacher_verified else 0,
            round(float(prev.weight), 6),
        )
        cur_rank = (
            1 if edge.edge_status == "teacher_rejected" else 0,
            1 if edge.teacher_verified else 0,
            round(float(edge.weight), 6),
        )
        if cur_rank > prev_rank:
            by_pair[pair] = edge

    candidate_edges: list[PrereqEdgeCandidate] = []
    rejected_edges: list[PrereqEdgeCandidate] = []
    for pair in sorted(by_pair):
        edge = by_pair[pair]
        if edge.edge_status == "teacher_rejected":
            rejected_edges.append(edge)
        else:
            candidate_edges.append(replace(edge, edge_status="active"))
    return candidate_edges, rejected_edges


def _compute_topo_levels(
    node_codes: Sequence[str],
    active_edges: Sequence[PrereqEdgeCandidate],
) -> dict[str, int]:
    graph = nx.DiGraph()
    for code in sorted(node_codes):
        graph.add_node(code)
    for edge in sorted(active_edges, key=_edge_sort_key):
        graph.add_edge(edge.from_kp_code, edge.to_kp_code)

    levels: dict[str, int] = {code: 0 for code in sorted(node_codes)}
    for node in nx.lexicographical_topological_sort(graph):
        preds = list(graph.predecessors(node))
        if preds:
            levels[node] = max(levels[p] for p in preds) + 1
    return {code: levels[code] for code in sorted(levels)}


def _raise_if_locked_cycle(candidate_edges: Sequence[PrereqEdgeCandidate]) -> None:
    """Fail closed if teacher-verified edges alone already contain a cycle."""
    locked_pairs = sorted(
        (e.from_kp_code, e.to_kp_code)
        for e in candidate_edges
        if e.teacher_verified
    )
    if not locked_pairs:
        return
    cycle = find_cycle(locked_pairs)
    if cycle:
        raise PrerequisiteCycleError(cycle)


def build_clean_dag(
    nodes: Sequence[KnowledgePointNode],
    edges: Sequence[PrereqEdgeCandidate],
) -> DagBuildResult:
    """Build a deterministic acyclic prerequisite DAG from nodes and candidate edges."""
    sorted_nodes = _dedupe_nodes(nodes)
    known_codes = {n.kp_code for n in sorted_nodes}
    candidate_edges, rejected_edges = _dedupe_edges(edges)

    for edge in candidate_edges:
        known_codes.add(edge.from_kp_code)
        known_codes.add(edge.to_kp_code)

    _raise_if_locked_cycle(candidate_edges)

    edge_map: dict[tuple[str, str], PrereqEdgeCandidate] = {}
    pruned_edges: list[PrereqEdgeCandidate] = []
    graph = nx.DiGraph()
    for code in sorted(known_codes):
        graph.add_node(code)

    for edge in candidate_edges:
        if edge.from_kp_code == edge.to_kp_code:
            pruned_edges.append(replace(edge, edge_status="pruned_cycle"))
            continue
        pair = (edge.from_kp_code, edge.to_kp_code)
        edge_map[pair] = edge
        graph.add_edge(*pair)

    while True:
        non_trivial_sccs = sorted(
            (tuple(sorted(scc)) for scc in nx.strongly_connected_components(graph) if len(scc) > 1)
        )
        if not non_trivial_sccs:
            break
        for scc in non_trivial_sccs:
            scc_set = set(scc)
            scc_edges = [
                edge_map[(u, v)]
                for u, v in sorted(graph.edges())
                if u in scc_set and v in scc_set
            ]
            prunable_edges = [e for e in scc_edges if not e.teacher_verified]
            if not prunable_edges:
                locked_cycle = find_cycle([(e.from_kp_code, e.to_kp_code) for e in scc_edges])
                raise PrerequisiteCycleError(locked_cycle or [scc[0], scc[0]])
            victim = min(prunable_edges, key=_prune_priority_key)
            graph.remove_edge(victim.from_kp_code, victim.to_kp_code)
            edge_map.pop((victim.from_kp_code, victim.to_kp_code), None)
            pruned_edges.append(replace(victim, edge_status="pruned_cycle"))

    # Conservative transitive reduction on the acyclic DAG:
    # mark auto-generated transitive shortcuts as `redundant_transitive`,
    # while never deleting or downgrading `teacher_verified=True` edges.
    reduced_edges = set(nx.transitive_reduction(graph).edges())
    for pair in sorted(list(edge_map)):
        if pair in reduced_edges:
            continue
        edge = edge_map[pair]
        if edge.teacher_verified:
            continue
        edge_map.pop(pair, None)
        graph.remove_edge(*pair)
        pruned_edges.append(replace(edge, edge_status="redundant_transitive"))

    active_edges = tuple(sorted(edge_map.values(), key=_edge_sort_key))
    topo_levels = _compute_topo_levels(sorted(known_codes), active_edges)
    return DagBuildResult(
        nodes=sorted_nodes,
        active_edges=active_edges,
        pruned_edges=tuple(sorted(pruned_edges, key=_edge_sort_key)),
        rejected_edges=tuple(sorted(rejected_edges, key=_edge_sort_key)),
        topo_levels=topo_levels,
    )

"""MP-MRP deterministic shortest micro-lesson remediation path planner (T13).

Pure domain logic with zero database or Neo4j I/O:
1. Mastery Frontier Pruning: reverse BFS from `target_kp_code`, halting whenever
   an upstream prerequisite has `P_eff >= 0.75` and recording it in
   `skipped_mastered_kps`.
2. Weighted Dijkstra Budget Selection: when merged weak clips exceed `600s`,
   computes node costs `duration_sec / (0.3 + deficit)` on the weak induced
   subgraph and selects the minimum-cost root-to-target critical chain fitting
   strictly within `600_000ms` (truncating only if the target clip alone exceeds
   the budget).
3. Adjacent Clip Merging: merges weak clips sharing the exact same `video_id`
   with gap `<= 15_000ms` (never merging across distinct videos), returning
   clips in deterministic `(topo_level, lesson_order, start_ms, kp_code)` order.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import time
from typing import Any, Mapping, Sequence

from .bkt_tracker import DEFAULT_P_INIT
from .schemas import (
    MASTERY_THRESHOLD,
    MERGE_GAP_MS,
    REMEDIATION_BUDGET_SEC,
    RemediationClip,
    RemediationPathResult,
    RemediationSource,
)


@dataclass(frozen=True)
class _NodeInfo:
    kp_code: str
    name: str
    video_id: int
    start_ms: int
    end_ms: int
    topo_level: int
    lesson_order: int

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def duration_sec(self) -> float:
        return self.duration_ms / 1000.0


def _normalize_node(
    raw: Mapping[str, Any],
    lesson_orders: Mapping[int, int] | None,
) -> _NodeInfo:
    code = str(raw["kp_code"]).strip()
    video_id = int(raw.get("primary_video_id") or 0)
    start_ms = max(0, int(raw.get("primary_start_ms") or 0))
    raw_end = int(raw.get("primary_end_ms") or start_ms)
    end_ms = max(start_ms, raw_end)
    topo_level = int(raw.get("topo_level") or 0)
    order = int(lesson_orders.get(video_id, video_id)) if lesson_orders else video_id
    return _NodeInfo(
        kp_code=code,
        name=str(raw.get("name") or code),
        video_id=video_id,
        start_ms=start_ms,
        end_ms=end_ms,
        topo_level=topo_level,
        lesson_order=order,
    )


def _node_sort_key(node: _NodeInfo) -> tuple[int, int, int, str]:
    return (node.topo_level, node.lesson_order, node.start_ms, node.kp_code)


def _node_weight(node: _NodeInfo, p_eff: float, threshold: float) -> float:
    deficit = max(0.0, threshold - p_eff)
    return max(0.001, node.duration_sec) / (0.3 + deficit)


def _merge_nodes_into_clips(
    nodes: Sequence[_NodeInfo],
    p_eff_map: Mapping[str, float],
    *,
    merge_gap_ms: int,
    budget_ms: int,
) -> tuple[list[RemediationClip], int]:
    """Merge consecutive topologically-ordered same-video intervals within `merge_gap_ms`."""
    if not nodes:
        return [], 0

    ordered_nodes = sorted(nodes, key=_node_sort_key)
    groups: list[list[_NodeInfo]] = []
    cur_group: list[_NodeInfo] = [ordered_nodes[0]]
    cur_start = ordered_nodes[0].start_ms
    cur_end = ordered_nodes[0].end_ms

    for node in ordered_nodes[1:]:
        prev_vid = cur_group[-1].video_id
        # Merge only consecutive topological runs sharing the same video_id > 0
        # so intermediate clips on another video never have prerequisite order inverted.
        gap_ms = max(0, node.start_ms - cur_end, cur_start - node.end_ms)
        if node.video_id > 0 and node.video_id == prev_vid and gap_ms <= merge_gap_ms:
            cur_group.append(node)
            cur_start = min(cur_start, node.start_ms)
            cur_end = max(cur_end, node.end_ms)
        else:
            groups.append(cur_group)
            cur_group = [node]
            cur_start = node.start_ms
            cur_end = node.end_ms
    groups.append(cur_group)

    clips: list[RemediationClip] = []
    for group in groups:
        ordered = sorted(group, key=_node_sort_key)
        start_ms = min(n.start_ms for n in ordered)
        end_ms = max(n.end_ms for n in ordered)
        truncated = False
        if len(groups) == 1 and len(ordered) == 1 and (end_ms - start_ms) > budget_ms:
            end_ms = start_ms + budget_ms
            truncated = True
        duration_ms = max(0, end_ms - start_ms)
        clips.append(
            RemediationClip(
                video_id=ordered[0].video_id,
                start_ms=start_ms,
                end_ms=end_ms,
                duration_sec=round(duration_ms / 1000.0, 3),
                kp_codes=[n.kp_code for n in ordered],
                names=[n.name for n in ordered],
                topo_level=min(n.topo_level for n in ordered),
                lesson_order=min(n.lesson_order for n in ordered),
                p_effective_min=round(min(p_eff_map[n.kp_code] for n in ordered), 6),
                merged_count=len(ordered),
                truncated_to_budget=truncated,
            )
        )

    clips.sort(key=lambda c: (c.topo_level, c.lesson_order, c.start_ms, c.kp_codes[0]))
    total_ms = sum(max(0, c.end_ms - c.start_ms) for c in clips)
    return clips, total_ms


def _select_budget_chain(
    target_code: str,
    weak_nodes: dict[str, _NodeInfo],
    weak_incoming: dict[str, list[str]],
    p_eff_map: dict[str, float],
    *,
    threshold: float,
    budget_ms: int,
    merge_gap_ms: int,
) -> list[_NodeInfo]:
    """Run reverse weighted Dijkstra from target to extract the best <= budget_ms critical chain."""
    dist: dict[str, float] = {
        target_code: _node_weight(weak_nodes[target_code], p_eff_map[target_code], threshold)
    }
    # next_toward_target[u] = v means edge u -> v lies on the shortest path from u to target
    next_toward_target: dict[str, str] = {}
    heap: list[tuple[float, str]] = [(dist[target_code], target_code)]
    settled: set[str] = set()

    while heap:
        cur_cost, cur = heapq.heappop(heap)
        if cur in settled:
            continue
        settled.add(cur)
        for prev in weak_incoming.get(cur, ()):
            cand_cost = cur_cost + _node_weight(weak_nodes[prev], p_eff_map[prev], threshold)
            if cand_cost < dist.get(prev, float("inf")) - 1e-12:
                dist[prev] = cand_cost
                next_toward_target[prev] = cur
                heapq.heappush(heap, (cand_cost, prev))

    roots = [code for code in weak_nodes if code in dist and not weak_incoming.get(code)]
    if not roots:
        roots = sorted(dist, key=lambda c: _node_sort_key(weak_nodes[c]))

    def _reconstruct_root_to_target(root: str) -> list[str]:
        chain: list[str] = []
        cur: str | None = root
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            if cur == target_code:
                break
            cur = next_toward_target.get(cur)
        return chain

    roots.sort(
        key=lambda c: (
            dist[c],
            -max(0.0, threshold - p_eff_map[c]),
            weak_nodes[c].topo_level,
            c,
        )
    )

    candidate_chains = [_reconstruct_root_to_target(r) for r in roots]
    for chain in candidate_chains:
        chain_nodes = [weak_nodes[c] for c in chain]
        _, total_ms = _merge_nodes_into_clips(
            chain_nodes, p_eff_map, merge_gap_ms=merge_gap_ms, budget_ms=budget_ms
        )
        if total_ms <= budget_ms:
            return chain_nodes

    # No full root-to-target chain fits; retain a connected suffix ending at target.
    best_chain = candidate_chains[0] if candidate_chains else [target_code]
    kept: list[_NodeInfo] = [weak_nodes[target_code]]
    for code in reversed(best_chain[:-1]):
        trial = [weak_nodes[code], *kept]
        _, trial_ms = _merge_nodes_into_clips(
            trial, p_eff_map, merge_gap_ms=merge_gap_ms, budget_ms=budget_ms
        )
        if trial_ms <= budget_ms:
            kept = trial
        else:
            break
    return kept


def compute_remediation_path(
    subgraph: Mapping[str, Any],
    effective_masteries: Mapping[str, float],
    *,
    lesson_orders: Mapping[int, int] | None = None,
    mastery_threshold: float = MASTERY_THRESHOLD,
    budget_sec: float = REMEDIATION_BUDGET_SEC,
    merge_gap_ms: int = MERGE_GAP_MS,
) -> RemediationPathResult:
    """Compute a deterministic bounded RemediationPath from an upstream subgraph."""
    started = time.perf_counter()
    series_id = int(subgraph.get("series_id") or 0)
    target_kp_code = str(subgraph.get("target_kp_code") or "").strip()
    raw_source = str(subgraph.get("source") or "mysql_fallback")
    source: RemediationSource = (
        raw_source if raw_source in ("neo4j", "mysql_fallback", "empty") else "mysql_fallback"
    )
    degraded_reason = subgraph.get("degraded_reason")
    budget_ms = max(0, int(round(float(budget_sec) * 1000.0)))

    target_raw = subgraph.get("target")
    if not target_raw:
        return RemediationPathResult(
            series_id=series_id,
            target_kp_code=target_kp_code,
            source="empty",
            degraded_reason=degraded_reason or "target_kp_not_found",
            mastery_threshold=mastery_threshold,
            budget_sec=budget_sec,
            budget_applied=False,
            total_duration_sec=0.0,
            clips=[],
            selected_kps=[],
            skipped_mastered_kps=[],
            dropped_budget_kps=[],
            compute_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )

    nodes_by_code: dict[str, _NodeInfo] = {}
    target_node = _normalize_node(target_raw, lesson_orders)
    target_code = target_node.kp_code
    nodes_by_code[target_code] = target_node
    for anc in subgraph.get("ancestors") or ():
        info = _normalize_node(anc, lesson_orders)
        nodes_by_code.setdefault(info.kp_code, info)

    incoming: dict[str, list[str]] = {}
    for edge in subgraph.get("edges") or ():
        if str(edge.get("edge_status") or "active") != "active":
            continue
        src = str(edge["from_kp_code"]).strip()
        dst = str(edge["to_kp_code"]).strip()
        if src == dst or src not in nodes_by_code or dst not in nodes_by_code:
            continue
        incoming.setdefault(dst, []).append(src)
    for dst in incoming:
        incoming[dst] = sorted(set(incoming[dst]))

    p_eff_map: dict[str, float] = {
        code: float(effective_masteries.get(code, DEFAULT_P_INIT))
        for code in nodes_by_code
    }

    # 1. Mastery Frontier Pruning: reverse BFS from failed target
    weak_nodes: dict[str, _NodeInfo] = {target_code: target_node}
    skipped_mastered: set[str] = set()
    queue: deque[str] = deque([target_code])
    while queue:
        cur = queue.popleft()
        for prev in incoming.get(cur, ()):
            if prev in weak_nodes or prev in skipped_mastered:
                continue
            if p_eff_map[prev] >= mastery_threshold:
                # Frontier hit: stop expanding deeper ancestors behind mastered node
                skipped_mastered.add(prev)
                continue
            weak_nodes[prev] = nodes_by_code[prev]
            queue.append(prev)

    weak_incoming: dict[str, list[str]] = {
        dst: [src for src in incoming.get(dst, ()) if src in weak_nodes]
        for dst in weak_nodes
    }

    # 2. Try merging all weak nodes first (checks merged duration, guarding merge overflow)
    all_weak_list = sorted(weak_nodes.values(), key=_node_sort_key)
    clips, total_ms = _merge_nodes_into_clips(
        all_weak_list, p_eff_map, merge_gap_ms=merge_gap_ms, budget_ms=budget_ms
    )
    budget_applied = False
    selected_nodes = all_weak_list

    if total_ms > budget_ms:
        budget_applied = True
        selected_nodes = _select_budget_chain(
            target_code,
            weak_nodes,
            weak_incoming,
            p_eff_map,
            threshold=mastery_threshold,
            budget_ms=budget_ms,
            merge_gap_ms=merge_gap_ms,
        )
        selected_nodes.sort(key=_node_sort_key)
        clips, total_ms = _merge_nodes_into_clips(
            selected_nodes, p_eff_map, merge_gap_ms=merge_gap_ms, budget_ms=budget_ms
        )
    elif any(c.truncated_to_budget for c in clips):
        budget_applied = True

    selected_set = {n.kp_code for n in selected_nodes}
    dropped_budget_kps = sorted(code for code in weak_nodes if code not in selected_set)
    skipped_mastered_kps = sorted(
        skipped_mastered, key=lambda c: _node_sort_key(nodes_by_code[c])
    )
    selected_kps = [n.kp_code for n in selected_nodes]

    return RemediationPathResult(
        series_id=series_id,
        target_kp_code=target_code,
        source=source,
        degraded_reason=degraded_reason,
        mastery_threshold=mastery_threshold,
        budget_sec=budget_sec,
        budget_applied=budget_applied,
        total_duration_sec=round(total_ms / 1000.0, 3),
        clips=clips,
        selected_kps=selected_kps,
        skipped_mastered_kps=skipped_mastered_kps,
        dropped_budget_kps=dropped_budget_kps,
        compute_ms=round((time.perf_counter() - started) * 1000.0, 3),
    )

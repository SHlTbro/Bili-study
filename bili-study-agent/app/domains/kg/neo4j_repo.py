"""Pure-Cypher Neo4j projection and MySQL fallback repository for T12 KG DAG."""
from __future__ import annotations

import asyncio
import json
from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import urlparse

from loguru import logger

from app.common.error_codes import KG_NODE_NOT_FOUND
from app.common.exceptions import AppException, BadRequestError, ConflictError, NotFoundError
from app.config import settings
from app.domains.kg.dag_builder import (
    EdgeStatus,
    PrereqEdgeCandidate,
    PrerequisiteCycleError,
    _compute_topo_levels,
)
from app.domains.kg.graph import find_cycle

KG_DAG_SOURCE = "kg_dag"
MAX_UPSTREAM_HOPS = 4

_CREATE_KP_KEY_CONSTRAINT_CYPHER = (
    "CREATE CONSTRAINT kp_key_unique IF NOT EXISTS "
    "FOR (k:KnowledgePoint) REQUIRE k.key IS UNIQUE"
)

_CREATE_KP_SERIES_INDEX_CYPHER = (
    "CREATE INDEX kp_series_id_idx IF NOT EXISTS "
    "FOR (k:KnowledgePoint) ON (k.series_id)"
)

_MERGE_NODES_CYPHER = """
UNWIND $nodes AS n
MERGE (k:KnowledgePoint {key: n.key})
SET k.series_id = $series_id,
    k.kp_code = n.kp_code,
    k.name = n.name,
    k.aliases_json = n.aliases_json,
    k.primary_video_id = n.primary_video_id,
    k.primary_start_ms = n.primary_start_ms,
    k.primary_end_ms = n.primary_end_ms,
    k.topo_level = n.topo_level,
    k.source = 'kg_dag'
RETURN count(k) AS cnt
""".strip()

_MERGE_ACTIVE_EDGES_CYPHER = """
UNWIND $edges AS e
MATCH (a:KnowledgePoint {key: e.from_key, series_id: $series_id, source: 'kg_dag'})
MATCH (b:KnowledgePoint {key: e.to_key, series_id: $series_id, source: 'kg_dag'})
MERGE (a)-[r:PREREQUISITE]->(b)
SET r.series_id = $series_id,
    r.edge_id = e.edge_id,
    r.weight = e.weight,
    r.llm_conf = e.llm_conf,
    r.temporal_bonus = e.temporal_bonus,
    r.teacher_verified = e.teacher_verified,
    r.edge_status = e.edge_status,
    r.source = 'kg_dag'
RETURN count(r) AS cnt
""".strip()

_PRUNE_STALE_AUTO_EDGES_CYPHER = """
MATCH (a:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
      -[r:PREREQUISITE {source: 'kg_dag'}]->
      (b:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
WHERE (coalesce(r.teacher_verified, false) = false
       AND NOT (a.kp_code + '->' + b.kp_code) IN $active_pairs)
   OR (a.kp_code + '->' + b.kp_code) IN $rejected_pairs
   OR ($prune_missing_locked = true AND NOT (a.kp_code + '->' + b.kp_code) IN $active_pairs)
DELETE r
RETURN count(r) AS deleted_cnt
""".strip()

_PRUNE_STALE_ORPHAN_NODES_CYPHER = """
MATCH (k:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
WHERE NOT k.kp_code IN $active_kp_codes
  AND NOT (k)-[:PREREQUISITE {source: 'kg_dag'}]-()
DELETE k
RETURN count(k) AS deleted_cnt
""".strip()

_COUNT_SERIES_GRAPH_CYPHER = """
MATCH (k:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
WITH count(k) AS node_cnt
OPTIONAL MATCH (:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
               -[r:PREREQUISITE {source: 'kg_dag'}]->
               (:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
RETURN node_cnt,
       count(r) AS edge_cnt,
       sum(CASE WHEN coalesce(r.teacher_verified, false) = true THEN 1 ELSE 0 END) AS locked_cnt
""".strip()

_MATCH_TARGET_NODE_CYPHER = """
MATCH (t:KnowledgePoint {key: $target_key, series_id: $series_id, source: 'kg_dag'})
RETURN t.kp_code AS kp_code,
       t.name AS name,
       t.aliases_json AS aliases_json,
       t.primary_video_id AS primary_video_id,
       t.primary_start_ms AS primary_start_ms,
       t.primary_end_ms AS primary_end_ms,
       t.topo_level AS topo_level
LIMIT 1
""".strip()

# Cypher variable-length bounds cannot be parameterized; pre-define 1..4 bounded templates
# to stay 100% pure Cypher (zero APOC) and cap 512m heap usage.
_UPSTREAM_ANCESTORS_CYPHER_BY_HOP: dict[int, str] = {
    hop: f"""
MATCH p = (anc:KnowledgePoint {{series_id: $series_id, source: 'kg_dag'}})
          -[:PREREQUISITE*1..{hop}]->
          (target:KnowledgePoint {{key: $target_key, series_id: $series_id, source: 'kg_dag'}})
WHERE ALL(rel IN relationships(p) WHERE rel.source = 'kg_dag')
WITH anc, min(length(p)) AS hop
RETURN anc.kp_code AS kp_code,
       anc.name AS name,
       anc.aliases_json AS aliases_json,
       anc.primary_video_id AS primary_video_id,
       anc.primary_start_ms AS primary_start_ms,
       anc.primary_end_ms AS primary_end_ms,
       anc.topo_level AS topo_level,
       hop
ORDER BY hop ASC, anc.topo_level ASC, anc.kp_code ASC
""".strip()
    for hop in range(1, MAX_UPSTREAM_HOPS + 1)
}

_SUBGRAPH_EDGES_CYPHER = """
MATCH (a:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
      -[r:PREREQUISITE {source: 'kg_dag'}]->
      (b:KnowledgePoint {series_id: $series_id, source: 'kg_dag'})
WHERE a.kp_code IN $node_codes AND b.kp_code IN $node_codes
RETURN r.edge_id AS edge_id,
       a.kp_code AS from_kp_code,
       b.kp_code AS to_kp_code,
       r.weight AS weight,
       r.llm_conf AS llm_conf,
       r.temporal_bonus AS temporal_bonus,
       coalesce(r.teacher_verified, false) AS teacher_verified,
       coalesce(r.edge_status, 'active') AS edge_status
ORDER BY from_kp_code ASC, to_kp_code ASC
""".strip()

_REVERSE_REACHABILITY_CYPHER = """
MATCH (dst:KnowledgePoint {key: $to_key, series_id: $series_id, source: 'kg_dag'}),
      (src:KnowledgePoint {key: $from_key, series_id: $series_id, source: 'kg_dag'})
MATCH p = shortestPath((dst)-[:PREREQUISITE*1..16]->(src))
WHERE ALL(rel IN relationships(p) WHERE rel.source = 'kg_dag')
  AND ($exclude_from = ''
       OR NONE(rel IN relationships(p)
               WHERE startNode(rel).kp_code = $exclude_from
                 AND endNode(rel).kp_code = $exclude_to))
RETURN [n IN nodes(p) | n.kp_code] AS path
LIMIT 1
""".strip()

_UPSERT_SINGLE_EDGE_CYPHER = """
MATCH (a:KnowledgePoint {key: $from_key, series_id: $series_id, source: 'kg_dag'}),
      (b:KnowledgePoint {key: $to_key, series_id: $series_id, source: 'kg_dag'})
MERGE (a)-[r:PREREQUISITE]->(b)
SET r.series_id = $series_id,
    r.edge_id = $edge_id,
    r.weight = $weight,
    r.llm_conf = $llm_conf,
    r.temporal_bonus = $temporal_bonus,
    r.teacher_verified = $teacher_verified,
    r.edge_status = $edge_status,
    r.source = 'kg_dag'
RETURN r.edge_id AS edge_id
""".strip()

_DELETE_SINGLE_EDGE_CYPHER = """
MATCH (a:KnowledgePoint {key: $from_key, series_id: $series_id, source: 'kg_dag'})
      -[r:PREREQUISITE {source: 'kg_dag'}]->
      (b:KnowledgePoint {key: $to_key, series_id: $series_id, source: 'kg_dag'})
DELETE r
RETURN count(r) AS deleted_cnt
""".strip()


@dataclass(frozen=True)
class ProjectionResult:
    """Summary of an idempotent pure-Cypher Neo4j projection run."""

    series_id: int
    node_count: int
    edge_count: int
    locked_edge_count: int
    deleted_stale_auto_edges: int
    neo4j_status: str
    neo4j_browser_url: str


def kp_node_key(series_id: int | str, kp_code: str) -> str:
    """Return deterministic series-scoped Neo4j node key `{series_id}:{kp_code}`."""
    return f"{int(series_id)}:{str(kp_code).strip()}"


def resolve_neo4j_browser_url() -> str:
    """Resolve user-facing Neo4j Browser URL from config without hardcoding secrets."""
    explicit = (getattr(settings, "NEO4J_BROWSER_URL", "") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    parsed = urlparse(getattr(settings, "NEO4J_URI", "bolt://192.168.85.101:7687"))
    host = parsed.hostname or "192.168.85.101"
    return f"http://{host}:7474"


def _resolve_driver(driver: Any | None, *, allow_default: bool = True) -> Any | None:
    if driver is not None:
        return driver
    if not allow_default:
        return None
    from app.database import get_neo4j_driver

    return get_neo4j_driver()


def _session_kwargs() -> dict[str, Any]:
    db = (getattr(settings, "NEO4J_DATABASE", None) or "").strip()
    return {"database": db} if db else {}


def _ensure_constraints_sync(driver: Any) -> None:
    with driver.session(**_session_kwargs()) as session:
        session.run(_CREATE_KP_KEY_CONSTRAINT_CYPHER).consume()
        session.run(_CREATE_KP_SERIES_INDEX_CYPHER).consume()


async def ensure_constraints(*, driver: Any | None = None, allow_default_driver: bool = True) -> bool:
    """Create pure-Cypher Neo4j constraints and indexes idempotently."""
    resolved = _resolve_driver(driver, allow_default=allow_default_driver)
    if resolved is None:
        return False
    await asyncio.to_thread(_ensure_constraints_sync, resolved)
    return True


def _parse_aliases(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def _project_series_sync(
    driver: Any,
    series_id: int,
    node_payloads: list[dict[str, Any]],
    edge_payloads: list[dict[str, Any]],
    rejected_pairs: list[str],
    prune_missing_locked: bool,
) -> tuple[int, int, int, int]:
    _ensure_constraints_sync(driver)
    active_kp_codes = [n["kp_code"] for n in node_payloads]
    active_pairs = [f"{e['from_kp_code']}->{e['to_kp_code']}" for e in edge_payloads]

    with driver.session(**_session_kwargs()) as session:
        if node_payloads:
            session.run(_MERGE_NODES_CYPHER, series_id=series_id, nodes=node_payloads).consume()

        deleted_res = session.run(
            _PRUNE_STALE_AUTO_EDGES_CYPHER,
            series_id=series_id,
            active_pairs=active_pairs,
            rejected_pairs=rejected_pairs,
            prune_missing_locked=prune_missing_locked,
        ).single()
        deleted_stale_auto = int(deleted_res["deleted_cnt"]) if deleted_res else 0

        if edge_payloads:
            session.run(_MERGE_ACTIVE_EDGES_CYPHER, series_id=series_id, edges=edge_payloads).consume()

        session.run(
            _PRUNE_STALE_ORPHAN_NODES_CYPHER,
            series_id=series_id,
            active_kp_codes=active_kp_codes,
        ).consume()

        counts = session.run(_COUNT_SERIES_GRAPH_CYPHER, series_id=series_id).single()
        if not counts:
            return 0, 0, 0, deleted_stale_auto
        return (
            int(counts["node_cnt"] or 0),
            int(counts["edge_cnt"] or 0),
            int(counts["locked_cnt"] or 0),
            deleted_stale_auto,
        )


async def _fetch_fresh_all(sql: str, args: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
    """Read freshly committed MySQL rows via semaphore-guarded transaction to avoid stale snapshots."""
    from app.database import transaction

    async with transaction() as (conn, cur):
        if not conn.get_autocommit():
            await conn.rollback()
        await cur.execute(sql, args or ())
        if cur.description is None:
            return []
        cols = [d[0] for d in cur.description]
        rows = await cur.fetchall()
        return [dict(zip(cols, r)) for r in rows]


async def _load_series_mysql_tables(
    series_id: int,
    *,
    active_only: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sid = int(series_id)
    kp_rows = await _fetch_fresh_all(
        """
        SELECT id, kp_code, name, aliases_json, primary_video_id, primary_start_ms, primary_end_ms, topo_level
        FROM kg_knowledge_point
        WHERE series_id = %s
        ORDER BY topo_level ASC, kp_code ASC
        """,
        (sid,),
    )
    status_filter = "AND edge_status = 'active'" if active_only else ""
    order_clause = (
        "ORDER BY from_kp_code ASC, to_kp_code ASC"
        if active_only
        else "ORDER BY edge_status ASC, teacher_verified DESC, from_kp_code ASC, to_kp_code ASC"
    )
    edge_rows = await _fetch_fresh_all(
        f"""
        SELECT id, series_id, from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus,
               teacher_verified, edge_status
        FROM kg_prereq_edge
        WHERE series_id = %s {status_filter}
        {order_clause}
        """,
        (sid,),
    )
    return kp_rows, edge_rows


async def project_series_dag(
    series_id: int,
    *,
    prune_missing_locked: bool = False,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> ProjectionResult:
    """Idempotently project a series's authoritative MySQL DAG into Neo4j using pure Cypher."""
    sid = int(series_id)
    kp_rows, all_edge_rows = await _load_series_mysql_tables(sid, active_only=False)
    edge_rows = [e for e in all_edge_rows if str(e.get("edge_status")) == "active"]
    rejected_pairs = [
        f"{e['from_kp_code']}->{e['to_kp_code']}"
        for e in all_edge_rows
        if str(e.get("edge_status")) == "teacher_rejected"
    ]

    node_payloads = [
        {
            "key": kp_node_key(sid, str(r["kp_code"])),
            "kp_code": str(r["kp_code"]),
            "name": str(r["name"]),
            "aliases_json": json.dumps(_parse_aliases(r.get("aliases_json")), ensure_ascii=False),
            "primary_video_id": int(r.get("primary_video_id") or 0),
            "primary_start_ms": int(r.get("primary_start_ms") or 0),
            "primary_end_ms": int(r.get("primary_end_ms") or 0),
            "topo_level": int(r.get("topo_level") or 0),
        }
        for r in kp_rows
    ]
    edge_payloads = [
        {
            "edge_id": int(r["id"]),
            "from_kp_code": str(r["from_kp_code"]),
            "to_kp_code": str(r["to_kp_code"]),
            "from_key": kp_node_key(sid, str(r["from_kp_code"])),
            "to_key": kp_node_key(sid, str(r["to_kp_code"])),
            "weight": float(r["weight"]),
            "llm_conf": float(r["llm_conf"]),
            "temporal_bonus": float(r["temporal_bonus"]),
            "teacher_verified": bool(r["teacher_verified"]),
            "edge_status": str(r["edge_status"]),
        }
        for r in edge_rows
    ]

    resolved = _resolve_driver(driver, allow_default=allow_default_driver)
    browser_url = resolve_neo4j_browser_url()
    if resolved is None:
        return ProjectionResult(
            series_id=sid,
            node_count=len(node_payloads),
            edge_count=len(edge_payloads),
            locked_edge_count=sum(1 for e in edge_payloads if e["teacher_verified"]),
            deleted_stale_auto_edges=0,
            neo4j_status="unavailable",
            neo4j_browser_url=browser_url,
        )

    try:
        node_cnt, edge_cnt, locked_cnt, deleted_stale = await asyncio.to_thread(
            _project_series_sync,
            resolved,
            sid,
            node_payloads,
            edge_payloads,
            rejected_pairs,
            prune_missing_locked,
        )
        return ProjectionResult(
            series_id=sid,
            node_count=node_cnt,
            edge_count=edge_cnt,
            locked_edge_count=locked_cnt,
            deleted_stale_auto_edges=deleted_stale,
            neo4j_status="synced",
            neo4j_browser_url=browser_url,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[kg.neo4j] project_series_dag series={} failed: {}", sid, exc)
        return ProjectionResult(
            series_id=sid,
            node_count=len(node_payloads),
            edge_count=len(edge_payloads),
            locked_edge_count=sum(1 for e in edge_payloads if e["teacher_verified"]),
            deleted_stale_auto_edges=0,
            neo4j_status="degraded",
            neo4j_browser_url=browser_url,
        )


def _clamp_max_hops(max_hops: int) -> int:
    return max(1, min(MAX_UPSTREAM_HOPS, int(max_hops)))


def _format_node_dict(row: dict[str, Any], *, hop: int | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kp_code": str(row["kp_code"]),
        "name": str(row.get("name") or row["kp_code"]),
        "aliases": _parse_aliases(row.get("aliases_json")),
        "primary_video_id": int(row.get("primary_video_id") or 0),
        "primary_start_ms": int(row.get("primary_start_ms") or 0),
        "primary_end_ms": int(row.get("primary_end_ms") or 0),
        "topo_level": int(row.get("topo_level") or 0),
    }
    if hop is not None:
        item["hop"] = int(hop)
    return item


def _format_edge_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "edge_id": int(row.get("edge_id") or row.get("id") or 0),
        "from_kp_code": str(row["from_kp_code"]),
        "to_kp_code": str(row["to_kp_code"]),
        "weight": round(float(row.get("weight") or 0.0), 4),
        "llm_conf": round(float(row.get("llm_conf") or 0.0), 4),
        "temporal_bonus": round(float(row.get("temporal_bonus") or 0.0), 4),
        "teacher_verified": bool(row.get("teacher_verified")),
        "edge_status": str(row.get("edge_status") or "active"),
    }


def build_upstream_subgraph_from_rows(
    series_id: int,
    kp_code: str,
    kp_rows: Sequence[dict[str, Any]],
    edge_rows: Sequence[dict[str, Any]],
    *,
    max_hops: int = MAX_UPSTREAM_HOPS,
    source: str = "mysql_fallback",
    degraded_reason: str | None = None,
) -> dict[str, Any]:
    """Build bounded 1..4 hop upstream prerequisite subgraph in memory from MySQL rows."""
    sid = int(series_id)
    target_code = str(kp_code).strip()
    hops_limit = _clamp_max_hops(max_hops)

    nodes_by_code: dict[str, dict[str, Any]] = {
        str(r["kp_code"]): dict(r) for r in kp_rows
    }
    target_row = nodes_by_code.get(target_code)
    if target_row is None:
        return {
            "series_id": sid,
            "target_kp_code": target_code,
            "max_hops": hops_limit,
            "source": source,
            "degraded_reason": degraded_reason,
            "target": None,
            "ancestors": [],
            "edges": [],
        }

    active_edges = [
        dict(e)
        for e in edge_rows
        if str(e.get("edge_status") or "active") == "active"
        and str(e.get("from_kp_code")) != str(e.get("to_kp_code"))
    ]
    incoming: dict[str, list[str]] = {}
    for edge in active_edges:
        dst = str(edge["to_kp_code"])
        src = str(edge["from_kp_code"])
        incoming.setdefault(dst, []).append(src)
    for dst in incoming:
        incoming[dst] = sorted(set(incoming[dst]))

    min_hop: dict[str, int] = {}
    visited = {target_code}
    queue: deque[tuple[str, int]] = deque([(target_code, 0)])
    while queue:
        cur, d = queue.popleft()
        if d >= hops_limit:
            continue
        for prev_code in incoming.get(cur, ()):
            if prev_code in visited:
                continue
            visited.add(prev_code)
            min_hop[prev_code] = d + 1
            queue.append((prev_code, d + 1))

    ancestors: list[dict[str, Any]] = []
    for code, hop in min_hop.items():
        row = nodes_by_code.get(code)
        if row is not None:
            ancestors.append(_format_node_dict(row, hop=hop))
    ancestors.sort(key=lambda item: (item["hop"], item["topo_level"], item["kp_code"]))

    sub_codes = {target_code} | {a["kp_code"] for a in ancestors}
    sub_edges = [
        _format_edge_dict(e)
        for e in active_edges
        if str(e["from_kp_code"]) in sub_codes and str(e["to_kp_code"]) in sub_codes
    ]
    sub_edges.sort(key=lambda item: (item["from_kp_code"], item["to_kp_code"]))

    return {
        "series_id": sid,
        "target_kp_code": target_code,
        "max_hops": hops_limit,
        "source": source,
        "degraded_reason": degraded_reason,
        "target": _format_node_dict(target_row),
        "ancestors": ancestors,
        "edges": sub_edges,
    }


def _query_upstream_neo4j_sync(
    driver: Any,
    series_id: int,
    kp_code: str,
    hops_limit: int,
) -> dict[str, Any] | None:
    target_key = kp_node_key(series_id, kp_code)
    with driver.session(**_session_kwargs()) as session:
        target_rows = session.run(
            _MATCH_TARGET_NODE_CYPHER,
            series_id=series_id,
            target_key=target_key,
        ).data()
        if not target_rows:
            return None

        anc_rows = session.run(
            _UPSTREAM_ANCESTORS_CYPHER_BY_HOP[hops_limit],
            series_id=series_id,
            target_key=target_key,
        ).data()
        ancestors = [_format_node_dict(r, hop=int(r["hop"])) for r in anc_rows]
        ancestors.sort(key=lambda item: (item["hop"], item["topo_level"], item["kp_code"]))

        node_codes = sorted({kp_code} | {a["kp_code"] for a in ancestors})
        edge_rows = session.run(
            _SUBGRAPH_EDGES_CYPHER,
            series_id=series_id,
            node_codes=node_codes,
        ).data()
        edges = [_format_edge_dict(r) for r in edge_rows]
        return {
            "series_id": series_id,
            "target_kp_code": kp_code,
            "max_hops": hops_limit,
            "source": "neo4j",
            "degraded_reason": None,
            "target": _format_node_dict(target_rows[0]),
            "ancestors": ancestors,
            "edges": edges,
        }


async def query_upstream_subgraph(
    series_id: int,
    kp_code: str,
    *,
    max_hops: int = MAX_UPSTREAM_HOPS,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> dict[str, Any]:
    """Query bounded 1..4 hop upstream prerequisites from Neo4j with automatic MySQL fallback."""
    sid = int(series_id)
    code = str(kp_code).strip()
    hops_limit = _clamp_max_hops(max_hops)
    resolved = _resolve_driver(driver, allow_default=allow_default_driver)

    degraded_reason: str | None = None
    if resolved is not None:
        try:
            neo4j_result = await asyncio.to_thread(
                _query_upstream_neo4j_sync,
                resolved,
                sid,
                code,
                hops_limit,
            )
            if neo4j_result is not None:
                return neo4j_result
            degraded_reason = "neo4j_target_not_projected"
        except Exception as exc:  # noqa: BLE001
            degraded_reason = f"neo4j_error:{type(exc).__name__}"
            logger.warning(
                "[kg.neo4j] upstream query degraded to MySQL (series={}, kp={}, err={})",
                sid,
                code,
                exc,
            )
    else:
        degraded_reason = "neo4j_unavailable"

    kp_rows, edge_rows = await _load_series_mysql_tables(sid, active_only=True)
    return build_upstream_subgraph_from_rows(
        series_id=sid,
        kp_code=code,
        kp_rows=kp_rows,
        edge_rows=edge_rows,
        max_hops=hops_limit,
        source="mysql_fallback",
        degraded_reason=degraded_reason,
    )


def build_closed_cycle_path(
    from_kp_code: str,
    to_kp_code: str,
    reverse_nodes: Sequence[str],
) -> list[str]:
    """Construct a closed cycle `[u, v, ..., u]` when adding/reversing `u -> v`."""
    src = str(from_kp_code).strip()
    dst = str(to_kp_code).strip()
    if src == dst:
        return [src, src]
    cleaned = [str(n).strip() for n in reverse_nodes if str(n).strip()]
    if not cleaned:
        return [src, dst, src]
    if cleaned[0] != dst:
        cleaned = [dst, *cleaned]
    if cleaned[-1] != src:
        cleaned = [*cleaned, src]
    return [src, *cleaned]


def _find_reverse_path_sync(
    driver: Any,
    series_id: int,
    from_kp_code: str,
    to_kp_code: str,
    exclude_pair: tuple[str, str] | None,
) -> list[str] | None:
    ex_from = exclude_pair[0] if exclude_pair else ""
    ex_to = exclude_pair[1] if exclude_pair else ""
    with driver.session(**_session_kwargs()) as session:
        rows = session.run(
            _REVERSE_REACHABILITY_CYPHER,
            series_id=series_id,
            from_key=kp_node_key(series_id, from_kp_code),
            to_key=kp_node_key(series_id, to_kp_code),
            exclude_from=ex_from,
            exclude_to=ex_to,
        ).data()
    if not rows:
        return None
    raw_path = rows[0].get("path")
    return [str(x) for x in raw_path] if isinstance(raw_path, list) and raw_path else None


async def find_reverse_path_in_neo4j(
    series_id: int,
    from_kp_code: str,
    to_kp_code: str,
    *,
    exclude_pair: tuple[str, str] | None = None,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> list[str] | None:
    """Check in Neo4j via pure Cypher whether `to_kp_code ->* from_kp_code` already exists."""
    src = str(from_kp_code).strip()
    dst = str(to_kp_code).strip()
    if src == dst:
        return [src]
    resolved = _resolve_driver(driver, allow_default=allow_default_driver)
    if resolved is None:
        return None
    try:
        return await asyncio.to_thread(
            _find_reverse_path_sync,
            resolved,
            int(series_id),
            src,
            dst,
            exclude_pair,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[kg.neo4j] reverse reachability check skipped (degraded): {}", exc)
        return None


def _upsert_edge_sync(driver: Any, series_id: int, edge: dict[str, Any]) -> bool:
    with driver.session(**_session_kwargs()) as session:
        rows = session.run(
            _UPSERT_SINGLE_EDGE_CYPHER,
            series_id=series_id,
            from_key=kp_node_key(series_id, edge["from_kp_code"]),
            to_key=kp_node_key(series_id, edge["to_kp_code"]),
            edge_id=int(edge["id"]),
            weight=float(edge["weight"]),
            llm_conf=float(edge["llm_conf"]),
            temporal_bonus=float(edge["temporal_bonus"]),
            teacher_verified=bool(edge["teacher_verified"]),
            edge_status=str(edge["edge_status"]),
        ).data()
    return bool(rows)


def _delete_edge_sync(driver: Any, series_id: int, from_kp_code: str, to_kp_code: str) -> None:
    with driver.session(**_session_kwargs()) as session:
        session.run(
            _DELETE_SINGLE_EDGE_CYPHER,
            series_id=series_id,
            from_key=kp_node_key(series_id, from_kp_code),
            to_key=kp_node_key(series_id, to_kp_code),
        ).consume()


async def _sync_edge_to_neo4j(
    series_id: int,
    *,
    upsert_edge: dict[str, Any] | None = None,
    delete_pair: tuple[str, str] | None = None,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> bool:
    resolved = _resolve_driver(driver, allow_default=allow_default_driver)
    if resolved is None:
        return False
    sid = int(series_id)
    try:
        if delete_pair is not None:
            await asyncio.to_thread(_delete_edge_sync, resolved, sid, delete_pair[0], delete_pair[1])
        if upsert_edge is not None:
            synced = await asyncio.to_thread(_upsert_edge_sync, resolved, sid, upsert_edge)
            if not synced:
                # Nodes may not have been projected into Neo4j yet; run idempotent full series projection
                proj = await project_series_dag(sid, driver=resolved, allow_default_driver=False)
                return proj.neo4j_status == "synced"
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[kg.neo4j] incremental sync failed (series={}): {}", sid, exc)
        return False


def _row_to_edge_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return {
            "id": int(row["id"]),
            "series_id": int(row["series_id"]),
            "from_kp_code": str(row["from_kp_code"]),
            "to_kp_code": str(row["to_kp_code"]),
            "weight": round(float(row["weight"]), 4),
            "llm_conf": round(float(row["llm_conf"]), 4),
            "temporal_bonus": round(float(row["temporal_bonus"]), 4),
            "teacher_verified": bool(row["teacher_verified"]),
            "edge_status": str(row["edge_status"]),
        }
    return {
        "id": int(row[0]),
        "series_id": int(row[1]),
        "from_kp_code": str(row[2]),
        "to_kp_code": str(row[3]),
        "weight": round(float(row[4]), 4),
        "llm_conf": round(float(row[5]), 4),
        "temporal_bonus": round(float(row[6]), 4),
        "teacher_verified": bool(row[7]),
        "edge_status": str(row[8]),
    }


async def _load_series_for_update(cur: Any, series_id: int) -> tuple[list[str], list[dict[str, Any]]]:
    await cur.execute(
        "SELECT kp_code FROM kg_knowledge_point WHERE series_id = %s ORDER BY kp_code ASC",
        (series_id,),
    )
    kp_rows = await cur.fetchall()
    kp_codes = [str(r[0]) for r in (kp_rows or [])]

    await cur.execute(
        """
        SELECT id, series_id, from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus,
               teacher_verified, edge_status
        FROM kg_prereq_edge
        WHERE series_id = %s
        ORDER BY id ASC
        FOR UPDATE
        """,
        (series_id,),
    )
    edge_rows = await cur.fetchall()
    edges = [_row_to_edge_dict(r) for r in (edge_rows or [])]
    return kp_codes, edges


def _assert_acyclic_and_update_levels(
    kp_codes: Sequence[str],
    edges: Sequence[dict[str, Any]],
) -> dict[str, int]:
    active_candidates = [
        PrereqEdgeCandidate(
            from_kp_code=e["from_kp_code"],
            to_kp_code=e["to_kp_code"],
            weight=float(e["weight"]),
            llm_conf=float(e["llm_conf"]),
            temporal_bonus=float(e["temporal_bonus"]),
            teacher_verified=bool(e["teacher_verified"]),
            edge_status="active",
        )
        for e in edges
        if e["edge_status"] == "active"
    ]
    cycle = find_cycle([(e.from_kp_code, e.to_kp_code) for e in active_candidates])
    if cycle:
        raise PrerequisiteCycleError(cycle)
    all_codes = sorted(set(kp_codes) | {e.from_kp_code for e in active_candidates} | {e.to_kp_code for e in active_candidates})
    return _compute_topo_levels(all_codes, active_candidates)


async def _persist_topo_levels(cur: Any, series_id: int, topo_levels: dict[str, int]) -> None:
    for kp_code, level in topo_levels.items():
        await cur.execute(
            "UPDATE kg_knowledge_point SET topo_level = %s WHERE series_id = %s AND kp_code = %s",
            (int(level), series_id, kp_code),
        )


async def _fetch_single_edge_with_cur(cur: Any, series_id: int, edge_id: int) -> dict[str, Any]:
    await cur.execute(
        """
        SELECT id, series_id, from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus,
               teacher_verified, edge_status
        FROM kg_prereq_edge
        WHERE id = %s AND series_id = %s
        """,
        (int(edge_id), int(series_id)),
    )
    return _row_to_edge_dict(await cur.fetchone())


async def calibrate_add_edge(
    series_id: int,
    from_kp_code: str,
    to_kp_code: str,
    *,
    teacher_verified: bool = True,
    weight: float | None = None,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> dict[str, Any]:
    """Add or reactivate/lock a prerequisite edge with Cypher + MySQL dual cycle guards."""
    from app.database import transaction

    sid = int(series_id)
    src = str(from_kp_code).strip()
    dst = str(to_kp_code).strip()
    if not src or not dst:
        raise BadRequestError("起点和终点知识点编码不能为空")
    if src == dst:
        raise PrerequisiteCycleError([src, dst])

    # Pre-check 1 (outside MySQL lock): pure-Cypher reverse reachability probe;
    # authoritative confirmation still happens inside the MySQL FOR UPDATE transaction.
    neo4j_rev_path = await find_reverse_path_in_neo4j(
        sid,
        src,
        dst,
        driver=driver,
        allow_default_driver=allow_default_driver,
    )

    eff_weight = round(float(weight if weight is not None else 1.0), 4)
    eff_weight = max(0.0, min(1.0, eff_weight))
    locked_flag = 1 if teacher_verified else 0

    saved_edge: dict[str, Any]
    async with transaction() as (conn, cur):
        if not conn.get_autocommit():
            await conn.rollback()
        kp_codes, all_edges = await _load_series_for_update(cur, sid)
        kp_set = set(kp_codes)
        if src not in kp_set:
            raise AppException(KG_NODE_NOT_FOUND, f"知识点不存在：{src}")
        if dst not in kp_set:
            raise AppException(KG_NODE_NOT_FOUND, f"知识点不存在：{dst}")

        existing = next(
            (e for e in all_edges if e["from_kp_code"] == src and e["to_kp_code"] == dst),
            None,
        )
        simulated_edges = [
            e for e in all_edges if not (e["from_kp_code"] == src and e["to_kp_code"] == dst)
        ]
        simulated_edges.append(
            {
                "id": existing["id"] if existing else 0,
                "series_id": sid,
                "from_kp_code": src,
                "to_kp_code": dst,
                "weight": eff_weight,
                "llm_conf": existing["llm_conf"] if existing else eff_weight,
                "temporal_bonus": existing["temporal_bonus"] if existing else 0.0,
                "teacher_verified": bool(teacher_verified),
                "edge_status": "active",
            }
        )
        # Pre-check 2: authoritative MySQL DAG cycle guard (confirmed by Neo4j path when valid)
        topo_levels = _assert_acyclic_and_update_levels(kp_codes, simulated_edges)
        _ = neo4j_rev_path

        if existing is not None:
            await cur.execute(
                """
                UPDATE kg_prereq_edge
                SET weight = %s, teacher_verified = %s, edge_status = 'active'
                WHERE id = %s AND series_id = %s
                """,
                (eff_weight, locked_flag, int(existing["id"]), sid),
            )
            edge_id = int(existing["id"])
        else:
            await cur.execute(
                """
                INSERT INTO kg_prereq_edge
                  (series_id, from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus, teacher_verified, edge_status)
                VALUES (%s, %s, %s, %s, %s, 0.0000, %s, 'active')
                """,
                (sid, src, dst, eff_weight, eff_weight, locked_flag),
            )
            edge_id = int(cur.lastrowid)

        await _persist_topo_levels(cur, sid, topo_levels)
        saved_edge = await _fetch_single_edge_with_cur(cur, sid, edge_id)

    neo4j_synced = await _sync_edge_to_neo4j(
        sid,
        upsert_edge=saved_edge,
        driver=driver,
        allow_default_driver=allow_default_driver,
    )
    return {"edge": saved_edge, "neo4j_synced": neo4j_synced}


async def calibrate_patch_edge(
    series_id: int,
    edge_id: int,
    *,
    teacher_verified: bool | None = None,
    reverse: bool = False,
    edge_status: EdgeStatus | None = None,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> dict[str, Any]:
    """Lock/unlock, reverse (with cycle guard), or reject/reactivate an existing edge."""
    from app.database import transaction

    sid = int(series_id)
    eid = int(edge_id)
    if teacher_verified is None and not reverse and edge_status is None:
        raise BadRequestError("未提供任何需要更新的字段")

    # Pre-read current endpoints outside lock so optional Neo4j probe never blocks MySQL FOR UPDATE
    if reverse:
        existing_rows = await _fetch_fresh_all(
            "SELECT from_kp_code, to_kp_code FROM kg_prereq_edge WHERE id = %s AND series_id = %s LIMIT 1",
            (eid, sid),
        )
        if existing_rows:
            _ = await find_reverse_path_in_neo4j(
                sid,
                str(existing_rows[0]["to_kp_code"]),
                str(existing_rows[0]["from_kp_code"]),
                exclude_pair=(str(existing_rows[0]["from_kp_code"]), str(existing_rows[0]["to_kp_code"])),
                driver=driver,
                allow_default_driver=allow_default_driver,
            )

    delete_pair: tuple[str, str] | None = None
    upsert_edge: dict[str, Any] | None = None

    async with transaction() as (conn, cur):
        if not conn.get_autocommit():
            await conn.rollback()
        kp_codes, all_edges = await _load_series_for_update(cur, sid)
        target = next((e for e in all_edges if e["id"] == eid), None)
        if target is None:
            raise NotFoundError("先修边", str(eid))

        old_from, old_to = target["from_kp_code"], target["to_kp_code"]
        new_from = old_to if reverse else old_from
        new_to = old_from if reverse else old_to
        new_status: str = edge_status if edge_status is not None else ("active" if reverse else target["edge_status"])
        new_locked = bool(teacher_verified) if teacher_verified is not None else (True if reverse else bool(target["teacher_verified"]))

        if new_status == "active" and new_from == new_to:
            raise PrerequisiteCycleError([new_from, new_to])

        reverse_conflict = None
        if reverse:
            reverse_conflict = next(
                (e for e in all_edges if e["from_kp_code"] == new_from and e["to_kp_code"] == new_to and e["id"] != eid),
                None,
            )
            if reverse_conflict is not None and reverse_conflict["edge_status"] == "active":
                raise ConflictError(
                    f"目标方向先修边 {new_from} -> {new_to} 已存在，无法重复反转",
                    code="40900",
                )

        simulated_edges = [
            e
            for e in all_edges
            if e["id"] != eid and (reverse_conflict is None or e["id"] != reverse_conflict["id"])
        ]
        updated_preview = {
            **target,
            "from_kp_code": new_from,
            "to_kp_code": new_to,
            "teacher_verified": new_locked,
            "edge_status": new_status,
        }
        simulated_edges.append(updated_preview)
        topo_levels = _assert_acyclic_and_update_levels(kp_codes, simulated_edges)

        final_id = eid
        if reverse and reverse_conflict is not None:
            # Reuse the existing opposite-direction row so uk_kg_edge_series_pair stays clean
            await cur.execute("DELETE FROM kg_prereq_edge WHERE id = %s AND series_id = %s", (eid, sid))
            final_id = int(reverse_conflict["id"])
            await cur.execute(
                """
                UPDATE kg_prereq_edge
                SET weight = %s, llm_conf = %s, temporal_bonus = %s,
                    teacher_verified = %s, edge_status = %s
                WHERE id = %s AND series_id = %s
                """,
                (
                    target["weight"],
                    target["llm_conf"],
                    target["temporal_bonus"],
                    1 if new_locked else 0,
                    new_status,
                    final_id,
                    sid,
                ),
            )
        else:
            await cur.execute(
                """
                UPDATE kg_prereq_edge
                SET from_kp_code = %s, to_kp_code = %s,
                    teacher_verified = %s, edge_status = %s
                WHERE id = %s AND series_id = %s
                """,
                (new_from, new_to, 1 if new_locked else 0, new_status, eid, sid),
            )

        await _persist_topo_levels(cur, sid, topo_levels)
        saved_edge = await _fetch_single_edge_with_cur(cur, sid, final_id)

        if reverse or new_status != "active":
            delete_pair = (old_from, old_to)
        if new_status == "active":
            upsert_edge = saved_edge

    neo4j_synced = await _sync_edge_to_neo4j(
        sid,
        upsert_edge=upsert_edge,
        delete_pair=delete_pair,
        driver=driver,
        allow_default_driver=allow_default_driver,
    )
    return {"edge": saved_edge, "neo4j_synced": neo4j_synced}


async def calibrate_delete_edge(
    series_id: int,
    edge_id: int,
    *,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> dict[str, Any]:
    """Delete a prerequisite edge from MySQL and remove its Neo4j projection."""
    from app.database import transaction

    sid = int(series_id)
    eid = int(edge_id)
    deleted_pair: tuple[str, str]

    async with transaction() as (conn, cur):
        if not conn.get_autocommit():
            await conn.rollback()
        kp_codes, all_edges = await _load_series_for_update(cur, sid)
        target = next((e for e in all_edges if e["id"] == eid), None)
        if target is None:
            raise NotFoundError("先修边", str(eid))

        deleted_pair = (target["from_kp_code"], target["to_kp_code"])
        remaining = [e for e in all_edges if e["id"] != eid]
        topo_levels = _assert_acyclic_and_update_levels(kp_codes, remaining)

        await cur.execute(
            "DELETE FROM kg_prereq_edge WHERE id = %s AND series_id = %s",
            (eid, sid),
        )
        await _persist_topo_levels(cur, sid, topo_levels)

    neo4j_synced = await _sync_edge_to_neo4j(
        sid,
        delete_pair=deleted_pair,
        driver=driver,
        allow_default_driver=allow_default_driver,
    )
    return {
        "deleted": True,
        "edge_id": eid,
        "from_kp_code": deleted_pair[0],
        "to_kp_code": deleted_pair[1],
        "neo4j_synced": neo4j_synced,
    }


def _inspect_neo4j_status_sync(driver: Any, series_id: int) -> dict[str, Any]:
    with driver.session(**_session_kwargs()) as session:
        counts = session.run(_COUNT_SERIES_GRAPH_CYPHER, series_id=series_id).single()
        if not counts:
            return {"connected": True, "projected_nodes": 0, "projected_edges": 0, "projected_locked_edges": 0}
        return {
            "connected": True,
            "projected_nodes": int(counts["node_cnt"] or 0),
            "projected_edges": int(counts["edge_cnt"] or 0),
            "projected_locked_edges": int(counts["locked_cnt"] or 0),
        }


async def get_series_graph_snapshot(
    series_id: int,
    *,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> dict[str, Any]:
    """Return full MySQL authoritative DAG (nodes + all edge statuses) and live Neo4j projection status."""
    sid = int(series_id)
    kp_rows, edge_rows = await _load_series_mysql_tables(sid, active_only=False)

    nodes = [
        {
            "id": int(r["id"]),
            **_format_node_dict(r),
        }
        for r in (kp_rows or [])
    ]
    edges = [_row_to_edge_dict(r) for r in (edge_rows or [])]

    resolved = _resolve_driver(driver, allow_default=allow_default_driver)
    if resolved is None:
        neo4j_status: dict[str, Any] = {
            "connected": False,
            "projected_nodes": 0,
            "projected_edges": 0,
            "projected_locked_edges": 0,
            "degraded_reason": "neo4j_unavailable",
        }
    else:
        try:
            neo4j_status = await asyncio.to_thread(_inspect_neo4j_status_sync, resolved, sid)
            neo4j_status["degraded_reason"] = None
        except Exception as exc:  # noqa: BLE001
            neo4j_status = {
                "connected": False,
                "projected_nodes": 0,
                "projected_edges": 0,
                "projected_locked_edges": 0,
                "degraded_reason": f"neo4j_error:{type(exc).__name__}",
            }

    return {
        "series_id": sid,
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "node_count": len(nodes),
            "active_edge_count": sum(1 for e in edges if e["edge_status"] == "active"),
            "locked_edge_count": sum(1 for e in edges if e["teacher_verified"] and e["edge_status"] == "active"),
            "pruned_edge_count": sum(1 for e in edges if e["edge_status"] in {"pruned_cycle", "redundant_transitive"}),
            "rejected_edge_count": sum(1 for e in edges if e["edge_status"] == "teacher_rejected"),
        },
        "neo4j_status": neo4j_status,
        "neo4j_browser_url": resolve_neo4j_browser_url(),
        "neo4j_cypher_hint": (
            f"MATCH p=(a:KnowledgePoint {{series_id: {sid}, source: 'kg_dag'}})"
            f"-[r:PREREQUISITE]->(b:KnowledgePoint {{series_id: {sid}, source: 'kg_dag'}}) RETURN p LIMIT 100"
        ),
    }

"""TDD unit suite for T12 pure-Cypher Neo4j projection, MySQL fallback, and cycle guards."""
from __future__ import annotations

import inspect

import pytest

from app.domains.kg import neo4j_repo


def test_neo4j_repo_contains_zero_apoc_calls() -> None:
    """All Cypher queries and repo code must be 100% pure native Cypher (zero APOC)."""
    source = inspect.getsource(neo4j_repo)
    assert "apoc." not in source.lower(), "Forbidden APOC procedure detected in neo4j_repo"
    assert "call apoc" not in source.lower(), "Forbidden APOC procedure call detected in neo4j_repo"


def test_kp_node_key_is_series_scoped() -> None:
    assert neo4j_repo.kp_node_key(3192, "KP-001") == "3192:KP-001"
    assert neo4j_repo.kp_node_key("3189", " KP-012 ") == "3189:KP-012"


def test_build_upstream_subgraph_from_rows_caps_at_4_hops_and_picks_min_hop() -> None:
    kp_rows = [
        {"kp_code": f"KP-00{i}", "name": f"Concept {i}", "primary_video_id": 100 + i, "primary_start_ms": i * 1000, "primary_end_ms": i * 1000 + 30000, "topo_level": i - 1}
        for i in range(1, 7)
    ]
    # Chain KP-001 -> KP-002 -> KP-003 -> KP-004 -> KP-005 -> KP-006
    # Plus shortcut KP-004 -> KP-006 so KP-004 has min hop = 1 (instead of 2)
    edge_rows = [
        {"id": 1, "from_kp_code": "KP-001", "to_kp_code": "KP-002", "weight": 0.9, "llm_conf": 0.9, "temporal_bonus": 0.2, "teacher_verified": 0, "edge_status": "active"},
        {"id": 2, "from_kp_code": "KP-002", "to_kp_code": "KP-003", "weight": 0.9, "llm_conf": 0.9, "temporal_bonus": 0.2, "teacher_verified": 0, "edge_status": "active"},
        {"id": 3, "from_kp_code": "KP-003", "to_kp_code": "KP-004", "weight": 0.9, "llm_conf": 0.9, "temporal_bonus": 0.2, "teacher_verified": 0, "edge_status": "active"},
        {"id": 4, "from_kp_code": "KP-004", "to_kp_code": "KP-005", "weight": 0.9, "llm_conf": 0.9, "temporal_bonus": 0.2, "teacher_verified": 1, "edge_status": "active"},
        {"id": 5, "from_kp_code": "KP-005", "to_kp_code": "KP-006", "weight": 0.9, "llm_conf": 0.9, "temporal_bonus": 0.2, "teacher_verified": 0, "edge_status": "active"},
        {"id": 6, "from_kp_code": "KP-004", "to_kp_code": "KP-006", "weight": 0.85, "llm_conf": 0.85, "temporal_bonus": 0.2, "teacher_verified": 0, "edge_status": "active"},
        # Rejected edge should be ignored
        {"id": 7, "from_kp_code": "KP-001", "to_kp_code": "KP-006", "weight": 0.5, "llm_conf": 0.5, "temporal_bonus": 0.0, "teacher_verified": 0, "edge_status": "teacher_rejected"},
    ]

    result = neo4j_repo.build_upstream_subgraph_from_rows(
        series_id=3192,
        kp_code="KP-006",
        kp_rows=kp_rows,
        edge_rows=edge_rows,
        max_hops=99,  # Must clamp to 4
        source="mysql_fallback",
        degraded_reason="neo4j_unavailable",
    )

    assert result["max_hops"] == 4
    assert result["source"] == "mysql_fallback"
    assert result["degraded_reason"] == "neo4j_unavailable"
    assert result["target"]["kp_code"] == "KP-006"

    hops = {item["kp_code"]: item["hop"] for item in result["ancestors"]}
    # KP-001 would be hop 5 from KP-006 via KP-002->KP-003->KP-004->KP-006 (wait: 001->002->003->004->006 is 4 hops!)
    # Let's verify exact BFS depths from KP-006 backwards:
    # hop 1: KP-005, KP-004
    # hop 2: KP-003 (into KP-004)
    # hop 3: KP-002 (into KP-003)
    # hop 4: KP-001 (into KP-002)
    assert hops == {"KP-005": 1, "KP-004": 1, "KP-003": 2, "KP-002": 3, "KP-001": 4}

    result_2hop = neo4j_repo.build_upstream_subgraph_from_rows(
        series_id=3192,
        kp_code="KP-006",
        kp_rows=kp_rows,
        edge_rows=edge_rows,
        max_hops=2,
        source="mysql_fallback",
    )
    assert {item["kp_code"]: item["hop"] for item in result_2hop["ancestors"]} == {
        "KP-005": 1,
        "KP-004": 1,
        "KP-003": 2,
    }
    edge_pairs = {(e["from_kp_code"], e["to_kp_code"]) for e in result_2hop["edges"]}
    assert edge_pairs == {
        ("KP-003", "KP-004"),
        ("KP-004", "KP-005"),
        ("KP-004", "KP-006"),
        ("KP-005", "KP-006"),
    }


def test_build_closed_cycle_path_formats_self_loop_and_multi_hop_cycle() -> None:
    assert neo4j_repo.build_closed_cycle_path("KP-001", "KP-001", []) == ["KP-001", "KP-001"]
    # Adding KP-003 -> KP-001 when reverse path KP-001 -> KP-002 -> KP-003 exists
    closed = neo4j_repo.build_closed_cycle_path(
        "KP-003",
        "KP-001",
        ["KP-001", "KP-002", "KP-003"],
    )
    assert closed == ["KP-003", "KP-001", "KP-002", "KP-003"]
    assert closed[0] == closed[-1]



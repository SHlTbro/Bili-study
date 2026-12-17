"""T12 Integration Seam: Real VM Neo4j 2026 pure-Cypher projection & MySQL fallback."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from neo4j import GraphDatabase
import pytest

from app.auth.schemas import UserRole
from app.auth.service import create_access_token
from app.common.exceptions import AppException
from app.database import close_mysql, close_neo4j, fetch_all, fetch_one, get_neo4j_driver, init_mysql, init_neo4j, transaction
from app.domains.kg.dag_builder import (
    KnowledgePointNode,
    PrereqEdgeCandidate,
    PrerequisiteCycleError,
    build_clean_dag,
)
from app.domains.kg.extractor import load_locked_edges_from_db, persist_series_dag
from app.domains.kg.neo4j_repo import (
    calibrate_add_edge,
    calibrate_delete_edge,
    calibrate_patch_edge,
    ensure_constraints,
    find_reverse_path_in_neo4j,
    project_series_dag,
    query_upstream_subgraph,
)
from app.domains.kg.router import router as kg_router
from app.main import app_exception_handler


@asynccontextmanager
async def _real_stores() -> AsyncIterator[Any]:
    await init_mysql()
    init_neo4j()
    drv = get_neo4j_driver()
    assert drv is not None, "VM Neo4j driver must be connected for T12 integration tests"
    try:
        yield drv
    finally:
        close_neo4j()
        await close_mysql()


@asynccontextmanager
async def _sandbox_series(drv: Any) -> AsyncIterator[tuple[int, int]]:
    base = await fetch_one("SELECT institution_id, created_by FROM series ORDER BY id ASC LIMIT 1")
    video = await fetch_one("SELECT id FROM session_video ORDER BY id ASC LIMIT 1")
    assert base is not None and video is not None
    code = f"__t12_test_{uuid.uuid4().hex[:10]}"
    async with transaction() as (_, cur):
        await cur.execute(
            """
            INSERT INTO series
              (institution_id, delivery_mode, series_code, series_name, sale_status, created_by, created_at, updated_at)
            VALUES (%s, 'online_recorded', %s, 'T12 Neo4j Sandbox', 'draft', %s, NOW(), NOW())
            """,
            (int(base["institution_id"]), code, int(base["created_by"])),
        )
        sid = int(cur.lastrowid)
    vid = int(video["id"])
    try:
        yield sid, vid
    finally:
        async with transaction() as (_, cur):
            await cur.execute("DELETE FROM series WHERE id = %s", (sid,))
        with drv.session() as session:
            session.run(
                "MATCH (k:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) DETACH DELETE k",
                sid=sid,
            )


def _neo4j_counts(drv: Any, series_id: int) -> tuple[int, int]:
    with drv.session() as session:
        n_row = session.run(
            "MATCH (k:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) RETURN count(k) AS cnt",
            sid=series_id,
        ).single()
        r_row = session.run(
            "MATCH (a:KnowledgePoint {series_id: $sid, source: 'kg_dag'})"
            "-[r:PREREQUISITE {source: 'kg_dag'}]->"
            "(b:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) "
            "RETURN count(r) AS cnt",
            sid=series_id,
        ).single()
        return int(n_row["cnt"]), int(r_row["cnt"])


@pytest.mark.asyncio
async def test_pure_cypher_projection_is_idempotent_and_preserves_locked_edges() -> None:
    async with _real_stores() as drv:
        await ensure_constraints(driver=drv)
        with drv.session() as session:
            constraints = session.run(
                "SHOW CONSTRAINTS YIELD name RETURN name"
            ).data()
        assert any(c["name"] == "kp_key_unique" for c in constraints)

        async with _sandbox_series(drv) as (sid, vid):
            nodes = [
                KnowledgePointNode(kp_code="KP-001", name="Variables", primary_video_id=vid, primary_start_ms=1000, primary_end_ms=31000),
                KnowledgePointNode(kp_code="KP-002", name="Loops", primary_video_id=vid, primary_start_ms=40000, primary_end_ms=70000),
                KnowledgePointNode(kp_code="KP-003", name="Functions", primary_video_id=vid, primary_start_ms=80000, primary_end_ms=110000),
            ]
            edges = [
                PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-002", weight=0.9, llm_conf=0.85, temporal_bonus=0.3, teacher_verified=True),
                PrereqEdgeCandidate(from_kp_code="KP-002", to_kp_code="KP-003", weight=0.8, llm_conf=0.8, temporal_bonus=0.24, teacher_verified=False),
            ]
            dag = build_clean_dag(nodes, edges)
            await persist_series_dag(sid, dag)

            res1 = await project_series_dag(sid, driver=drv)
            res2 = await project_series_dag(sid, driver=drv)

            assert res1.node_count == 3 and res1.edge_count == 2
            assert res2.node_count == 3 and res2.edge_count == 2
            n_cnt, r_cnt = _neo4j_counts(drv, sid)
            assert (n_cnt, r_cnt) == (3, 2)

            # Re-project with KP-002->KP-003 removed from auto edges while KP-001->KP-002 is locked
            dag2 = build_clean_dag(
                nodes,
                [
                    PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-002", weight=0.9, llm_conf=0.85, temporal_bonus=0.3, teacher_verified=True),
                    PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-003", weight=0.82, llm_conf=0.82, temporal_bonus=0.24, teacher_verified=False),
                ],
            )
            await persist_series_dag(sid, dag2)
            res3 = await project_series_dag(sid, driver=drv)
            assert res3.deleted_stale_auto_edges == 1

            with drv.session() as session:
                rels = session.run(
                    "MATCH (a:KnowledgePoint {series_id: $sid, source: 'kg_dag'})"
                    "-[r:PREREQUISITE {source: 'kg_dag'}]->"
                    "(b:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) "
                    "RETURN a.kp_code AS src, b.kp_code AS dst, r.teacher_verified AS locked "
                    "ORDER BY src, dst",
                    sid=sid,
                ).data()
            assert rels == [
                {"src": "KP-001", "dst": "KP-002", "locked": True},
                {"src": "KP-001", "dst": "KP-003", "locked": False},
            ]


@pytest.mark.asyncio
async def test_upstream_subgraph_1_to_4_hops_and_mysql_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unreachable_driver = GraphDatabase.driver(
        "bolt://127.0.0.1:17687",
        auth=("neo4j", "invalid"),
        connection_timeout=0.3,
        max_transaction_retry_time=0.3,
    )
    try:
        async with _real_stores() as drv:
            async with _sandbox_series(drv) as (sid, vid):
                nodes = [
                    KnowledgePointNode(
                        kp_code=f"KP-00{i}",
                        name=f"Step {i}",
                        primary_video_id=vid,
                        primary_start_ms=i * 1000,
                        primary_end_ms=i * 1000 + 30000,
                    )
                    for i in range(1, 7)
                ]
                # Strict 5-hop chain: KP-001 -> KP-002 -> KP-003 -> KP-004 -> KP-005 -> KP-006
                edges = [
                    PrereqEdgeCandidate(
                        from_kp_code=f"KP-00{i}",
                        to_kp_code=f"KP-00{i+1}",
                        weight=0.85,
                        llm_conf=0.85,
                        temporal_bonus=0.2,
                        teacher_verified=(i == 4),
                    )
                    for i in range(1, 6)
                ]
                dag = build_clean_dag(nodes, edges)
                await persist_series_dag(sid, dag)
                await project_series_dag(sid, driver=drv)

                neo4j_sub = await query_upstream_subgraph(sid, "KP-006", max_hops=4, driver=drv)
                assert neo4j_sub["source"] == "neo4j"
                assert neo4j_sub["degraded_reason"] is None
                assert neo4j_sub["target"]["kp_code"] == "KP-006"
                assert {a["kp_code"]: a["hop"] for a in neo4j_sub["ancestors"]} == {
                    "KP-005": 1,
                    "KP-004": 2,
                    "KP-003": 3,
                    "KP-002": 4,
                }
                # KP-001 is 5 hops away and must NOT be traversed
                assert all(a["kp_code"] != "KP-001" for a in neo4j_sub["ancestors"])

                # Real Neo4j driver pointing to closed local bolt port -> must degrade to MySQL
                fallback_sub = await query_upstream_subgraph(
                    sid,
                    "KP-006",
                    max_hops=4,
                    driver=unreachable_driver,
                    allow_default_driver=False,
                )
                assert fallback_sub["source"] == "mysql_fallback"
                assert fallback_sub["degraded_reason"] is not None
                assert fallback_sub["target"]["kp_code"] == "KP-006"
                assert [(a["kp_code"], a["hop"]) for a in fallback_sub["ancestors"]] == [
                    (a["kp_code"], a["hop"]) for a in neo4j_sub["ancestors"]
                ]
                assert [(e["from_kp_code"], e["to_kp_code"]) for e in fallback_sub["edges"]] == [
                    (e["from_kp_code"], e["to_kp_code"]) for e in neo4j_sub["edges"]
                ]

                # Also verify HTTP endpoint GET /api/kg/series/{sid}/concepts/{kp}/upstream degrades cleanly
                monkeypatch.setattr("app.database.get_neo4j_driver", lambda: unreachable_driver)
                test_app = _make_kg_test_app()
                async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
                    http_fb = await client.get(f"/api/kg/series/{sid}/concepts/KP-006/upstream?max_hops=4")
                assert http_fb.status_code == 200
                fb_data = http_fb.json()["data"]
                assert fb_data["source"] == "mysql_fallback"
                assert [(a["kp_code"], a["hop"]) for a in fb_data["ancestors"]] == [
                    (a["kp_code"], a["hop"]) for a in neo4j_sub["ancestors"]
                ]
    finally:
        unreachable_driver.close()


@pytest.mark.asyncio
async def test_teacher_calibration_cycle_guard_reverse_and_delete() -> None:
    async with _real_stores() as drv:
        async with _sandbox_series(drv) as (sid, vid):
            nodes = [
                KnowledgePointNode(kp_code="KP-001", name="A", primary_video_id=vid, primary_start_ms=0, primary_end_ms=30000),
                KnowledgePointNode(kp_code="KP-002", name="B", primary_video_id=vid, primary_start_ms=30000, primary_end_ms=60000),
                KnowledgePointNode(kp_code="KP-003", name="C", primary_video_id=vid, primary_start_ms=60000, primary_end_ms=90000),
            ]
            edges = [
                PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-002", weight=0.8, llm_conf=0.8, temporal_bonus=0.2, teacher_verified=False),
                PrereqEdgeCandidate(from_kp_code="KP-002", to_kp_code="KP-003", weight=0.8, llm_conf=0.8, temporal_bonus=0.2, teacher_verified=False),
            ]
            await persist_series_dag(sid, build_clean_dag(nodes, edges))
            await project_series_dag(sid, driver=drv)

            # Pure-Cypher reverse reachability probe detects KP-001 -> KP-002 -> KP-003 when adding KP-003 -> KP-001
            rev = await find_reverse_path_in_neo4j(sid, "KP-003", "KP-001", driver=drv)
            assert rev == ["KP-001", "KP-002", "KP-003"]

            # Adding cycle KP-003 -> KP-001 MUST fail closed with PrerequisiteCycleError (HTTP 409)
            with pytest.raises(PrerequisiteCycleError) as exc_info:
                await calibrate_add_edge(sid, "KP-003", "KP-001", teacher_verified=True, driver=drv)
            assert exc_info.value.http_status == 409
            assert exc_info.value.cycle_path[0] == exc_info.value.cycle_path[-1]
            assert set(exc_info.value.cycle_path) == {"KP-001", "KP-002", "KP-003"}

            # Adding valid locked edge KP-001 -> KP-003 succeeds and syncs to Neo4j
            added = await calibrate_add_edge(sid, "KP-001", "KP-003", teacher_verified=True, driver=drv)
            assert added["edge"]["teacher_verified"] is True
            assert added["neo4j_synced"] is True

            # Reversing KP-001 -> KP-003 into KP-003 -> KP-001 would form cycle via KP-001->KP-002->KP-003 -> MUST fail 409
            with pytest.raises(PrerequisiteCycleError) as rev_exc:
                await calibrate_patch_edge(sid, int(added["edge"]["id"]), reverse=True, driver=drv)
            assert rev_exc.value.http_status == 409
            assert rev_exc.value.cycle_path[0] == rev_exc.value.cycle_path[-1]

            # Deleting KP-001 -> KP-003 removes from both MySQL and Neo4j
            deleted = await calibrate_delete_edge(sid, int(added["edge"]["id"]), driver=drv)
            assert deleted["deleted"] is True
            assert deleted["neo4j_synced"] is True
            _, edge_cnt = _neo4j_counts(drv, sid)
            assert edge_cnt == 2

            # Now reversing KP-001 -> KP-002 to KP-002 -> KP-001 (since KP-002->KP-003 has no path back to KP-001) succeeds!
            row_12 = await fetch_one(
                "SELECT id FROM kg_prereq_edge WHERE series_id = %s AND from_kp_code = 'KP-001' AND to_kp_code = 'KP-002'",
                (sid,),
            )
            assert row_12 is not None
            reversed_res = await calibrate_patch_edge(
                sid,
                int(row_12["id"]),
                reverse=True,
                teacher_verified=True,
                driver=drv,
            )
            assert reversed_res["edge"]["from_kp_code"] == "KP-002"
            assert reversed_res["edge"]["to_kp_code"] == "KP-001"
            assert reversed_res["edge"]["teacher_verified"] is True
            with drv.session() as session:
                pairs = session.run(
                    "MATCH (a:KnowledgePoint {series_id: $sid, source: 'kg_dag'})"
                    "-[r:PREREQUISITE {source: 'kg_dag'}]->"
                    "(b:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) "
                    "RETURN a.kp_code AS src, b.kp_code AS dst ORDER BY src, dst",
                    sid=sid,
                ).data()
            assert pairs == [
                {"src": "KP-002", "dst": "KP-001"},
                {"src": "KP-002", "dst": "KP-003"},
            ]


def _make_kg_test_app() -> FastAPI:
    test_app = FastAPI()
    test_app.add_exception_handler(AppException, app_exception_handler)
    test_app.include_router(kg_router)
    return test_app


@pytest.mark.asyncio
async def test_calibrate_rest_api_rbac_403_cycle_409_and_upstream_endpoint() -> None:
    # Ensure calibrate_router is mounted on kg_router
    from app.domains.kg import calibrate_router  # noqa: F401

    async with _real_stores() as drv:
        admin_row = await fetch_one(
            "SELECT u.id FROM sys_user u JOIN sys_user_auth a ON a.user_id = u.id "
            "WHERE u.yn = 1 AND a.role_code = 'admin' LIMIT 1"
        )
        student_row = await fetch_one(
            "SELECT u.id FROM sys_user u JOIN sys_user_auth a ON a.user_id = u.id "
            "WHERE u.yn = 1 AND a.role_code = 'student' LIMIT 1"
        )
        assert admin_row is not None and student_row is not None
        admin_token, _ = create_access_token(int(admin_row["id"]), UserRole.ADMIN)
        student_token, _ = create_access_token(int(student_row["id"]), UserRole.STUDENT)

        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        student_headers = {"Authorization": f"Bearer {student_token}"}

        test_app = _make_kg_test_app()

        async with _sandbox_series(drv) as (sid, vid):
            nodes = [
                KnowledgePointNode(kp_code="KP-001", name="Variables", primary_video_id=vid, primary_start_ms=0, primary_end_ms=30000),
                KnowledgePointNode(kp_code="KP-002", name="Branching", primary_video_id=vid, primary_start_ms=30000, primary_end_ms=60000),
                KnowledgePointNode(kp_code="KP-003", name="Recursion", primary_video_id=vid, primary_start_ms=60000, primary_end_ms=90000),
            ]
            edges = [
                PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-002", weight=0.85, llm_conf=0.85, temporal_bonus=0.2, teacher_verified=False),
                PrereqEdgeCandidate(from_kp_code="KP-002", to_kp_code="KP-003", weight=0.85, llm_conf=0.85, temporal_bonus=0.2, teacher_verified=False),
            ]
            await persist_series_dag(sid, build_clean_dag(nodes, edges))

            async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
                # 1. Student MUST get 403 on all 5 admin calibration endpoints
                assert (await client.get(f"/api/admin/kg/series/{sid}/graph", headers=student_headers)).status_code == 403
                assert (await client.post(f"/api/admin/kg/series/{sid}/project", headers=student_headers)).status_code == 403
                assert (
                    await client.post(
                        f"/api/admin/kg/series/{sid}/edges",
                        json={"from_kp_code": "KP-001", "to_kp_code": "KP-003"},
                        headers=student_headers,
                    )
                ).status_code == 403
                assert (
                    await client.patch(
                        f"/api/admin/kg/series/{sid}/edges/1",
                        json={"teacher_verified": True},
                        headers=student_headers,
                    )
                ).status_code == 403
                assert (await client.delete(f"/api/admin/kg/series/{sid}/edges/1", headers=student_headers)).status_code == 403

                # 2. Admin GET graph + POST project
                g_resp = await client.get(f"/api/admin/kg/series/{sid}/graph", headers=admin_headers)
                assert g_resp.status_code == 200
                g_data = g_resp.json()["data"]
                assert len(g_data["nodes"]) == 3
                assert g_data["stats"]["active_edge_count"] == 2
                assert ":7474" in g_data["neo4j_browser_url"]

                p_resp = await client.post(f"/api/admin/kg/series/{sid}/project", headers=admin_headers)
                assert p_resp.status_code == 200
                assert p_resp.json()["data"]["neo4j_status"] == "synced"
                assert p_resp.json()["data"]["node_count"] == 3

                # 3. Admin adding cycle KP-003 -> KP-001 MUST return HTTP 409 + code 40910 + closed cycle_path
                cyc_resp = await client.post(
                    f"/api/admin/kg/series/{sid}/edges",
                    json={"from_kp_code": "KP-003", "to_kp_code": "KP-001", "teacher_verified": True},
                    headers=admin_headers,
                )
                assert cyc_resp.status_code == 409
                cyc_body = cyc_resp.json()
                assert cyc_body["code"] == "40910"
                assert cyc_body["data"]["cycle_path"][0] == cyc_body["data"]["cycle_path"][-1]
                assert set(cyc_body["data"]["cycle_path"]) == {"KP-001", "KP-002", "KP-003"}

                # 4. Admin adds valid edge KP-001 -> KP-003, locks, attempts illegal reverse (409), marks rejected, then deletes
                add_resp = await client.post(
                    f"/api/admin/kg/series/{sid}/edges",
                    json={"from_kp_code": "KP-001", "to_kp_code": "KP-003", "teacher_verified": True},
                    headers=admin_headers,
                )
                assert add_resp.status_code == 200
                edge_id = int(add_resp.json()["data"]["edge"]["id"])
                assert add_resp.json()["data"]["edge"]["teacher_verified"] is True

                rev_409 = await client.patch(
                    f"/api/admin/kg/series/{sid}/edges/{edge_id}",
                    json={"reverse": True},
                    headers=admin_headers,
                )
                assert rev_409.status_code == 409
                assert rev_409.json()["code"] == "40910"
                assert rev_409.json()["data"]["cycle_path"][0] == rev_409.json()["data"]["cycle_path"][-1]

                rej_resp = await client.patch(
                    f"/api/admin/kg/series/{sid}/edges/{edge_id}",
                    json={"edge_status": "teacher_rejected"},
                    headers=admin_headers,
                )
                assert rej_resp.status_code == 200
                assert rej_resp.json()["data"]["edge"]["edge_status"] == "teacher_rejected"

                del_resp = await client.delete(
                    f"/api/admin/kg/series/{sid}/edges/{edge_id}",
                    headers=admin_headers,
                )
                assert del_resp.status_code == 200
                assert del_resp.json()["data"]["deleted"] is True

                # 5. Student/public upstream endpoint returns 1..4 hop Neo4j subgraph
                up_resp = await client.get(
                    f"/api/kg/series/{sid}/concepts/KP-003/upstream?max_hops=4",
                    headers=student_headers,
                )
                assert up_resp.status_code == 200
                up_data = up_resp.json()["data"]
                assert up_data["source"] == "neo4j"
                assert [a["kp_code"] for a in up_data["ancestors"]] == ["KP-002", "KP-001"]

                miss_resp = await client.get(
                    f"/api/kg/series/{sid}/concepts/KP-999/upstream?max_hops=4",
                    headers=student_headers,
                )
                assert miss_resp.status_code == 404
                assert miss_resp.json()["code"] == "40462"

                miss_series_resp = await client.get(
                    "/api/kg/series/999999999/concepts/KP-001/upstream?max_hops=4",
                    headers=student_headers,
                )
                assert miss_series_resp.status_code == 404
                assert miss_series_resp.json()["code"] == "40460"


@pytest.mark.asyncio
async def test_four_real_courses_project_idempotently_to_vm_neo4j() -> None:
    async with _real_stores() as drv:
        for sid in (3189, 3190, 3191, 3192):
            kp_row = await fetch_one(
                "SELECT COUNT(*) AS cnt FROM kg_knowledge_point WHERE series_id = %s",
                (sid,),
            )
            edge_row = await fetch_one(
                "SELECT COUNT(*) AS cnt FROM kg_prereq_edge WHERE series_id = %s AND edge_status = 'active'",
                (sid,),
            )
            expected_nodes = int(kp_row["cnt"])
            expected_edges = int(edge_row["cnt"])
            assert expected_nodes > 0, f"Course {sid} missing T11 KnowledgePoints in MySQL"

            r1 = await project_series_dag(sid, driver=drv)
            r2 = await project_series_dag(sid, driver=drv)

            assert r1.neo4j_status == "synced"
            assert r2.neo4j_status == "synced"
            assert (r1.node_count, r1.edge_count) == (expected_nodes, expected_edges)
            assert (r2.node_count, r2.edge_count) == (expected_nodes, expected_edges)
            assert _neo4j_counts(drv, sid) == (expected_nodes, expected_edges)


@pytest.mark.asyncio
async def test_recompile_preserves_teacher_verified_edges_in_mysql_and_neo4j() -> None:
    async with _real_stores() as drv:
        async with _sandbox_series(drv) as (sid, vid):
            nodes = [
                KnowledgePointNode(kp_code="KP-001", name="Foundations", primary_video_id=vid, primary_start_ms=0, primary_end_ms=30000),
                KnowledgePointNode(kp_code="KP-002", name="Intermediate", primary_video_id=vid, primary_start_ms=30000, primary_end_ms=60000),
                KnowledgePointNode(kp_code="KP-003", name="Advanced", primary_video_id=vid, primary_start_ms=60000, primary_end_ms=90000),
            ]
            initial_edges = [
                PrereqEdgeCandidate(from_kp_code="KP-001", to_kp_code="KP-002", weight=0.80, llm_conf=0.80, temporal_bonus=0.2, teacher_verified=False),
            ]
            await persist_series_dag(sid, build_clean_dag(nodes, initial_edges))
            await project_series_dag(sid, driver=drv)

            # Teacher adds and locks KP-001 -> KP-003
            await calibrate_add_edge(sid, "KP-001", "KP-003", teacher_verified=True, weight=0.95, driver=drv)

            # Simulate course re-extraction emitting only KP-002 -> KP-003 (and NOT KP-001 -> KP-003)
            locked = await load_locked_edges_from_db(sid)
            new_auto = [
                PrereqEdgeCandidate(from_kp_code="KP-002", to_kp_code="KP-003", weight=0.82, llm_conf=0.82, temporal_bonus=0.2, teacher_verified=False),
            ]
            locked_pairs = {(e.from_kp_code, e.to_kp_code) for e in locked}
            recompiled_dag = build_clean_dag(
                nodes,
                [e for e in new_auto if (e.from_kp_code, e.to_kp_code) not in locked_pairs] + locked,
            )
            await persist_series_dag(sid, recompiled_dag)
            await project_series_dag(sid, driver=drv)

            mysql_locked = await fetch_all(
                "SELECT from_kp_code, to_kp_code, teacher_verified, edge_status "
                "FROM kg_prereq_edge WHERE series_id = %s AND teacher_verified = 1",
                (sid,),
            )
            assert len(mysql_locked) == 1
            assert mysql_locked[0]["from_kp_code"] == "KP-001"
            assert mysql_locked[0]["to_kp_code"] == "KP-003"
            assert mysql_locked[0]["edge_status"] == "active"

            with drv.session() as session:
                neo4j_locked = session.run(
                    "MATCH (a:KnowledgePoint {series_id: $sid, source: 'kg_dag'})"
                    "-[r:PREREQUISITE {source: 'kg_dag', teacher_verified: true}]->"
                    "(b:KnowledgePoint {series_id: $sid, source: 'kg_dag'}) "
                    "RETURN a.kp_code AS src, b.kp_code AS dst",
                    sid=sid,
                ).data()
            assert neo4j_locked == [{"src": "KP-001", "dst": "KP-003"}]

            # If a locked edge is removed directly in MySQL while Neo4j was out of sync,
            # prune_missing_locked=True reconciles Neo4j to MySQL authority.
            async with transaction() as (_, cur):
                await cur.execute(
                    "DELETE FROM kg_prereq_edge WHERE series_id = %s AND from_kp_code = 'KP-001' AND to_kp_code = 'KP-003'",
                    (sid,),
                )
            reconciled = await project_series_dag(sid, prune_missing_locked=True, driver=drv)
            assert reconciled.locked_edge_count == 0
            assert _neo4j_counts(drv, sid) == (3, 1)

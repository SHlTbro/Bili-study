"""Teacher KG prerequisite calibration REST API and 1..4-hop upstream query endpoint (T12)."""
from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.auth import require_role
from app.auth.schemas import UserRole
from app.common.error_codes import (
    KG_COURSE_NOT_FOUND,
    KG_NODE_NOT_FOUND,
    KG_PREREQUISITE_CYCLE,
)
from app.common.exceptions import AppException
from app.core.resp import ok
from app.database import fetch_one
from app.domains.kg.dag_builder import PrerequisiteCycleError
from app.domains.kg.neo4j_repo import (
    calibrate_add_edge,
    calibrate_delete_edge,
    calibrate_patch_edge,
    get_series_graph_snapshot,
    project_series_dag,
    query_upstream_subgraph,
)

admin_router = APIRouter(
    prefix="/api/admin/kg",
    tags=["kg · 教师先修图谱校准"],
    dependencies=[Depends(require_role([UserRole.ADMIN, UserRole.MANAGER]))],
)

public_router = APIRouter(
    prefix="/api/kg",
    tags=["kg · 知识图谱（Neo4j 先修图）"],
)

router = APIRouter()


class CreateEdgeRequest(BaseModel):
    from_kp_code: str = Field(..., min_length=1, max_length=64, description="先修起点知识点编码")
    to_kp_code: str = Field(..., min_length=1, max_length=64, description="后继终点知识点编码")
    teacher_verified: bool = Field(True, description="是否锁定为教师校准边")
    weight: float | None = Field(None, ge=0.0, le=1.0, description="可选边权重")


class PatchEdgeRequest(BaseModel):
    teacher_verified: bool | None = Field(None, description="锁定或解锁该先修边")
    reverse: bool = Field(False, description="是否反转方向（带成环预检）")
    edge_status: Literal["active", "teacher_rejected"] | None = Field(
        None,
        description="更新边生命周期状态（active 或 teacher_rejected）",
    )


def _cycle_409_response(exc: PrerequisiteCycleError) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={
            "code": KG_PREREQUISITE_CYCLE,
            "message": exc.message,
            "data": {"cycle_path": exc.cycle_path},
        },
    )


async def _ensure_series_exists(series_id: int) -> None:
    row = await fetch_one("SELECT id FROM series WHERE id = %s LIMIT 1", (int(series_id),))
    if row is None:
        raise AppException(KG_COURSE_NOT_FOUND, f"课程系列不存在：{series_id}")


@admin_router.get("/series/{series_id}/graph", summary="获取课程先修图谱节点、边与 Neo4j 投影状态")
async def get_series_graph(series_id: int):
    await _ensure_series_exists(series_id)
    data = await get_series_graph_snapshot(series_id)
    return ok(data=data)


@admin_router.post("/series/{series_id}/project", summary="幂等投影课程先修 DAG 至 Neo4j（纯 Cypher 无 APOC）")
async def project_series_graph(series_id: int):
    await _ensure_series_exists(series_id)
    result = await project_series_dag(series_id, prune_missing_locked=True)
    return ok(data=asdict(result))


@admin_router.post("/series/{series_id}/edges", summary="新增或锁定教师校准先修边（成环拦截返 409）")
async def add_calibrated_edge(series_id: int, body: CreateEdgeRequest):
    await _ensure_series_exists(series_id)
    try:
        result = await calibrate_add_edge(
            series_id,
            body.from_kp_code,
            body.to_kp_code,
            teacher_verified=body.teacher_verified,
            weight=body.weight,
        )
    except PrerequisiteCycleError as exc:
        return _cycle_409_response(exc)
    return ok(data=result)


@admin_router.patch("/series/{series_id}/edges/{edge_id}", summary="锁定/解锁、反转方向或拒绝先修边")
async def patch_calibrated_edge(series_id: int, edge_id: int, body: PatchEdgeRequest):
    await _ensure_series_exists(series_id)
    try:
        result = await calibrate_patch_edge(
            series_id,
            edge_id,
            teacher_verified=body.teacher_verified,
            reverse=body.reverse,
            edge_status=body.edge_status,
        )
    except PrerequisiteCycleError as exc:
        return _cycle_409_response(exc)
    return ok(data=result)


@admin_router.delete("/series/{series_id}/edges/{edge_id}", summary="删除先修边并同步清理 Neo4j 关系")
async def delete_calibrated_edge(series_id: int, edge_id: int):
    await _ensure_series_exists(series_id)
    result = await calibrate_delete_edge(series_id, edge_id)
    return ok(data=result)


@public_router.get(
    "/series/{series_id}/concepts/{kp_code}/upstream",
    summary="查询知识点 1..4 跳上游先修子图（Neo4j 断连自动降级 MySQL）",
)
async def get_concept_upstream_subgraph(
    series_id: int,
    kp_code: str,
    max_hops: int = Query(4, ge=1, le=4, description="最大上游跳数（1..4）"),
):
    await _ensure_series_exists(series_id)
    result = await query_upstream_subgraph(series_id, kp_code, max_hops=max_hops)
    if result.get("target") is None:
        raise AppException(KG_NODE_NOT_FOUND, f"知识点不存在：{kp_code}")
    return ok(data=result)


router.include_router(admin_router)
router.include_router(public_router)

"""T02 Seam 4: GET /health/ready five-store readiness contract tests."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core import warmup
from app.routers import health


def _make_client() -> TestClient:
    app = FastAPI()
    app.include_router(health.router)
    return TestClient(app)


def _ready_warmup() -> dict:
    return {
        "status": "ready",
        "elapsed_ms": 120.0,
        "started_at": 1.0,
        "finished_at": 2.0,
        "components": {
            "bge_m3": {"ok": True, "elapsed_ms": 100.0, "detail": "ready"},
            "cloud_embed": {"ok": True, "elapsed_ms": 100.0, "detail": "ready"},
        },
    }


def _five_stores_detail(*, fail_store: str | None = None) -> dict:
    components = {
        "mysql": "ok",
        "milvus": {"status": "ok", "collection": "bili_study_v2_kb", "loaded": True, "row_count": 1238},
        "minio": "ok",
        "neo4j": "ok",
        "redis": {"status": "ok", "used_memory_human": "1.61M"},
    }
    if fail_store == "mysql":
        components["mysql"] = "error: connection refused"
    elif fail_store == "milvus":
        components["milvus"] = {"status": "ok", "collection": "bili_study_v2_kb", "loaded": False, "row_count": 0}
    elif fail_store == "minio":
        components["minio"] = "error: bucket absent"
    elif fail_store == "neo4j":
        components["neo4j"] = "error: unauthorized"
    elif fail_store == "redis":
        components["redis"] = "degraded: timeout"
    return {"status": "ok" if fail_store is None else "degraded", "components": components}


def test_health_ready_passes_with_five_active_stores_and_no_mongodb(monkeypatch) -> None:
    monkeypatch.setattr(warmup, "snapshot", _ready_warmup)
    monkeypatch.setattr(health.settings, "NEO4J_ENABLED", True)

    async def fake_detail():
        return _five_stores_detail()

    monkeypatch.setattr(health, "health_detail", fake_detail)
    client = _make_client()
    resp = client.get("/health/ready")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ready"
    assert body["stores"] == {
        "mysql": True,
        "milvus": True,
        "minio": True,
        "neo4j": True,
        "redis": True,
    }
    assert "mongodb" not in body["stores"]


def test_health_ready_returns_503_when_any_of_five_stores_fails(monkeypatch) -> None:
    monkeypatch.setattr(warmup, "snapshot", _ready_warmup)
    monkeypatch.setattr(health.settings, "NEO4J_ENABLED", True)
    client = _make_client()

    for broken in ("mysql", "milvus", "minio", "neo4j", "redis"):
        async def fake_detail(target=broken):
            return _five_stores_detail(fail_store=target)

        monkeypatch.setattr(health, "health_detail", fake_detail)
        resp = client.get("/health/ready")
        assert resp.status_code == 503, f"Expected 503 when {broken} fails, got {resp.status_code}"
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["stores"][broken] is False


def test_health_ready_does_not_block_on_optional_reranker_warmup(monkeypatch) -> None:
    def running_warmup_with_primary_ready() -> dict:
        return {
            "status": "running",
            "elapsed_ms": None,
            "started_at": "2026-12-09T20:32:44",
            "finished_at": None,
            "components": {
                "bge_m3": {"ok": True, "elapsed_ms": 2100.0, "detail": "BGE-M3 ready"},
            },
        }

    monkeypatch.setattr(health.settings, "EMBED_BACKEND", "cuda")
    monkeypatch.setattr(health.settings, "NEO4J_ENABLED", True)
    monkeypatch.setattr(warmup, "snapshot", running_warmup_with_primary_ready)

    async def fake_detail():
        return _five_stores_detail()

    monkeypatch.setattr(health, "health_detail", fake_detail)
    client = _make_client()
    resp = client.get("/health/ready")
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "ready"

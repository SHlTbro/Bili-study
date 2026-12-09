"""T02 Seam 3: .env.example and local .env dotenv parsing contract tests."""
from __future__ import annotations

import logging
from pathlib import Path

from dotenv import dotenv_values

AGENT_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = AGENT_ROOT / ".env.example"
LOCAL_ENV = AGENT_ROOT / ".env"


def _parse_with_warnings(path: Path) -> tuple[dict[str, str | None], list[str]]:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {path}"
    raw.decode("utf-8", errors="strict")

    warnings: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            warnings.append(record.getMessage())

    dotenv_logger = logging.getLogger("dotenv.main")
    handler = _Capture()
    dotenv_logger.addHandler(handler)
    try:
        parsed = dotenv_values(path)
    finally:
        dotenv_logger.removeHandler(handler)
    return parsed, warnings


def test_env_example_targets_vm_five_stores_with_zero_parse_warnings() -> None:
    assert ENV_EXAMPLE.is_file(), f"Missing {ENV_EXAMPLE}"
    parsed, warnings = _parse_with_warnings(ENV_EXAMPLE)
    assert warnings == [], f"python-dotenv warnings in .env.example: {warnings}"

    assert parsed.get("DEBUG") == "false"
    assert parsed.get("MYSQL_HOST") == "192.168.85.101"
    assert parsed.get("MYSQL_PORT") == "3306"
    assert parsed.get("MYSQL_DATABASE") == "bili_study_v2"
    assert parsed.get("MILVUS_URI") == "http://192.168.85.101:19530"
    assert parsed.get("MILVUS_COLLECTION") == "bili_study_v2_kb"
    assert parsed.get("MINIO_ENDPOINT") == "192.168.85.101:9000"
    assert parsed.get("NEO4J_ENABLED") == "true"
    assert parsed.get("NEO4J_URI") == "bolt://192.168.85.101:7687"
    assert parsed.get("REDIS_URL") == "redis://192.168.85.101:6379/0"

    for deprecated_key in ("MONGO_URI", "MONGO_DB", "STATE_BACKEND"):
        assert deprecated_key not in parsed, f"Deprecated key {deprecated_key} still in .env.example"

    for secret_key in ("MYSQL_PASSWORD", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY", "NEO4J_PASSWORD", "LLM_API_KEY", "JWT_SECRET"):
        val = (parsed.get(secret_key) or "").strip()
        assert val in ("", "REPLACE_ME"), f"Secret {secret_key} must not contain a real credential in .env.example"


def test_local_env_when_present_loads_with_zero_parse_warnings() -> None:
    if not LOCAL_ENV.is_file():
        return
    parsed, warnings = _parse_with_warnings(LOCAL_ENV)
    assert warnings == [], f"python-dotenv warnings in local .env: {warnings}"
    assert parsed.get("MYSQL_HOST") == "192.168.85.101"
    assert parsed.get("MYSQL_DATABASE") == "bili_study_v2"
    assert parsed.get("MILVUS_COLLECTION") == "bili_study_v2_kb"
    assert "MONGO_URI" not in parsed

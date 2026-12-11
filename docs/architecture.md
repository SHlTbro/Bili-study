# System Architecture (`Bili-Study v2`)

> Evergreen architecture reference. Edit this file in place when topology or module boundaries change; do not create versioned copies.

## 1. Runtime & Storage Topology

```text
Host (Windows 10 · RTX 4060 8GB)                     CentOS 7 VM (192.168.85.101 · 7.6GB RAM)
├── bili-study-frontend (:3322)                      ├── MySQL 8 (:3306)         -> bili_study_v2 (OLTP & READY authority)
│   ├── public/*.html (19 clay-style pages)          ├── Milvus 2.5 (:19530)     -> 1024-dim BGE-M3 dense+sparse hybrid
│   └── Next.js shell (/api/*, /media/* proxy)       │   └── Attu (:7000)        -> Vector inspection UI
└── bili-study-agent (:9988, Python 3.11)            ├── MinIO (:9000 / :9001)   -> Original MP4s & VideoArtifact blobs
    ├── Local GPU: bge-m3 + bge-reranker-v2-m3       ├── Neo4j (:7474 / :7687)   -> Pure-Cypher DAG projection (no APOC)
    ├── Offline CLI: faster-whisper + MinerU         └── Redis 7 (:6379 / :6377) -> Semantic cache, leases, rate limits
    └── Cloud LLM: Async multi-provider endpoints
```

## 2. Core Thesis Pillars (D + B + C)

| Pillar | Target Modules | Responsibility | Status |
|---|---|---|---|
| **D · Evidence-Anchored Assessment** | `app/domains/video_learning/{bloom_schemas,exercise_pipeline,diagnosis}.py` | Bloom 4-tier `PydanticAI` generation, deterministic `SourceWindow` binding, two-stage Blind Solver + Critic, O(1) misconception diagnosis & variant pool | T08–T09 landed, T10 planned |
| **B · Prerequisite DAG & Remediation** | `app/domains/kg/{extractor,dag_builder,neo4j_repo,calibrate_router}.py`, `app/domains/review/mastery/` | Multi-part `KnowledgePoint` extraction, deterministic cycle-breaking DAG, pure-Cypher Neo4j projection, `pyBKT × py-fsrs` mastery decay & MP-MRP `RemediationPath` | Planned (T11–T14) |
| **C · Async Lightweight Tutoring** | `app/core/{providers,gpu_guard}.py`, `app/ai_engine/` | Multi-provider LLM circuit breaker, RTX 4060 VRAM guard + Redis offline lease, `EduHarness` (`StudyScope` auth, zero-recall recovery, Int8 semantic cache, 48-char Socratic window), 4-node LangGraph | Planned (T04–T07) |

## 3. Preserved Legacy Backbone

- **Video Knowledge Compiler (`app/domains/video_learning/`)**: Original MP4 playback remains authoritative; transcript/ASR/summary/mindmap/vector ingestion are rebuildable derived assets gated by `READY` publication status.
- **Core Learning & Auth (`app/auth/`, `app/domains/{course,course_admin,enrollment,learning,question_admin,review}/`, `app/gamification/`, `app/progress/`, `app/interactive/quiz/`, `app/knowledge/`)**: Retained and exposed over FastAPI `:9988`.
- **Transitional `app/ai/`**: Kept temporarily for `/api/chat/stream` compatibility during T01–T06; scheduled for removal in T07 (see [ADR-0004](adr/0004-lightweight-eduharness-over-9node-graph.md)).

## 4. Related Decisions

- [ADR-0001: Keep Clay HTML Frontend](adr/0001-keep-clay-html-drop-legacy-react.md)
- [ADR-0002: Unified VM Five Stores](adr/0002-unified-vm-five-stores-drop-mongodb.md)
- [ADR-0003: RTX 4060 GPU Guard](adr/0003-rtx4060-gpu-guard-and-redis-lease.md)
- [ADR-0004: Lightweight EduHarness](adr/0004-lightweight-eduharness-over-9node-graph.md)
- [ADR-0005: Deterministic Quiz Verification](adr/0005-deterministic-source-window-dual-verify-quiz.md)
- [ADR-0006: MySQL Prereq Authority & Pure Cypher](adr/0006-mysql-prereq-authority-pure-cypher-neo4j.md)
- [ADR-0007: Mastery Subpackage Isolation](adr/0007-isolate-mastery-under-review-subpackage.md)

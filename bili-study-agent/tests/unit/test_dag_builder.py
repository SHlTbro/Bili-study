"""TDD suite for T11 deterministic prerequisite DAG builder and KG extractor."""
from __future__ import annotations

import json
import random
from dataclasses import asdict

import pytest

from app.domains.kg.dag_builder import (
    KnowledgePointNode,
    PrereqEdgeCandidate,
    PrerequisiteCycleError,
    build_clean_dag,
)


def _node(kp_code: str, name: str | None = None) -> KnowledgePointNode:
    return KnowledgePointNode(kp_code=kp_code, name=name or kp_code)


def _edge(
    from_kp: str,
    to_kp: str,
    *,
    weight: float = 0.8,
    llm_conf: float = 0.8,
    temporal_bonus: float = 0.24,
    violates_temporal: bool = False,
    teacher_verified: bool = False,
    edge_status: str = "active",
) -> PrereqEdgeCandidate:
    return PrereqEdgeCandidate(
        from_kp_code=from_kp,
        to_kp_code=to_kp,
        weight=weight,
        llm_conf=llm_conf,
        temporal_bonus=temporal_bonus,
        violates_temporal=violates_temporal,
        teacher_verified=teacher_verified,
        edge_status=edge_status,
    )


def test_build_clean_dag_acyclic_graph_and_topo_levels() -> None:
    nodes = [_node("KP-003"), _node("KP-001"), _node("KP-004"), _node("KP-002")]
    edges = [
        _edge("KP-001", "KP-002", weight=0.85),
        _edge("KP-002", "KP-003", weight=0.88),
        # teacher_rejected edge must be excluded from active graph
        _edge("KP-003", "KP-004", weight=0.7, edge_status="teacher_rejected"),
    ]

    result = build_clean_dag(nodes, edges)

    assert [(e.from_kp_code, e.to_kp_code) for e in result.active_edges] == [
        ("KP-001", "KP-002"),
        ("KP-002", "KP-003"),
    ]
    assert result.pruned_edges == ()
    assert result.topo_levels == {
        "KP-001": 0,
        "KP-002": 1,
        "KP-003": 2,
        "KP-004": 0,
    }


def test_build_clean_dag_breaks_cycles_by_temporal_then_weight_then_lex() -> None:
    nodes = [_node("KP-001"), _node("KP-002"), _node("KP-003")]
    # Cycle KP-001 -> KP-002 -> KP-003 -> KP-001:
    # KP-003 -> KP-001 has highest weight (0.95), but violates_temporal=True so it MUST be pruned first.
    edges = [
        _edge("KP-001", "KP-002", weight=0.60, violates_temporal=False),
        _edge("KP-002", "KP-003", weight=0.55, violates_temporal=False),
        _edge("KP-003", "KP-001", weight=0.95, violates_temporal=True),
    ]

    result = build_clean_dag(nodes, edges)

    assert [(e.from_kp_code, e.to_kp_code) for e in result.active_edges] == [
        ("KP-001", "KP-002"),
        ("KP-002", "KP-003"),
    ]
    assert len(result.pruned_edges) == 1
    assert result.pruned_edges[0].from_kp_code == "KP-003"
    assert result.pruned_edges[0].to_kp_code == "KP-001"
    assert result.pruned_edges[0].edge_status == "pruned_cycle"
    assert result.topo_levels == {"KP-001": 0, "KP-002": 1, "KP-003": 2}


def test_build_clean_dag_breaks_cycle_by_lowest_weight_and_lex_tiebreak() -> None:
    # Two same-temporal cycles:
    # 1) A -> B -> C -> A with weights (0.8, 0.4, 0.9): lowest weight B -> C pruned.
    # 2) D -> E -> D with equal weights (0.5, 0.5): lex smaller (D, E) pruned over (E, D).
    nodes = [_node(k) for k in ("A", "B", "C", "D", "E")]
    edges = [
        _edge("A", "B", weight=0.8),
        _edge("B", "C", weight=0.4),
        _edge("C", "A", weight=0.9),
        _edge("D", "E", weight=0.5),
        _edge("E", "D", weight=0.5),
        _edge("D", "D", weight=0.99),  # self-loop must be pruned
    ]

    result = build_clean_dag(nodes, edges)

    pruned_pairs = {(e.from_kp_code, e.to_kp_code): e.edge_status for e in result.pruned_edges}
    assert pruned_pairs == {
        ("B", "C"): "pruned_cycle",
        ("D", "D"): "pruned_cycle",
        ("D", "E"): "pruned_cycle",
    }
    assert [(e.from_kp_code, e.to_kp_code) for e in result.active_edges] == [
        ("A", "B"),
        ("C", "A"),
        ("E", "D"),
    ]


def test_build_clean_dag_handles_nested_multi_cycles() -> None:
    # Nested figure-8 SCC: A -> B -> C -> A and B -> D -> B
    nodes = [_node(k) for k in ("A", "B", "C", "D")]
    edges = [
        _edge("A", "B", weight=0.9),
        _edge("B", "C", weight=0.8),
        _edge("C", "A", weight=0.7, violates_temporal=True),
        _edge("B", "D", weight=0.85),
        _edge("D", "B", weight=0.3),
    ]

    result = build_clean_dag(nodes, edges)

    assert [(e.from_kp_code, e.to_kp_code) for e in result.pruned_edges] == [
        ("C", "A"),
        ("D", "B"),
    ]
    assert [(e.from_kp_code, e.to_kp_code) for e in result.active_edges] == [
        ("A", "B"),
        ("B", "C"),
        ("B", "D"),
    ]


def test_build_clean_dag_never_prunes_teacher_verified_edge_in_mixed_cycle() -> None:
    nodes = [_node(k) for k in ("A", "B", "C")]
    # C -> A violates temporal and has lower weight (0.2), BUT is teacher_verified=True.
    # Therefore A -> B (0.9) or B -> C (0.8) must be pruned instead -> B -> C (0.8).
    edges = [
        _edge("A", "B", weight=0.9),
        _edge("B", "C", weight=0.8),
        _edge("C", "A", weight=0.2, violates_temporal=True, teacher_verified=True),
    ]

    result = build_clean_dag(nodes, edges)

    assert [(e.from_kp_code, e.to_kp_code) for e in result.pruned_edges] == [("B", "C")]
    assert ("C", "A") in [(e.from_kp_code, e.to_kp_code) for e in result.active_edges]
    assert result.topo_levels == {"C": 0, "A": 1, "B": 2}


@pytest.mark.parametrize(
    ("edges", "expected_cycle_len"),
    [
        (
            [
                _edge("KP-1", "KP-2", teacher_verified=True),
                _edge("KP-2", "KP-3", teacher_verified=True),
                _edge("KP-3", "KP-1", teacher_verified=True),
            ],
            4,
        ),
        (
            [
                _edge("KP-1", "KP-2", teacher_verified=True),
                _edge("KP-2", "KP-1", teacher_verified=True),
                _edge("KP-2", "KP-3", teacher_verified=False),
            ],
            3,
        ),
        (
            [
                _edge("KP-1", "KP-1", teacher_verified=True),
            ],
            2,
        ),
    ],
)
def test_build_clean_dag_fails_closed_on_teacher_verified_cycle(
    edges: list[PrereqEdgeCandidate],
    expected_cycle_len: int,
) -> None:
    nodes = [_node("KP-1"), _node("KP-2"), _node("KP-3")]

    with pytest.raises(PrerequisiteCycleError) as exc_info:
        build_clean_dag(nodes, edges)

    err = exc_info.value
    assert err.code == "40910"
    assert err.http_status == 409
    assert len(err.cycle_path) == expected_cycle_len
    assert err.cycle_path[0] == err.cycle_path[-1]


def test_build_clean_dag_conservative_transitive_reduction_preserves_teacher_verified() -> None:
    nodes = [_node(k) for k in ("A", "B", "C", "D")]
    # A->B->C with auto shortcut A->C (redundant_transitive)
    # B->C->D with teacher_verified shortcut B->D (MUST stay active!)
    edges = [
        _edge("A", "B", weight=0.9),
        _edge("B", "C", weight=0.9),
        _edge("A", "C", weight=0.7, teacher_verified=False),
        _edge("C", "D", weight=0.9),
        _edge("B", "D", weight=0.6, teacher_verified=True),
    ]

    result = build_clean_dag(nodes, edges)

    active_pairs = {(e.from_kp_code, e.to_kp_code): e for e in result.active_edges}
    assert ("A", "C") not in active_pairs
    assert ("B", "D") in active_pairs
    assert active_pairs[("B", "D")].teacher_verified is True
    assert active_pairs[("B", "D")].edge_status == "active"

    assert len(result.pruned_edges) == 1
    assert result.pruned_edges[0].from_kp_code == "A"
    assert result.pruned_edges[0].to_kp_code == "C"
    assert result.pruned_edges[0].edge_status == "redundant_transitive"


def _assert_shuffle_determinism(
    nodes: list[KnowledgePointNode],
    edges: list[PrereqEdgeCandidate],
    seeds: tuple[int, ...],
) -> None:
    serialized_runs: list[str] = []
    for seed in seeds:
        shuffled_nodes = list(nodes)
        shuffled_edges = list(edges)
        rng = random.Random(seed)
        rng.shuffle(shuffled_nodes)
        rng.shuffle(shuffled_edges)

        res = build_clean_dag(shuffled_nodes, shuffled_edges)
        payload = json.dumps(
            {
                "active_edges": [asdict(e) for e in res.active_edges],
                "pruned_edges": [asdict(e) for e in res.pruned_edges],
                "topo_levels": res.topo_levels,
            },
            ensure_ascii=False,
            sort_keys=False,
        )
        serialized_runs.append(payload)

    assert len(set(serialized_runs)) == 1


def test_build_clean_dag_byte_identical_across_5_random_shuffles() -> None:
    nodes = [_node(f"KP-{i:03d}") for i in range(1, 8)]
    base_edges = [
        _edge("KP-001", "KP-002", weight=0.90),
        _edge("KP-002", "KP-003", weight=0.85),
        _edge("KP-001", "KP-003", weight=0.70),  # transitive redundant
        _edge("KP-003", "KP-001", weight=0.95, violates_temporal=True),  # cycle + temporal violation
        _edge("KP-003", "KP-004", weight=0.88),
        _edge("KP-004", "KP-005", weight=0.82),
        _edge("KP-005", "KP-003", weight=0.40),  # cycle
        _edge("KP-004", "KP-006", weight=0.75, teacher_verified=True),
        _edge("KP-006", "KP-007", weight=0.80),
        _edge("KP-004", "KP-007", weight=0.65, teacher_verified=True),  # locked transitive kept
        _edge("KP-007", "KP-006", weight=0.91, violates_temporal=True),  # cycle with locked edge
    ]
    _assert_shuffle_determinism(nodes, base_edges, (11, 29, 101, 409, 997))


def test_normalize_micro_clip_window_enforces_30_to_180_seconds() -> None:
    from app.domains.kg.extractor import normalize_micro_clip_window

    # Short 10s span expands symmetrically/forward to 30s within video duration
    assert normalize_micro_clip_window(50_000, 60_000, duration_ms=300_000) == (50_000, 80_000)
    # Near end of video: pulls start backward to preserve 30s when possible
    assert normalize_micro_clip_window(290_000, 295_000, duration_ms=300_000) == (270_000, 300_000)
    # Long 260s span caps to 180s
    assert normalize_micro_clip_window(10_000, 270_000, duration_ms=400_000) == (10_000, 190_000)
    # Very short total video (< 30s) clamps cleanly to [0, duration_ms]
    assert normalize_micro_clip_window(2_000, 10_000, duration_ms=20_000) == (0, 20_000)


def test_merge_concepts_across_parts_union_find_and_earliest_anchor() -> None:
    from app.domains.kg.extractor import RawConceptMention, merge_concepts_across_parts

    # Build unit vectors in 1024-dim space:
    # e1 and e2 have cosine ~ 0.96 >= 0.88 -> MUST merge!
    # e3 is orthogonal -> MUST NOT merge.
    def _unit(primary_idx: int, tilt_idx: int | None = None, tilt: float = 0.0) -> list[float]:
        vec = [0.0] * 1024
        vec[primary_idx] = 1.0
        if tilt_idx is not None:
            vec[tilt_idx] = tilt
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    v_a1 = _unit(0)
    v_a2 = _unit(0, 1, 0.25)  # cos = 1 / sqrt(1.0625) ~= 0.9701 >= 0.88
    v_b = _unit(2)  # orthogonal to v_a*

    mentions = [
        # Later lesson appears first in input order to verify earliest anchor selection
        RawConceptMention(
            name="动态规划思想",
            aliases=("DP",),
            lesson_order=3,
            video_id=203,
            start_ms=40_000,
            end_ms=100_000,
            duration_ms=300_000,
            embedding=v_a2,
        ),
        RawConceptMention(
            name="动态规划",
            aliases=("Dynamic Programming",),
            lesson_order=1,
            video_id=201,
            start_ms=15_000,
            end_ms=95_000,
            duration_ms=300_000,
            embedding=v_a1,
        ),
        # Alias-matched mention (different vector, but normalized alias hits "dp")
        RawConceptMention(
            name="DP 状态转移",
            aliases=("dp",),
            lesson_order=4,
            video_id=204,
            start_ms=5_000,
            end_ms=65_000,
            duration_ms=300_000,
            embedding=_unit(5),
        ),
        RawConceptMention(
            name="二分查找",
            aliases=("Binary Search",),
            lesson_order=2,
            video_id=202,
            start_ms=12_000,
            end_ms=72_000,
            duration_ms=300_000,
            embedding=v_b,
        ),
    ]

    merged, alias_to_kp = merge_concepts_across_parts(mentions)

    assert len(merged) == 2
    # Earliest mention in lesson 1 should become KP-001 with primary_video_id=201
    kp_dp = merged[0]
    assert kp_dp.kp_code == "KP-001"
    assert kp_dp.name == "动态规划"
    assert kp_dp.primary_video_id == 201
    assert kp_dp.primary_start_ms == 15_000
    assert kp_dp.primary_end_ms == 95_000
    assert {"动态规划", "动态规划思想", "DP 状态转移", "Dynamic Programming", "DP"}.issubset(
        set(kp_dp.aliases)
    )
    assert alias_to_kp["动态规划"] == "KP-001"
    assert alias_to_kp["dp"] == "KP-001"
    assert merged[1].kp_code == "KP-002"
    assert merged[1].name == "二分查找"


def test_compute_prereq_weight_matches_temporal_prior_formula() -> None:
    import math
    from app.domains.kg.extractor import compute_prereq_weight

    # Same lesson, forward order: exp(-0.15 * 0) = 1.0 -> 0.70*0.8 + 0.30*1.0 = 0.86
    w_same, bonus_same, viol_same = compute_prereq_weight(
        llm_conf=0.8,
        from_lesson=1,
        from_start_ms=10_000,
        to_lesson=1,
        to_start_ms=50_000,
    )
    assert viol_same is False
    assert bonus_same == pytest.approx(0.30, abs=1e-6)
    assert w_same == pytest.approx(0.86, abs=1e-6)

    # Cross lesson (lesson 1 -> lesson 3): delta = 2 -> 0.30 * exp(-0.30)
    w_cross, bonus_cross, viol_cross = compute_prereq_weight(
        llm_conf=0.9,
        from_lesson=1,
        from_start_ms=10_000,
        to_lesson=3,
        to_start_ms=5_000,
    )
    expected_bonus = 0.30 * math.exp(-0.15 * 2)
    assert viol_cross is False
    assert bonus_cross == pytest.approx(expected_bonus, abs=1e-6)
    assert w_cross == pytest.approx(0.70 * 0.9 + expected_bonus, abs=1e-6)

    # Reverse temporal order (lesson 3 -> lesson 1): bonus = 0.0, violates_temporal = True
    w_rev, bonus_rev, viol_rev = compute_prereq_weight(
        llm_conf=0.95,
        from_lesson=3,
        from_start_ms=5_000,
        to_lesson=1,
        to_start_ms=10_000,
    )
    assert viol_rev is True
    assert bonus_rev == 0.0
    assert w_rev == pytest.approx(0.70 * 0.95, abs=1e-6)


@pytest.mark.asyncio
async def test_extract_series_concepts_end_to_end_with_boundary_providers() -> None:
    from app.core.providers import EmbeddingResult, LLMCompletionResult, ModelTier
    from app.domains.kg.extractor import LessonArtifactInput, extract_series_concepts

    class FakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages, *, tier=ModelTier.FAST, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            prompt = str(messages[-1]["content"])
            if "第 1 课" in prompt:
                body = json.dumps(
                    {
                        "concepts": [
                            {
                                "name": "哈希表",
                                "aliases": ["HashMap"],
                                "start_ms": 5_000,
                                "end_ms": 45_000,
                                "is_full_explanation": True,
                            },
                            {
                                "name": "前缀和",
                                "aliases": ["Prefix Sum"],
                                "start_ms": 60_000,
                                "end_ms": 110_000,
                                "is_full_explanation": True,
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            elif "第 2 课" in prompt:
                body = json.dumps(
                    {
                        "concepts": [
                            {
                                "name": "哈希映射",
                                "aliases": ["HashMap"],
                                "start_ms": 10_000,
                                "end_ms": 50_000,
                                "is_full_explanation": False,
                            },
                            {
                                "name": "两数之和",
                                "aliases": ["Two Sum"],
                                "start_ms": 60_000,
                                "end_ms": 120_000,
                                "is_full_explanation": True,
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            else:
                # Edge induction step returning a forward edge + a reverse-temporal cycle edge
                body = json.dumps(
                    {
                        "edges": [
                            {"from_kp": "KP-001", "to_kp": "KP-002", "confidence": 0.9},
                            {"from_kp": "KP-002", "to_kp": "KP-003", "confidence": 0.85},
                            {"from_kp": "KP-003", "to_kp": "KP-001", "confidence": 0.92},
                        ]
                    },
                    ensure_ascii=False,
                )
            return LLMCompletionResult(
                content=body,
                tier=ModelTier.FAST,
                model="fake-llm",
                provider_fingerprint="fake://llm",
            )

        def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    class FakeEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            vecs: list[list[float]] = []
            for idx, txt in enumerate(texts):
                vec = [0.0] * 1024
                if "哈希" in txt or "Hash" in txt:
                    vec[0] = 1.0
                elif "前缀" in txt:
                    vec[1] = 1.0
                else:
                    vec[min(10 + idx, 1023)] = 1.0
                vecs.append(vec)
            return EmbeddingResult(vectors=vecs, dim=1024, backend="fake_bge_m3", model="BAAI/bge-m3")

    lessons = [
        LessonArtifactInput(
            series_id=3189,
            lesson_order=1,
            video_id=101,
            title="第 1 课 基础数据结构",
            duration_ms=200_000,
            segments=(
                (5_000, 45_000, "首先讲解哈希表的散列冲突与 O(1) 查找。"),
                (60_000, 110_000, "接着讲解前缀和区间求和技巧。"),
            ),
            summary_overview="讲解哈希表与前缀和",
        ),
        LessonArtifactInput(
            series_id=3189,
            lesson_order=2,
            video_id=102,
            title="第 2 课 双指针与哈希应用",
            duration_ms=200_000,
            segments=(
                (10_000, 50_000, "回顾哈希映射定位目标值。"),
                (60_000, 120_000, "结合哈希映射实现两数之和。"),
            ),
            summary_overview="两数之和实战",
        ),
        # Empty-transcript lesson must be skipped safely without crashing
        LessonArtifactInput(
            series_id=3189,
            lesson_order=3,
            video_id=103,
            title="第 3 课 空字幕测试",
            duration_ms=100_000,
            segments=(),
            summary_overview="",
        ),
    ]

    existing_locked = [
        _edge("KP-001", "KP-003", weight=0.99, teacher_verified=True),
    ]

    extraction = await extract_series_concepts(
        3189,
        lessons=lessons,
        existing_locked_edges=existing_locked,
        llm_provider=FakeLLM(),
        embedding_provider=FakeEmbedder(),
    )

    assert len(extraction.dag.nodes) == 3  # 哈希表 + 哈希映射 merged into KP-001
    assert extraction.dag.nodes[0].primary_video_id == 101
    assert any(
        e.from_kp_code == "KP-003" and e.to_kp_code == "KP-001" and e.edge_status == "pruned_cycle"
        for e in extraction.dag.pruned_edges
    )
    # Teacher-locked transitive edge KP-001 -> KP-003 must remain active!
    assert any(
        e.from_kp_code == "KP-001" and e.to_kp_code == "KP-003" and e.teacher_verified
        for e in extraction.dag.active_edges
    )


async def _open_real_mysql_connection():
    import os
    from dotenv import load_dotenv

    load_dotenv(".env")
    host = os.getenv("MYSQL_HOST", "")
    pwd = os.getenv("MYSQL_PASSWORD", "")
    if not host or not pwd or pwd == "ci-placeholder-password":
        return None

    import asyncmy

    return await asyncmy.connect(
        host=host,
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=pwd,
        db=os.getenv("MYSQL_DATABASE", "bili_study_v2"),
        charset="utf8mb4",
        autocommit=False,
    )


@pytest.mark.asyncio
async def test_persist_series_dag_idempotent_upsert_protects_teacher_verified() -> None:
    from app.domains.kg.extractor import persist_series_dag

    nodes = [
        KnowledgePointNode(
            kp_code="KP-T1",
            name="测试概念1",
            aliases=("Test1",),
            primary_video_id=101,
            primary_start_ms=10_000,
            primary_end_ms=50_000,
        ),
        KnowledgePointNode(
            kp_code="KP-T2",
            name="测试概念2",
            aliases=("Test2",),
            primary_video_id=101,
            primary_start_ms=60_000,
            primary_end_ms=110_000,
        ),
    ]
    dag1 = build_clean_dag(
        nodes,
        [_edge("KP-T1", "KP-T2", weight=0.99, llm_conf=0.99, teacher_verified=True)],
    )
    dag2 = build_clean_dag(
        nodes,
        [_edge("KP-T1", "KP-T2", weight=0.45, llm_conf=0.45, teacher_verified=False)],
    )

    class _RecordingCursor:
        def __init__(self) -> None:
            self.executed: list[tuple[str, tuple]] = []

        async def execute(self, sql: str, params: tuple = ()) -> None:
            self.executed.append((sql, params))

        async def fetchall(self):
            return []

    stub_cur = _RecordingCursor()
    summary = await persist_series_dag(3189, dag2, cursor=stub_cur)
    assert summary["upserted_kps"] == 2
    assert summary["upserted_edges"] == 1
    edge_sqls = [sql for sql, _ in stub_cur.executed if "kg_prereq_edge" in sql and "ON DUPLICATE KEY UPDATE" in sql]
    assert len(edge_sqls) == 1
    assert "teacher_verified = 1" in edge_sqls[0]
    assert "teacher_rejected" in edge_sqls[0]

    conn = await _open_real_mysql_connection()
    if conn is None:
        return
    try:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id FROM session_video ORDER BY id ASC LIMIT 1")
            vid_row = await cur.fetchone()
            assert vid_row is not None
            video_id = int(vid_row[0])

            real_nodes = [
                KnowledgePointNode(
                    kp_code="KP-T1",
                    name="测试概念1",
                    aliases=("Test1",),
                    primary_video_id=video_id,
                    primary_start_ms=10_000,
                    primary_end_ms=50_000,
                ),
                KnowledgePointNode(
                    kp_code="KP-T2",
                    name="测试概念2",
                    aliases=("Test2",),
                    primary_video_id=video_id,
                    primary_start_ms=60_000,
                    primary_end_ms=110_000,
                ),
            ]
            await persist_series_dag(3189, build_clean_dag(real_nodes, dag1.active_edges), cursor=cur)
            await persist_series_dag(3189, build_clean_dag(real_nodes, dag2.active_edges), cursor=cur)

            await cur.execute(
                """
                SELECT COUNT(*), MAX(weight), MAX(teacher_verified), MAX(edge_status)
                FROM kg_prereq_edge
                WHERE series_id = %s AND from_kp_code = %s AND to_kp_code = %s
                """,
                (3189, "KP-T1", "KP-T2"),
            )
            row = await cur.fetchone()
            assert row is not None
            assert int(row[0]) == 1
            assert float(row[1]) == pytest.approx(0.99, abs=1e-4)
            assert int(row[2]) == 1
            assert str(row[3]) == "active"

            await cur.execute(
                "SELECT COUNT(*) FROM kg_knowledge_point WHERE series_id = %s AND kp_code IN ('KP-T1','KP-T2')",
                (3189,),
            )
            kp_count = await cur.fetchone()
            assert kp_count is not None and int(kp_count[0]) == 2
        await conn.rollback()
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_persist_series_dag_deletes_stale_unreferenced_kps_while_protecting_locked() -> None:
    from app.domains.kg.extractor import persist_series_dag

    class _StaleKpCursor:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple]] = []

        async def execute(self, sql: str, params: tuple = ()) -> None:
            self.calls.append((sql, params))

        async def fetchall(self):
            last_sql = self.calls[-1][0]
            if "FROM kg_prereq_edge" in last_sql and "teacher_verified = 1" in last_sql:
                return [("KP-OLD-LOCKED", "KP-KEEP")]
            if "FROM kg_knowledge_point" in last_sql:
                return [(10, "KP-KEEP"), (11, "KP-OLD-LOCKED"), (12, "KP-OLD-AUTO")]
            return []

    nodes_run2 = [
        KnowledgePointNode(
            kp_code="KP-KEEP",
            name="保留节点",
            aliases=(),
            primary_video_id=101,
            primary_start_ms=0,
            primary_end_ms=30_000,
        )
    ]
    stub_cur = _StaleKpCursor()
    stats = await persist_series_dag(3189, build_clean_dag(nodes_run2, []), cursor=stub_cur)
    assert stats["deleted_stale_kps"] == 1
    delete_kp_calls = [
        (sql, params) for sql, params in stub_cur.calls if "DELETE FROM kg_knowledge_point" in sql
    ]
    assert len(delete_kp_calls) == 1
    assert delete_kp_calls[0][1] == (12,)

    conn = await _open_real_mysql_connection()
    if conn is None:
        return
    try:
        async with conn.cursor() as cur:
            await cur.execute("SELECT id FROM session_video ORDER BY id ASC LIMIT 1")
            vid_row = await cur.fetchone()
            assert vid_row is not None
            video_id = int(vid_row[0])

            k_keep = KnowledgePointNode("KP-KEEP-T", "保留", (), video_id, 0, 30_000)
            k_locked = KnowledgePointNode("KP-LOCK-T", "锁定旧点", (), video_id, 0, 30_000)
            k_stale = KnowledgePointNode("KP-STALE-T", "可删旧点", (), video_id, 30_000, 60_000)
            dag1 = build_clean_dag(
                [k_keep, k_locked, k_stale],
                [_edge("KP-LOCK-T", "KP-KEEP-T", weight=0.95, teacher_verified=True)],
            )
            await persist_series_dag(3189, dag1, cursor=cur)

            stats_real = await persist_series_dag(3189, build_clean_dag([k_keep], []), cursor=cur)
            assert stats_real["deleted_stale_kps"] >= 1

            await cur.execute(
                "SELECT kp_code FROM kg_knowledge_point WHERE series_id = %s AND kp_code IN ('KP-KEEP-T','KP-LOCK-T','KP-STALE-T') ORDER BY kp_code",
                (3189,),
            )
            remaining = {str(r[0]) for r in await cur.fetchall()}
            assert remaining == {"KP-KEEP-T", "KP-LOCK-T"}
        await conn.rollback()
    finally:
        conn.close()


def test_merge_concepts_respects_cosine_088_boundary_and_punctuation_aliases() -> None:
    import math
    from app.domains.kg.extractor import RawConceptMention, merge_concepts_across_parts

    def _pair_with_cosine(target_cos: float) -> tuple[list[float], list[float]]:
        v1 = [0.0] * 1024
        v1[0] = 1.0
        v2 = [0.0] * 1024
        v2[0] = target_cos
        v2[1] = math.sqrt(max(0.0, 1.0 - target_cos * target_cos))
        return v1, v2

    a1, a_below = _pair_with_cosine(0.879)
    b1, b_exact = _pair_with_cosine(0.880001)

    nodes_below, _ = merge_concepts_across_parts(
        [
            RawConceptMention("概念甲", (), 1, 1, 0, 30_000, 120_000, a1),
            RawConceptMention("概念乙", (), 2, 2, 0, 30_000, 120_000, a_below),
        ]
    )
    assert len(nodes_below) == 2

    nodes_merged, alias_map = merge_concepts_across_parts(
        [
            RawConceptMention("二分查找（Binary Search）", ("Binary-Search",), 1, 10, 0, 40_000, 120_000, b1),
            RawConceptMention("二分查找法", (), 2, 11, 5_000, 45_000, 120_000, b_exact),
            RawConceptMention("binary search", ("二分·查找",), 3, 12, 10_000, 50_000, 120_000, [0.0] * 1023 + [1.0]),
        ]
    )
    assert len(nodes_merged) == 1
    assert alias_map["binarysearch"] == "KP-001"


def test_build_clean_dag_intertwined_locked_cycle_and_ten_shuffles_determinism() -> None:
    locked_cycle_edges = [
        _edge("A", "B", teacher_verified=True),
        _edge("B", "C", teacher_verified=False),
        _edge("B", "D", teacher_verified=True),
        _edge("D", "A", teacher_verified=True),
        _edge("C", "A", teacher_verified=False),
    ]
    with pytest.raises(PrerequisiteCycleError) as exc_info:
        build_clean_dag([_node(k) for k in ("A", "B", "C", "D")], locked_cycle_edges)
    assert exc_info.value.code == "40910"
    assert exc_info.value.cycle_path[0] == exc_info.value.cycle_path[-1]

    nodes = [_node(f"N{i:02d}") for i in range(1, 10)]
    edges = [
        _edge("N01", "N02", weight=0.9),
        _edge("N02", "N03", weight=0.85),
        _edge("N01", "N03", weight=0.7),
        _edge("N03", "N01", weight=0.95, violates_temporal=True),
        _edge("N03", "N04", weight=0.8),
        _edge("N04", "N05", weight=0.75),
        _edge("N05", "N03", weight=0.4),
        _edge("N04", "N06", weight=0.88, teacher_verified=True),
        _edge("N06", "N07", weight=0.82),
        _edge("N04", "N07", weight=0.6, teacher_verified=True),
        _edge("N07", "N05", weight=0.91, violates_temporal=True),
        _edge("N07", "N08", weight=0.77),
        _edge("N08", "N09", weight=0.79),
        _edge("N09", "N08", weight=0.79),
    ]
    _assert_shuffle_determinism(nodes, edges, tuple(range(1000, 1010)))


@pytest.mark.asyncio
async def test_extract_series_concepts_handles_empty_course_and_vec_lock_guard() -> None:
    from app.core.providers import EmbeddingResult, LLMCompletionResult, ModelTier, VectorSpaceLockError
    from app.domains.kg.extractor import (
        LessonArtifactInput,
        extract_series_concepts,
        normalize_micro_clip_window,
    )

    assert normalize_micro_clip_window(10_000, 610_000, duration_ms=0) == (0, 0)
    assert normalize_micro_clip_window(50_000, 650_000, duration_ms=900_000) == (50_000, 230_000)

    class _NoopLLM:
        async def complete(self, messages, *, tier=ModelTier.FAST, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("LLM must not be called when all lessons are empty")

        def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    class _NoopEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            raise AssertionError("Embedder must not be called when raw_mentions is empty")

    res_empty = await extract_series_concepts(
        9999,
        lessons=[],
        existing_locked_edges=[],
        llm_provider=_NoopLLM(),
        embedding_provider=_NoopEmbedder(),
    )
    assert res_empty.dag.nodes == ()
    assert res_empty.dag.active_edges == ()

    res_blank = await extract_series_concepts(
        9999,
        lessons=[
            LessonArtifactInput(
                series_id=9999,
                lesson_order=1,
                video_id=1,
                title="空字幕课",
                duration_ms=100_000,
                segments=(),
            )
        ],
        existing_locked_edges=[],
        llm_provider=_NoopLLM(),
        embedding_provider=_NoopEmbedder(),
    )
    assert res_blank.dag.nodes == ()
    assert res_blank.raw_mention_count == 0

    # Verify VEC-LOCK rejects non-1024-dim embeddings and string "false" is_full_explanation
    class _SingleConceptLLM:
        async def complete(self, messages, *, tier=ModelTier.FAST, **kwargs):  # type: ignore[no-untyped-def]
            return LLMCompletionResult(
                content=json.dumps(
                    {
                        "concepts": [
                            {
                                "name": "向量空间锁",
                                "aliases": [],
                                "start_ms": 0,
                                "end_ms": 40_000,
                                "is_full_explanation": "false",
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                tier=tier,
                model="fake",
                provider_fingerprint="fake://llm",
            )

        def stream(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    class _BadDimEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            return EmbeddingResult(vectors=[[0.1, 0.2]], dim=2, backend="bad_dim", model="wrong")

    with pytest.raises(VectorSpaceLockError):
        await extract_series_concepts(
            9999,
            lessons=[
                LessonArtifactInput(
                    series_id=9999,
                    lesson_order=1,
                    video_id=1,
                    title="第1课",
                    duration_ms=100_000,
                    segments=((0, 40_000, "向量空间锁说明"),),
                )
            ],
            existing_locked_edges=[],
            llm_provider=_SingleConceptLLM(),
            embedding_provider=_BadDimEmbedder(),
        )







# Glossary

Shared domain vocabulary for `Bili-Study v2`. Use these canonical terms in code, APIs, tests, specs, and thesis chapters.

**VideoArtifact** — The immutable, versioned compilation output of a single lesson video (transcript, summary, notes, mindmap, and SHA-256 fingerprint). Only a `READY` publication of a `VideoArtifact` is authoritative for student retrieval and exercise generation. _Avoid: 编译包, 资料缓存, 视频文档._

**SourceWindow** — A server-indexed contiguous slice of a `VideoArtifact` transcript identified by an integer `source_window_id` with exact `start_ms`, `end_ms`, and verbatim `quote`. Models only select `source_window_id`; the server deterministically populates timestamps and quotes. _Avoid: 字幕片段, 文本块, 切片引用._

**KnowledgePoint** — A fine-grained teachable concept extracted from a course series and anchored to one or more `SourceWindow` spans for exercise alignment, mastery tracking, and remediation. _Avoid: 考点, 标签, 概念节点._

**PrerequisiteEdge** — A directed dependency `(from_kp -> to_kp)` meaning mastery of `from_kp` is required before `to_kp`, stored authoritatively in MySQL (`kg_prereq_edge`) as an acyclic DAG and projected to Neo4j for multi-hop queries. _Avoid: 关联边, 知识边, 拓扑连线._

**RemediationPath** — A bounded, ordered list of micro-lesson video clips (≤ 600s total) computed from a learner's failed `KnowledgePoint` by walking unmastered `PrerequisiteEdge` ancestors and merging adjacent timestamps. _Avoid: 复习列表, 推荐课单, 错题视频._

**EduHarness** — The lightweight, fully async orchestration guard layer in `app/ai_engine/` that enforces `StudyScope` authorization, zero-recall recovery, semantic cache lookup, citation grounding, and Socratic hint-level protection around the chat engine. _Avoid: Agent 管道, 工作流外壳, 六节点外壳._

**StudyScope** — The server-verified authorization boundary `(user_id, series_id, session_id, video_id, artifact_sha256, generation)` attached to every student tutoring query so retrieval and caching never leak across courses or unpublished versions. _Avoid: 课程参数, 过滤条件, 上下文参数._

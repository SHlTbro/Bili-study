# 0005. Deterministic SourceWindow Anchoring with Blind Solver and Critic Quiz Verification

We generate Bloom-tiered multiple-choice exercises using `PydanticAI` where the LLM selects only an integer `source_window_id` and misconception metadata per distractor, while the server deterministically fills `start_ms`, `end_ms`, and verbatim transcript quotes. Every candidate question must pass a two-stage Blind Solver (option permutation + context-free shortcut check) and a three-dimensional Critic before entering the active bank or audit table.

## Considered Options
- Allow LLMs to emit timestamps and quotes directly: rejected because models hallucinate out-of-range timestamps and misquote transcripts.
- Single-pass prompt generation without verification: rejected because surface cues (longest option, stem-option lexical leakage) undermine pedagogical validity and thesis evaluation.

## Consequences
- Distractor selection enables O(1) misconception attribution and direct video timestamp jump without an extra LLM call.
- Rejected candidates are capped at 2 repair attempts and persisted to `exercise_generation_audit` for ablation metrics.

# 0004. Replace Legacy 9-Node Sync Graph with Async EduHarness and 4-Node LangGraph

We replace the legacy ~17,000-line synchronous 9-node graph and 6-node harness in `app/ai/` with a fully async `app/ai_engine/` consisting of `EduHarness` (~950 lines covering `StudyScope` guard, zero-recall transcript recovery, Int8 semantic cache, citation stripping, and Socratic hint-level guard) paired with a 4-node LangGraph escalation flow. Legacy `app/ai/` remains temporarily mounted during T01–T06 so existing `/api/chat/stream` callers do not break, and is deleted in T07 once `app/ai_engine/` takes over.

## Considered Options
- Patch the existing 9-node graph and MCP tool chain in place: rejected because synchronous blocking, same-provider fallback loops, and 50KB monolith files caused 20–33s stalls.
- Drop LangGraph entirely for a plain function call: rejected because L2 multi-step retrieval and Socratic state transitions benefit from explicit graph state checkpoints.

## Consequences
- MCP tool execution is retired in v2 (`app/mcp` removed in T01).
- All LLM providers use distinct fast/strong upstream credentials with circuit breaking (`app/core/providers.py`).

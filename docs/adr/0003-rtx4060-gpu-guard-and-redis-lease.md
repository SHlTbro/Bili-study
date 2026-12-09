# 0003. Enforce RTX 4060 8GB GpuResourceGuard and Cross-Process Redis Lease

We keep `bge-m3` resident on the local RTX 4060 8GB GPU, cap `bge-reranker-v2-m3` to Top-20 inputs with 180s idle eviction, offload all torch inference via `asyncio.to_thread`, and coordinate offline ASR/MinerU workers through a Redis exclusive lease (`edu:gpu:offline_lease`). We explicitly do not host a local 7B LLM on the 8GB card, routing generation to async multi-provider cloud endpoints instead.

## Considered Options
- Keep BGE-M3, Reranker, Whisper ASR, and a local 7B LLM simultaneously in VRAM: rejected because peak memory exceeds 8,188 MiB and causes CUDA OOM.
- Move embedding entirely to cloud APIs: rejected to preserve the existing 1024-dim `BGE-M3` vector space and avoid re-embedding costs.

## Consequences
- Peak VRAM stays below 6.8 GB during concurrent RAG and offline video compilation.
- When `edu:gpu:offline_lease` is held by ASR/MinerU, online queries transparently fall back to RRF without returning HTTP 500.

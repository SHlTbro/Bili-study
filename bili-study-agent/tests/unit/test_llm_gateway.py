"""T04 TDD unit tests for AsyncLLMGateway and DAG circuit breaker."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.providers import (
    AsyncLLMGateway,
    EndpointCircuitState,
    LLMGatewayConfig,
    LLMGatewayError,
    LLMProvider,
    ModelTier,
)


def _make_settings(**overrides):
    defaults = {
        "LLM_API_KEY": "sk-default-secret-999",
        "LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "LLM_MODEL_FAST": "qwen-flash",
        "LLM_MODEL_STRONG": "qwen-plus",
        "LLM_FAST_BASE_URL": "",
        "LLM_FAST_API_KEY": "",
        "LLM_STRONG_BASE_URL": "",
        "LLM_STRONG_API_KEY": "",
        "LLM_TEMPERATURE": 0.0,
        "LLM_MAX_TOKENS": 2000,
        "LLM_THINKING_DISABLED": True,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_same_origin_fingerprint_auto_disables_cross_tier_fallback_and_masks_secret() -> None:
    """When fast/strong share the same origin_fingerprint, cross-tier fallback is disabled
    and API keys never appear in repr/str."""
    settings = _make_settings(
        LLM_API_KEY="sk-super-secret-token-12345",
        LLM_BASE_URL="https://api.example.com/v1/",
    )
    cfg = LLMGatewayConfig.from_settings(settings)

    assert cfg.fast.tier == ModelTier.FAST
    assert cfg.strong.tier == ModelTier.STRONG
    assert cfg.fast.origin_fingerprint == cfg.strong.origin_fingerprint
    assert cfg.cross_tier_fallback_enabled is False
    assert "sk-super-secret-token-12345" not in repr(cfg)
    assert "sk-super-secret-token-12345" not in str(cfg)
    assert "sk-super-secret-token-12345" not in repr(cfg.fast)
    assert "sk-super-secret-token-12345" not in str(cfg.fast)


def test_distinct_origin_fingerprints_enable_cross_tier_fallback() -> None:
    """Distinct fast/strong base URLs or keys produce distinct fingerprints and allow fallback."""
    settings = _make_settings(
        LLM_FAST_BASE_URL="https://ark.cn-beijing.volces.com/api/plan/v3",
        LLM_FAST_API_KEY="ark-fast-secret-aaa",
        LLM_MODEL_FAST="ark-code-latest",
        LLM_STRONG_BASE_URL="https://api.deepseek.com/v1",
        LLM_STRONG_API_KEY="sk-strong-secret-bbb",
        LLM_MODEL_STRONG="deepseek-chat",
    )
    cfg = LLMGatewayConfig.from_settings(settings)

    assert cfg.fast.origin_fingerprint != cfg.strong.origin_fingerprint
    assert cfg.cross_tier_fallback_enabled is True
    assert "ark-fast-secret-aaa" not in repr(cfg)
    assert "sk-strong-secret-bbb" not in repr(cfg)


def _distinct_config(**overrides) -> LLMGatewayConfig:
    settings = _make_settings(
        LLM_FAST_BASE_URL="https://fast.provider.test/v1",
        LLM_FAST_API_KEY="sk-fast-secret-111",
        LLM_MODEL_FAST="ark-code-latest",
        LLM_STRONG_BASE_URL="https://strong.provider.test/v1",
        LLM_STRONG_API_KEY="sk-strong-secret-222",
        LLM_MODEL_STRONG="deepseek-chat",
        **overrides,
    )
    return LLMGatewayConfig.from_settings(settings)


async def test_complete_returns_text_usage_cache_hit_and_uses_http2_false() -> None:
    """complete() parses content + usage (including cached tokens), injects thinking.disabled
    only for deepseek-* models, and shares an httpx.AsyncClient with http2=False."""
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if request.url.host == "fast.provider.test":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-fast-1",
                    "choices": [{"message": {"role": "assistant", "content": "fast-ok"}}],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 18,
                        "total_tokens": 138,
                        "prompt_tokens_details": {"cached_tokens": 64},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-strong-1",
                "choices": [{"message": {"role": "assistant", "content": "strong-ok"}}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 40,
                    "total_tokens": 240,
                    "prompt_cache_hit_tokens": 128,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    gateway = AsyncLLMGateway(_distinct_config(), transport=transport)
    assert isinstance(gateway, LLMProvider)
    assert gateway.http2_enabled is False

    try:
        fast_res = await gateway.complete(
            [{"role": "user", "content": "hi"}],
            tier=ModelTier.FAST,
        )
        assert fast_res.content == "fast-ok"
        assert fast_res.tier == ModelTier.FAST
        assert fast_res.model == "ark-code-latest"
        assert fast_res.usage.prompt_tokens == 120
        assert fast_res.usage.completion_tokens == 18
        assert fast_res.usage.total_tokens == 138
        assert fast_res.usage.cache_hit_tokens == 64
        assert "thinking" not in seen_payloads[0]

        strong_res = await gateway.complete(
            [{"role": "user", "content": "explain"}],
            tier=ModelTier.STRONG,
        )
        assert strong_res.content == "strong-ok"
        assert strong_res.tier == ModelTier.STRONG
        assert strong_res.usage.cache_hit_tokens == 128
        assert seen_payloads[1]["thinking"] == {"type": "disabled"}
    finally:
        await gateway.aclose()


@pytest.mark.parametrize("status_code", [400, 422])
async def test_http_400_422_never_retries_never_falls_back_and_never_trips_breaker(
    status_code: int,
) -> None:
    """HTTP 400/422 parameter errors fail fast without retry, fallback, or breaker trips."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(
            status_code,
            json={"error": {"message": "invalid parameter", "type": "invalid_request_error"}},
        )

    gateway = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(handler))
    try:
        for _ in range(4):
            with pytest.raises(LLMGatewayError) as exc_info:
                await gateway.complete([{"role": "user", "content": "bad"}], tier=ModelTier.FAST)
            assert exc_info.value.status_code == status_code
            assert exc_info.value.retryable is False

        assert calls == ["fast.provider.test"] * 4
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.CLOSED
    finally:
        await gateway.aclose()


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (401, {"error": {"message": "invalid api key"}}),
        (402, {"error": {"message": "insufficient balance"}}),
        (403, {"error": {"message": "forbidden"}}),
        (400, {"error": {"code": "InvalidSubscription", "message": "subscription expired"}}),
        (429, {"error": {"code": "QuotaExceeded", "message": "quota exhausted"}}),
    ],
)
async def test_auth_or_subscription_failure_marks_auth_dead_300s_and_switches_at_0ms(
    status_code: int,
    body: dict,
) -> None:
    """401/402/403 or InvalidSubscription/QuotaExceeded immediately lock primary as
    AUTH_DEAD for 300s with zero sleep and fail over to the alternate origin."""
    now = [1000.0]
    sleeps: list[float] = []
    calls: list[str] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "fast.provider.test":
            if now[0] < 1300.0:
                return httpx.Response(status_code, json=body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "fast-recovered"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "strong-fallback-ok"}}]},
        )

    gateway = AsyncLLMGateway(
        _distinct_config(),
        transport=httpx.MockTransport(handler),
        clock=lambda: now[0],
        sleeper=fake_sleep,
    )
    try:
        # 1st call: fast fails -> 0ms switch to strong, fast becomes AUTH_DEAD for 300s
        res1 = await gateway.complete([{"role": "user", "content": "q1"}], tier=ModelTier.FAST)
        assert res1.content == "strong-fallback-ok"
        assert res1.tier == ModelTier.STRONG
        assert res1.fallback_used is True
        assert sleeps == []
        assert calls == ["fast.provider.test", "strong.provider.test"]
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.AUTH_DEAD

        # 2nd call within 300s (at t=1299s): skips fast completely, hits strong directly
        now[0] = 1299.0
        res2 = await gateway.complete([{"role": "user", "content": "q2"}], tier=ModelTier.FAST)
        assert res2.content == "strong-fallback-ok"
        assert res2.fallback_used is True
        assert calls == ["fast.provider.test", "strong.provider.test", "strong.provider.test"]

        # 3rd call after 300s (at t=1300s): fast enters HALF_OPEN, probe succeeds -> CLOSED
        now[0] = 1300.0
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.HALF_OPEN
        res3 = await gateway.complete([{"role": "user", "content": "q3"}], tier=ModelTier.FAST)
        assert res3.content == "fast-recovered"
        assert res3.tier == ModelTier.FAST
        assert res3.fallback_used is False
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.CLOSED
    finally:
        await gateway.aclose()


@pytest.mark.parametrize("failure_mode", ["429", "503", "timeout"])
async def test_transient_failure_retries_once_then_falls_back_and_opens_after_3_failures(
    failure_mode: str,
) -> None:
    """429/5xx/Timeout retries at most once on the same endpoint, then switches to
    the alternate origin; 3 consecutive failed requests open the breaker for 45s."""
    now = [2000.0]
    sleeps: list[float] = []
    calls: list[str] = []
    fast_should_fail = [True]

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "fast.provider.test":
            if fast_should_fail[0]:
                if failure_mode == "timeout":
                    raise httpx.ReadTimeout("upstream timed out", request=request)
                code = int(failure_mode)
                return httpx.Response(code, json={"error": {"message": f"http {code}"}})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "fast-healed"}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "strong-backup"}}]},
        )

    gateway = AsyncLLMGateway(
        _distinct_config(),
        transport=httpx.MockTransport(handler),
        clock=lambda: now[0],
        sleeper=fake_sleep,
    )
    try:
        # 3 failed requests on fast -> each tries fast twice (1 retry, 1 sleep) then falls back to strong
        for i in range(3):
            res = await gateway.complete([{"role": "user", "content": f"q{i}"}], tier=ModelTier.FAST)
            assert res.content == "strong-backup"
            assert res.tier == ModelTier.STRONG
            assert res.fallback_used is True

        assert len(sleeps) == 3
        assert calls == [
            "fast.provider.test", "fast.provider.test", "strong.provider.test",
            "fast.provider.test", "fast.provider.test", "strong.provider.test",
            "fast.provider.test", "fast.provider.test", "strong.provider.test",
        ]
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.OPEN

        # Within 45s (t=2044s): fast is OPEN -> skipped immediately, no sleep
        now[0] = 2044.0
        calls.clear()
        sleeps.clear()
        res4 = await gateway.complete([{"role": "user", "content": "q4"}], tier=ModelTier.FAST)
        assert res4.content == "strong-backup"
        assert calls == ["strong.provider.test"]
        assert sleeps == []

        # After 45s (t=2045s): HALF_OPEN probe fails -> re-opens for another 45s
        now[0] = 2045.0
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.HALF_OPEN
        res5 = await gateway.complete([{"role": "user", "content": "q5"}], tier=ModelTier.FAST)
        assert res5.content == "strong-backup"
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.OPEN

        # After another 45s (t=2090s): HALF_OPEN probe succeeds -> CLOSED
        now[0] = 2090.0
        fast_should_fail[0] = False
        res6 = await gateway.complete([{"role": "user", "content": "q6"}], tier=ModelTier.FAST)
        assert res6.content == "fast-healed"
        assert res6.tier == ModelTier.FAST
        assert res6.fallback_used is False
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.CLOSED
    finally:
        await gateway.aclose()


async def test_same_origin_never_loops_and_dual_failure_terminates_without_cycle() -> None:
    """Same-origin config never invokes cross-tier fallback; dual-origin total outage
    attempts at most 2 distinct fingerprints and raises LLMGatewayError."""
    same_calls: list[str] = []

    def same_handler(request: httpx.Request) -> httpx.Response:
        same_calls.append(request.url.host)
        return httpx.Response(401, json={"error": {"message": "expired"}})

    same_cfg = LLMGatewayConfig.from_settings(
        _make_settings(
            LLM_BASE_URL="https://shared.provider.test/v1",
            LLM_API_KEY="sk-shared-key",
        )
    )
    assert same_cfg.cross_tier_fallback_enabled is False

    same_gw = AsyncLLMGateway(same_cfg, transport=httpx.MockTransport(same_handler))
    try:
        with pytest.raises(LLMGatewayError) as exc_info:
            await same_gw.complete([{"role": "user", "content": "hi"}], tier=ModelTier.FAST)
        assert exc_info.value.status_code == 401
        assert same_calls == ["shared.provider.test"]
    finally:
        await same_gw.aclose()

    dual_calls: list[str] = []

    def dual_handler(request: httpx.Request) -> httpx.Response:
        dual_calls.append(request.url.host)
        return httpx.Response(401, json={"error": {"message": "both dead"}})

    dual_gw = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(dual_handler))
    try:
        with pytest.raises(LLMGatewayError):
            await dual_gw.complete([{"role": "user", "content": "hi"}], tier=ModelTier.FAST)
        assert dual_calls == ["fast.provider.test", "strong.provider.test"]
    finally:
        await dual_gw.aclose()


class _BrokenAsyncByteStream(httpx.AsyncByteStream):
    """Test boundary stream that yields selected chunks and then raises a transport error."""

    def __init__(self, chunks: list[bytes], exc: Exception) -> None:
        self._chunks = chunks
        self._exc = exc

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk
        raise self._exc

    async def aclose(self) -> None:
        return None


def _sse_chunk(delta: str | None = None, *, finish_reason: str | None = None, usage: dict | None = None) -> bytes:
    payload: dict = {"choices": []}
    if delta is not None or finish_reason is not None:
        payload["choices"] = [
            {
                "delta": ({} if delta is None else {"content": delta}),
                "finish_reason": finish_reason,
            }
        ]
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def test_stream_switches_seamlessly_when_disconnect_happens_before_first_token() -> None:
    """If the primary stream disconnects before emitting any non-empty delta (pre-TTFT),
    gateway seamlessly switches to the alternate origin and streams the complete answer."""
    calls: list[str] = []
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is True
        assert "thinking" not in body
        if request.url.host == "fast.provider.test":
            # Disconnect after an empty role-only frame, before any content delta (pre-TTFT)
            stream = _BrokenAsyncByteStream(
                [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'],
                httpx.RemoteProtocolError("peer closed before first token"),
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        ok_bytes = (
            _sse_chunk("你好")
            + _sse_chunk("，同学")
            + _sse_chunk(
                None,
                finish_reason="stop",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "total_tokens": 60,
                    "prompt_cache_hit_tokens": 32,
                },
            )
            + b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=ok_bytes)

    gateway = AsyncLLMGateway(
        _distinct_config(),
        transport=httpx.MockTransport(handler),
        sleeper=fake_sleep,
    )
    try:
        chunks = [
            chunk
            async for chunk in gateway.stream(
                [{"role": "user", "content": "hello"}],
                tier=ModelTier.FAST,
            )
        ]
        text = "".join(c.delta for c in chunks)
        assert text == "你好，同学"
        assert any(c.fallback_used for c in chunks)
        assert chunks[-1].done is True
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.cache_hit_tokens == 32
        assert calls == ["fast.provider.test", "fast.provider.test", "strong.provider.test"]
        assert len(sleeps) == 1
    finally:
        await gateway.aclose()


async def test_stream_midstream_disconnect_after_first_token_raises_without_fallback() -> None:
    """Once the first content delta has been emitted (post-TTFT), a mid-stream disconnect
    immediately raises LLMGatewayError and NEVER falls back or splices another answer."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "fast.provider.test":
            stream = _BrokenAsyncByteStream(
                [_sse_chunk("半截回答")],
                httpx.RemoteProtocolError("connection reset mid-stream"),
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunk("不应该拼接的内容") + b"data: [DONE]\n\n",
        )

    gateway = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(handler))
    received: list[str] = []
    try:
        with pytest.raises(LLMGatewayError) as exc_info:
            async for chunk in gateway.stream(
                [{"role": "user", "content": "explain"}],
                tier=ModelTier.FAST,
            ):
                if chunk.delta:
                    received.append(chunk.delta)

        assert received == ["半截回答"]
        assert exc_info.value.error_code == "50303"
        assert exc_info.value.retryable is False
        assert calls == ["fast.provider.test"]
    finally:
        await gateway.aclose()


async def test_build_pydantic_ai_model_lazy_import_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_pydantic_ai_model raises a clear RuntimeError when pydantic_ai is absent,
    and constructs a circuit-aware tier-bound model sharing the gateway client when available."""
    import sys
    import types

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fast.provider.test":
            return httpx.Response(401, json={"error": {"message": "dead key"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    gateway = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(handler))
    try:
        # 1) Missing package branch: force ImportError via sys.modules sentinel
        monkeypatch.setitem(sys.modules, "pydantic_ai", None)
        monkeypatch.setitem(sys.modules, "pydantic_ai.models", None)
        monkeypatch.setitem(sys.modules, "pydantic_ai.models.openai", None)
        monkeypatch.setitem(sys.modules, "pydantic_ai.providers", None)
        monkeypatch.setitem(sys.modules, "pydantic_ai.providers.openai", None)
        with pytest.raises(RuntimeError, match="pydantic-ai"):
            gateway.build_pydantic_ai_model(ModelTier.FAST)

        # 2) Installed package branch: verify tier binding, shared httpx client, and circuit failover
        created_providers: list[dict] = []
        created_models: list[dict] = []

        class _FakeOpenAIProvider:
            def __init__(self, *, base_url: str, api_key: str, http_client: httpx.AsyncClient):
                self.base_url = base_url
                self.api_key = api_key
                self.http_client = http_client
                created_providers.append(
                    {"base_url": base_url, "http_client": http_client}
                )

        class _FakeOpenAIChatModel:
            def __init__(self, model_name: str, *, provider: _FakeOpenAIProvider):
                self.model_name = model_name
                self.provider = provider
                created_models.append({"model_name": model_name, "provider": provider})

        fake_root = types.ModuleType("pydantic_ai")
        fake_models = types.ModuleType("pydantic_ai.models")
        fake_models_openai = types.ModuleType("pydantic_ai.models.openai")
        fake_models_openai.OpenAIChatModel = _FakeOpenAIChatModel
        fake_providers = types.ModuleType("pydantic_ai.providers")
        fake_providers_openai = types.ModuleType("pydantic_ai.providers.openai")
        fake_providers_openai.OpenAIProvider = _FakeOpenAIProvider

        monkeypatch.setitem(sys.modules, "pydantic_ai", fake_root)
        monkeypatch.setitem(sys.modules, "pydantic_ai.models", fake_models)
        monkeypatch.setitem(sys.modules, "pydantic_ai.models.openai", fake_models_openai)
        monkeypatch.setitem(sys.modules, "pydantic_ai.providers", fake_providers)
        monkeypatch.setitem(sys.modules, "pydantic_ai.providers.openai", fake_providers_openai)

        m_fast = gateway.build_pydantic_ai_model(ModelTier.FAST)
        assert m_fast.model_name == "ark-code-latest"
        assert m_fast.provider.base_url == "https://fast.provider.test/v1"
        assert m_fast.provider.http_client is gateway._client

        # Trip FAST to AUTH_DEAD, then build_pydantic_ai_model(FAST) selects healthy STRONG origin
        await gateway.complete([{"role": "user", "content": "trip"}], tier=ModelTier.FAST)
        assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.AUTH_DEAD
        m_failover = gateway.build_pydantic_ai_model(ModelTier.FAST)
        assert m_failover.model_name == "deepseek-chat"
        assert m_failover.provider.base_url == "https://strong.provider.test/v1"
        assert m_failover.provider.http_client is gateway._client
    finally:
        await gateway.aclose()


@pytest.mark.parametrize("bad_kind", ["408", "200_html"])
async def test_interrogate_http_408_and_200_non_json_retry_once_and_failover(
    bad_kind: str,
) -> None:
    """HTTP 408 and HTTP 200 non-JSON proxy error pages are treated as transient failures:
    retry at most once, then fail over to the alternate origin."""
    calls: list[str] = []
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "fast.provider.test":
            if bad_kind == "408":
                return httpx.Response(408, text="request timeout")
            return httpx.Response(200, text="<html>502 Bad Gateway</html>")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "strong-clean-json"}}]},
        )

    gateway = AsyncLLMGateway(
        _distinct_config(),
        transport=httpx.MockTransport(handler),
        sleeper=fake_sleep,
    )
    try:
        res = await gateway.complete([{"role": "user", "content": "hi"}], tier=ModelTier.FAST)
        assert res.content == "strong-clean-json"
        assert res.fallback_used is True
        assert calls == ["fast.provider.test", "fast.provider.test", "strong.provider.test"]
        assert len(sleeps) == 1
    finally:
        await gateway.aclose()


# ============================================================================
# Adversarial / Interrogate regression tests
# ============================================================================

async def test_interrogate_same_origin_url_normalization_and_forced_flag_override() -> None:
    """Equivalent URLs differing by case, default :443 port, trailing slash, or key
    whitespace must share the exact same origin_fingerprint and force fallback off."""
    from pydantic import SecretStr
    from app.core.providers import LLMEndpointConfig

    fast_ep = LLMEndpointConfig(
        tier=ModelTier.FAST,
        base_url="HTTPS://API.EXAMPLE.COM:443/v1/",
        api_key=SecretStr("  sk-normalize-secret-777  "),
        model="qwen-flash",
    )
    strong_ep = LLMEndpointConfig(
        tier=ModelTier.STRONG,
        base_url="https://api.example.com/v1",
        api_key=SecretStr("sk-normalize-secret-777"),
        model="qwen-plus",
    )
    cfg = LLMGatewayConfig(
        fast=fast_ep,
        strong=strong_ep,
        cross_tier_fallback_enabled=True,  # explicitly forced True by caller
    )
    assert cfg.fast.origin_fingerprint == cfg.strong.origin_fingerprint
    assert cfg.cross_tier_fallback_enabled is False
    assert "sk-normalize-secret-777" not in cfg.model_dump_json()


async def test_interrogate_secret_never_leaks_in_error_messages_or_logs() -> None:
    """Even if an upstream echoes the raw API key in a 401/500 error body, neither
    LLMGatewayError nor loguru logs ever contain the raw secret."""
    from loguru import logger as loguru_logger

    leaked_fast_key = "sk-top-secret-fast-987654321"
    leaked_strong_key = "sk-top-secret-strong-123456789"
    cfg = LLMGatewayConfig.from_settings(
        _make_settings(
            LLM_FAST_BASE_URL="https://fast.provider.test/v1",
            LLM_FAST_API_KEY=leaked_fast_key,
            LLM_STRONG_BASE_URL="https://strong.provider.test/v1",
            LLM_STRONG_API_KEY=leaked_strong_key,
        )
    )

    log_lines: list[str] = []
    sink_id = loguru_logger.add(lambda msg: log_lines.append(str(msg)), level="DEBUG")

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        return httpx.Response(401, text=f"unauthorized header={auth}")

    gateway = AsyncLLMGateway(cfg, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(LLMGatewayError) as exc_info:
            await gateway.complete([{"role": "user", "content": "hi"}], tier=ModelTier.FAST)
        err_str = str(exc_info.value)
        combined = err_str + "\n" + "\n".join(log_lines)
        assert leaked_fast_key not in combined
        assert leaked_strong_key not in combined
    finally:
        loguru_logger.remove(sink_id)
        await gateway.aclose()


async def test_interrogate_retry_success_resets_consecutive_failure_counter() -> None:
    """If attempt 1 returns 429 and retry attempt 2 succeeds, consecutive failures reset
    to 0 and the circuit stays CLOSED across repeated transient blips."""
    attempts_per_call = [0]
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        attempts_per_call[0] += 1
        if attempts_per_call[0] % 2 == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "recovered-on-retry"}}]},
        )

    gateway = AsyncLLMGateway(
        _distinct_config(),
        transport=httpx.MockTransport(handler),
        sleeper=fake_sleep,
    )
    try:
        for _ in range(5):
            res = await gateway.complete([{"role": "user", "content": "ping"}], tier=ModelTier.FAST)
            assert res.content == "recovered-on-retry"
            assert res.tier == ModelTier.FAST
            assert res.fallback_used is False
            assert gateway.circuit_state(ModelTier.FAST) == EndpointCircuitState.CLOSED
        assert len(sleeps) == 5
    finally:
        await gateway.aclose()


async def test_interrogate_stream_http_401_and_400_match_complete_semantics() -> None:
    """stream() applies the same 0ms AUTH_DEAD failover on 401 and zero-fallback fail-fast on 400."""
    calls: list[str] = []

    def handler_401(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "fast.provider.test":
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_chunk("backup-stream") + b"data: [DONE]\n\n",
        )

    gw1 = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(handler_401))
    try:
        chunks = [c async for c in gw1.stream([{"role": "user", "content": "hi"}], tier=ModelTier.FAST)]
        assert "".join(c.delta for c in chunks) == "backup-stream"
        assert gw1.circuit_state(ModelTier.FAST) == EndpointCircuitState.AUTH_DEAD
        assert calls == ["fast.provider.test", "strong.provider.test"]
    finally:
        await gw1.aclose()

    calls_400: list[str] = []

    def handler_400(request: httpx.Request) -> httpx.Response:
        calls_400.append(request.url.host)
        return httpx.Response(400, json={"error": {"message": "bad param"}})

    gw2 = AsyncLLMGateway(_distinct_config(), transport=httpx.MockTransport(handler_400))
    try:
        with pytest.raises(LLMGatewayError) as exc_info:
            async for _ in gw2.stream([{"role": "user", "content": "hi"}], tier=ModelTier.FAST):
                pass
        assert exc_info.value.status_code == 400
        assert calls_400 == ["fast.provider.test"]
        assert gw2.circuit_state(ModelTier.FAST) == EndpointCircuitState.CLOSED
    finally:
        await gw2.aclose()

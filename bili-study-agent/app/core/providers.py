"""Async multi-provider LLM gateway with DAG circuit breaker (T04)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, SecretStr, model_validator


_AUTH_DEAD_BODY_MARKERS = ("invalidsubscription", "quotaexceeded")
_MAX_DAG_CANDIDATES = 2


class ModelTier(str, Enum):
    """Logical model tier for fast vs strong LLM routing."""

    FAST = "fast"
    STRONG = "strong"


class EndpointCircuitState(str, Enum):
    """Circuit breaker state for a single LLM provider origin."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"
    AUTH_DEAD = "auth_dead"


class _HttpErrorKind(str, Enum):
    """Internal HTTP error classification driving the DAG circuit breaker."""

    AUTH_DEAD = "auth_dead"
    BAD_REQUEST = "bad_request"
    TRANSIENT = "transient"
    FATAL = "fatal"


def _normalize_base_url(raw_url: str) -> str:
    return (raw_url or "").strip().rstrip("/")


def _compute_origin_fingerprint(base_url: str, api_key: str) -> str:
    """Compute a non-reversible fingerprint identifying (origin + credential)."""
    normalized = _normalize_base_url(base_url)
    parts = urlsplit(normalized)
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    default_port = 443 if scheme == "https" else 80
    netloc = f"{host}:{port}" if (port is not None and port != default_port) else host
    path = (parts.path or "").rstrip("/")
    canonical_origin = f"{scheme}://{netloc}{path}"
    key_digest = hashlib.sha256((api_key or "").strip().encode("utf-8")).hexdigest()[:12]
    return f"{canonical_origin}#{key_digest}"


class LLMEndpointConfig(BaseModel):
    """Configuration for a single OpenAI-compatible LLM endpoint."""

    model_config = ConfigDict(frozen=True)

    tier: ModelTier
    base_url: str
    api_key: SecretStr
    model: str
    thinking_disabled: bool = True

    @model_validator(mode="after")
    def _normalize(self) -> "LLMEndpointConfig":
        normalized = _normalize_base_url(self.base_url)
        if not normalized:
            raise ValueError(f"LLM endpoint base_url for tier '{self.tier.value}' must not be empty")
        if normalized != self.base_url:
            object.__setattr__(self, "base_url", normalized)
        return self

    @property
    def origin_fingerprint(self) -> str:
        return _compute_origin_fingerprint(self.base_url, self.api_key.get_secret_value())

    @property
    def chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"


class LLMGatewayConfig(BaseModel):
    """Gateway configuration holding fast/strong endpoints and circuit breaker thresholds."""

    model_config = ConfigDict(frozen=True)

    fast: LLMEndpointConfig
    strong: LLMEndpointConfig
    cross_tier_fallback_enabled: bool = True
    default_temperature: float = 0.0
    default_max_tokens: int = 2000
    timeout_s: float = 60.0
    connect_timeout_s: float = 10.0
    auth_dead_seconds: float = 300.0
    open_seconds: float = 45.0
    failure_threshold: int = 3
    retry_backoff_s: float = 0.5

    @model_validator(mode="after")
    def _guard_same_origin(self) -> "LLMGatewayConfig":
        if self.fast.origin_fingerprint == self.strong.origin_fingerprint:
            object.__setattr__(self, "cross_tier_fallback_enabled", False)
        return self

    def endpoint_for(self, tier: ModelTier | str) -> LLMEndpointConfig:
        resolved = tier if isinstance(tier, ModelTier) else ModelTier(str(tier).lower())
        return self.fast if resolved == ModelTier.FAST else self.strong

    @classmethod
    def from_settings(cls, settings: Any) -> "LLMGatewayConfig":
        default_base = getattr(settings, "LLM_BASE_URL", "")
        default_key = getattr(settings, "LLM_API_KEY", "")
        thinking_disabled = bool(getattr(settings, "LLM_THINKING_DISABLED", True))

        fast_base = (getattr(settings, "LLM_FAST_BASE_URL", "") or "").strip() or default_base
        fast_key = (getattr(settings, "LLM_FAST_API_KEY", "") or "").strip() or default_key
        fast_model = (getattr(settings, "LLM_MODEL_FAST", "") or "qwen-flash").strip()

        strong_base = (getattr(settings, "LLM_STRONG_BASE_URL", "") or "").strip() or default_base
        strong_key = (getattr(settings, "LLM_STRONG_API_KEY", "") or "").strip() or default_key
        strong_model = (getattr(settings, "LLM_MODEL_STRONG", "") or "qwen-plus").strip()

        return cls(
            fast=LLMEndpointConfig(
                tier=ModelTier.FAST,
                base_url=fast_base,
                api_key=SecretStr(fast_key),
                model=fast_model,
                thinking_disabled=thinking_disabled,
            ),
            strong=LLMEndpointConfig(
                tier=ModelTier.STRONG,
                base_url=strong_base,
                api_key=SecretStr(strong_key),
                model=strong_model,
                thinking_disabled=thinking_disabled,
            ),
            cross_tier_fallback_enabled=bool(
                getattr(settings, "LLM_CROSS_TIER_FALLBACK_ENABLED", True)
            ),
            default_temperature=float(getattr(settings, "LLM_TEMPERATURE", 0.0)),
            default_max_tokens=int(getattr(settings, "LLM_MAX_TOKENS", 2000)),
            timeout_s=float(getattr(settings, "LLM_GATEWAY_TIMEOUT_S", 60.0)),
            connect_timeout_s=float(getattr(settings, "LLM_GATEWAY_CONNECT_TIMEOUT_S", 10.0)),
            auth_dead_seconds=float(getattr(settings, "LLM_GATEWAY_AUTH_DEAD_SECONDS", 300.0)),
            open_seconds=float(getattr(settings, "LLM_GATEWAY_OPEN_SECONDS", 45.0)),
            failure_threshold=int(getattr(settings, "LLM_GATEWAY_FAILURE_THRESHOLD", 3)),
            retry_backoff_s=float(getattr(settings, "LLM_GATEWAY_RETRY_BACKOFF_S", 0.5)),
        )


@dataclass(frozen=True)
class LLMUsage:
    """Normalized token usage metrics across OpenAI/DeepSeek/Ark providers."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0

    @classmethod
    def from_raw(cls, raw: dict[str, Any] | None) -> "LLMUsage":
        if not isinstance(raw, dict):
            return cls()
        prompt = int(raw.get("prompt_tokens") or 0)
        completion = int(raw.get("completion_tokens") or 0)
        total = int(raw.get("total_tokens") or (prompt + completion))
        cache_hit = raw.get("prompt_cache_hit_tokens")
        if cache_hit is None:
            details = raw.get("prompt_tokens_details")
            if isinstance(details, dict):
                cache_hit = details.get("cached_tokens")
        return cls(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cache_hit_tokens=int(cache_hit or 0),
        )


@dataclass(frozen=True)
class LLMCompletionResult:
    """Standardized non-streaming completion output."""

    content: str
    tier: ModelTier
    model: str
    provider_fingerprint: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    fallback_used: bool = False
    finish_reason: str | None = None


@dataclass(frozen=True)
class LLMStreamChunk:
    """Standardized streaming chunk emitted by AsyncLLMGateway.stream()."""

    delta: str
    tier: ModelTier
    model: str
    provider_fingerprint: str
    done: bool = False
    usage: LLMUsage | None = None
    fallback_used: bool = False
    finish_reason: str | None = None


class LLMGatewayError(RuntimeError):
    """Standardized gateway error with structured error_code and HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "50301",
        status_code: int | None = None,
        tier: ModelTier | None = None,
        provider_fingerprint: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code
        self.tier = tier
        self.provider_fingerprint = provider_fingerprint
        self.retryable = retryable


@dataclass
class _EndpointCircuit:
    state: EndpointCircuitState = EndpointCircuitState.CLOSED
    consecutive_failures: int = 0
    locked_until: float = 0.0

    def effective_state(self, now: float) -> EndpointCircuitState:
        if self.state in (EndpointCircuitState.OPEN, EndpointCircuitState.AUTH_DEAD):
            if now >= self.locked_until:
                return EndpointCircuitState.HALF_OPEN
        return self.state

    def is_blocked(self, now: float) -> bool:
        return self.effective_state(now) in (
            EndpointCircuitState.OPEN,
            EndpointCircuitState.AUTH_DEAD,
        )

    def record_success(self) -> None:
        self.state = EndpointCircuitState.CLOSED
        self.consecutive_failures = 0
        self.locked_until = 0.0

    def mark_auth_dead(self, now: float, duration_s: float) -> None:
        self.state = EndpointCircuitState.AUTH_DEAD
        self.consecutive_failures = 0
        self.locked_until = now + duration_s

    def record_transient_failure(
        self,
        now: float,
        *,
        failure_threshold: int,
        open_seconds: float,
    ) -> EndpointCircuitState:
        current = self.effective_state(now)
        if current == EndpointCircuitState.HALF_OPEN:
            self.state = EndpointCircuitState.OPEN
            self.consecutive_failures = failure_threshold
            self.locked_until = now + open_seconds
            return self.state

        self.consecutive_failures += 1
        if self.consecutive_failures >= failure_threshold:
            self.state = EndpointCircuitState.OPEN
            self.locked_until = now + open_seconds
        return self.state


def _is_auth_dead_response(status_code: int, body_text: str) -> bool:
    if status_code in (401, 402, 403):
        return True
    lowered = (body_text or "").lower()
    return any(marker in lowered for marker in _AUTH_DEAD_BODY_MARKERS)


def _sanitize_error_snippet(
    body_text: str,
    *,
    secrets: tuple[str, ...] = (),
    limit: int = 160,
) -> str:
    cleaned = " ".join((body_text or "").split())
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "***")
    return cleaned[:limit]


@runtime_checkable
class LLMProvider(Protocol):
    """Public protocol seam for async LLM completion and streaming."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier | str = ModelTier.FAST,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMCompletionResult: ...

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier | str = ModelTier.FAST,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]: ...


class AsyncLLMGateway:
    """Shared-pool OpenAI-compatible async LLM gateway with DAG circuit breaker."""

    def __init__(
        self,
        config: LLMGatewayConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or asyncio.sleep
        self.http2_enabled: bool = False
        timeout = httpx.Timeout(
            timeout=config.timeout_s,
            connect=config.connect_timeout_s,
        )
        self._client = httpx.AsyncClient(
            http2=False,
            timeout=timeout,
            transport=transport,
            trust_env=False,
        )
        self._circuits: dict[str, _EndpointCircuit] = {}

    def _get_circuit(self, fingerprint: str) -> "_EndpointCircuit":
        circuit = self._circuits.get(fingerprint)
        if circuit is None:
            circuit = _EndpointCircuit()
            self._circuits[fingerprint] = circuit
        return circuit

    def circuit_state(self, tier: ModelTier | str) -> EndpointCircuitState:
        endpoint = self.config.endpoint_for(tier)
        circuit = self._get_circuit(endpoint.origin_fingerprint)
        return circuit.effective_state(self._clock())

    async def aclose(self) -> None:
        await self._client.aclose()

    def _build_headers(self, endpoint: LLMEndpointConfig) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {endpoint.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        endpoint: LLMEndpointConfig,
        messages: list[dict[str, Any]],
        *,
        stream: bool,
        model_override: str | None,
        temperature: float | None,
        max_tokens: int | None,
        extra_body: dict[str, Any] | None,
    ) -> dict[str, Any]:
        effective_model = (model_override or endpoint.model).strip()
        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "temperature": (
                self.config.default_temperature if temperature is None else float(temperature)
            ),
            "max_tokens": (
                self.config.default_max_tokens if max_tokens is None else int(max_tokens)
            ),
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        elif endpoint.thinking_disabled and effective_model.lower().startswith("deepseek-"):
            payload["thinking"] = {"type": "disabled"}
        if extra_body:
            payload.update(extra_body)
        return payload

    def _candidate_chain(self, tier: ModelTier | str) -> list[tuple[LLMEndpointConfig, bool]]:
        primary = self.config.endpoint_for(tier)
        chain: list[tuple[LLMEndpointConfig, bool]] = [(primary, False)]
        if not self.config.cross_tier_fallback_enabled:
            return chain
        alt_tier = ModelTier.STRONG if primary.tier == ModelTier.FAST else ModelTier.FAST
        alternate = self.config.endpoint_for(alt_tier)
        if alternate.origin_fingerprint != primary.origin_fingerprint:
            chain.append((alternate, True))
        return chain[:_MAX_DAG_CANDIDATES]

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier | str = ModelTier.FAST,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        candidates = self._candidate_chain(tier)
        attempted_fingerprints: set[str] = set()
        last_error: LLMGatewayError | None = None

        for endpoint, is_fallback in candidates:
            fp = endpoint.origin_fingerprint
            if fp in attempted_fingerprints or len(attempted_fingerprints) >= _MAX_DAG_CANDIDATES:
                continue
            circuit = self._get_circuit(fp)
            now = self._clock()
            if circuit.is_blocked(now):
                last_error = LLMGatewayError(
                    f"LLM endpoint circuit is {circuit.effective_state(now).value}",
                    error_code="50301",
                    tier=endpoint.tier,
                    provider_fingerprint=fp,
                    retryable=True,
                )
                continue

            attempted_fingerprints.add(fp)
            payload = self._build_payload(
                endpoint,
                messages,
                stream=False,
                model_override=None if is_fallback else model,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )

            endpoint_error: LLMGatewayError | None = None
            max_attempts = 2  # initial attempt + at most 1 retry on transient failure
            for attempt in range(max_attempts):
                try:
                    resp = await self._client.post(
                        endpoint.chat_completions_url,
                        headers=self._build_headers(endpoint),
                        json=payload,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    endpoint_error = LLMGatewayError(
                        f"LLM transport/timeout error: {type(exc).__name__}",
                        error_code="50301",
                        tier=endpoint.tier,
                        provider_fingerprint=fp,
                        retryable=True,
                    )
                    if attempt == 0:
                        await self._sleeper(self.config.retry_backoff_s)
                        continue
                    new_state = circuit.record_transient_failure(
                        self._clock(),
                        failure_threshold=self.config.failure_threshold,
                        open_seconds=self.config.open_seconds,
                    )
                    logger.warning(
                        "[LLMGateway] tier={} fp={} transient error ({}) -> state={}",
                        endpoint.tier.value,
                        fp,
                        type(exc).__name__,
                        new_state.value,
                    )
                    break

                if resp.status_code >= 400:
                    kind, err = self._classify_http_error(
                        endpoint, circuit, resp.status_code, resp.text
                    )
                    if kind == _HttpErrorKind.BAD_REQUEST:
                        raise err
                    endpoint_error = err
                    if kind == _HttpErrorKind.TRANSIENT:
                        if attempt == 0:
                            await self._sleeper(self.config.retry_backoff_s)
                            continue
                        new_state = circuit.record_transient_failure(
                            self._clock(),
                            failure_threshold=self.config.failure_threshold,
                            open_seconds=self.config.open_seconds,
                        )
                        logger.warning(
                            "[LLMGateway] tier={} fp={} HTTP {} after retry -> state={}",
                            endpoint.tier.value,
                            fp,
                            resp.status_code,
                            new_state.value,
                        )
                    break

                try:
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise ValueError("LLM response payload is not a JSON object")
                except (ValueError, json.JSONDecodeError) as exc:
                    endpoint_error = LLMGatewayError(
                        f"LLM invalid JSON response: {type(exc).__name__}",
                        error_code="50301",
                        status_code=resp.status_code,
                        tier=endpoint.tier,
                        provider_fingerprint=fp,
                        retryable=True,
                    )
                    if attempt == 0:
                        await self._sleeper(self.config.retry_backoff_s)
                        continue
                    new_state = circuit.record_transient_failure(
                        self._clock(),
                        failure_threshold=self.config.failure_threshold,
                        open_seconds=self.config.open_seconds,
                    )
                    logger.warning(
                        "[LLMGateway] tier={} fp={} invalid JSON after retry -> state={}",
                        endpoint.tier.value,
                        fp,
                        new_state.value,
                    )
                    break

                circuit.record_success()
                choices = data.get("choices") or []
                first = choices[0] if choices else {}
                message = first.get("message") or {}
                content = str(message.get("content") or "")
                return LLMCompletionResult(
                    content=content,
                    tier=endpoint.tier,
                    model=payload["model"],
                    provider_fingerprint=fp,
                    usage=LLMUsage.from_raw(data.get("usage")),
                    fallback_used=is_fallback,
                    finish_reason=first.get("finish_reason"),
                )

            if endpoint_error is not None:
                last_error = endpoint_error

        if last_error is not None:
            raise last_error
        raise LLMGatewayError("No available LLM endpoint candidates", error_code="50301")

    def _secret_values(self) -> tuple[str, ...]:
        return (
            self.config.fast.api_key.get_secret_value(),
            self.config.strong.api_key.get_secret_value(),
        )

    def _classify_http_error(
        self,
        endpoint: LLMEndpointConfig,
        circuit: _EndpointCircuit,
        status_code: int,
        body_text: str,
    ) -> tuple[_HttpErrorKind, LLMGatewayError]:
        """Classify an HTTP >= 400 response for the DAG circuit breaker."""
        fp = endpoint.origin_fingerprint
        snippet = _sanitize_error_snippet(body_text, secrets=self._secret_values())
        if _is_auth_dead_response(status_code, body_text):
            circuit.mark_auth_dead(self._clock(), self.config.auth_dead_seconds)
            logger.warning(
                "[LLMGateway] tier={} fp={} marked AUTH_DEAD for {}s (HTTP {})",
                endpoint.tier.value,
                fp,
                self.config.auth_dead_seconds,
                status_code,
            )
            return (
                _HttpErrorKind.AUTH_DEAD,
                LLMGatewayError(
                    f"LLM auth/subscription failure (HTTP {status_code}): {snippet}",
                    error_code="50302",
                    status_code=status_code,
                    tier=endpoint.tier,
                    provider_fingerprint=fp,
                    retryable=False,
                ),
            )
        if status_code in (400, 422):
            return (
                _HttpErrorKind.BAD_REQUEST,
                LLMGatewayError(
                    f"LLM bad request (HTTP {status_code}): {snippet}",
                    error_code="40000",
                    status_code=status_code,
                    tier=endpoint.tier,
                    provider_fingerprint=fp,
                    retryable=False,
                ),
            )
        if status_code in (408, 429) or status_code >= 500:
            return (
                _HttpErrorKind.TRANSIENT,
                LLMGatewayError(
                    f"LLM upstream error (HTTP {status_code}): {snippet}",
                    error_code="50301",
                    status_code=status_code,
                    tier=endpoint.tier,
                    provider_fingerprint=fp,
                    retryable=True,
                ),
            )
        return (
            _HttpErrorKind.FATAL,
            LLMGatewayError(
                f"LLM HTTP error (HTTP {status_code}): {snippet}",
                error_code="50301",
                status_code=status_code,
                tier=endpoint.tier,
                provider_fingerprint=fp,
                retryable=False,
            ),
        )

    async def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: ModelTier | str = ModelTier.FAST,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        candidates = self._candidate_chain(tier)
        attempted_fingerprints: set[str] = set()
        last_error: LLMGatewayError | None = None

        for endpoint, is_fallback in candidates:
            fp = endpoint.origin_fingerprint
            if fp in attempted_fingerprints or len(attempted_fingerprints) >= _MAX_DAG_CANDIDATES:
                continue
            circuit = self._get_circuit(fp)
            now = self._clock()
            if circuit.is_blocked(now):
                last_error = LLMGatewayError(
                    f"LLM endpoint circuit is {circuit.effective_state(now).value}",
                    error_code="50301",
                    tier=endpoint.tier,
                    provider_fingerprint=fp,
                    retryable=True,
                )
                continue

            attempted_fingerprints.add(fp)
            payload = self._build_payload(
                endpoint,
                messages,
                stream=True,
                model_override=None if is_fallback else model,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
            )

            endpoint_error: LLMGatewayError | None = None
            max_attempts = 2
            for attempt in range(max_attempts):
                first_token_emitted = False
                last_usage: LLMUsage | None = None
                last_finish_reason: str | None = None
                try:
                    async with self._client.stream(
                        "POST",
                        endpoint.chat_completions_url,
                        headers=self._build_headers(endpoint),
                        json=payload,
                    ) as resp:
                        if resp.status_code >= 400:
                            raw_body = await resp.aread()
                            body_text = raw_body.decode("utf-8", errors="replace")
                            kind, err = self._classify_http_error(
                                endpoint, circuit, resp.status_code, body_text
                            )
                            if kind == _HttpErrorKind.BAD_REQUEST:
                                raise err
                            endpoint_error = err
                            if kind == _HttpErrorKind.TRANSIENT:
                                if attempt == 0:
                                    await self._sleeper(self.config.retry_backoff_s)
                                    continue
                                new_state = circuit.record_transient_failure(
                                    self._clock(),
                                    failure_threshold=self.config.failure_threshold,
                                    open_seconds=self.config.open_seconds,
                                )
                                logger.warning(
                                    "[LLMGateway] stream tier={} fp={} HTTP {} after retry -> state={}",
                                    endpoint.tier.value,
                                    fp,
                                    resp.status_code,
                                    new_state.value,
                                )
                            break

                        async for line in resp.aiter_lines():
                            stripped = line.strip()
                            if not stripped or stripped.startswith(":"):
                                continue
                            if not stripped.startswith("data:"):
                                continue
                            data_str = stripped[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                frame = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            if isinstance(frame.get("usage"), dict):
                                last_usage = LLMUsage.from_raw(frame["usage"])

                            choices = frame.get("choices") or []
                            if not choices:
                                continue
                            first_choice = choices[0] or {}
                            if first_choice.get("finish_reason"):
                                last_finish_reason = str(first_choice["finish_reason"])
                            delta_obj = first_choice.get("delta") or {}
                            delta_text = delta_obj.get("content")
                            if delta_text:
                                first_token_emitted = True
                                yield LLMStreamChunk(
                                    delta=str(delta_text),
                                    tier=endpoint.tier,
                                    model=payload["model"],
                                    provider_fingerprint=fp,
                                    done=False,
                                    usage=None,
                                    fallback_used=is_fallback,
                                    finish_reason=None,
                                )

                    circuit.record_success()
                    yield LLMStreamChunk(
                        delta="",
                        tier=endpoint.tier,
                        model=payload["model"],
                        provider_fingerprint=fp,
                        done=True,
                        usage=last_usage,
                        fallback_used=is_fallback,
                        finish_reason=last_finish_reason,
                    )
                    return

                except LLMGatewayError:
                    raise
                except (httpx.TimeoutException, httpx.TransportError, httpx.StreamError) as exc:
                    if first_token_emitted:
                        new_state = circuit.record_transient_failure(
                            self._clock(),
                            failure_threshold=self.config.failure_threshold,
                            open_seconds=self.config.open_seconds,
                        )
                        logger.warning(
                            "[LLMGateway] mid-stream disconnect after TTFT tier={} fp={} ({}) -> state={}",
                            endpoint.tier.value,
                            fp,
                            type(exc).__name__,
                            new_state.value,
                        )
                        raise LLMGatewayError(
                            f"LLM stream interrupted after first token: {type(exc).__name__}",
                            error_code="50303",
                            tier=endpoint.tier,
                            provider_fingerprint=fp,
                            retryable=False,
                        ) from exc

                    endpoint_error = LLMGatewayError(
                        f"LLM stream transport error before TTFT: {type(exc).__name__}",
                        error_code="50301",
                        tier=endpoint.tier,
                        provider_fingerprint=fp,
                        retryable=True,
                    )
                    if attempt == 0:
                        await self._sleeper(self.config.retry_backoff_s)
                        continue
                    new_state = circuit.record_transient_failure(
                        self._clock(),
                        failure_threshold=self.config.failure_threshold,
                        open_seconds=self.config.open_seconds,
                    )
                    logger.warning(
                        "[LLMGateway] pre-TTFT stream error tier={} fp={} ({}) -> state={}",
                        endpoint.tier.value,
                        fp,
                        type(exc).__name__,
                        new_state.value,
                    )
                    break

            if endpoint_error is not None:
                last_error = endpoint_error

        if last_error is not None:
            raise last_error
        raise LLMGatewayError("No available LLM endpoint candidates", error_code="50301")

    def build_pydantic_ai_model(
        self,
        tier: ModelTier | str = ModelTier.STRONG,
        *,
        model: str | None = None,
    ) -> Any:
        """Lazy-import adapter exporting a tier-bound PydanticAI OpenAI model sharing our httpx client."""
        try:
            from pydantic_ai.models import openai as pai_openai
            from pydantic_ai.providers import openai as pai_providers
        except ImportError as exc:
            raise RuntimeError(
                "pydantic-ai is not installed; install `pydantic-ai` to use build_pydantic_ai_model()."
            ) from exc

        now = self._clock()
        selected_endpoint: LLMEndpointConfig | None = None
        selected_is_fallback = False
        for candidate, is_fallback in self._candidate_chain(tier):
            if not self._get_circuit(candidate.origin_fingerprint).is_blocked(now):
                selected_endpoint = candidate
                selected_is_fallback = is_fallback
                break
        endpoint = selected_endpoint or self.config.endpoint_for(tier)
        effective_model = (
            endpoint.model if selected_is_fallback else (model or endpoint.model)
        ).strip()
        provider_cls = getattr(pai_providers, "OpenAIProvider")
        provider = provider_cls(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key.get_secret_value(),
            http_client=self._client,
        )
        model_cls = getattr(pai_openai, "OpenAIChatModel", None) or getattr(pai_openai, "OpenAIModel")
        return model_cls(effective_model, provider=provider)


_default_gateway: AsyncLLMGateway | None = None


def get_llm_gateway() -> AsyncLLMGateway:
    """Return the process-wide default AsyncLLMGateway built from app.config.settings."""
    global _default_gateway
    if _default_gateway is None:
        from app.config import settings

        _default_gateway = AsyncLLMGateway(LLMGatewayConfig.from_settings(settings))
    return _default_gateway


async def close_llm_gateway() -> None:
    """Close and reset the process-wide default AsyncLLMGateway."""
    global _default_gateway
    if _default_gateway is not None:
        gw = _default_gateway
        _default_gateway = None
        await gw.aclose()


def build_pydantic_ai_model(
    tier: ModelTier | str = ModelTier.STRONG,
    *,
    model: str | None = None,
) -> Any:
    """Convenience module-level wrapper delegating to the default AsyncLLMGateway."""
    return get_llm_gateway().build_pydantic_ai_model(tier, model=model)


# ============================================================
# Embedding & Rerank Providers (T05: GpuResourceGuard + VEC-LOCK)
# ============================================================
VEC_LOCK_DIM = 1024
_FORBIDDEN_PSEUDO_BACKENDS = ("sha256", "pseudo", "fake", "hash")


class VectorSpaceLockError(RuntimeError):
    """Raised when an embedding violates the 1024-dim BGE-M3 VEC-LOCK contract."""

    def __init__(self, message: str, *, error_code: str = "50310") -> None:
        super().__init__(message)
        self.error_code = error_code


def _is_same_space_bge_m3_model(model_name: str) -> bool:
    return "bge-m3" in (model_name or "").strip().lower()


def _validate_vec_lock_vectors(
    vectors: list[list[float]],
    *,
    expected_count: int,
    backend: str,
) -> list[list[float]]:
    """Enforce VEC-LOCK: reject pseudo vectors, verify count == expected_count, dim == 1024, finite & non-zero."""
    import math

    lowered_backend = (backend or "").lower()
    if any(marker in lowered_backend for marker in _FORBIDDEN_PSEUDO_BACKENDS):
        raise VectorSpaceLockError(f"VEC-LOCK forbids synthetic/pseudo vector backend '{backend}'")
    if len(vectors) != expected_count:
        raise VectorSpaceLockError(
            f"VEC-LOCK vector count mismatch from '{backend}': expected {expected_count}, got {len(vectors)}"
        )
    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != VEC_LOCK_DIM:
            raise VectorSpaceLockError(
                f"VEC-LOCK dimension mismatch at index {idx} from '{backend}': "
                f"expected {VEC_LOCK_DIM}, got {len(vec)}"
            )
        floats = [float(x) for x in vec]
        if any(not math.isfinite(x) for x in floats):
            raise VectorSpaceLockError(
                f"VEC-LOCK non-finite value at index {idx} from '{backend}'"
            )
        if not any(x != 0.0 for x in floats):
            raise VectorSpaceLockError(
                f"VEC-LOCK zero vector rejected at index {idx} from '{backend}'"
            )
        validated.append(floats)
    return validated


@dataclass(frozen=True)
class EmbeddingResult:
    """Standardized 1024-dim BGE-M3 embedding output."""

    vectors: list[list[float]]
    dim: int
    backend: str
    model: str
    degraded_reason: str | None = None


@dataclass(frozen=True)
class RerankResult:
    """Standardized rerank score output aligned to evaluated documents."""

    scores: list[float]
    evaluated_count: int
    truncated_docs: int
    backend: str
    degraded_reason: str | None = None


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Public protocol seam for async 1024-dim BGE-M3 dense embedding."""

    async def embed(self, texts: list[str]) -> EmbeddingResult: ...


@runtime_checkable
class RerankProvider(Protocol):
    """Public protocol seam for async reranking with Top-20 cap and offline bypass."""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> RerankResult: ...


_CPU_BGE_LOCK = threading.Lock()
_CPU_BGE_MODEL = None


def _default_cpu_bge_embed(texts: list[str]) -> list[list[float]]:
    """Standalone CPU BGE-M3 encoder used only during offline GPU lease when no same-space cloud is configured."""
    global _CPU_BGE_MODEL
    from pathlib import Path

    with _CPU_BGE_LOCK:
        if _CPU_BGE_MODEL is None:
            from FlagEmbedding import BGEM3FlagModel

            from app.config import settings

            model_path = Path(settings.BGE_M3_PATH)
            if not model_path.exists():
                raise VectorSpaceLockError(f"CPU BGE-M3 model directory missing: {model_path}")
            _CPU_BGE_MODEL = BGEM3FlagModel(str(model_path), use_fp16=False, device="cpu")

    import torch

    from app.config import settings
    from app.knowledge.importer import embedder

    with torch.inference_mode():
        out = _CPU_BGE_MODEL.encode(
            texts,
            batch_size=int(getattr(settings, "EMBED_BATCH_SIZE", 8) or 8),
            max_length=8192,
        )
    raw_vecs = out.get("dense_vecs", []) if isinstance(out, dict) else out
    return embedder._l2_normalize([[float(x) for x in v] for v in raw_vecs])  # noqa: SLF001


class LocalOrCloudEmbedder:
    """Async EmbeddingProvider delegating local GPU work to GpuResourceGuard with VEC-LOCK."""

    def __init__(
        self,
        *,
        gpu_guard: Any | None = None,
        cloud_base_url: str = "",
        cloud_api_key: str = "",
        cloud_model: str = "BAAI/bge-m3",
        timeout_s: float = 30.0,
        cpu_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        redis_client: Any | None = None,
    ) -> None:
        from app.core.gpu_guard import get_gpu_guard

        self._gpu_guard = gpu_guard or get_gpu_guard()
        self._cloud_base_url = _normalize_base_url(cloud_base_url)
        self._cloud_api_key = (cloud_api_key or "").strip()
        self._cloud_model = (cloud_model or "BAAI/bge-m3").strip()
        self._cpu_embed_fn = cpu_embed_fn or _default_cpu_bge_embed
        self._redis_client = redis_client
        self._client = httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(timeout=timeout_s, connect=10.0),
            transport=transport,
            trust_env=False,
        )

    @classmethod
    def from_settings(cls, settings: Any, *, gpu_guard: Any | None = None) -> "LocalOrCloudEmbedder":
        return cls(
            gpu_guard=gpu_guard,
            cloud_base_url=str(getattr(settings, "EMBEDDING_API_URL", "") or ""),
            cloud_api_key=str(getattr(settings, "EMBEDDING_API_KEY", "") or ""),
            cloud_model=str(getattr(settings, "EMBEDDING_MODEL", "BAAI/bge-m3") or "BAAI/bge-m3"),
        )

    def _has_same_space_cloud(self) -> bool:
        return bool(
            self._cloud_base_url
            and self._cloud_api_key
            and _is_same_space_bge_m3_model(self._cloud_model)
        )

    async def _embed_cloud(self, texts: list[str]) -> list[list[float]]:
        if not self._has_same_space_cloud():
            raise VectorSpaceLockError(
                f"Same-space cloud BGE-M3 not configured (model={self._cloud_model!r})"
            )
        url = (
            self._cloud_base_url
            if self._cloud_base_url.endswith("/embeddings")
            else f"{self._cloud_base_url}/embeddings"
        )
        resp = await self._client.post(
            url,
            headers={
                "Authorization": f"Bearer {self._cloud_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._cloud_model,
                "input": texts,
                "encoding_format": "float",
            },
        )
        if resp.status_code != 200:
            raise VectorSpaceLockError(f"Cloud BGE-M3 HTTP {resp.status_code}")
        payload = resp.json()
        items = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise VectorSpaceLockError("Cloud BGE-M3 returned malformed data list")
        ordered = sorted(items, key=lambda x: int(x.get("index", 0)) if isinstance(x, dict) else 0)
        vecs = [item.get("embedding", []) for item in ordered if isinstance(item, dict)]
        return _validate_vec_lock_vectors(vecs, expected_count=len(texts), backend="cloud_bge_m3")

    async def _embed_cpu(self, texts: list[str]) -> list[list[float]]:
        vecs = await asyncio.to_thread(self._cpu_embed_fn, list(texts))
        return _validate_vec_lock_vectors(vecs, expected_count=len(texts), backend="cpu_bge_m3")

    async def _embed_cloud_or_cpu(
        self,
        texts: list[str],
        *,
        cloud_reason: str,
        cpu_reason: str,
        context_label: str,
    ) -> EmbeddingResult:
        if self._has_same_space_cloud():
            try:
                vecs = await self._embed_cloud(texts)
                return EmbeddingResult(
                    vectors=vecs,
                    dim=VEC_LOCK_DIM,
                    backend="cloud_bge_m3",
                    model=self._cloud_model,
                    degraded_reason=cloud_reason,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Embedder] {} cloud BGE-M3 failed, trying CPU BGE-M3: {}", context_label, exc)
        try:
            vecs = await self._embed_cpu(texts)
            return EmbeddingResult(
                vectors=vecs,
                dim=VEC_LOCK_DIM,
                backend="cpu_bge_m3",
                model="bge-m3-cpu",
                degraded_reason=cpu_reason,
            )
        except VectorSpaceLockError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VectorSpaceLockError(
                f"VEC-LOCK: {context_label} failed on both cloud & CPU BGE-M3 ({exc}); "
                "pseudo vectors are forbidden"
            ) from exc

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], dim=VEC_LOCK_DIM, backend="noop", model="bge-m3")

        lease_active = await self._gpu_guard.is_offline_lease_active(redis_client=self._redis_client)
        if lease_active:
            return await self._embed_cloud_or_cpu(
                texts,
                cloud_reason="offline_lease_cloud_bypass",
                cpu_reason="offline_lease_cpu_bypass",
                context_label="offline lease bypass",
            )

        # Normal path: local GPU BGE-M3 via GpuResourceGuard
        try:
            raw_vecs = await self._gpu_guard.embed_local(texts)
            vecs = _validate_vec_lock_vectors(raw_vecs, expected_count=len(texts), backend="local_bge_m3")
            return EmbeddingResult(
                vectors=vecs,
                dim=VEC_LOCK_DIM,
                backend="local_bge_m3",
                model="bge-m3",
                degraded_reason=None,
            )
        except VectorSpaceLockError:
            raise
        except Exception as local_exc:  # noqa: BLE001
            logger.warning("[Embedder] Local GPU BGE-M3 failed, attempting same-space fallback: {}", local_exc)

        return await self._embed_cloud_or_cpu(
            texts,
            cloud_reason="local_gpu_fallback_cloud",
            cpu_reason="local_gpu_fallback_cpu",
            context_label="local GPU fallback",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _rrf_passthrough_scores(count: int, *, k: float = 60.0) -> list[float]:
    return [round(1.0 / (k + idx + 1.0), 6) for idx in range(count)]


class LocalOrCloudReranker:
    """Async RerankProvider delegating local GPU rerank to GpuResourceGuard with zero-500 bypass."""

    def __init__(
        self,
        *,
        gpu_guard: Any | None = None,
        cloud_url: str = "",
        cloud_api_key: str = "",
        cloud_model: str = "BAAI/bge-reranker-v2-m3",
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
        redis_client: Any | None = None,
    ) -> None:
        from app.core.gpu_guard import get_gpu_guard

        self._gpu_guard = gpu_guard or get_gpu_guard()
        self._cloud_url = _normalize_base_url(cloud_url)
        self._cloud_api_key = (cloud_api_key or "").strip()
        self._cloud_model = (cloud_model or "BAAI/bge-reranker-v2-m3").strip()
        self._redis_client = redis_client
        self._client = httpx.AsyncClient(
            http2=False,
            timeout=httpx.Timeout(timeout=timeout_s, connect=5.0),
            transport=transport,
            trust_env=False,
        )

    @classmethod
    def from_settings(cls, settings: Any, *, gpu_guard: Any | None = None) -> "LocalOrCloudReranker":
        return cls(
            gpu_guard=gpu_guard,
            cloud_url=str(getattr(settings, "RERANK_API_URL", "") or ""),
            cloud_api_key=str(
                getattr(settings, "RERANK_API_KEY", "") or getattr(settings, "EMBEDDING_API_KEY", "") or ""
            ),
            cloud_model=str(getattr(settings, "RERANK_MODEL", "BAAI/bge-reranker-v2-m3") or "BAAI/bge-reranker-v2-m3"),
        )

    def _cap_inputs(self, documents: list[str], top_k: int | None) -> tuple[list[str], int]:
        from app.core.gpu_guard import RERANK_MAX_DOC_CHARS, RERANK_MAX_DOCS

        cap_docs = min(RERANK_MAX_DOCS, max(1, int(top_k))) if top_k is not None else RERANK_MAX_DOCS
        sliced = list(documents[:cap_docs])
        truncated = max(0, len(documents) - len(sliced))
        capped = [str(d or "")[:RERANK_MAX_DOC_CHARS] for d in sliced]
        return capped, truncated

    async def _rerank_cloud(self, query: str, capped_docs: list[str]) -> list[float]:
        url = self._cloud_url if self._cloud_url.endswith("/rerank") else f"{self._cloud_url}/rerank"
        resp = await self._client.post(
            url,
            headers={
                "Authorization": f"Bearer {self._cloud_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._cloud_model,
                "query": query,
                "documents": capped_docs,
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Cloud rerank HTTP {resp.status_code}")
        data = resp.json()
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise RuntimeError("Cloud rerank returned malformed results")
        scores = [0.0] * len(capped_docs)
        for item in results:
            if not isinstance(item, dict):
                continue
            idx = int(item.get("index", -1))
            if 0 <= idx < len(capped_docs):
                scores[idx] = float(item.get("relevance_score", 0.0))
        return scores

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
    ) -> RerankResult:
        if not documents:
            return RerankResult(scores=[], evaluated_count=0, truncated_docs=0, backend="noop")

        capped_docs, truncated_docs = self._cap_inputs(documents, top_k)
        lease_active = await self._gpu_guard.is_offline_lease_active(redis_client=self._redis_client)

        if lease_active:
            if self._cloud_url and self._cloud_api_key:
                try:
                    scores = await self._rerank_cloud(query, capped_docs)
                    return RerankResult(
                        scores=scores,
                        evaluated_count=len(capped_docs),
                        truncated_docs=truncated_docs,
                        backend="cloud_rerank",
                        degraded_reason="offline_lease_cloud_bypass",
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Reranker] Cloud rerank bypass failed, falling back to RRF: {}", exc)
            return RerankResult(
                scores=_rrf_passthrough_scores(len(capped_docs)),
                evaluated_count=len(capped_docs),
                truncated_docs=truncated_docs,
                backend="rrf_passthrough",
                degraded_reason="offline_lease_rrf_bypass",
            )

        try:
            guard_res = await self._gpu_guard.rerank(query, documents, max_docs=top_k)
            return RerankResult(
                scores=guard_res.scores,
                evaluated_count=guard_res.evaluated_count,
                truncated_docs=guard_res.truncated_docs,
                backend="local_gpu",
                degraded_reason=None,
            )
        except Exception as exc:  # noqa: BLE001 - never return 500 on rerank failure
            logger.warning("[Reranker] Local GPU rerank failed, falling back to RRF passthrough: {}", exc)
            return RerankResult(
                scores=_rrf_passthrough_scores(len(capped_docs)),
                evaluated_count=len(capped_docs),
                truncated_docs=truncated_docs,
                backend="rrf_passthrough",
                degraded_reason="local_rerank_fallback_rrf",
            )

    async def aclose(self) -> None:
        await self._client.aclose()


_default_embedder: LocalOrCloudEmbedder | None = None
_default_reranker: LocalOrCloudReranker | None = None


def get_embedding_provider() -> LocalOrCloudEmbedder:
    global _default_embedder
    if _default_embedder is None:
        from app.config import settings

        _default_embedder = LocalOrCloudEmbedder.from_settings(settings)
    return _default_embedder


async def close_embedding_provider() -> None:
    global _default_embedder
    if _default_embedder is not None:
        inst = _default_embedder
        _default_embedder = None
        await inst.aclose()


def get_rerank_provider() -> LocalOrCloudReranker:
    global _default_reranker
    if _default_reranker is None:
        from app.config import settings

        _default_reranker = LocalOrCloudReranker.from_settings(settings)
    return _default_reranker


async def close_rerank_provider() -> None:
    global _default_reranker
    if _default_reranker is not None:
        inst = _default_reranker
        _default_reranker = None
        await inst.aclose()

"""Stateful Socratic tutoring skill with Redis hint_level (1->2->3) and 48-char anti-spoiler guard (T07)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from loguru import logger

DEFAULT_SOCRATIC_TTL_SECONDS = 1800
DEFAULT_WINDOW_SIZE = 48
REDACTION_REPLACEMENT = "「提示：请先结合本节视频的关键概念思考并排除干扰项，暂不直接公布选项」"

_SAFE_KEY_PART_RE = re.compile(r"[^A-Za-z0-9_.-]+")

_OPT_WRAP = r"[\s\*_`\"'「」【】\(\)（）《》]*"
_SPOILER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "正确答案是B" / "答案：**C**" / "答案: D选项"
    re.compile(
        rf"(?:正确|最终|标准|本题|这道题的?|唯一)?\s*答案\s*(?:应该|就是|为|是|选|[:：])\s*"
        rf"(?:选项\s*)?{_OPT_WRAP}[A-Ha-h]{_OPT_WRAP}(?:项|选项)?",
        re.IGNORECASE,
    ),
    # "应该选A项" / "直接选择B" / "所以选C" / "本题选D"
    re.compile(
        rf"(?:应该|直接|所以|因此|故|本题|建议|可以|只能|应当|必须)\s*(?:选择?|选定)\s*"
        rf"(?:选项\s*)?{_OPT_WRAP}[A-Ha-h]{_OPT_WRAP}(?:项|选项)?",
        re.IGNORECASE,
    ),
    # "正确选项为B" / "唯一正确选项是C"
    re.compile(
        rf"(?:正确|最终|唯一(?:正确)?)\s*选项\s*(?:为|是|[:：])\s*"
        rf"{_OPT_WRAP}[A-Ha-h]{_OPT_WRAP}(?:项|选项)?",
        re.IGNORECASE,
    ),
    # Reverse phrasing: "B是正确答案" / "选项C是正确的" / "D项才是正确选项"
    re.compile(
        rf"(?:选项\s*)?{_OPT_WRAP}[A-Ha-h]{_OPT_WRAP}(?:项|选项)?\s*"
        rf"(?:才是|就是|为|是)\s*(?:唯一的?)?(?:正确|最终|标准)(?:答案|选项|的)",
        re.IGNORECASE,
    ),
    # English: "the correct answer is B" / "answer: C"
    re.compile(
        rf"(?<![A-Za-z])(?:the\s+)?(?:correct\s+|final\s+)?answer\s*(?:is|[:：])\s*"
        rf"(?:option\s*)?{_OPT_WRAP}[A-Ha-h]{_OPT_WRAP}(?![A-Za-z])",
        re.IGNORECASE,
    ),
)


def redact_spoilers(text: str, *, replacement: str = REDACTION_REPLACEMENT) -> tuple[str, int]:
    """Redact answer-spoiler phrases in text and return (redacted_text, count)."""
    if not text:
        return text, 0
    total = 0
    out = text
    for pattern in _SPOILER_PATTERNS:
        out, count = pattern.subn(replacement, out)
        total += count
    return out, total


def _sanitize_key_part(value: Any, *, default: str = "default") -> str:
    raw = str(value if value is not None else "").strip()
    if not raw:
        return default
    cleaned = _SAFE_KEY_PART_RE.sub("_", raw)[:64].strip("_")
    return cleaned or default


def _decode_hash(raw: dict[Any, Any] | None) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        ks = k.decode("utf-8", errors="ignore") if isinstance(k, (bytes, bytearray)) else str(k)
        vs = v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, bytearray)) else str(v)
        out[ks] = vs
    return out


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class SocraticState:
    """Persisted Socratic tutoring hint state for (user_id, session_id, question_id)."""

    hint_level: int
    attempts: int
    revealed: bool
    redis_key: str


class SocraticStreamGuard:
    """Streaming 48-character sliding-window spoiler guard for hint_level in (1, 2)."""

    def __init__(
        self,
        *,
        hint_level: int = 1,
        window_size: int = DEFAULT_WINDOW_SIZE,
        replacement: str = REDACTION_REPLACEMENT,
    ) -> None:
        self.hint_level = max(1, min(3, int(hint_level)))
        self.window_size = max(16, int(window_size))
        self.replacement = replacement
        self._buf: str = ""
        self.redacted_count: int = 0

    @property
    def active(self) -> bool:
        return self.hint_level in (1, 2)

    @property
    def was_redacted(self) -> bool:
        return self.redacted_count > 0

    def _redact_buffer(self) -> None:
        if not self._buf:
            return
        text = self._buf
        for pattern in _SPOILER_PATTERNS:
            text, count = pattern.subn(self.replacement, text)
            if count > 0:
                self.redacted_count += count
        self._buf = text

    def feed(self, delta: str) -> str:
        """Ingest one streaming chunk and emit only the safe prefix outside the 48-char lookahead window."""
        if not delta:
            return ""
        if not self.active:
            return delta
        self._buf += delta
        self._redact_buffer()
        if len(self._buf) <= self.window_size:
            return ""
        emit_len = len(self._buf) - self.window_size
        out = self._buf[:emit_len]
        self._buf = self._buf[emit_len:]
        return out

    def flush(self) -> str:
        """Redact and emit any remaining characters in the lookahead buffer at stream end."""
        if not self._buf:
            return ""
        if self.active:
            self._redact_buffer()
        out = self._buf
        self._buf = ""
        return out


class SocraticSkill:
    """Redis Hash-backed Socratic state machine controlling hint_level (1 -> 2 -> 3)."""

    def __init__(
        self,
        *,
        redis_client: Any | None = None,
        ttl_seconds: int = DEFAULT_SOCRATIC_TTL_SECONDS,
        key_prefix: str = "edu:socratic",
    ) -> None:
        self._redis = redis_client
        self._ttl_seconds = max(60, int(ttl_seconds))
        self._key_prefix = (key_prefix or "edu:socratic").strip().rstrip(":")

    def _get_redis(self) -> Any:
        if self._redis is not None:
            return self._redis
        from app.database import get_redis

        return get_redis()

    def key_for(
        self,
        user_id: int,
        session_id: int | str | None,
        question_id: str | int | None = None,
    ) -> str:
        uid = _sanitize_key_part(user_id, default="0")
        sid = _sanitize_key_part(session_id, default="0")
        qid = _sanitize_key_part(question_id, default="default")
        return f"{self._key_prefix}:{uid}:{sid}:{qid}"

    @staticmethod
    def compute_hint_level(*, attempts: int, revealed: bool) -> int:
        if revealed or attempts >= 3:
            return 3
        if attempts == 2:
            return 2
        return 1

    async def load_or_advance(
        self,
        *,
        user_id: int,
        session_id: int | str | None,
        question_id: str | int | None = None,
        reveal_answer: bool = False,
        advance: bool = True,
    ) -> SocraticState:
        """Load current Redis Hash state, advance attempt/reveal transition, and refresh TTL=1800s."""
        key = self.key_for(user_id, session_id, question_id)
        prior_attempts = 0
        prior_revealed = False

        client: Any | None = None
        try:
            client = self._get_redis()
            raw = await client.hgetall(key)
            decoded = _decode_hash(raw)
            prior_attempts = max(0, _safe_int(decoded.get("attempts"), 0))
            prior_revealed = decoded.get("revealed") in {"1", "true", "True"}
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SocraticSkill] Redis read failed for {}, degrading statelessly: {}", key, exc)
            client = None

        attempts = prior_attempts + 1 if advance else max(1, prior_attempts)
        revealed = bool(prior_revealed or reveal_answer or attempts >= 3)
        hint_level = self.compute_hint_level(attempts=attempts, revealed=revealed)

        if client is not None:
            try:
                await client.hset(
                    key,
                    mapping={
                        "hint_level": str(hint_level),
                        "attempts": str(attempts),
                        "revealed": "1" if revealed else "0",
                    },
                )
                await client.expire(key, self._ttl_seconds)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[SocraticSkill] Redis write failed for {}: {}", key, exc)

        return SocraticState(
            hint_level=hint_level,
            attempts=attempts,
            revealed=revealed,
            redis_key=key,
        )

    @staticmethod
    def build_prompt_instruction(hint_level: int) -> str:
        """Return level-appropriate Socratic system guidance."""
        lvl = max(1, min(3, int(hint_level)))
        if lvl == 1:
            return (
                "当前处于苏格拉底引导阶段 L1（概念启发）：禁止直接给出最终选项或答案，"
                "请用1-2个启发式反问引导学生回顾视频中的关键定义，并标注引用编号 [E1]..[E6]。"
            )
        if lvl == 2:
            return (
                "当前处于苏格拉底引导阶段 L2（思路窄化）：仍禁止直接说出最终选项或答案，"
                "请指出解题的关键步骤或排除一个常见误区，引导学生自主得出结论，并标注引用 [E1]..[E6]。"
            )
        return (
            "当前处于苏格拉底阶段 L3（完整解析已解锁）：可以完整给出清晰解答、推导步骤与对应视频引用 [E1]..[E6]。"
        )

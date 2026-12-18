"""SSE(Server-Sent Events)를 지원하는 채팅 스트리밍 엔드포인트를 정의합니다.

이 라우터는 사용자의 질문을 받아 RAG 파이프라인을 실행하고,
그 결과를 실시간으로 클라이언트에게 스트리밍하는 API를 제공합니다.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import openai
import os
import re
import secrets
import tempfile
import time
from datetime import date, datetime
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional
from dotenv import load_dotenv


from fastapi import (
    APIRouter,
    Body,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    File,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from .. import deps as ai_deps
from ..config import explicit_env_only_enabled, get_settings
from ..contracts.stream_requests import ChatFiltersRequest, ChatStreamRequest
from ..deps import (
    get_agent,
    get_baseball_connection_pool,
    get_connection_pool,
    get_rag_pipeline,
    require_ai_internal_token,
)
from ..agents.baseball_agent import BaseballStatisticsAgent
from ..core.ratelimit import (
    rate_limit_chat_dependency,
    rate_limit_chat_voice_dependency,
)
from ..core.fingerprint import build_response_fingerprint
from ..core.answer_provenance import fill_db_answer_sources
from ..core.cache_provenance import (
    build_cache_provenance,
    is_cacheable_provenance,
    restore_cache_provenance,
)
from ..core.chat_queue import ChatQueueFull, ChatQueueReservation, get_chat_queue
from ..core.chat_cache_key import (
    CHAT_CACHE_SCHEMA_VERSION,
    build_chat_cache_key,
    has_temporal_keyword,
)
from ..core.chat_cache import (
    get_cached_response,
    save_to_cache,
    update_hit_count,
    get_stats,
    delete_by_intent,
    delete_by_key,
)
from ..core.chat_cost_metrics import (
    classify_chat_question_type,
    record_chat_token_estimate,
)
from ..core.chat_semantic_cache import (
    complete_semantic_shadow_observation,
    delete_semantic_by_key,
    get_semantic_cached_response,
    record_semantic_shadow_decision,
    record_semantic_shadow_observation,
    save_semantic_cache,
    update_semantic_hit_count,
)
from ..core.embeddings import async_embed_query
from ..core.entity_extractor import extract_player_names
from ..core.rag import (
    _build_manual_baseball_data_required_result,
    _build_static_kbo_faq_result,
)
from ..tools.team_code_resolver import CANONICAL_CODES, TeamCodeResolver
from ..tools.operator_data_query import (
    get_operator_data_query_domain,
    is_operator_data_query,
    try_build_operator_fast_path_result,
)
from ..observability.metrics import AI_RESPONSE_CACHE_BY_INTENT
from ..streaming.versioned_sse import (
    negotiate_event_version,
    versioned_event_source,
)


def _record_cache_by_intent(intent: str, result: str) -> None:
    try:
        AI_RESPONSE_CACHE_BY_INTENT.labels(
            intent=intent or "unknown", result=result
        ).inc()
    except Exception:  # noqa: BLE001
        pass


logger = logging.getLogger(__name__)
# BEGA_EXPLICIT_ENV_ONLY 이면 .env 를 프로세스 환경에 주입하지 않는다(OCI_DB_URL 등이 새어 들어온다).
if not explicit_env_only_enabled():
    load_dotenv()
router = APIRouter(prefix="/ai/chat", tags=["chat"])

MAX_HISTORY_MESSAGES = 8  # user/assistant 메시지 합산 기준

MAX_CHAT_QUESTION_LENGTH = 1200
MAX_CHAT_HISTORY_ENTRY_LENGTH = 2000
MAX_CHAT_REQUEST_BYTES = 12 * 1024
MAX_VOICE_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_VOICE_CONTENT_TYPES = {
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
    "audio/x-m4a",
}

# 일시적 내부 오류 메시지는 캐시하지 않습니다.
_NON_CACHEABLE_RESPONSE_MARKERS = (
    "질문 분석 중 오류가 발생했습니다.",
    "답변 생성 중 오류가 발생했습니다.",
    "서버 오류가 발생했습니다.",
    "잠시 후 다시 시도해주세요.",
    "질문 분석 중 오류가 발생했습니다",
    "답변 생성 중 오류가 발생했습니다",
    "서버 오류가 발생했습니다",
    "잠시 후 다시 시도해주세요",
    # 제로히트/정보없음 응답: 데이터가 나중에 인제스트되면 캐시된 정보없음 응답이
    # 계속 서빙되는 stale cache 문제를 방지한다. 서빙 시점에도 감지되면 캐시를 자동 삭제.
    "저장된 KBO 데이터에서는 관련 근거를 찾지 못했습니다",
    "현재 연결된 자료만으로는 질문에 대해 확인된 답을 만들지 못했습니다",
    "추정하지 않고 확인된 범위에서만 말씀드리겠습니다",
    "현재 연결된 자료",
    "자료만으로는",
    "단정하기 어렵",
    "Unknown",
)


def _normalize_cache_guard_text(response_text: str) -> str:
    text = (response_text or "").strip()
    return "".join(ch for ch in text if not ch.isspace())


def _decode_history_payload(payload: Any) -> Optional[List[Dict[str, str]]]:
    """클라이언트에서 전달된 history 데이터를 정규화합니다."""
    if not payload:
        return None

    items: Any = None

    if isinstance(payload, list):
        items = payload  # 이미 파싱된 리스트
    elif isinstance(payload, str):
        try:
            decoded = base64.b64decode(payload).decode("utf-8")
            items = json.loads(decoded)
        except Exception:  # noqa: BLE001
            logger.warning("대화 history 디코딩에 실패했습니다.")
            return None

    if not isinstance(items, list) or not items:
        return None

    normalized: List[Dict[str, str]] = []
    for item in items[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if (
            not isinstance(role, str)
            or role not in {"user", "assistant"}
            or not isinstance(content, str)
        ):
            continue
        text = content.strip()
        if not text:
            continue
        if len(text) > MAX_CHAT_HISTORY_ENTRY_LENGTH:
            raise HTTPException(
                status_code=400,
                detail="히스토리 메시지가 너무 깁니다. 최대 2000자까지 허용됩니다.",
            )
        normalized.append({"role": role, "content": text})

    return normalized or None


def _validate_chat_payload(payload: Dict[str, Any]) -> None:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="요청 형식이 올바르지 않습니다.")

    try:
        payload_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    except TypeError as exc:
        raise HTTPException(
            status_code=400, detail="요청 본문을 파싱할 수 없습니다."
        ) from exc

    if payload_bytes > MAX_CHAT_REQUEST_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"요청 본문이 너무 큽니다. 최대 {MAX_CHAT_REQUEST_BYTES // 1024}KB까지 허용됩니다.",
        )


def _validate_chat_filters(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        return ChatFiltersRequest.model_validate(
            {"filters": payload.get("filters")}
        ).filters
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail="filters는 객체 또는 null이어야 합니다.",
        ) from exc


def _chat_filter_openapi_extra() -> Dict[str, Any]:
    return {
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {
                        "properties": {
                            "filters": {
                                "anyOf": [
                                    {"type": "object", "additionalProperties": True},
                                    {"type": "null"},
                                ],
                                "default": None,
                                "title": "Filters",
                            }
                        }
                    }
                }
            }
        }
    }


def _chat_filter_openapi_responses() -> Dict[int, Dict[str, Any]]:
    return {
        422: {
            "description": "Invalid request body or filters.",
            "content": {
                "application/json": {
                    "schema": {
                        "anyOf": [
                            {"$ref": "#/components/schemas/HTTPValidationError"},
                            {
                                "type": "object",
                                "properties": {"detail": {"type": "string"}},
                                "required": ["detail"],
                            },
                        ]
                    }
                }
            },
        }
    }


async def _validate_chat_filters_before_agent(request: Request) -> None:
    """Reject malformed filters before the agent dependency opens DB connections."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Leave malformed JSON to FastAPI's normal request-body validation.
        return

    if not isinstance(payload, dict):
        raise RequestValidationError(
            [
                {
                    "type": "dict_type",
                    "loc": ("body",),
                    "msg": "Input should be a valid dictionary",
                    "input": payload,
                }
            ]
        )

    _validate_chat_payload(payload)
    _validate_chat_filters(payload)


async def _render_answer(result: Dict[str, Any], style: str) -> str:
    """에이전트 결과를 지정된 스타일에 맞게 렌더링합니다."""
    if style == "json":
        return json.dumps(result, ensure_ascii=False, indent=2)
    if style == "compact":
        answer = result.get("answer", "").replace("\n", " ").strip()
        return answer
    # 기본값은 markdown 또는 plain text 형식입니다.
    return result.get("answer", "")


def _build_completion_fallback_answer(reason: str) -> str:
    """completion 경로에서 비동기 제너레이터 소비 실패 시 사용할 안전한 문자열 답변."""
    return (
        "방금 답변이 중간에 끊겼습니다. 같은 질문을 한 번 더 보내주시면 "
        "바로 다시 이어서 답하겠습니다."
    )


def _remaining_timeout_seconds(deadline: Optional[float]) -> Optional[float]:
    if deadline is None:
        return None
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        return 0.0
    return remaining


def _format_chatbot_table_row(cells: List[str]) -> Optional[str]:
    normalized = [str(cell).strip() for cell in cells if str(cell).strip()]
    if not normalized:
        return None
    label = normalized[0]
    particle = _select_topic_particle(label)
    if len(normalized) >= 3:
        return (
            f"{label}{particle} {normalized[1]}이고, "
            f"{normalized[2]} 정도로 보면 됩니다."
        )
    if len(normalized) == 2:
        return f"{label}{particle} {normalized[1]}입니다."
    return normalized[0]


def _extract_particle_target(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
        cleaned = cleaned[2:-2].strip()
    cleaned = re.sub(r"[`*_~]+", "", cleaned)
    return cleaned.strip()


def _get_last_char(text: str) -> str:
    cleaned = _extract_particle_target(text)
    return cleaned[-1] if cleaned else ""


def _has_batchim(text: str) -> bool:
    last_char = _get_last_char(text)
    if not last_char:
        return False
    if "가" <= last_char <= "힣":
        return (ord(last_char) - ord("가")) % 28 != 0
    return False


def _select_topic_particle(text: str) -> str:
    return "은" if _has_batchim(text) else "는"


def _select_subject_particle(text: str) -> str:
    return "이" if _has_batchim(text) else "가"


def _select_direction_particle(text: str) -> str:
    last_char = _get_last_char(text)
    if not last_char:
        return "로"
    if "가" <= last_char <= "힣":
        final_consonant = (ord(last_char) - ord("가")) % 28
        if final_consonant == 0 or final_consonant == 8:
            return "로"
        return "으로"
    return "로"


def _postprocess_chatbot_answer_text(text: str) -> str:
    normalized = text.strip()
    if not normalized:
        return normalized

    normalized = re.sub(
        r"^(.*?는) 타선은 ([^,]+), 마운드는 ([^.]+) 기준으로 현재 전력의 방향성은 확인 가능합니다\.$",
        r"\1 \2의 타선과 \3의 마운드를 보면 지금 전력 흐름은 읽힙니다.",
        normalized,
        count=1,
        flags=re.MULTILINE,
    )

    def replace_bold_particle(match: re.Match[str]) -> str:
        token = match.group(1)
        particle = match.group(2)
        if particle in {"은", "는"}:
            fixed = _select_topic_particle(token)
        elif particle in {"이", "가"}:
            fixed = _select_subject_particle(token)
        else:
            fixed = _select_direction_particle(token)
        return f"{token}{fixed}"

    normalized = re.sub(
        r"(\*\*[^*]+\*\*)(은|는|이|가|로)(?=[\s,.)!?]|$)",
        replace_bold_particle,
        normalized,
    )
    return normalized


def _normalize_chatbot_answer_text(answer: str) -> str:
    text = answer or ""
    paragraphs: List[str] = []
    table_rows: List[List[str]] = []
    table_headers: List[str] = []

    def flush_table() -> None:
        nonlocal table_rows, table_headers
        if not table_rows:
            return
        table_sentences: List[str] = []
        for row in table_rows[:4]:
            sentence = _format_chatbot_table_row(row)
            if sentence:
                table_sentences.append(sentence)
        if table_sentences:
            paragraphs.append(" ".join(table_sentences))
        table_rows = []
        table_headers = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush_table()
            continue

        lowered = stripped.lower()
        if stripped.startswith("## ") or stripped.startswith("### "):
            flush_table()
            continue
        if lowered.startswith("출처:") or lowered.startswith("- 출처:"):
            flush_table()
            continue
        if lowered.startswith("source:") or lowered.startswith("- source:"):
            flush_table()
            continue

        if stripped.startswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            is_divider = all(cell and set(cell) <= {"-", ":", " "} for cell in cells)
            if is_divider:
                continue
            if not table_headers:
                table_headers = cells
            else:
                table_rows.append(cells)
            continue

        flush_table()

        if stripped.startswith("- ") or stripped.startswith("* "):
            stripped = stripped[2:].strip()
        if stripped:
            paragraphs.append(stripped)

    flush_table()
    normalized = "\n\n".join(part for part in paragraphs if part).strip()
    return _postprocess_chatbot_answer_text(normalized or text.strip())


def _ensure_quality_answer_text(answer: str) -> str:
    return _normalize_chatbot_answer_text(answer or "")


async def _build_static_chat_result(question: str) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    if settings.operator_data_fast_path_enabled and is_operator_data_query(question):
        domain = get_operator_data_query_domain(question)
        if domain is None:
            return _build_manual_baseball_data_required_result(question)
        try:
            pool = (
                get_baseball_connection_pool()
                if domain == "baseball"
                else get_connection_pool()
            )
            async with pool.connection() as conn:
                result = await try_build_operator_fast_path_result(
                    conn, question, domain=domain
                )
            if result is not None:
                payload = dict(result)
                payload["answer"] = _ensure_quality_answer_text(
                    str(payload.get("answer") or "")
                )
                payload["cached"] = False
                payload["model_usage"] = []
                payload["model_usage_complete"] = True
                payload["fallback_triggered"] = bool(
                    payload.get("fallback_triggered", False)
                )
                payload["fallback_answer_used"] = bool(
                    payload.get("fallback_answer_used", False)
                )
                return payload
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatStatic] operator data fast-path skipped (error_type=%s)",
                type(exc).__name__,
            )

        return _build_manual_baseball_data_required_result(question)

    result = _build_static_kbo_faq_result(question)
    if result is None:
        return None
    payload = dict(result)
    payload["answer"] = _ensure_quality_answer_text(str(payload.get("answer") or ""))
    payload["cached"] = False
    payload["model_usage"] = []
    payload["model_usage_complete"] = True
    payload["fallback_triggered"] = bool(payload.get("fallback_triggered", False))
    payload["fallback_answer_used"] = bool(payload.get("fallback_answer_used", False))
    return payload


async def _make_static_sse_response(
    result: Dict[str, Any], style: str, event_version: int = 1
) -> EventSourceResponse:
    result = fill_db_answer_sources(result)

    async def static_generator():
        answer = await _render_answer(result, style)
        answer = _ensure_quality_answer_text(answer)
        yield {
            "event": "status",
            "data": json.dumps({"message": "답변을 준비했습니다."}, ensure_ascii=False),
        }
        yield {
            "event": "message",
            "data": json.dumps({"delta": answer}, ensure_ascii=False),
        }
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "tool_calls": result.get("tool_calls", []),
                    "tool_results": result.get("tool_results", []),
                    "data_sources": result.get("data_sources", []),
                    "verified": bool(result.get("verified", True)),
                    "visualizations": result.get("visualizations", []),
                    "style": style,
                    "cached": False,
                    "intent": result.get("intent"),
                    "planner_mode": result.get("planner_mode", "fast_path"),
                    "planner_cache_hit": bool(result.get("planner_cache_hit", False)),
                    "tool_execution_mode": result.get("tool_execution_mode", "none"),
                    "fallback_triggered": bool(result.get("fallback_triggered", False)),
                    "fallback_answer_used": bool(
                        result.get("fallback_answer_used", False)
                    ),
                    "fingerprint": build_response_fingerprint(get_settings(), result),
                    "grounding_mode": result.get("grounding_mode"),
                    "source_tier": result.get("source_tier"),
                    "answer_sources": result.get("answer_sources", []),
                    "as_of_date": result.get("as_of_date"),
                    "fallback_reason": result.get("fallback_reason"),
                    "model_usage": result.get("model_usage", []),
                    "model_usage_complete": bool(
                        result.get("model_usage_complete", True)
                    ),
                    "perf": result.get("perf", {}),
                },
                ensure_ascii=False,
            ),
        }
        yield {"event": "done", "data": "[DONE]"}

    return versioned_event_source(
        static_generator(),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        ping=max(1, int(get_settings().chat_sse_ping_seconds)),
    )


def _is_non_cacheable_response(response_text: str) -> bool:
    normalized = _normalize_cache_guard_text(response_text)
    if not normalized:
        return True
    compact_markers = tuple(
        _normalize_cache_guard_text(marker)
        for marker in _NON_CACHEABLE_RESPONSE_MARKERS
    )
    return any(
        marker in normalized for marker in _NON_CACHEABLE_RESPONSE_MARKERS
    ) or any(marker in normalized for marker in compact_markers)


_TEAM_RESOLVER: TeamCodeResolver | None = None


def _get_team_resolver() -> TeamCodeResolver:
    global _TEAM_RESOLVER
    if _TEAM_RESOLVER is None:
        _TEAM_RESOLVER = TeamCodeResolver()
    return _TEAM_RESOLVER


def _coerce_filters_dict(filters: Any) -> Dict[str, Any]:
    if isinstance(filters, dict):
        return dict(filters)
    if isinstance(filters, str):
        try:
            parsed = json.loads(filters)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _extract_semantic_guard_years(text: str, filters: Dict[str, Any]) -> set[int]:
    years = {
        int(match) for match in re.findall(r"(?<!\d)(19[8-9]\d|20[0-5]\d)(?!\d)", text)
    }
    for key, value in filters.items():
        if "year" not in str(key).lower() and "season" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            try:
                year = int(str(item).strip())
            except (TypeError, ValueError):
                continue
            if 1982 <= year <= 2059:
                years.add(year)
    return years


def _extract_semantic_guard_game_types(text: str, filters: Dict[str, Any]) -> set[str]:
    normalized = text.upper()
    game_types: set[str] = set()
    if any(token in normalized for token in ("REGULAR", "정규", "페넌트")):
        game_types.add("REGULAR")
    if any(token in normalized for token in ("PRE", "시범")):
        game_types.add("PRE")
    if any(
        token in normalized for token in ("POST", "포스트", "가을", "KS", "한국시리즈")
    ):
        game_types.add("POST")

    for key, value in filters.items():
        lowered_key = str(key).lower()
        if "game_type" not in lowered_key and "league_type" not in lowered_key:
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            raw = str(item or "").strip().upper()
            if raw in {"REGULAR", "PRE", "POST"}:
                game_types.add(raw)
            elif raw in {"0", "REG"}:
                game_types.add("REGULAR")
            elif raw == "1":
                game_types.add("PRE")
            elif raw in {"2", "3", "4", "5"}:
                game_types.add("POST")
    return game_types


def _extract_semantic_guard_teams(text: str, filters: Dict[str, Any]) -> set[str]:
    resolver = _get_team_resolver()
    teams: set[str] = set()
    text_upper = text.upper()

    for raw_name, canonical in resolver.name_to_canonical.items():
        if canonical not in CANONICAL_CODES:
            continue
        name = str(raw_name or "").strip()
        if not name:
            continue
        if re.search(r"[가-힣\s]", name):
            if name in text:
                teams.add(canonical)
            continue
        pattern = rf"(?<![A-Z0-9]){re.escape(name.upper())}(?![A-Z0-9])"
        if re.search(pattern, text_upper):
            teams.add(canonical)

    for key, value in filters.items():
        if "team" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            canonical = resolver.resolve_canonical(str(item or ""))
            if canonical in CANONICAL_CODES:
                teams.add(canonical)
    return teams


def _extract_semantic_guard_players(
    text: str, filters: Dict[str, Any], *, question_type: str
) -> set[str]:
    players = (
        set(extract_player_names(text, limit=8))
        if question_type in {"player_analysis", "multi_player_narrative"}
        else set()
    )
    for key, value in filters.items():
        if "player" not in str(key).lower():
            continue
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for item in values:
            normalized = str(item or "").strip()
            if normalized:
                players.add(normalized)
    return players


def _extract_semantic_guard_source_tier(
    filters: Dict[str, Any], source_tier: Any = None
) -> Optional[str]:
    raw = source_tier
    if raw is None:
        raw = filters.get("source_tier") or filters.get("expected_source_tier")
    normalized = str(raw or "").strip().lower()
    return normalized or None


def _build_semantic_guard_signature(
    *,
    question: str,
    filters: Any,
    source_tier: Any = None,
) -> Dict[str, Any]:
    filters_dict = _coerce_filters_dict(filters)
    question_type = classify_chat_question_type(question)
    return {
        "teams": sorted(_extract_semantic_guard_teams(question, filters_dict)),
        "players": sorted(
            _extract_semantic_guard_players(
                question,
                filters_dict,
                question_type=question_type,
            )
        ),
        "years": sorted(_extract_semantic_guard_years(question, filters_dict)),
        "game_types": sorted(
            _extract_semantic_guard_game_types(question, filters_dict)
        ),
        "source_tier": _extract_semantic_guard_source_tier(filters_dict, source_tier),
        "question_type": question_type,
    }


def _semantic_guard_dimension_matches(left: List[Any], right: List[Any]) -> bool:
    if not left and not right:
        return True
    return left == right


def _semantic_cache_quality_gate(
    *,
    question: str,
    filters: Optional[Dict[str, Any]],
    cached: Dict[str, Any],
) -> tuple[bool, Optional[str]]:
    current = _build_semantic_guard_signature(
        question=question,
        filters=filters,
    )
    cached_signature = _build_semantic_guard_signature(
        question=str(cached.get("question_text") or ""),
        filters=cached.get("filters_json"),
        source_tier=cached.get("source_tier"),
    )

    for key in ("teams", "players", "years", "game_types"):
        if not _semantic_guard_dimension_matches(current[key], cached_signature[key]):
            return False, f"{key}_mismatch"

    if current["question_type"] != cached_signature["question_type"]:
        return False, "question_type_mismatch"

    current_source_tier = current.get("source_tier")
    cached_source_tier = cached_signature.get("source_tier")
    if cached_source_tier in {"cache", "semantic_cache"}:
        return False, "source_tier_cache_reuse"
    if (
        current_source_tier
        and cached_source_tier
        and current_source_tier != cached_source_tier
    ):
        return False, "source_tier_mismatch"

    return True, None


def _safe_serialize(obj: Any) -> Any:
    """JSON 직렬화 가능한 형태로 객체를 변환합니다."""
    if obj is None:
        return None
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "to_dict"):
        return _safe_serialize(obj.to_dict())
    if isinstance(obj, dict):
        return {key: _safe_serialize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(item) for item in obj]
    if hasattr(obj, "__dict__"):
        return {key: _safe_serialize(value) for key, value in obj.__dict__.items()}
    return str(obj)


def _result_model_name(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    perf = payload.get("perf")
    if not isinstance(perf, dict):
        return None
    model = str(perf.get("model") or "").strip()
    return model or None


async def _async_update_hit_count(cache_key: str) -> None:
    """백그라운드에서 hit_count를 업데이트합니다 (응답 지연 없음)."""
    try:
        pool = get_connection_pool()
        async with pool.connection() as conn:
            await update_hit_count(conn, cache_key)
    except Exception as exc:
        logger.warning(
            "[ChatCache] hit_count background update failed (error_type=%s)",
            type(exc).__name__,
        )


async def _async_delete_cache_key(cache_key: str) -> None:
    """백그라운드에서 stale 캐시를 삭제합니다."""
    try:
        pool = get_connection_pool()
        async with pool.connection() as conn:
            deleted = await delete_by_key(conn, cache_key)
        if deleted:
            logger.info("[ChatCache] Deleted stale key=%s...", cache_key[:8])
    except Exception as exc:
        logger.warning(
            "[ChatCache] stale cache delete failed (error_type=%s)",
            type(exc).__name__,
        )


async def _async_delete_semantic_cache_key(cache_key: str) -> None:
    """백그라운드에서 stale semantic cache를 삭제합니다."""
    try:
        pool = get_connection_pool()
        async with pool.connection() as conn:
            deleted = await delete_semantic_by_key(conn, cache_key)
        if deleted:
            logger.info("[ChatSemanticCache] Deleted stale key=%s...", cache_key[:8])
    except Exception as exc:
        logger.warning(
            "[ChatSemanticCache] stale cache delete failed (error_type=%s)",
            type(exc).__name__,
        )


async def _async_update_semantic_hit_count(cache_key: str) -> None:
    """백그라운드에서 semantic cache hit_count를 업데이트합니다."""
    try:
        pool = get_connection_pool()
        async with pool.connection() as conn:
            await update_semantic_hit_count(conn, cache_key)
    except Exception as exc:
        logger.warning(
            "[ChatSemanticCache] hit_count background update failed (error_type=%s)",
            type(exc).__name__,
        )


def _is_semantic_cache_shadow_enabled(settings: Any) -> bool:
    return bool(getattr(settings, "chat_semantic_cache_shadow_enabled", False))


def _semantic_cache_rollout_percent(settings: Any) -> int:
    try:
        return max(
            0,
            min(
                100, int(getattr(settings, "chat_semantic_cache_rollout_percent", 100))
            ),
        )
    except (TypeError, ValueError):
        return 0


def _semantic_cache_rollout_selected(cache_key: str, rollout_percent: int) -> bool:
    percent = max(0, min(100, int(rollout_percent)))
    if percent <= 0:
        return False
    if percent >= 100:
        return True
    digest = hashlib.sha256(str(cache_key).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], byteorder="big") % 100
    return bucket < percent


def _is_semantic_cache_lookup_enabled(settings: Any) -> bool:
    if bool(getattr(settings, "chat_semantic_cache_kill_switch", False)):
        return False
    if _is_semantic_cache_shadow_enabled(settings):
        return True
    return bool(getattr(settings, "chat_semantic_cache_enabled", False)) and (
        _semantic_cache_rollout_percent(settings) > 0
    )


def _is_semantic_cache_serving_enabled(settings: Any) -> bool:
    return (
        bool(getattr(settings, "chat_semantic_cache_enabled", False))
        and not _is_semantic_cache_shadow_enabled(settings)
        and not bool(getattr(settings, "chat_semantic_cache_kill_switch", False))
        and _semantic_cache_rollout_percent(settings) > 0
    )


async def _get_semantic_cache_hit(
    question: str,
    filters: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    settings = get_settings()
    if not _is_semantic_cache_lookup_enabled(settings):
        return None

    try:
        question_embedding = await async_embed_query(question, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[ChatSemanticCache] embedding lookup failed (error_type=%s)",
            type(exc).__name__,
        )
        return None

    if not question_embedding:
        return None

    pool = get_connection_pool()
    async with pool.connection() as conn:
        return await get_semantic_cached_response(
            conn,
            question_embedding=question_embedding,
            filters_json=filters,
            settings=settings,
            threshold=float(
                getattr(settings, "chat_semantic_cache_min_similarity", 0.93)
            ),
            limit=int(getattr(settings, "chat_semantic_cache_candidate_limit", 3)),
        )


async def _prepare_semantic_cache_hit_for_response(
    *,
    route: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    cache_key: str,
    history: Optional[List[Dict[str, str]]],
) -> Optional[tuple[Dict[str, Any], str]]:
    settings = get_settings()
    shadow_enabled = _is_semantic_cache_shadow_enabled(settings)
    serving_enabled = _is_semantic_cache_serving_enabled(settings)
    if serving_enabled and not _semantic_cache_rollout_selected(
        cache_key,
        _semantic_cache_rollout_percent(settings),
    ):
        logger.info(
            "[ChatSemanticCache] ROLLOUT_SKIP key=%s... percent=%d route=%s",
            cache_key[:8],
            _semantic_cache_rollout_percent(settings),
            route,
        )
        return None
    semantic_cached = await _get_semantic_cache_hit(question, filters)

    if not semantic_cached:
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="miss")
        return None

    semantic_text = semantic_cached.get("response_text", "")
    semantic_key = str(semantic_cached.get("cache_key") or cache_key)
    similarity = float(semantic_cached.get("similarity") or 0.0)

    if _is_non_cacheable_response(semantic_text):
        logger.info(
            "[ChatSemanticCache] BYPASS stale key=%s... reason=non_cacheable_response",
            semantic_key[:8],
        )
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="stale")
        asyncio.create_task(_async_delete_semantic_cache_key(semantic_key))
        return None

    quality_ok, quality_reason = _semantic_cache_quality_gate(
        question=question,
        filters=filters,
        cached=semantic_cached,
    )
    if not quality_ok:
        logger.info(
            "[ChatSemanticCache] REJECT key=%s... reason=%s similarity=%.3f",
            semantic_key[:8],
            quality_reason,
            similarity,
        )
        if shadow_enabled:
            record_semantic_shadow_decision(route=route, result="quality_reject")
        return None

    if shadow_enabled:
        logger.info(
            "[ChatSemanticCache] SHADOW_HIT key=%s... similarity=%.3f route=%s",
            semantic_key[:8],
            similarity,
            route,
        )
        record_semantic_shadow_decision(route=route, result="hit")
        observation_recorded = False
        try:
            pool = get_connection_pool()
            async with pool.connection() as conn:
                observation_recorded = await record_semantic_shadow_observation(
                    conn,
                    request_cache_key=cache_key,
                    candidate_cache_key=semantic_key,
                    route=route,
                    question_text=question,
                    filters_json=filters,
                    cached_answer=str(semantic_text),
                    similarity=similarity,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatSemanticCache] shadow observation connection failed (error_type=%s)",
                type(exc).__name__,
            )
        record_semantic_shadow_decision(
            route=route,
            result="sample_recorded" if observation_recorded else "sample_error",
        )
        record_chat_token_estimate(
            settings,
            route=route,
            cache_state="semantic_cache_shadow_hit_potential_saved",
            question=question,
            answer=str(semantic_text),
            history=history,
            planner_mode=str(semantic_cached.get("planner_mode") or "unknown"),
        )
        return None

    if not serving_enabled:
        return None

    logger.info(
        "[ChatSemanticCache] HIT key=%s... similarity=%.3f",
        semantic_key[:8],
        similarity,
    )
    _record_cache_by_intent(semantic_cached.get("intent", "unknown"), "hit")
    asyncio.create_task(_async_update_semantic_hit_count(semantic_key))
    record_chat_token_estimate(
        settings,
        route=route,
        cache_state="semantic_cache_hit_saved",
        question=question,
        answer=str(semantic_text),
        history=history,
        planner_mode=str(semantic_cached.get("planner_mode") or "unknown"),
    )
    return semantic_cached, semantic_key


async def _save_chat_response_caches(
    *,
    cache_key: str,
    question: str,
    filters: Optional[Dict[str, Any]],
    intent: Optional[str],
    source_tier: Optional[str],
    response_text: str,
    model_name: Optional[str],
    provenance: Optional[Dict[str, Any]] = None,
) -> None:
    if not is_cacheable_provenance(provenance):
        logger.info("[ChatCache] skip save: no cacheable provenance")
        return
    settings = get_settings()
    pool = get_connection_pool()
    async with pool.connection() as conn:
        await save_to_cache(
            conn,
            cache_key=cache_key,
            question_text=question,
            filters_json=filters,
            intent=intent,
            response_text=response_text,
            model_name=model_name,
            provenance=provenance,
        )
        if _is_semantic_cache_shadow_enabled(settings):
            await complete_semantic_shadow_observation(
                conn,
                request_cache_key=cache_key,
                fresh_answer=response_text,
            )

    if not _is_semantic_cache_lookup_enabled(settings):
        return

    try:
        question_embedding = await async_embed_query(question, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[ChatSemanticCache] embedding save failed (error_type=%s)",
            type(exc).__name__,
        )
        return
    if not question_embedding:
        return

    async with pool.connection() as conn:
        await save_semantic_cache(
            conn,
            cache_key=cache_key,
            question_text=question,
            question_embedding=question_embedding,
            filters_json=filters,
            intent=intent,
            source_tier=source_tier,
            response_text=response_text,
            model_name=model_name,
            settings=settings,
            provenance=provenance,
        )


def _build_cached_completion_payload(
    cached: Dict[str, Any],
    *,
    cache_key: str,
    semantic_cached: bool = False,
) -> Dict[str, Any]:
    cache_mode = "semantic_cache" if semantic_cached else "cache"
    cached_text = _ensure_quality_answer_text(cached.get("response_text", ""))
    prov = restore_cache_provenance(cached.get("provenance"))
    payload: Dict[str, Any] = {
        "answer": cached_text,
        "tool_calls": [],
        "tool_results": [],
        "data_sources": prov["data_sources"],
        "verified": prov["verified"],
        "visualizations": [],
        "intent": cached.get("intent"),
        "cached": True,
        "semantic_cached": semantic_cached,
        "planner_mode": cache_mode,
        "planner_cache_hit": False,
        "tool_execution_mode": "none",
        "grounding_mode": cache_mode,
        "source_tier": cache_mode,
        "answer_sources": prov["answer_sources"],
        "as_of_date": prov["as_of_date"],
        "fallback_reason": prov["fallback_reason"],
        "origin_grounding_mode": prov["origin_grounding_mode"],
        "origin_source_tier": prov["origin_source_tier"],
        "provenance_hash": prov["provenance_hash"],
        "fingerprint": prov["fingerprint"],
        "model_usage": [],
        "model_usage_complete": True,
        "cache_key_prefix": cache_key[:8],
        "perf": {
            "total_ms": 0.0,
            "analysis_ms": 0.0,
            "tool_ms": 0.0,
            "answer_ms": 0.0,
            "first_token_ms": 0.0,
            "tool_count": 0,
            "tool_execution_mode": "none",
            "planner_cache_hit": False,
            "planner_mode": cache_mode,
            "model": cache_mode,
        },
    }
    if semantic_cached:
        payload["cache_similarity"] = float(cached.get("similarity") or 0.0)
    return payload


def _make_cached_sse_response(
    cached: dict,
    style: str,
    cache_key: str,
    *,
    event_version: int = 1,
    semantic_cached: bool = False,
) -> EventSourceResponse:
    """캐시된 응답을 SSE 형식으로 재스트리밍합니다.

    프론트엔드가 실제 스트리밍과 동일한 이벤트 시퀀스를 받을 수 있도록
    status → message(청크) → meta → done 순서로 이벤트를 생성합니다.
    """

    async def cached_generator():
        response_text = _ensure_quality_answer_text(cached["response_text"])
        settings = get_settings()
        cache_mode = "semantic_cache" if semantic_cached else "cache"
        prov = restore_cache_provenance(cached.get("provenance"))

        # status 이벤트: 캐시 히트 표시 (번개 이모지로 빠른 응답임을 암시)
        yield {
            "event": "status",
            "data": json.dumps({"message": "⚡"}, ensure_ascii=False),
        }

        # message 이벤트: 200자 청크로 나눠 전송 (프론트엔드 타이핑 효과 유지)
        chunk_size = max(1, int(settings.chat_cached_stream_chunk_size))
        for i in range(0, len(response_text), chunk_size):
            chunk = response_text[i : i + chunk_size]
            yield {
                "event": "message",
                "data": json.dumps({"delta": chunk}, ensure_ascii=False),
            }

        # meta 이벤트 (cached: True 포함)
        yield {
            "event": "meta",
            "data": json.dumps(
                {
                    "tool_calls": [],
                    "tool_results": [],
                    "data_sources": prov["data_sources"],
                    "verified": prov["verified"],
                    "visualizations": [],
                    "style": style,
                    "cached": True,
                    "semantic_cached": semantic_cached,
                    "intent": cached.get("intent"),
                    "planner_mode": cache_mode,
                    "planner_cache_hit": False,
                    "tool_execution_mode": "none",
                    "grounding_mode": cache_mode,
                    "source_tier": cache_mode,
                    "answer_sources": prov["answer_sources"],
                    "as_of_date": prov["as_of_date"],
                    "fallback_reason": prov["fallback_reason"],
                    "origin_grounding_mode": prov["origin_grounding_mode"],
                    "origin_source_tier": prov["origin_source_tier"],
                    "provenance_hash": prov["provenance_hash"],
                    "fingerprint": prov["fingerprint"],
                    "model_usage": [],
                    "model_usage_complete": True,
                    "finish_reason": "completed",
                    "cancelled": False,
                    "cache_key_prefix": cache_key[:8],
                    "cache_similarity": (
                        float(cached.get("similarity") or 0.0)
                        if semantic_cached
                        else None
                    ),
                    "perf": {
                        "total_ms": 0.0,
                        "analysis_ms": 0.0,
                        "tool_ms": 0.0,
                        "answer_ms": 0.0,
                        "first_token_ms": 0.0,
                        "stream_first_message_ms": 0.0,
                        "tool_count": 0,
                        "tool_execution_mode": "none",
                        "planner_cache_hit": False,
                        "planner_mode": cache_mode,
                        "model": cache_mode,
                    },
                },
                ensure_ascii=False,
            ),
        }
        yield {"event": "done", "data": "[DONE]"}

    return versioned_event_source(
        cached_generator(),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Cache": "HIT",
        },
        ping=max(1, int(get_settings().chat_sse_ping_seconds)),
    )


async def _request_is_disconnected(request: Optional[Request]) -> bool:
    if request is None:
        return False

    try:
        return await request.is_disconnected()
    except RuntimeError:
        return False


def _log_cancelled_stream(source: str) -> None:
    logger.info("chat_stream cancelled source=%s", source)


def _clone_perf_payload(raw_perf: Any) -> Dict[str, Any]:
    if isinstance(raw_perf, dict):
        return dict(raw_perf)
    return {}


def _finalize_stream_perf_payload(
    raw_perf: Any,
    *,
    first_message_ms: Optional[float],
) -> Dict[str, Any]:
    perf_payload = _clone_perf_payload(raw_perf)
    raw_first_token_ms = perf_payload.get("first_token_ms")
    if not isinstance(raw_first_token_ms, (int, float)):
        perf_payload["first_token_ms"] = first_message_ms
    perf_payload["stream_first_message_ms"] = first_message_ms
    return perf_payload


def _public_chat_error(error: Any) -> Optional[str]:
    if not error:
        return None
    if error == "MANUAL_BASEBALL_DATA_REQUIRED":
        return error
    return "temporary_generation_issue"


def _temporary_generation_error_event() -> Dict[str, str]:
    return {
        "event": "error",
        "data": json.dumps(
            {
                "message": "temporary_generation_issue",
                "detail": "답변 생성이 잠깐 끊겨 재시도가 필요합니다.",
                "retryable": True,
            },
            ensure_ascii=False,
        ),
    }


def _fill_stream_result_answer_sources(
    source: Dict[str, Any],
    *,
    stream_cancelled: bool,
    public_error: Optional[str],
    answer_stream_error: Optional[str],
) -> None:
    """Fill DB answer sources on the result itself before meta/cache use.

    Applies the same gates the stream meta payload uses (cancelled,
    public/stream errors) so the cached provenance matches the emitted
    meta without promoting cancelled or failed streams.
    """
    if not isinstance(source, dict) or source.get("answer_sources"):
        return
    probe = {
        **source,
        "verified": bool(source.get("verified", False))
        and not bool(answer_stream_error),
        "fallback_answer_used": bool(source.get("fallback_answer_used", False))
        or bool(answer_stream_error),
        "error": public_error or source.get("error"),
        "cancelled": stream_cancelled or bool(source.get("cancelled")),
    }
    filled = fill_db_answer_sources(probe)
    if filled.get("answer_sources"):
        source["answer_sources"] = filled["answer_sources"]


async def _chat_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    result: Optional[Dict[str, Any]],
    error_payload: Optional[Dict[str, Any]],
    cache_key: Optional[str],
) -> AsyncGenerator[Dict[str, str], None]:
    """Build the SSE event stream while respecting downstream disconnects."""
    stream_started_at = time.perf_counter()
    first_message_ms: Optional[float] = None

    def _mark_first_message() -> None:
        nonlocal first_message_ms
        if first_message_ms is None:
            first_message_ms = round(
                (time.perf_counter() - stream_started_at) * 1000,
                2,
            )

    if error_payload:
        if await _request_is_disconnected(request):
            _log_cancelled_stream("before-error-status")
            return
        yield {
            "event": "status",
            "data": json.dumps({"message": "⚠️"}, ensure_ascii=False),
        }
        if await _request_is_disconnected(request):
            _log_cancelled_stream("after-error-status")
            return
        yield {
            "event": "error",
            "data": json.dumps(error_payload, ensure_ascii=False),
        }
        if await _request_is_disconnected(request):
            _log_cancelled_stream("after-error")
            return
        yield {"event": "done", "data": "[DONE]"}
        return

    if not result:
        if not await _request_is_disconnected(request):
            yield {"event": "done", "data": "[DONE]"}
        return

    if await _request_is_disconnected(request):
        _log_cancelled_stream("before-status")
        return

    yield {
        "event": "status",
        "data": json.dumps({"message": "⏺️"}, ensure_ascii=False),
    }

    answer = result.get("answer")
    full_response_chunks: List[str] = []
    answer_stream_error: Optional[str] = None
    stream_cancelled = False

    if hasattr(answer, "__aiter__"):
        try:
            async for delta in answer:
                if await _request_is_disconnected(request):
                    stream_cancelled = True
                    _log_cancelled_stream("downstream-disconnect")
                    break
                if not delta:
                    continue
                full_response_chunks.append(delta)
                _mark_first_message()
                yield {
                    "event": "message",
                    "data": json.dumps({"delta": delta}, ensure_ascii=False),
                }
        except asyncio.CancelledError:
            stream_cancelled = True
            _log_cancelled_stream("answer-iterator-cancelled")
        except Exception as exc:  # noqa: BLE001
            answer_stream_error = type(exc).__name__
            logger.error(
                "chat_stream answer iteration failed (error_type=%s)",
                answer_stream_error,
            )
            fallback_text = (
                "지금 답변이 중간에 잠깐 끊겼습니다. "
                "같은 질문을 한 번 더 보내주시면 바로 다시 이어서 볼게요."
            )
            full_response_chunks.append(fallback_text)
            _mark_first_message()
            yield {
                "event": "message",
                "data": json.dumps({"delta": fallback_text}, ensure_ascii=False),
            }
            yield _temporary_generation_error_event()
    else:
        if await _request_is_disconnected(request):
            stream_cancelled = True
            _log_cancelled_stream("before-single-message")
        else:
            rendered = await _render_answer(result, style)
            full_response_chunks.append(_ensure_quality_answer_text(rendered))
            full_response_text = "".join(full_response_chunks)
            _mark_first_message()
            yield {
                "event": "message",
                "data": json.dumps({"delta": full_response_text}, ensure_ascii=False),
            }

    full_response_text = "".join(full_response_chunks)
    if not stream_cancelled and await _request_is_disconnected(request):
        stream_cancelled = True
        _log_cancelled_stream("before-meta")

    tool_results_raw = result.get("tool_results", [])
    tool_results_serialized = _safe_serialize(tool_results_raw)
    tool_calls_raw = result.get("tool_calls", [])
    tool_calls_serialized = [
        tc.to_dict() if hasattr(tc, "to_dict") else tc for tc in tool_calls_raw
    ]

    intent = result.get("intent")
    public_error = None
    internal_result_error = result.get("error")
    if internal_result_error:
        public_result_error = _public_chat_error(internal_result_error)
        logger.warning(
            "chat_stream user_error_hidden result_error=%s",
            public_result_error,
        )
        public_error = public_result_error
    if answer_stream_error:
        logger.warning(
            "chat_stream user_error_hidden stream_error_type=%s",
            answer_stream_error,
        )
        public_error = "temporary_generation_issue"

    finish_reason = (
        "cancelled" if stream_cancelled else ("error" if public_error else "completed")
    )
    _fill_stream_result_answer_sources(
        result,
        stream_cancelled=stream_cancelled,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
    )
    meta_payload_raw = {
        "tool_calls": tool_calls_serialized,
        "tool_results": tool_results_serialized,
        "data_sources": result.get("data_sources", []),
        "verified": bool(result.get("verified", False))
        and not bool(answer_stream_error),
        "visualizations": result.get("visualizations", []),
        "style": style,
        "cached": False,
        "intent": intent,
        "strategy": result.get("strategy"),
        "planner_mode": result.get("planner_mode"),
        "planner_cache_hit": bool(result.get("planner_cache_hit", False)),
        "tool_execution_mode": result.get("tool_execution_mode"),
        "grounding_mode": result.get("grounding_mode"),
        "source_tier": result.get("source_tier"),
        "answer_sources": result.get("answer_sources", []),
        "as_of_date": result.get("as_of_date"),
        "fallback_reason": result.get("fallback_reason"),
        "fingerprint": build_response_fingerprint(get_settings(), result),
        "claim_grounding": result.get("claim_grounding"),
        "llm_attribution": result.get("llm_attribution"),
        "fallback_answer_used": bool(result.get("fallback_answer_used", False))
        or bool(answer_stream_error),
        "model_usage": result.get("model_usage", []),
        "model_usage_complete": not stream_cancelled and answer_stream_error is None,
        "perf": _finalize_stream_perf_payload(
            result.get("perf"),
            first_message_ms=first_message_ms,
        ),
        "error": public_error,
        "finish_reason": finish_reason,
        "cancelled": stream_cancelled,
    }

    if stream_cancelled:
        if cache_key and full_response_text:
            logger.info(
                "[ChatCache] SKIP save key=%s... reason=cancelled",
                cache_key[:8],
            )

        if not await _request_is_disconnected(request):
            meta_payload = _safe_serialize(meta_payload_raw)
            yield {
                "event": "meta",
                "data": json.dumps(meta_payload, ensure_ascii=False),
            }
            yield {"event": "done", "data": "[DONE]"}
        return
    meta_payload = _safe_serialize(meta_payload_raw)
    yield {
        "event": "meta",
        "data": json.dumps(meta_payload, ensure_ascii=False),
    }

    result_error = result.get("error") if isinstance(result, dict) else None
    if (
        cache_key
        and full_response_text
        and not result_error
        and not public_error
        and not bool(answer_stream_error)
        and not _is_non_cacheable_response(full_response_text)
    ):
        from ..config import get_settings as _get_settings

        _settings = _get_settings()
        model_name = (
            getattr(_settings, "coach_openrouter_model", None)
            or getattr(_settings, "openrouter_model", None)
            or getattr(_settings, "gemini_model", None)
            or "unknown"
        )
        try:
            await _save_chat_response_caches(
                cache_key=cache_key,
                question=question,
                filters=filters,
                intent=intent,
                source_tier=result.get("source_tier"),
                response_text=full_response_text,
                model_name=model_name,
                provenance=build_cache_provenance(
                    result, build_response_fingerprint(get_settings(), result)
                ),
            )
            logger.info(
                "[ChatCache] SAVED key=%s... intent=%s",
                cache_key[:8],
                intent,
            )
            _record_cache_by_intent(intent, "miss")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatCache] save failed (error_type=%s)", type(exc).__name__
            )
    if full_response_text and not result_error and not public_error:
        record_chat_token_estimate(
            get_settings(),
            route="stream",
            cache_state="generated",
            question=question,
            answer=full_response_text,
            planner_mode=str(result.get("planner_mode") or "unknown"),
            model_name=_result_model_name(result),
        )
    elif cache_key and full_response_text:
        if result_error:
            reason = "result_error"
        elif public_error or answer_stream_error:
            reason = "public_or_stream_error"
        else:
            reason = "non_cacheable_response"
        logger.info(
            "[ChatCache] SKIP save key=%s... reason=%s",
            cache_key[:8],
            reason,
        )

    yield {"event": "done", "data": "[DONE]"}


async def _close_live_stream_iterator(iterator: Any, *, source: str) -> None:
    close_iterator = getattr(iterator, "aclose", None)
    if not callable(close_iterator):
        return
    try:
        await close_iterator()
    except asyncio.CancelledError:
        current_task = asyncio.current_task()
        if current_task is None or current_task.cancelling():
            raise
        logger.warning("chat_stream %s cleanup was cancelled", source)
    except Exception as exc:  # cleanup must not mask the stream outcome
        logger.warning(
            "chat_stream %s cleanup failed: %s",
            source,
            type(exc).__name__,
        )


async def _chat_live_event_generator(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream,
) -> AsyncGenerator[Dict[str, str], None]:
    event_stream = _chat_live_event_generator_body(
        request=request,
        question=question,
        filters=filters,
        style=style,
        cache_key=cache_key,
        stream=stream,
    )
    try:
        async for event in event_stream:
            yield event
    finally:
        try:
            await _close_live_stream_iterator(event_stream, source="event stream")
        finally:
            await _close_live_stream_iterator(stream, source="upstream stream")


async def _chat_live_event_generator_body(
    *,
    request: Optional[Request],
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    cache_key: Optional[str],
    stream,
) -> AsyncGenerator[Dict[str, str], None]:
    settings = get_settings()
    stream_started_at = time.perf_counter()
    first_message_ms: Optional[float] = None
    full_response_chunks: List[str] = []
    buffered_meta: Dict[str, Any] = {}
    answer_stream_error: Optional[str] = None
    stream_cancelled = False

    if await _request_is_disconnected(request):
        _log_cancelled_stream("before-live-status")
        return

    yield {
        "event": "status",
        "data": json.dumps({"message": "⏺️"}, ensure_ascii=False),
    }

    def _mark_first_message() -> None:
        nonlocal first_message_ms
        if first_message_ms is None:
            first_message_ms = round(
                (time.perf_counter() - stream_started_at) * 1000,
                2,
            )

    try:
        async for event in stream:
            if await _request_is_disconnected(request):
                stream_cancelled = True
                _log_cancelled_stream("downstream-disconnect-live")
                break

            event_type = event.get("type")
            if event_type == "status":
                status_message = str(event.get("message", "")).strip()
                if status_message:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": status_message}, ensure_ascii=False
                        ),
                    }
            elif event_type == "tool_start":
                tool_name = str(event.get("tool", "")).strip()
                if tool_name:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": f"{tool_name} 조회 중"}, ensure_ascii=False
                        ),
                    }
            elif event_type == "tool_result":
                tool_message = str(event.get("message", "")).strip()
                if tool_message:
                    yield {
                        "event": "status",
                        "data": json.dumps(
                            {"message": tool_message}, ensure_ascii=False
                        ),
                    }
            elif event_type == "answer_chunk":
                delta = event.get("content")
                if not delta:
                    continue
                full_response_chunks.append(delta)
                _mark_first_message()
                yield {
                    "event": "message",
                    "data": json.dumps({"delta": delta}, ensure_ascii=False),
                }
            elif event_type == "metadata":
                raw_meta = event.get("data")
                if isinstance(raw_meta, dict):
                    buffered_meta = raw_meta
    except asyncio.CancelledError:
        stream_cancelled = True
        _log_cancelled_stream("live-stream-cancelled")
    except Exception as exc:  # noqa: BLE001
        answer_stream_error = type(exc).__name__
        logger.error(
            "chat_stream process_query_stream iteration failed (error_type=%s)",
            answer_stream_error,
        )
        fallback_text = (
            "지금 답변이 중간에 잠깐 끊겼습니다. "
            "같은 질문을 한 번 더 보내주시면 바로 다시 이어서 볼게요."
        )
        full_response_chunks.append(fallback_text)
        _mark_first_message()
        yield {
            "event": "message",
            "data": json.dumps({"delta": fallback_text}, ensure_ascii=False),
        }
        yield _temporary_generation_error_event()

    full_response_text = "".join(full_response_chunks)
    if not stream_cancelled and await _request_is_disconnected(request):
        stream_cancelled = True
        _log_cancelled_stream("before-live-meta")

    tool_results_raw = buffered_meta.get("tool_results", [])
    tool_results_serialized = _safe_serialize(tool_results_raw)
    tool_calls_raw = buffered_meta.get("tool_calls", [])
    tool_calls_serialized = [
        tc.to_dict() if hasattr(tc, "to_dict") else tc for tc in tool_calls_raw
    ]

    public_error = None
    internal_result_error = buffered_meta.get("error")
    if internal_result_error:
        public_result_error = _public_chat_error(internal_result_error)
        logger.warning(
            "chat_stream user_error_hidden result_error=%s",
            public_result_error,
        )
        public_error = public_result_error
    if answer_stream_error:
        logger.warning(
            "chat_stream user_error_hidden stream_error_type=%s",
            answer_stream_error,
        )
        public_error = "temporary_generation_issue"

    intent = buffered_meta.get("intent")
    finish_reason = (
        "cancelled" if stream_cancelled else ("error" if public_error else "completed")
    )
    _fill_stream_result_answer_sources(
        buffered_meta,
        stream_cancelled=stream_cancelled,
        public_error=public_error,
        answer_stream_error=answer_stream_error,
    )
    meta_payload_raw = {
        "tool_calls": tool_calls_serialized,
        "tool_results": tool_results_serialized,
        "data_sources": buffered_meta.get("data_sources", []),
        "verified": bool(buffered_meta.get("verified", False))
        and not bool(answer_stream_error),
        "visualizations": buffered_meta.get("visualizations", []),
        "style": style,
        "cached": False,
        "intent": intent,
        "strategy": buffered_meta.get("strategy"),
        "planner_mode": buffered_meta.get("planner_mode"),
        "planner_cache_hit": bool(buffered_meta.get("planner_cache_hit", False)),
        "tool_execution_mode": buffered_meta.get("tool_execution_mode"),
        "grounding_mode": buffered_meta.get("grounding_mode"),
        "source_tier": buffered_meta.get("source_tier"),
        "answer_sources": buffered_meta.get("answer_sources", []),
        "as_of_date": buffered_meta.get("as_of_date"),
        "fallback_reason": buffered_meta.get("fallback_reason"),
        "fingerprint": build_response_fingerprint(get_settings(), buffered_meta),
        "claim_grounding": buffered_meta.get("claim_grounding"),
        "llm_attribution": buffered_meta.get("llm_attribution"),
        "fallback_answer_used": bool(buffered_meta.get("fallback_answer_used", False))
        or bool(answer_stream_error),
        "model_usage": buffered_meta.get("model_usage", []),
        "model_usage_complete": not stream_cancelled and answer_stream_error is None,
        "perf": _finalize_stream_perf_payload(
            buffered_meta.get("perf"),
            first_message_ms=first_message_ms,
        ),
        "error": public_error,
        "finish_reason": finish_reason,
        "cancelled": stream_cancelled,
    }

    if stream_cancelled:
        if cache_key and full_response_text:
            logger.info(
                "[ChatCache] SKIP save key=%s... reason=cancelled",
                cache_key[:8],
            )

        if not await _request_is_disconnected(request):
            meta_payload = _safe_serialize(meta_payload_raw)
            yield {
                "event": "meta",
                "data": json.dumps(meta_payload, ensure_ascii=False),
            }
            yield {"event": "done", "data": "[DONE]"}
        return
    meta_payload = _safe_serialize(meta_payload_raw)
    yield {
        "event": "meta",
        "data": json.dumps(meta_payload, ensure_ascii=False),
    }

    result_error = buffered_meta.get("error")
    intent = buffered_meta.get("intent")
    if (
        cache_key
        and full_response_text
        and not result_error
        and not public_error
        and not bool(answer_stream_error)
        and not _is_non_cacheable_response(full_response_text)
    ):
        model_name = (
            getattr(settings, "coach_openrouter_model", None)
            or getattr(settings, "openrouter_model", None)
            or getattr(settings, "gemini_model", None)
            or "unknown"
        )
        try:
            await _save_chat_response_caches(
                cache_key=cache_key,
                question=question,
                filters=filters,
                intent=intent,
                source_tier=buffered_meta.get("source_tier"),
                response_text=full_response_text,
                model_name=model_name,
                provenance=build_cache_provenance(
                    buffered_meta,
                    build_response_fingerprint(get_settings(), buffered_meta),
                ),
            )
            logger.info(
                "[ChatCache] SAVED key=%s... intent=%s",
                cache_key[:8],
                intent,
            )
            _record_cache_by_intent(intent, "miss")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[ChatCache] save failed (error_type=%s)", type(exc).__name__
            )
    if full_response_text and not result_error and not public_error:
        record_chat_token_estimate(
            settings,
            route="stream",
            cache_state="generated",
            question=question,
            answer=full_response_text,
            planner_mode=str(buffered_meta.get("planner_mode") or "unknown"),
            model_name=_result_model_name(buffered_meta),
        )
    elif cache_key and full_response_text:
        if result_error:
            reason = "result_error"
        elif public_error or answer_stream_error:
            reason = "public_or_stream_error"
        else:
            reason = "non_cacheable_response"
        logger.info(
            "[ChatCache] SKIP save key=%s... reason=%s",
            cache_key[:8],
            reason,
        )

    yield {"event": "done", "data": "[DONE]"}


async def _stream_response(
    request: Request,
    question: str,
    *,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    pipeline: Any = None,
    cache_key: Optional[str] = None,
    event_version: int = 1,
):
    """질문에 대한 답변을 생성하고 SSE 스트림으로 반환하는 핵심 로직입니다.

    cache_key가 전달된 경우, 스트리밍 완료 후 응답 텍스트를 DB 캐시에 저장합니다.
    캐싱 조건(history-free & 실시간 키워드 없음)은 호출자(chat_stream_post)에서 판단합니다.
    """
    del pipeline

    if not question.strip():
        raise HTTPException(status_code=400, detail="질문을 입력해주세요.")

    settings = get_settings()
    return versioned_event_source(
        _chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
        ),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Nginx 등 프록시에서 버퍼링 방지
        },
        ping=max(1, int(settings.chat_sse_ping_seconds)),
    )


async def _chat_stream_event_generator(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
) -> AsyncGenerator[Dict[str, str], None]:
    context_messages = history if history else [{"role": "user", "content": question}]
    agent_context = {
        "filters": filters,
        "history": history,
        "messages": context_messages,
        "request_mode": "stream",
        "persona": "chat",
    }

    if hasattr(agent, "process_query_stream"):
        try:
            live_stream = agent.process_query_stream(question, context=agent_context)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "chat_stream live stream initialization failed (error_type=%s)",
                type(exc).__name__,
            )
            live_stream = None
        else:
            async for event in _chat_live_event_generator(
                request=request,
                question=question,
                filters=filters,
                style=style,
                cache_key=cache_key,
                stream=live_stream,
            ):
                yield event
            return

    result: Optional[Dict[str, Any]] = None
    error_payload: Optional[Dict[str, Any]] = None
    try:
        result = await agent.process_query(
            question,
            context=agent_context,
        )
    except asyncio.CancelledError:
        _log_cancelled_stream("before-response-start")
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "chat_stream request processing failed (error_type=%s)",
            type(exc).__name__,
        )
        error_payload = {
            "message": "temporary_issue",
            "detail": "지금은 응답 템포가 잠깐 흔들리고 있어요. 같은 질문을 다시 보내주세요.",
        }

    async for event in _chat_event_generator(
        request=request,
        question=question,
        filters=filters,
        style=style,
        result=result,
        error_payload=error_payload,
        cache_key=cache_key,
    ):
        yield event


async def _finish_chat_reservation(reservation: ChatQueueReservation) -> None:
    if reservation.admitted:
        await reservation.release()
    else:
        await reservation.cancel()


async def _reserve_fast_path_chat_capacity(settings) -> ChatQueueReservation | None:
    """Apply the shared stream RPM budget to static and cached responses.

    Fast paths fail with 429 instead of occupying a queue position while
    holding a response that is already ready to send.
    """
    if not bool(getattr(settings, "chat_queue_enabled", True)):
        return None

    try:
        reservation = await get_chat_queue(settings).reserve()
    except ChatQueueFull as exc:
        raise HTTPException(
            status_code=429,
            detail="요청이 많아 잠시 후 다시 시도해주세요.",
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc

    if not reservation.admitted:
        status = reservation.status()
        if not reservation.admitted:
            await reservation.cancel()
            raise HTTPException(
                status_code=429,
                detail="요청이 많아 잠시 후 다시 시도해주세요.",
                headers={"Retry-After": str(max(1, status.estimated_wait_time))},
            )

    return reservation


def _attach_fast_path_reservation(
    response: Any,
    reservation: ChatQueueReservation | None,
) -> Any:
    if reservation is not None:
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is not None:

            async def cleanup_body_iterator() -> AsyncGenerator[Any, None]:
                try:
                    async for chunk in body_iterator:
                        yield chunk
                finally:
                    await _finish_chat_reservation(reservation)

            response.body_iterator = cleanup_body_iterator()
        response.background = BackgroundTask(_finish_chat_reservation, reservation)
    return response


async def _queued_chat_stream_event_generator(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
    reservation: ChatQueueReservation,
) -> AsyncGenerator[Dict[str, str], None]:
    async def is_disconnected() -> bool:
        return await _request_is_disconnected(request)

    try:
        if not reservation.admitted:
            statuses = reservation.iter_statuses(disconnect_checker=is_disconnected)
            try:
                async for status in statuses:
                    yield {
                        "event": "queue",
                        "data": json.dumps(status.to_payload(), ensure_ascii=False),
                    }
                    if status.state == "processing":
                        break
            finally:
                await statuses.aclose()

        if not reservation.admitted:
            return

        async for event in _chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
        ):
            yield event
    finally:
        await _finish_chat_reservation(reservation)


def _make_queued_stream_response(
    *,
    request: Request,
    question: str,
    filters: Optional[Dict[str, Any]],
    style: str,
    history: Optional[List[Dict[str, str]]],
    agent: BaseballStatisticsAgent,
    cache_key: Optional[str],
    reservation: ChatQueueReservation,
    event_version: int = 1,
) -> EventSourceResponse:
    settings = get_settings()
    response = versioned_event_source(
        _queued_chat_stream_event_generator(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
            reservation=reservation,
        ),
        endpoint="chat",
        version=event_version,
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        ping=max(1, int(settings.chat_sse_ping_seconds)),
    )
    response.background = BackgroundTask(_finish_chat_reservation, reservation)
    return response


class ChatPayload(Dict[str, Any]):
    """채팅 요청 시 POST body의 스키마 정의."""

    question: str
    filters: Optional[Dict[str, Any]] = None
    style: Optional[str] = None


def _validate_chat_question(question: Any) -> str:
    if not isinstance(question, str):
        raise HTTPException(status_code=400, detail="질문 형식이 올바르지 않습니다.")

    normalized = question.strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="질문을 입력해주세요.")

    if len(normalized) > MAX_CHAT_QUESTION_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"질문이 너무 깁니다. 최대 {MAX_CHAT_QUESTION_LENGTH}자까지 허용됩니다.",
        )

    return normalized


async def _get_chat_agent(
    request: Request,
) -> AsyncGenerator[Optional[BaseballStatisticsAgent], None]:
    """Skip agent/database setup only for validated, local static FAQ answers."""
    if request.method == "GET":
        question = _validate_chat_question(request.query_params.get("q", ""))
    else:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        question = (
            _validate_chat_question(payload.get("question", ""))
            if isinstance(payload, dict)
            else None
        )

    if question is not None:
        static_result = _build_static_kbo_faq_result(question)
        if (
            not is_operator_data_query(question)
            and static_result is not None
            and static_result.get("intent") != "manual_data_request"
            and static_result.get("strategy") != "manual_baseball_data_required"
        ):
            yield None
            return

    async with asynccontextmanager(ai_deps.get_db_connection)() as conn:
        async with asynccontextmanager(
            ai_deps.get_baseball_db_connection
        )() as baseball_conn:
            async with asynccontextmanager(get_agent)(conn, baseball_conn) as agent:
                yield agent


def _normalize_content_type(content_type: Optional[str]) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


async def _read_upload_with_limit(
    upload: UploadFile,
    max_bytes: int,
    *,
    allowed_content_types: set[str] | None = None,
) -> tuple[bytes, str]:
    content_type = _normalize_content_type(upload.content_type)
    if allowed_content_types is not None and content_type not in allowed_content_types:
        raise HTTPException(status_code=415, detail="지원되지 않는 파일 타입입니다.")

    with tempfile.SpooledTemporaryFile(max_size=max_bytes, mode="w+b") as spool:
        total = 0
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413, detail="업로드 파일 크기가 너무 큽니다."
                )
            spool.write(chunk)

        if total == 0:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")

        spool.seek(0)
        return spool.read(), content_type or "application/octet-stream"


@router.post(
    "/completion",
    responses=_chat_filter_openapi_responses(),
    openapi_extra=_chat_filter_openapi_extra(),
)
async def chat_completion(
    payload: Dict[str, Any] = Body(...),
    __: None = Depends(rate_limit_chat_dependency),  # 요청 빈도 제한 적용
    _: None = Depends(require_ai_internal_token),
    __filters: None = Depends(_validate_chat_filters_before_agent),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
):
    """단일 JSON 응답으로 전체 채팅 답변을 반환하는 엔드포인트입니다."""
    _validate_chat_payload(payload)
    filters = _validate_chat_filters(payload)
    question = _validate_chat_question(payload.get("question", ""))

    history = _decode_history_payload(payload.get("history"))
    cache_bypass = bool(payload.get("cache_bypass"))

    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] completion fast-path")
        return JSONResponse(_safe_serialize(fill_db_answer_sources(static_result)))
    assert agent is not None, "non-static chat requests require an agent"

    cacheable = (
        not cache_bypass and (history is None) and (not has_temporal_keyword(question))
    )
    cache_key: Optional[str] = None

    if cacheable:
        cache_key, _ = build_chat_cache_key(
            question=question,
            filters=filters,
            schema_version=CHAT_CACHE_SCHEMA_VERSION,
        )
        pool = get_connection_pool()
        async with pool.connection() as conn:
            cached = await get_cached_response(conn, cache_key)

        if cached:
            cached_text = cached.get("response_text", "")
            if _is_non_cacheable_response(cached_text):
                logger.info(
                    "[ChatCache] BYPASS stale key=%s... reason=non_cacheable_response",
                    cache_key[:8],
                )
                asyncio.create_task(_async_delete_cache_key(cache_key))
            else:
                logger.info(
                    "[ChatCache] HIT key=%s... hit_count=%d",
                    cache_key[:8],
                    cached["hit_count"],
                )
                _record_cache_by_intent(cached.get("intent", "unknown"), "hit")
                asyncio.create_task(_async_update_hit_count(cache_key))
                record_chat_token_estimate(
                    get_settings(),
                    route="completion",
                    cache_state="exact_cache_hit_saved",
                    question=question,
                    answer=cached_text,
                    history=history,
                    planner_mode=str(cached.get("planner_mode") or "unknown"),
                )
                return JSONResponse(
                    _build_cached_completion_payload(
                        cached,
                        cache_key=cache_key,
                        semantic_cached=False,
                    )
                )
        semantic_hit = await _prepare_semantic_cache_hit_for_response(
            route="completion",
            question=question,
            filters=filters,
            cache_key=cache_key,
            history=history,
        )
        if semantic_hit:
            semantic_cached, semantic_key = semantic_hit
            return JSONResponse(
                _build_cached_completion_payload(
                    semantic_cached,
                    cache_key=semantic_key,
                    semantic_cached=True,
                )
            )

    settings = get_settings()
    completion_timeout_seconds = max(
        0.0, float(settings.chat_completion_timeout_seconds)
    )
    timeout_deadline: Optional[float] = None
    if completion_timeout_seconds > 0:
        timeout_deadline = (
            asyncio.get_running_loop().time() + completion_timeout_seconds
        )

    try:
        context_messages = (
            history if history else [{"role": "user", "content": question}]
        )
        context = {
            "filters": filters,
            "history": history,
            "messages": context_messages,
            "request_mode": "completion",
            "persona": "chat",
        }
        if completion_timeout_seconds > 0:
            result = await asyncio.wait_for(
                agent.process_query(question, context=context),
                timeout=completion_timeout_seconds,
            )
        else:
            result = await agent.process_query(question, context=context)
    except asyncio.TimeoutError as exc:
        logger.warning(
            "chat_completion timeout before answer stream: timeout=%.1fs",
            completion_timeout_seconds,
        )
        raise HTTPException(
            status_code=504,
            detail="답변 생성 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.",
        ) from exc

    # If the answer is an async generator, consume it for non-streaming response.
    import inspect

    answer_obj = result.get("answer")
    model_usage_complete = True
    if inspect.isasyncgen(answer_obj) or hasattr(answer_obj, "__aiter__"):
        model_usage_complete = False
        full_answer_chunks: List[str] = []
        public_error: Optional[str] = None
        try:
            if completion_timeout_seconds > 0:
                remaining_timeout = _remaining_timeout_seconds(timeout_deadline)
                if remaining_timeout is not None and remaining_timeout <= 0:
                    raise TimeoutError
                async with asyncio.timeout(remaining_timeout):
                    async for chunk in answer_obj:
                        if chunk:
                            full_answer_chunks.append(chunk)
            else:
                async for chunk in answer_obj:
                    if chunk:
                        full_answer_chunks.append(chunk)
            result["answer"] = "".join(full_answer_chunks)
            model_usage_complete = True
        except TimeoutError as exc:
            logger.warning(
                "chat_completion timeout while consuming stream: timeout=%.1fs",
                completion_timeout_seconds,
            )
            raise HTTPException(
                status_code=504,
                detail="답변 생성 시간이 초과되었습니다. 잠시 후 다시 시도해주세요.",
            ) from exc
        except Exception as exc:
            logger.error(
                "Error consuming generator (error_type=%s)",
                type(exc).__name__,
            )
            public_error = "temporary_generation_issue"
            if full_answer_chunks:
                result["answer"] = "".join(full_answer_chunks)
            else:
                result["answer"] = _build_completion_fallback_answer(
                    "temporary_generation_issue"
                )
        if public_error:
            result["error"] = public_error
            result["verified"] = False

    if isinstance(result.get("answer"), str):
        result["answer"] = _ensure_quality_answer_text(result["answer"])

    if isinstance(result, dict):
        result = fill_db_answer_sources(result)

    # 정상 응답은 completion 경로에서도 캐시에 저장합니다.
    if isinstance(result, dict):
        full_response_text = str(result.get("answer", "") or "")
        result_error = result.get("error")
        intent = result.get("intent")
        if (
            cache_key
            and full_response_text
            and not result_error
            and not _is_non_cacheable_response(full_response_text)
        ):
            settings = get_settings()
            model_name = (
                getattr(settings, "coach_openrouter_model", None)
                or getattr(settings, "openrouter_model", None)
                or getattr(settings, "gemini_model", None)
                or "unknown"
            )
            try:
                await _save_chat_response_caches(
                    cache_key=cache_key,
                    question=question,
                    filters=filters,
                    intent=intent,
                    source_tier=result.get("source_tier"),
                    response_text=full_response_text,
                    model_name=model_name,
                    provenance=build_cache_provenance(
                        result, build_response_fingerprint(get_settings(), result)
                    ),
                )
                logger.info(
                    "[ChatCache] SAVED key=%s... intent=%s (completion)",
                    cache_key[:8],
                    intent,
                )
                _record_cache_by_intent(intent, "miss")
            except Exception as exc:
                logger.warning(
                    "[ChatCache] completion save failed (error_type=%s)",
                    type(exc).__name__,
                )
        if full_response_text and not result_error:
            record_chat_token_estimate(
                settings,
                route="completion",
                cache_state="generated",
                question=question,
                answer=full_response_text,
                history=history,
                planner_mode=str(result.get("planner_mode") or "unknown"),
                model_name=_result_model_name(result),
            )

    if isinstance(result, dict):
        result.setdefault("model_usage", [])
        result["model_usage_complete"] = model_usage_complete
        payload_serialized = _safe_serialize(result)
        if isinstance(payload_serialized, dict):
            answer_text = payload_serialized.get("answer")
            if isinstance(answer_text, str):
                payload_serialized["answer"] = _ensure_quality_answer_text(answer_text)
            payload_serialized.setdefault("cached", False)
            if payload_serialized.get("error"):
                public_error = _public_chat_error(payload_serialized.get("error"))
                logger.warning(
                    "chat_completion user_error_hidden error=%s",
                    public_error,
                )
                payload_serialized["error"] = public_error
        return JSONResponse(payload_serialized)
    else:
        # result가 객체라면 dict로 변환
        answer_text = getattr(result, "answer", str(result))
        if not isinstance(answer_text, str):
            answer_text = str(answer_text)
        answer_text = _ensure_quality_answer_text(answer_text)
        return JSONResponse(
            _safe_serialize(
                {
                    "answer": answer_text,
                    "citations": getattr(result, "citations", []),
                    "intent": getattr(result, "intent", "unknown"),
                    "cached": False,
                    "perf": {
                        "total_ms": 0.0,
                        "analysis_ms": 0.0,
                        "tool_ms": 0.0,
                        "answer_ms": 0.0,
                        "first_token_ms": None,
                        "tool_count": 0,
                        "model": "unknown",
                    },
                }
            )
        )


@router.post(
    "/stream",
    responses=_chat_filter_openapi_responses(),
    openapi_extra=_chat_filter_openapi_extra(),
)
async def chat_stream_post(
    payload: Dict[str, Any] = Body(...),
    style: str = Query("markdown", pattern="^(markdown|json|compact)$"),
    event_version_header: str | None = Header(
        default=None,
        alias="X-AI-Event-Version",
    ),
    __: None = Depends(rate_limit_chat_dependency),
    _: None = Depends(require_ai_internal_token),
    __filters: None = Depends(_validate_chat_filters_before_agent),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
    request: Request = None,
):
    """POST 요청을 통해 질문을 받고, 답변을 SSE 스트림으로 반환합니다."""
    _validate_chat_payload(payload)
    filters = _validate_chat_filters(payload)
    event_version = negotiate_event_version(
        event_version_header,
        endpoint="chat",
    )
    question = _validate_chat_question(payload.get("question", ""))
    history = _decode_history_payload(payload.get("history"))
    cache_bypass = bool(payload.get("cache_bypass"))

    # payload에 style이 지정된 경우, 쿼리 파라미터보다 우선 적용합니다.
    style_override = payload.get("style")
    if isinstance(style_override, str) and style_override in {
        "markdown",
        "json",
        "compact",
    }:
        style = style_override

    typed_payload = ChatStreamRequest.model_validate(
        {
            "question": question,
            "filters": filters,
            "history": history,
            "cache_bypass": bool(payload.get("cache_bypass")),
            "style": style,
        }
    )
    filters = typed_payload.filters

    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] stream fast-path")
        reservation = await _reserve_fast_path_chat_capacity(get_settings())
        try:
            response = await _make_static_sse_response(
                static_result,
                style,
                event_version,
            )
        except BaseException:
            if reservation is not None:
                await _finish_chat_reservation(reservation)
            raise
        return _attach_fast_path_reservation(response, reservation)
    assert agent is not None, "non-static chat requests require an agent"

    # 캐시 적용 조건: history-free 쿼리이고 실시간 키워드 없음
    # history가 있으면 대화 맥락이 있으므로 캐싱 불가
    # 실시간 키워드("오늘", "지금" 등)가 있으면 최신성이 중요하므로 캐싱 불가
    cacheable = (
        not cache_bypass and (history is None) and (not has_temporal_keyword(question))
    )
    cache_key: Optional[str] = None

    if cacheable:
        cache_key, _ = build_chat_cache_key(
            question=question,
            filters=filters,
            schema_version=CHAT_CACHE_SCHEMA_VERSION,
        )
        pool = get_connection_pool()
        async with pool.connection() as conn:
            cached = await get_cached_response(conn, cache_key)

        if cached:
            cached_text = cached.get("response_text", "")
            if _is_non_cacheable_response(cached_text):
                logger.info(
                    "[ChatCache] BYPASS stale key=%s... reason=non_cacheable_response",
                    cache_key[:8],
                )
                asyncio.create_task(_async_delete_cache_key(cache_key))
            else:
                logger.info(
                    "[ChatCache] HIT key=%s... hit_count=%d",
                    cache_key[:8],
                    cached["hit_count"],
                )
                _record_cache_by_intent(cached.get("intent", "unknown"), "hit")
                # hit_count는 background에서 업데이트 (응답 지연 없음)
                asyncio.create_task(_async_update_hit_count(cache_key))
                record_chat_token_estimate(
                    get_settings(),
                    route="stream",
                    cache_state="exact_cache_hit_saved",
                    question=question,
                    answer=cached_text,
                    history=history,
                    planner_mode=str(cached.get("planner_mode") or "unknown"),
                )
                reservation = await _reserve_fast_path_chat_capacity(get_settings())
                try:
                    response = _make_cached_sse_response(
                        cached,
                        style,
                        cache_key,
                        event_version=event_version,
                    )
                except BaseException:
                    if reservation is not None:
                        await _finish_chat_reservation(reservation)
                    raise
                return _attach_fast_path_reservation(response, reservation)
        semantic_hit = await _prepare_semantic_cache_hit_for_response(
            route="stream",
            question=question,
            filters=filters,
            cache_key=cache_key,
            history=history,
        )
        if semantic_hit:
            semantic_cached, semantic_key = semantic_hit
            reservation = await _reserve_fast_path_chat_capacity(get_settings())
            try:
                response = _make_cached_sse_response(
                    semantic_cached,
                    style,
                    semantic_key,
                    event_version=event_version,
                    semantic_cached=True,
                )
            except BaseException:
                if reservation is not None:
                    await _finish_chat_reservation(reservation)
                raise
            return _attach_fast_path_reservation(response, reservation)

    settings = get_settings()
    if bool(getattr(settings, "chat_queue_enabled", True)):
        queue = get_chat_queue(settings)
        try:
            reservation = await queue.reserve()
        except ChatQueueFull as exc:
            raise HTTPException(
                status_code=429,
                detail="요청이 많아 잠시 후 다시 시도해주세요.",
                headers={"Retry-After": str(exc.retry_after_seconds)},
            ) from exc

        return _make_queued_stream_response(
            request=request,
            question=question,
            filters=filters,
            style=style,
            history=history,
            agent=agent,
            cache_key=cache_key,
            reservation=reservation,
            event_version=event_version,
        )

    return await _stream_response(
        request,
        question,
        filters=filters,
        style=style,
        history=history,
        agent=agent,
        cache_key=cache_key,  # None이면 _stream_response 내에서 캐시 저장 건너뜀
        event_version=event_version,
    )


@router.get("/stream", deprecated=True)
async def chat_stream_get(
    q: str = Query("", description="질문 텍스트"),
    style: str = Query("markdown", pattern="^(markdown|json|compact)$"),
    __: None = Depends(rate_limit_chat_dependency),
    _: None = Depends(require_ai_internal_token),
    agent: Optional[BaseballStatisticsAgent] = Depends(_get_chat_agent),
    request: Request = None,
):
    """GET 요청을 통해 질문을 받고, 답변을 SSE 스트림으로 반환합니다."""
    question = _validate_chat_question(q)
    history_param = None
    if request is not None:
        history_param = request.query_params.get("history")

    history = _decode_history_payload(history_param)

    # GET 엔드포인트: filters 없음, cache_key 없음 (캐싱 미적용)
    # GET은 브라우저 테스트/디버깅 용도이므로 캐싱 복잡도를 추가하지 않음
    static_result = await _build_static_chat_result(question)
    if static_result is not None:
        logger.info("[ChatStatic] legacy GET stream fast-path")
        return await _make_static_sse_response(static_result, style, event_version=1)

    assert agent is not None, "non-static chat requests require an agent"
    return await _stream_response(
        request,
        question,
        filters=None,
        style=style,
        history=history,
        agent=agent,
        cache_key=None,
        event_version=1,
    )


_whisper_client: openai.AsyncOpenAI | None = None


def _get_whisper_client() -> openai.AsyncOpenAI:
    api_key = os.getenv("OPENAI_API_KEY2") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503, detail="OPENAI_API_KEY가 설정되지 않았습니다."
        )
    global _whisper_client
    if _whisper_client is None:
        _whisper_client = openai.AsyncOpenAI(api_key=api_key)
    return _whisper_client


@router.post("/voice")
async def transcribe_audio(
    file: UploadFile = File(...),
    __: None = Depends(rate_limit_chat_voice_dependency),
    _: None = Depends(require_ai_internal_token),
):
    logger.info(f"===== 음성 변환 시작 =====")
    logger.info(f"파일명: {file.filename}, 타입: {file.content_type}")

    try:
        contents, content_type = await _read_upload_with_limit(
            file,
            MAX_VOICE_FILE_BYTES,
            allowed_content_types=ALLOWED_VOICE_CONTENT_TYPES,
        )
        logger.info(f"정규화된 파일 타입: {content_type}")
        logger.info(f"파일 크기: {len(contents)} bytes")

        import io

        audio_file = io.BytesIO(contents)
        audio_file.name = "audio.webm"

        logger.info("OpenAI Whisper API 호출 중...")

        whisper_client = _get_whisper_client()
        # 비동기 호출로 변경
        response = await whisper_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language="ko",
            prompt="야구, KBO, 직관, 경기, 선수, 팀에 대한 질문입니다.",
        )

        logger.info(f" 변환 성공! 텍스트 길이: {len(response.text)}")

        return {"text": response.text}

    except HTTPException as exc:
        status_code = exc.status_code
        logger.warning(
            "Voice transcription request rejected: status=%s",
            status_code,
        )
        raise
    except Exception as exc:
        logger.error("Voice transcription failed (error_type=%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="서버 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
        )


# ─── 캐시 관리 API ────────────────────────────────────────────────────────────
# 내부 관리용 엔드포인트입니다.
# 기본값은 비활성화(404)이며, 활성화 시 X-Cache-Admin-Token 헤더 검증이 필요합니다.


async def _require_chat_cache_admin(
    x_cache_admin_token: str = Header(default="", alias="X-Cache-Admin-Token"),
) -> None:
    """캐시 관리 API 접근 제어 dependency."""
    settings = get_settings()

    if not settings.chat_cache_admin_enabled:
        raise HTTPException(status_code=404, detail="Not Found")

    expected_token = (settings.chat_cache_admin_token or "").strip()
    if not expected_token:
        logger.error("[ChatCache] Admin API is enabled but token is not configured")
        raise HTTPException(status_code=503, detail="Chat cache admin misconfigured")

    if not secrets.compare_digest(x_cache_admin_token, expected_token):
        raise HTTPException(status_code=401, detail="Unauthorized")


@router.get("/cache/stats")
async def chat_cache_stats(
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """캐시 현황 통계를 반환합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        stats = await get_stats(conn)
    return {"stats": stats}


@router.delete("/cache")
async def flush_cache_by_intent(
    intent: str = Query(..., description="삭제할 intent"),
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """특정 intent의 캐시 항목을 모두 삭제합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        deleted = await delete_by_intent(conn, intent)
    return {"deleted": deleted, "intent": intent}


@router.delete("/cache/{cache_key}")
async def invalidate_cache_entry(
    cache_key: str,
    _: None = Depends(require_ai_internal_token),
    cache_admin: None = Depends(_require_chat_cache_admin),
):
    """특정 캐시 키를 무효화합니다."""
    pool = get_connection_pool()
    async with pool.connection() as conn:
        deleted = await delete_by_key(conn, cache_key)
    return {"deleted": deleted, "cache_key": cache_key}

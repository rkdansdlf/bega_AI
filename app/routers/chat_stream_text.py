"""Request payload validation and Korean text normalization helpers for chat_stream.

Extracted from `app/routers/chat_stream.py` to separate pure request validation,
Korean particle selection, and chatbot answer postprocessing from SSE streaming
and cache orchestration. Re-exported from `app/routers/chat_stream.py` for full
backward import compatibility.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from ..contracts.stream_requests import ChatFiltersRequest

logger = logging.getLogger("app.routers.chat_stream")

MAX_HISTORY_MESSAGES = 8  # user/assistant 메시지 합산 기준
MAX_CHAT_QUESTION_LENGTH = 1200
MAX_CHAT_HISTORY_ENTRY_LENGTH = 2000
MAX_CHAT_REQUEST_BYTES = 12 * 1024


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

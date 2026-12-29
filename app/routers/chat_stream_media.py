"""채팅 요청 페이로드 검증 및 음성 파일 업로드 제한 헬퍼."""

from __future__ import annotations

import tempfile
from typing import Any, Dict, Optional

from fastapi import HTTPException, UploadFile

from .chat_stream_text import MAX_CHAT_QUESTION_LENGTH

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

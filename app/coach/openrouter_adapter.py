"""Coach 전용 OpenRouter 스트리밍 및 LLM 어댑터 모듈."""

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
from time import perf_counter
from typing import Any, Optional

logger = logging.getLogger(__name__)

COACH_OPENROUTER_BLOCKED_MODELS = {
    "openrouter/auto",
}
COACH_OPENROUTER_RETRY_LIMIT = 1
COACH_OPENROUTER_RETRY_BACKOFF_SECONDS = 0.75
COACH_OPENROUTER_MAX_RETRY_BACKOFF_SECONDS = 8.0
COACH_OPENROUTER_MAX_TOKENS = 4000


def _extract_text_from_openrouter_content(content: Any) -> str:
    """OpenRouter delta/message content를 안전하게 문자열로 변환합니다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
                continue
            if isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str) and text_value:
                    parts.append(text_value)
                    continue
                nested_content = item.get("content")
                if isinstance(nested_content, str) and nested_content:
                    parts.append(nested_content)
        return "".join(parts)
    if isinstance(content, dict):
        text_value = content.get("text")
        if isinstance(text_value, str):
            return text_value
    return ""


def _parse_openrouter_stream_delta(payload: Any) -> tuple[str, str]:
    """SSE payload에서 텍스트 delta를 추출하고 파싱 상태 코드를 반환합니다."""
    if not isinstance(payload, dict):
        return "", "non_object_payload"

    choices = payload.get("choices")
    if not isinstance(choices, list):
        return "", "missing_choices"
    if not choices:
        return "", "empty_choices"

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return "", "malformed_choice"

    delta_obj = first_choice.get("delta")
    if isinstance(delta_obj, dict):
        delta_text = _extract_text_from_openrouter_content(delta_obj.get("content"))
        if delta_text:
            return delta_text, "ok"

    message_obj = first_choice.get("message")
    if isinstance(message_obj, dict):
        message_text = _extract_text_from_openrouter_content(message_obj.get("content"))
        if message_text:
            return message_text, "ok"

    text_value = first_choice.get("text")
    if isinstance(text_value, str) and text_value:
        return text_value, "ok"

    if first_choice.get("finish_reason"):
        return "", "finished"
    return "", "empty_content"


def _has_non_empty_reasoning_field(container: Any) -> bool:
    if not isinstance(container, dict):
        return False
    for field in ("reasoning", "reasoning_content", "reasoning_details"):
        value = container.get(field)
        if isinstance(value, str) and value:
            return True
        if isinstance(value, (list, dict)) and value:
            return True
    return False


def _inspect_openrouter_stream_meta(
    payload: Any,
) -> tuple[Optional[str], bool, Optional[str]]:
    """SSE payload에서 resolved model, reasoning 유무, finish_reason을 추출합니다."""
    if not isinstance(payload, dict):
        return None, False, None

    raw_model = payload.get("model")
    resolved_model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    )

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return resolved_model, False, None

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return resolved_model, False, None

    raw_finish = first_choice.get("finish_reason")
    finish_reason = (
        raw_finish.strip()
        if isinstance(raw_finish, str) and raw_finish.strip()
        else None
    )
    has_reasoning = _has_non_empty_reasoning_field(
        first_choice.get("delta")
    ) or _has_non_empty_reasoning_field(first_choice.get("message"))
    return resolved_model, has_reasoning, finish_reason


def resolve_coach_openrouter_models(
    primary_model: str, fallback_models: list[str]
) -> list[str]:
    candidates: list[str] = []
    for model in [primary_model] + list(fallback_models):
        normalized = str(model or "").strip()
        if not normalized:
            continue
        if normalized in COACH_OPENROUTER_BLOCKED_MODELS:
            logger.warning("[Coach LLM] Skipping blocked model: %s", normalized)
            continue
        if normalized not in candidates:
            candidates.append(normalized)

    if candidates:
        return candidates

    return ["openrouter/free"]


def is_retryable_coach_openrouter_error(exc: Exception) -> bool:
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500

    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx.TransportError,
            httpx.ReadError,
        ),
    )


def clamp_coach_openrouter_max_tokens(requested_tokens: int) -> int:
    normalized = max(256, int(requested_tokens))
    return min(normalized, COACH_OPENROUTER_MAX_TOKENS)


def _compute_retry_backoff_seconds(retry_index: int) -> float:
    return min(
        COACH_OPENROUTER_RETRY_BACKOFF_SECONDS * (2**retry_index),
        COACH_OPENROUTER_MAX_RETRY_BACKOFF_SECONDS,
    )


def _classify_empty_chunk_reason(
    *,
    malformed_chunk_count: int,
    reasoning_chunk_count: int,
    empty_choice_count: int,
) -> str:
    if malformed_chunk_count > 0:
        return "malformed_stream_payload"
    if reasoning_chunk_count > 0:
        return "reasoning_only_stream"
    if empty_choice_count > 0:
        return "empty_choices"
    return "empty_chunk"


def build_coach_llm_generator(
    *,
    settings_getter: Callable[[], Any],
    httpx_client_getter: Callable[..., Any],
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    resolve_models_fn: Callable[
        [str, list[str]], list[str]
    ] = resolve_coach_openrouter_models,
    clamp_max_tokens_fn: Callable[[int], int] = clamp_coach_openrouter_max_tokens,
    is_retryable_error_fn: Callable[
        [Exception], bool
    ] = is_retryable_coach_openrouter_error,
    logger_name: str = "CoachLLM",
):
    """
    Coach 전용 LLM generator를 생성합니다.

    OpenRouter만 지원하며, 호출 시점의 설정/HTTP 클라이언트/재시도 훅을
    주입받아 테스트 및 의존성 주입 경계를 분리합니다.
    """
    import httpx

    coach_logger = logging.getLogger(logger_name)
    settings = settings_getter()

    async def coach_openrouter_generator(
        messages,
        max_tokens: int,
        empty_chunk_retry_limit: Optional[int] = None,
        request_timeout_seconds: Optional[float] = None,
    ):
        """Coach 전용 OpenRouter generator."""
        if not settings.openrouter_api_key:
            raise RuntimeError("OpenRouter API key is required for Coach.")

        effective_max_tokens = clamp_max_tokens_fn(max_tokens)
        if effective_max_tokens != max_tokens:
            coach_logger.warning(
                "[Coach LLM] Clamped max_tokens from %d to %d",
                max_tokens,
                effective_max_tokens,
            )

        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": settings.openrouter_referer or "",
            "X-Title": settings.openrouter_app_title or "",
        }

        primary_model = settings.coach_openrouter_model or settings.openrouter_model
        fallback_models = list(settings.coach_openrouter_fallback_models)
        models_to_try = resolve_models_fn(primary_model, fallback_models)

        coach_logger.info(
            "[Coach LLM] OpenRouter models=%s, max_tokens=%d",
            models_to_try,
            effective_max_tokens,
        )

        effective_retry_limit = (
            COACH_OPENROUTER_RETRY_LIMIT
            if empty_chunk_retry_limit is None
            else max(0, int(empty_chunk_retry_limit))
        )
        effective_request_timeout_seconds = (
            120.0
            if request_timeout_seconds is None
            else max(5.0, float(request_timeout_seconds))
        )

        last_exception = None
        for i, model in enumerate(models_to_try):
            is_fallback = i > 0
            if is_fallback:
                coach_logger.warning(
                    "[Coach LLM Fallback] Trying model %d/%d: %s",
                    i + 1,
                    len(models_to_try),
                    model,
                )

            omit_reasoning = not bool(
                getattr(settings, "coach_openrouter_disable_reasoning", True)
            )
            attempt_max_tokens = effective_max_tokens

            for retry_index in range(effective_retry_limit + 1):
                try:
                    attempt_started = perf_counter()
                    chunk_count = 0
                    empty_choice_count = 0
                    malformed_chunk_count = 0
                    reasoning_chunk_count = 0
                    resolved_model: Optional[str] = None
                    last_finish_reason: Optional[str] = None
                    client = httpx_client_getter(
                        "openrouter",
                        timeout=120.0,
                        limits=httpx.Limits(
                            max_connections=20,
                            max_keepalive_connections=10,
                        ),
                    )
                    for _reasoning_pass in range(2):
                        payload: dict[str, Any] = {
                            "model": model,
                            "messages": messages,
                            "stream": True,
                            "temperature": 0.2,
                            "top_p": 0.6,
                            "max_tokens": attempt_max_tokens,
                        }
                        if not omit_reasoning:
                            payload["reasoning"] = {"enabled": False}

                        coach_logger.info(
                            "[Coach LLM] Attempt start model=%s attempt=%d/%d timeout=%.1fs max_tokens=%d reasoning_disabled=%s",
                            model,
                            retry_index + 1,
                            effective_retry_limit + 1,
                            effective_request_timeout_seconds,
                            attempt_max_tokens,
                            not omit_reasoning,
                        )
                        retry_without_reasoning = False
                        chunk_count = 0
                        empty_choice_count = 0
                        malformed_chunk_count = 0
                        reasoning_chunk_count = 0
                        resolved_model = None
                        last_finish_reason = None

                        async with client.stream(
                            "POST",
                            f"{settings.openrouter_base_url.rstrip('/')}/chat/completions",
                            json=payload,
                            headers=headers,
                            timeout=effective_request_timeout_seconds,
                        ) as response:
                            if response.status_code == 400 and not omit_reasoning:
                                coach_logger.warning(
                                    "[Coach LLM] Model %s returned HTTP 400 with reasoning disabled; retrying without reasoning parameter",
                                    model,
                                )
                                omit_reasoning = True
                                retry_without_reasoning = True
                            else:
                                if (
                                    response.status_code >= 400
                                    and response.status_code < 500
                                ):
                                    coach_logger.error(
                                        "[Coach OpenRouter 4xx] Status: %s",
                                        response.status_code,
                                    )
                                response.raise_for_status()
                                async for line in response.aiter_lines():
                                    line = line.strip()
                                    if not line:
                                        continue
                                    if line.startswith("data: "):
                                        data_str = line[6:].strip()
                                        if data_str == "[DONE]":
                                            break
                                        try:
                                            data = json.loads(data_str)
                                            chunk_model, has_reasoning, finish = (
                                                _inspect_openrouter_stream_meta(data)
                                            )
                                            if chunk_model and not resolved_model:
                                                resolved_model = chunk_model
                                            if has_reasoning:
                                                reasoning_chunk_count += 1
                                            if finish:
                                                last_finish_reason = finish
                                            delta, parse_reason = (
                                                _parse_openrouter_stream_delta(data)
                                            )
                                            if parse_reason in {
                                                "missing_choices",
                                                "empty_choices",
                                            }:
                                                empty_choice_count += 1
                                            elif parse_reason in {
                                                "non_object_payload",
                                                "malformed_choice",
                                            }:
                                                malformed_chunk_count += 1
                                            if delta:
                                                chunk_count += 1
                                                yield delta
                                        except json.JSONDecodeError:
                                            malformed_chunk_count += 1
                                            continue
                                    else:
                                        if line and not line.startswith(":"):
                                            has_error_marker = "error" in line.lower()
                                            coach_logger.info(
                                                "[Coach OpenRouter] Non-data stream line model=%s chars=%d contains_error=%s",
                                                model,
                                                len(line),
                                                has_error_marker,
                                            )
                                            if has_error_marker:
                                                coach_logger.error(
                                                    "[Coach OpenRouter] Non-data stream error line model=%s chars=%d",
                                                    model,
                                                    len(line),
                                                )

                        if retry_without_reasoning:
                            continue
                        break

                    if chunk_count == 0:
                        empty_chunk_reason = _classify_empty_chunk_reason(
                            malformed_chunk_count=malformed_chunk_count,
                            reasoning_chunk_count=reasoning_chunk_count,
                            empty_choice_count=empty_choice_count,
                        )
                        resolved_label = resolved_model or "unknown"
                        finish_label = last_finish_reason or "none"
                        error_msg = (
                            f"Empty response (0 chunks) from {model}. "
                            f"reason={empty_chunk_reason}, resolved_model={resolved_label}, "
                            f"reasoning_chunks={reasoning_chunk_count}, finish_reason={finish_label}, "
                            f"empty_choices={empty_choice_count}, malformed={malformed_chunk_count}"
                        )
                        last_exception = RuntimeError(error_msg)
                        if empty_chunk_reason == "reasoning_only_stream":
                            attempt_max_tokens = clamp_max_tokens_fn(
                                max(attempt_max_tokens, COACH_OPENROUTER_MAX_TOKENS)
                            )
                        if retry_index < effective_retry_limit:
                            coach_logger.warning(
                                "[Coach LLM Retry] model=%s resolved_model=%s retry_index=%d/%d reason=%s reasoning_chunks=%d finish_reason=%s next_max_tokens=%d",
                                model,
                                resolved_label,
                                retry_index + 1,
                                effective_retry_limit + 1,
                                empty_chunk_reason,
                                reasoning_chunk_count,
                                finish_label,
                                attempt_max_tokens,
                            )
                            await sleep_fn(_compute_retry_backoff_seconds(retry_index))
                            continue
                        coach_logger.warning(
                            "[Coach LLM] Empty response model=%s resolved_model=%s elapsed_sec=%.2f reason=%s reasoning_chunks=%d finish_reason=%s empty_choices=%d malformed=%d",
                            model,
                            resolved_label,
                            perf_counter() - attempt_started,
                            empty_chunk_reason,
                            reasoning_chunk_count,
                            finish_label,
                            empty_choice_count,
                            malformed_chunk_count,
                        )
                        break
                    if empty_choice_count > 0 or malformed_chunk_count > 0:
                        coach_logger.info(
                            "[Coach LLM StreamParse] model=%s resolved_model=%s chunk_count=%d reasoning_chunks=%d empty_choices=%d malformed_chunks=%d",
                            model,
                            resolved_model or "unknown",
                            chunk_count,
                            reasoning_chunk_count,
                            empty_choice_count,
                            malformed_chunk_count,
                        )
                    coach_logger.info(
                        "[Coach LLM] Success model=%s resolved_model=%s elapsed_sec=%.2f chunk_count=%d reasoning_chunks=%d empty_choices=%d malformed_chunks=%d",
                        model,
                        resolved_model or "unknown",
                        perf_counter() - attempt_started,
                        chunk_count,
                        reasoning_chunk_count,
                        empty_choice_count,
                        malformed_chunk_count,
                    )
                    return
                except Exception as e:
                    retryable = is_retryable_error_fn(e)
                    coach_logger.error(
                        "[Coach LLM] OpenRouter model %s failed attempt=%d/%d retryable=%s elapsed_sec=%.2f error_type=%s",
                        model,
                        retry_index + 1,
                        effective_retry_limit + 1,
                        retryable,
                        perf_counter() - attempt_started,
                        type(e).__name__,
                    )
                    last_exception = e
                    if retryable and retry_index < effective_retry_limit:
                        await sleep_fn(_compute_retry_backoff_seconds(retry_index))
                        continue
                    break

        raise last_exception or RuntimeError("All OpenRouter models failed")

    async def coach_llm(
        messages,
        max_tokens=None,
        empty_chunk_retry_limit: Optional[int] = None,
        request_timeout_seconds: Optional[float] = None,
    ):
        """Coach LLM entrypoint (OpenRouter only).

        Note: Coach feature only supports OpenRouter.
        COACH_OPENROUTER_MODEL/COACH_OPENROUTER_FALLBACK_MODELS settings
        control which models are used.
        """
        effective_max_tokens = max_tokens or settings.coach_max_output_tokens

        try:
            async for chunk in coach_openrouter_generator(
                messages,
                effective_max_tokens,
                empty_chunk_retry_limit=empty_chunk_retry_limit,
                request_timeout_seconds=request_timeout_seconds,
            ):
                yield chunk
        except Exception as e:
            coach_logger.error(
                "[Coach LLM] OpenRouter failed (error_type=%s)",
                type(e).__name__,
            )
            raise

    return coach_llm

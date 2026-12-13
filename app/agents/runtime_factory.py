from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, Optional

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ..config import get_settings
from ..core.http_clients import get_shared_httpx_client
from ..core.chat_model_usage import ModelCallOutcome
from ..observability.metrics import AI_LLM_FALLBACK_TOTAL
from .baseball_agent import BaseballAgentRuntime

logger = logging.getLogger(__name__)
OPENROUTER_BLOCKED_MODELS = {"openrouter/auto"}


def _extract_text_from_openrouter_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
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


def resolve_openrouter_model_candidates(
    primary_model: str, fallback_models: list[str]
) -> list[str]:
    candidates: list[str] = []
    for model in [primary_model] + list(fallback_models):
        normalized = str(model or "").strip()
        if not normalized:
            continue
        if normalized in OPENROUTER_BLOCKED_MODELS:
            logger.warning("[LLM] Skipping blocked model: %s", normalized)
            continue
        if normalized not in candidates:
            candidates.append(normalized)

    if candidates:
        return candidates

    if primary_model:
        normalized_primary = str(primary_model).strip()
        logger.warning(
            "[LLM] All configured models are blocked; fallback to primary: %s",
            normalized_primary,
        )
        return [normalized_primary]

    return [str(model).strip() for model in fallback_models if str(model or "").strip()]


def _classify_openrouter_fallback_reason(exception: Exception | None) -> str:
    if isinstance(exception, httpx.HTTPStatusError):
        return f"http_status_{exception.response.status_code}"
    if exception is None:
        return "unknown"
    return exception.__class__.__name__


def _notify_usage_observer(
    observer: Any,
    *,
    provider: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    output_text: str,
    outcome: ModelCallOutcome,
) -> None:
    if observer is None:
        return
    try:
        messages_snapshot = deepcopy(messages)
    except BaseException as exc:  # noqa: BLE001
        logger.error(
            "[LLM] Usage observer message snapshot failed (error_type=%s)",
            type(exc).__name__,
        )
        messages_snapshot = []

    try:
        observer(
            provider=provider,
            model=model,
            messages=messages_snapshot,
            output_text=output_text,
            outcome=outcome,
        )
    except BaseException as exc:  # noqa: BLE001
        logger.error(
            "[LLM] Usage observer failed (error_type=%s)",
            type(exc).__name__,
        )


def build_baseball_llm_generator(settings: Any):
    llm_logger = logging.getLogger("BaseballAgent")

    def log_openrouter_retry(retry_state) -> None:
        outcome = retry_state.outcome
        exception = outcome.exception() if outcome is not None else None
        next_action = retry_state.next_action
        sleep_seconds = next_action.sleep if next_action is not None else 0.0
        error_type = type(exception).__name__ if exception is not None else "unknown"
        llm_logger.warning(
            "[LLM Retry] attempt=%d sleep_sec=%.3f error_type=%s",
            retry_state.attempt_number,
            sleep_seconds,
            error_type,
        )

    def is_server_error(exception: Exception) -> bool:
        return (
            isinstance(exception, httpx.HTTPStatusError)
            and exception.response.status_code >= 500
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception(is_server_error),
        before_sleep=log_openrouter_retry,
    )
    async def fetch_completion_stream(payload, headers):
        client = get_shared_httpx_client(
            "openrouter",
            timeout=120.0,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        async with client.stream(
            "POST",
            f"{settings.openrouter_base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
        ) as response:
            if 400 <= response.status_code < 500:
                llm_logger.error(
                    "[OpenRouter 4xx] Status: %s",
                    response.status_code,
                )
            response.raise_for_status()
            async for line in response.aiter_lines():
                yield line

    async def openrouter_generator(
        messages,
        max_tokens=None,
        model_override=None,
        usage_observer=None,
    ):
        if not settings.openrouter_api_key:
            raise RuntimeError("OpenRouter API key is required.")

        effective_max_tokens = max_tokens or settings.max_output_tokens
        primary_model = str(model_override or settings.openrouter_model or "").strip()
        fallback_models = [] if model_override else settings.openrouter_fallback_models
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": settings.openrouter_referer or "",
            "X-Title": settings.openrouter_app_title or "",
        }
        models_to_try = resolve_openrouter_model_candidates(
            primary_model,
            fallback_models,
        )
        llm_logger.info(
            "[LLM] Models to try (filtered): %s, max_tokens=%s override=%s",
            models_to_try,
            effective_max_tokens,
            bool(model_override),
        )

        last_exception = None
        empty_chunk_retries = max(0, int(settings.chat_openrouter_empty_chunk_retries))
        empty_chunk_backoff_ms = max(
            50, int(settings.chat_openrouter_empty_chunk_backoff_ms)
        )

        for index, model in enumerate(models_to_try):
            if index > 0:
                AI_LLM_FALLBACK_TOTAL.labels(
                    provider="openrouter",
                    reason=_classify_openrouter_fallback_reason(last_exception),
                ).inc()
                llm_logger.warning(
                    "[LLM Fallback] Trying model %d/%d: %s",
                    index + 1,
                    len(models_to_try),
                    model,
                )
            else:
                llm_logger.info(
                    "[LLM] Primary: %s, Fallbacks available: %s",
                    model,
                    fallback_models,
                )

            for retry_index in range(empty_chunk_retries + 1):
                payload = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                    "temperature": 0.1,
                    "max_tokens": effective_max_tokens,
                }

                attempt_chunks: list[str] = []
                attempt_observed = False
                try:
                    chunk_count = 0
                    empty_choice_count = 0
                    malformed_chunk_count = 0

                    async for line in fetch_completion_stream(payload, headers):
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                data = json.loads(data_str)
                                delta, parse_reason = _parse_openrouter_stream_delta(
                                    data
                                )
                                if parse_reason in {"missing_choices", "empty_choices"}:
                                    empty_choice_count += 1
                                elif parse_reason in {
                                    "non_object_payload",
                                    "malformed_choice",
                                }:
                                    malformed_chunk_count += 1
                                if delta:
                                    chunk_count += 1
                                    attempt_chunks.append(delta)
                                    yield delta
                            except json.JSONDecodeError:
                                llm_logger.warning("[LLM] JSON decode failed for chunk")
                                continue

                    should_retry_empty = (
                        chunk_count == 0
                        and retry_index < empty_chunk_retries
                        and empty_choice_count > 0
                    )
                    if should_retry_empty:
                        _notify_usage_observer(
                            usage_observer,
                            provider="openrouter",
                            model=model,
                            messages=messages,
                            output_text="".join(attempt_chunks),
                            outcome="failed",
                        )
                        attempt_observed = True
                        llm_logger.warning(
                            "[LLM] Empty completion chunk set detected for %s "
                            "(attempt %d/%d, empty_choice_count=%d malformed=%d)",
                            model,
                            retry_index + 1,
                            empty_chunk_retries + 1,
                            empty_choice_count,
                            malformed_chunk_count,
                        )
                        await asyncio.sleep(empty_chunk_backoff_ms / 1000.0)
                        continue

                    _notify_usage_observer(
                        usage_observer,
                        provider="openrouter",
                        model=model,
                        messages=messages,
                        output_text="".join(attempt_chunks),
                        outcome="success",
                    )
                    attempt_observed = True
                    llm_logger.info(
                        "[LLM] Success: %d chunks from %s", chunk_count, model
                    )
                    return

                except Exception as exc:  # noqa: BLE001
                    _notify_usage_observer(
                        usage_observer,
                        provider="openrouter",
                        model=model,
                        messages=messages,
                        output_text="".join(attempt_chunks),
                        outcome="failed",
                    )
                    attempt_observed = True
                    llm_logger.error(
                        "[LLM] Model %s failed (error_type=%s)",
                        model,
                        type(exc).__name__,
                    )
                    last_exception = exc
                    break
                finally:
                    if not attempt_observed:
                        _notify_usage_observer(
                            usage_observer,
                            provider="openrouter",
                            model=model,
                            messages=messages,
                            output_text="".join(attempt_chunks),
                            outcome="failed",
                        )

        last_error_type = (
            type(last_exception).__name__ if last_exception is not None else "unknown"
        )
        llm_logger.error(
            "[LLM] All %d models failed. Last error type: %s",
            len(models_to_try),
            last_error_type,
        )
        raise last_exception or RuntimeError("All models failed")

    async def gemini_generator(
        messages,
        max_tokens=None,
        model_override=None,
        usage_observer=None,
    ):
        from google import genai
        from google.genai import types as genai_types

        if not settings.gemini_api_key:
            raise RuntimeError("Gemini API key is required.")

        effective_max_tokens = max_tokens or settings.max_output_tokens
        model_name = str(model_override or settings.gemini_model)

        gemini_messages: list[Any] = []
        system_instruction = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                system_instruction = content
            else:
                gemini_role = "user" if role == "user" else "model"
                gemini_messages.append(
                    genai_types.Content(
                        role=gemini_role,
                        parts=[genai_types.Part.from_text(text=str(content))],
                    )
                )

        config = genai_types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=effective_max_tokens,
            system_instruction=system_instruction or None,
        )

        attempt_chunks: list[str] = []
        attempt_observed = False
        sdk_client = None
        try:
            sdk_client = genai.Client(api_key=settings.gemini_api_key)
            async with sdk_client.aio as client:
                response = await client.models.generate_content_stream(
                    model=model_name,
                    contents=gemini_messages,
                    config=config,
                )
                async for chunk in response:
                    if chunk.text:
                        attempt_chunks.append(chunk.text)
                        yield chunk.text
        except Exception as exc:  # noqa: BLE001
            _notify_usage_observer(
                usage_observer,
                provider="gemini",
                model=model_name,
                messages=messages,
                output_text="".join(attempt_chunks),
                outcome="failed",
            )
            attempt_observed = True
            llm_logger.error(
                "Gemini generation failed (error_type=%s)",
                type(exc).__name__,
            )
            raise
        else:
            _notify_usage_observer(
                usage_observer,
                provider="gemini",
                model=model_name,
                messages=messages,
                output_text="".join(attempt_chunks),
                outcome="success",
            )
            attempt_observed = True
        finally:
            if sdk_client is not None:
                try:
                    sdk_client.close()
                except Exception as exc:  # noqa: BLE001
                    llm_logger.error(
                        "Gemini client close failed (error_type=%s)",
                        type(exc).__name__,
                    )
            if not attempt_observed:
                _notify_usage_observer(
                    usage_observer,
                    provider="gemini",
                    model=model_name,
                    messages=messages,
                    output_text="".join(attempt_chunks),
                    outcome="failed",
                )

    if settings.llm_provider == "gemini":
        return gemini_generator
    return openrouter_generator


def create_baseball_agent_runtime(
    settings: Optional[Any] = None,
) -> BaseballAgentRuntime:
    resolved_settings = settings or get_settings()
    return BaseballAgentRuntime(
        llm_generator=build_baseball_llm_generator(resolved_settings),
        settings=resolved_settings,
        fast_path_enabled=resolved_settings.chat_fast_path_enabled,
        fast_path_scope=resolved_settings.chat_fast_path_scope,
        fast_path_min_messages=resolved_settings.chat_fast_path_min_messages,
        fast_path_tool_cap=resolved_settings.chat_fast_path_tool_cap,
        fast_path_fallback_on_empty=resolved_settings.chat_fast_path_fallback_on_empty,
        chat_dynamic_token_enabled=resolved_settings.chat_dynamic_token_enabled,
        chat_analysis_max_tokens=resolved_settings.chat_analysis_max_tokens,
        chat_answer_max_tokens_short=resolved_settings.chat_answer_max_tokens_short,
        chat_answer_max_tokens_long=resolved_settings.chat_answer_max_tokens_long,
        chat_answer_max_tokens_team=resolved_settings.chat_answer_max_tokens_team,
        chat_tool_result_max_chars=resolved_settings.chat_tool_result_max_chars,
        chat_tool_result_max_items=resolved_settings.chat_tool_result_max_items,
        chat_first_token_watchdog_seconds=resolved_settings.chat_first_token_watchdog_seconds,
        chat_first_token_retry_max_attempts=resolved_settings.chat_first_token_retry_max_attempts,
        chat_stream_first_token_watchdog_seconds=resolved_settings.chat_stream_first_token_watchdog_seconds,
        chat_stream_first_token_retry_max_attempts=resolved_settings.chat_stream_first_token_retry_max_attempts,
    )

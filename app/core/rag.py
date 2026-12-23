"""
RAG (Retrieval-Augmented Generation) 파이프라인의 핵심 로직을 구현한 모듈입니다.

이 모듈은 사용자 쿼리에 대해 관련성 높은 정보를 검색하고,
LLM(Large Language Model)을 사용하여 자연스러운 답변을 생성하는 과정을 담당합니다.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache, wraps
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Sequence, Tuple
import psycopg
from psycopg_pool import AsyncConnectionPool

import httpx

from ..config import Settings
from .embeddings import async_embed_query
from .http_clients import get_shared_httpx_client
from .prompts import FOLLOWUP_PROMPT, SYSTEM_PROMPT, HYDE_PROMPT
from .retrieval import record_retrieval_event, similarity_search
from .rag_storage import resolve_embedding_model
from .chat_model_usage import ModelPricingCatalog
from .llm_provider import (
    AllProvidersFailed,
    LLMResult,
    ProviderRouter,
    UsageSink,
    build_router,
    provider_health,
)
from .llm_usage_accounting import account_llm_usage, publish_circuit_states
from ..eval.grounding import build_runtime_grounding
from .relevance_guard import apply_relevance_guard
from .reranker import build_reranker
from .retrieval_policy import protected_filter_keys
from .oracle_rag import oracle_similarity_search
from . import kbo_metrics
from .entity_extractor import (
    build_invalid_season_year_message,
    enhance_search_strategy,
    extract_entities_from_query,
)
from .query_normalizer import full_normalize
from .query_transformer import QueryTransformer, multi_query_retrieval
from .context_formatter import ContextFormatter
from ..agents.baseball_agent import BaseballAgentRuntime
from ..agents.shared_runtime import initialize_shared_baseball_agent_runtime
from ..tools.operator_data_query import (
    get_operator_data_query_domain,
    is_operator_data_query,
    try_build_operator_fast_path_result,
)
from .wpa_calculator import WPACalculator
from .retry_utils import llm_retry
from .exceptions import DBRetrievalError
from ..observability.metrics import (
    AI_LLM_CALL_DURATION_SECONDS,
    AI_RAG_STAGE_DURATION_SECONDS,
)
from time import perf_counter as _rag_perf_counter
from .rag_postprocess import (  # noqa: F401 - re-exported
    TEAM_MAP,
    _RRF_QUERY_TOKEN_PATTERN,
    _RRF_STOPWORDS,
    _RRF_MAX_QUERY_TOKENS,
    _RRF_LOG_PREVIEW_LEN,
    _DEFINITION_CONTEXT_MARKERS,
    _REGULATION_KEYWORDS,
    _build_retrieval_event_filter,
    _build_citations,
    _is_regulation_query_text,
    _context_source_priority,
    _sort_docs_for_context,
    _preview_text,
    _append_unique_term,
    _build_rrf_keyword,
)
from .rag_static_routes import (  # noqa: F401 - re-exported
    _STATIC_KBO_TEAMS,
    _STATIC_TEAM_STADIUMS,
    _STATIC_TEAM_ALIAS_MAP,
    _STATIC_EXPLAINER_ANSWERS,
    _LIVE_MANUAL_DATA_TIME_TOKENS,
    _VAGUE_GAME_DETAIL_TOKENS,
    _LIVE_MANUAL_DATA_SUBJECT_TOKENS,
    _SCHEDULE_MANUAL_DATA_TOKENS,
    _FUTURE_EVENT_DEFINITIONS,
    _FUTURE_EVENT_EXPLAINER_TOKENS,
    _FUTURE_EVENT_STATUS_TOKENS,
    _FAN_EXPERIENCE_MANUAL_DATA_TOKENS,
    _LEAGUE_WIDE_CURRENT_DATA_TOKENS,
    _LEADERBOARD_MANUAL_DATA_TOKENS,
    _ROSTER_EVALUATION_MANUAL_DATA_TOKENS,
    _TEAM_PAIR_COMPARISON_COMPACT_TOKENS,
    _REGULATION_MANUAL_DATA_TOKENS,
    _build_static_kbo_result,
    _build_invalid_season_year_result,
    _manual_baseball_data_required_answer,
    _build_manual_baseball_data_required_result,
    _extract_query_year,
    _is_event_pending_for_date,
    _has_explicit_single_game_date,
    _has_explicit_game_date_range,
    _is_db_answerable_schedule_query,
    _is_db_answerable_rank_lookup_query,
    _is_db_answerable_standings_table_query,
    _is_doru_success_rate_explainer_query,
    _is_db_answerable_leaderboard_or_team_form_query,
    _build_future_event_pending_result,
    _is_live_manual_data_query,
    _extract_static_team_name,
    _build_static_chatbot_meta_result,
    _build_static_kbo_faq_result,
    _attribution_dict,
)

logger = logging.getLogger(__name__)


# --- Constants and Helpers ---

MIN_IP_SP = 70
MIN_IP_RP = 30
MIN_PA_BATTER = 100
DB_UNAVAILABLE_PREFIX = (
    "⚠️ 현재 KBO 통계 DB에 일시적으로 접속할 수 없어 정확한 수치를 확인하지 못했습니다. "
    "아래 내용은 일반 야구 지식 기반의 참고 답변입니다."
)
EMBEDDING_FAILED_PREFIX = (
    "검색용 임베딩 생성에 실패해 저장된 KBO 근거를 확인하지 못했습니다. "
    "아래 내용은 제한적인 참고 답변입니다."
)
ZERO_HIT_PREFIX = "저장된 KBO 데이터에서는 관련 근거를 찾지 못했습니다."
_FORCE_AGENT_FAST_PATH_KEYWORDS = (
    "홈런왕",
    "홈런 1위",
    "최다 홈런",
    "최다홈런",
    "최다안타",
    "안타왕",
    "안타 1위",
    "승률 흐름",
    "현재 순위",
    "상대 전적",
    "상대전적",
    "유독 꼬이",
    "수비 실책",
    "실책 때문에",
    "같은 포지션",
)
_FORCE_TEAM_ANALYSIS_FAST_PATH_KEYWORDS = (
    "팀 타율",
    "팀 평균자책점",
    "팀 평균자책",
    "팀 era",
    "타선",
    "마운드",
    "선발진",
    "선발",
    "불펜",
    "홈런 생산력",
    "도루",
    "주루",
    "가을야구",
    "플레이오프",
    "플옵",
    "홈 경기",
    "원정 경기",
    "승패 흐름",
    "순위와 승패",
    "패턴",
    "최근",
    "5경기",
    "10경기",
    "흐름",
    "득점",
    "강점",
    "약점",
    "전력",
    "상태",
    "페이스",
    "폼",
    "가능성",
    "무너진",
    "대표 경기",
    "최다 득점",
    "역전승",
    "리드를 지킨",
    "중심타선",
)
_FORCE_PLAYER_FAST_PATH_KEYWORDS = (
    "시즌 성적",
    "주요 기록",
    "기록도",
    "강점",
    "약점",
    "같은 포지션",
    "타자야",
    "투수야",
    "타율",
    "ops",
    "홈런",
    "안타",
    "타점",
    "도루",
    "출루율",
    "장타율",
    "평균자책",
    "평균 자책",
    "era",
    "whip",
    "다승",
    "세이브",
    "홀드",
    "탈삼진",
)


def _to_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _ensure_answer_prefix(answer: str, prefix: str) -> str:
    answer_text = (answer or "").strip()
    if not prefix:
        return answer_text
    if answer_text.startswith(prefix):
        return answer_text
    if not answer_text:
        return prefix
    return f"{prefix}\n\n{answer_text}"


def _ensure_zero_hit_answer_prefix(answer: str) -> str:
    answer_text = (answer or "").strip()
    if answer_text.startswith("저장된"):
        return answer_text
    if not answer_text:
        return ZERO_HIT_PREFIX
    return f"{ZERO_HIT_PREFIX} {answer_text}"


def _get_safe_stat(meta: Dict, key: str, default: Any = None) -> Optional[float]:
    """메타 데이터에서 안전하게 실수 값을 가져옵니다."""
    val = meta.get(key)
    if val in (None, ""):
        return default
    try:
        if isinstance(val, (int, float)):
            return float(val)
        return float(str(val).strip())
    except (ValueError, TypeError):
        return default


def _get_team_name(raw_name: str) -> str:
    """팀 이름을 표준화합니다."""
    return TEAM_MAP.get(raw_name, raw_name)


def batter_rank_score(wrc_plus, war):
    """wRC+와 WAR을 가중 평균하여 타자 점수를 계산합니다."""
    wrc_plus_score = wrc_plus if wrc_plus is not None else 80
    war_score = (war * 20) if war is not None else 0  # WAR 1승당 wRC+ 20점 가치로 환산
    return 0.7 * wrc_plus_score + 0.3 * war_score


HISTORY_CONTEXT_LIMIT = 6
_RAG_CACHE_MAX = 10000
_LEAGUE_CONTEXT = kbo_metrics.LeagueContext()
RetrievalState = Dict[str, Any]

# --- Intent-branching keyword sets (frozenset for O(1) lookup) ---
# 각 메서드(`_is_statistical_query`, `_is_regulation_query`, `_is_game_query`,
# `_is_game_flow_narrative_query`, `_is_general_conversation`)가 매 요청마다
# 키워드 list를 새로 만들지 않도록 모듈 레벨 상수로 추출.
# 모두 query.lower() 기준으로 substring match에 사용된다.
_STAT_CHITCHAT_KEYWORDS = frozenset(
    {
        "안녕",
        "누구",
        "좋아해",
        "응원",
        "날씨",
        "어때",
        "뭐해",
        "어디",
        "언제",
        "왜",
        "어떻게",
        "고마워",
        "미안",
        "반가워",
        "잘가",
        "소개",
        "설명",
        "도움",
        "기능",
        "사용법",
    }
)
_STATISTICAL_KEYWORDS = frozenset(
    {
        "타율",
        "홈런",
        "타점",
        "득점",
        "ops",
        "era",
        "방어율",
        "whip",
        "승",
        "패",
        "세이브",
        "홀드",
        "삼진",
        "볼넷",
        "출루율",
        "장타율",
        "wrc+",
        "war",
        "fip",
        "babip",
        "몇위",
        "순위",
        "1위",
        "최고",
        "상위",
        "리더",
        "기록",
        "통계",
        "성적",
        "몇개",
        "몇점",
        "얼마나",
        "vs",
        "대",
        "비교",
        "누가",
        "더",
        "뛰어난",
        "우수한",
        "좋은",
        "맞대결",
    }
)
_STAT_SPECIFIC_REQUEST_WORDS = frozenset(
    {
        "알려줘",
        "궁금",
        "얼마",
        "몇",
        "는",
        "은",
        "의",
    }
)
_STAT_CORE_INDICATORS = frozenset(
    {
        "타율",
        "홈런",
        "ops",
        "era",
        "방어율",
    }
)
# 규정 청크가 저장된 source_table 목록. similarity_search의 source_table_in 필터에 사용.
_REGULATION_SOURCES: frozenset[str] = frozenset(
    {
        "markdown_docs",
        "kbo_regulations",
        "kbo_definitions",
    }
)
_GAME_KEYWORDS = frozenset(
    {
        "경기",
        "게임",
        "박스스코어",
        "스코어",
        "결과",
        "이닝별",
        "이닝별 득점",
        "몇 점",
        "7회",
        "8회",
        "9회",
        "연장",
        "오늘",
        "어제",
        "내일",
        "날짜",
        "언제",
        "몇일",
        "며칠",
        "vs",
        "대",
        "맞대결",
        "직접대결",
        "상대전적",
        "시리즈",
        "승부",
        "이겼",
        "졌",
        "무승부",
        "점수",
        "승리",
        "패배",
        "홈",
        "원정",
        "away",
        "home",
        "구장에서",
        "에서",
        "몇점",
        "득점",
        "실점",
        "타점",
        "안타",
        "홈런친",
        "투구",
        "선발",
        "등판",
        "세이브",
        "홀드",
        "승",
        "패",
    }
)
# Game query 보조: 날짜 패턴 (미리 컴파일)
_GAME_DATE_PATTERNS = (
    re.compile(r"\d{4}-\d{1,2}-\d{1,2}"),  # 2025-10-15
    re.compile(r"\d{1,2}/\d{1,2}"),  # 10/15
    re.compile(r"\d{1,2}월\s*\d{1,2}일"),  # 10월 15일
    re.compile(r"오늘|어제|내일|모레|그저께"),
)
# Game query 보조: 팀 vs 팀 (case-insensitive, 미리 컴파일)
_GAME_TEAM_VS_PATTERN = re.compile(
    r"(KIA|HT|LG|DB|DO|OB|두산|LT|롯데|SS|삼성|KH|KI|WO|NX|키움|HH|한화|KT|NC|SSG|SK)"
    r".*(vs|대|vs\.|대전|맞대결).*"
    r"(KIA|HT|LG|DB|DO|OB|두산|LT|롯데|SS|삼성|KH|KI|WO|NX|키움|HH|한화|KT|NC|SSG|SK)",
    re.IGNORECASE,
)
_GAME_FLOW_NARRATIVE_KEYWORDS = frozenset(
    {
        "경기 흐름",
        "흐름 요약",
        "승부처",
        "언제 갈렸어",
        "언제 갈렸",
        "역전",
        "동점 흐름",
        "초중후반 득점",
        "득점 양상",
    }
)
_GENERAL_BASEBALL_KEYWORDS = frozenset(
    {
        "ops",
        "wrc+",
        "war",
        "era",
        "whip",
        "babip",
        "fip",
        "골든글러브",
        "fa",
        "신인왕",
        "mvp",
        "타율",
        "방어율",
        "출루율",
        "장타율",
        "자책점",
        "세이브",
        "홀드",
        "승리투수",
        "뜻",
        "의미",
        "정의",
        "계산",
        "어떻게",
        "무엇",
        "기준",
        # 통계 질문 키워드 추가
        "홈런",
        "타점",
        "득점",
        "승",
        "패",
        "삼진",
        "볼넷",
        "몇위",
        "순위",
        "1위",
        "최고",
        "상위",
        "리더",
        "기록",
        "통계",
        "성적",
        "몇개",
        "몇점",
        "얼마나",
        "얼마",
        "vs",
        "대",
        "비교",
        "누가",
        "더",
        "뛰어난",
        "우수한",
        "좋은",
        "맞대결",
        "시즌",
        "년",
        "연도",
    }
)
_GENERAL_CONVERSATION_KEYWORDS = frozenset(
    {
        "안녕",
        "누구",
        "좋아해",
        "응원",
        "날씨",
        "어때",
        "뭐해",
        "고마워",
        "미안",
        "반가워",
        "잘가",
        "소개",
        "도움",
        "기능",
        "사용법",
    }
)


def _meta_cache_key(meta: Dict[str, Any]) -> str:
    try:
        return json.dumps(
            meta, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str
        )
    except (TypeError, ValueError):
        return str(meta)


def _new_retrieval_state() -> RetrievalState:
    return {
        "db_error": None,
        "embedding_error": None,
        "partial_errors": [],
        "error_type": None,
    }


def _record_retrieval_state_error(
    retrieval_state: Optional[RetrievalState],
    *,
    error_type: str,
    message: str,
) -> None:
    if retrieval_state is None:
        return
    retrieval_state["error_type"] = error_type
    if error_type == "db_unavailable":
        retrieval_state["db_error"] = message
    elif error_type == "embedding_failed":
        retrieval_state["embedding_error"] = message
    partial_errors = retrieval_state.setdefault("partial_errors", [])
    if isinstance(partial_errors, list):
        partial_errors.append({"error_type": error_type, "message": message})


def _resolve_default_season_year(settings: Settings) -> int:
    configured = getattr(settings, "default_kbo_season_year", None)
    if configured:
        return int(configured)
    return datetime.now().year


class MetaWrapper:
    """
    메타 데이터를 감싸서 효율적인 캐싱을 지원하는 래퍼 클래스입니다.
    source_row_id가 있으면 이를 해시 키로 사용하고, 없으면 전체 메타 데이터의 JSON 문자열을 사용합니다.
    """

    def __init__(self, meta: Dict[str, Any]):
        self.meta = meta
        self._hash_key = self._generate_hash_key()

    def _generate_hash_key(self) -> str:
        row_id = self.meta.get("source_row_id")
        if row_id:
            content_hash_value = self.meta.get("content_hash")
            if content_hash_value:
                return f"id:{row_id}:hash:{content_hash_value}"
            updated_at = self.meta.get("updated_at")
            if updated_at:
                return f"id:{row_id}:updated:{updated_at}"

        return _meta_cache_key(self.meta)

    def __hash__(self):
        return hash(self._hash_key)

    def __eq__(self, other):
        if not isinstance(other, MetaWrapper):
            return False
        return self._hash_key == other._hash_key


@lru_cache(maxsize=_RAG_CACHE_MAX)
def _process_stat_doc_cached(
    source_table: str, meta_wrapper: MetaWrapper
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    meta = meta_wrapper.meta  # Wrapper에서 직접 meta 접근

    # [Optimized] If score is already pre-calculated in meta, use it directly
    if "score" in meta:
        return meta, None

    if source_table == "player_season_pitching":
        ip = _get_safe_stat(meta, "innings_pitched", 0.0)
        gs = _get_safe_stat(meta, "games_started", 0)

        role = "SP" if ip >= MIN_IP_SP or gs >= 10 else "RP"
        min_ip_threshold = MIN_IP_SP if role == "SP" else MIN_IP_RP

        if ip < min_ip_threshold:
            return None, (
                f"'{meta.get('player_name', 'N/A')}' 선수는 표본 부족(IP < {min_ip_threshold})으로 제외되었습니다."
            )

        era = _get_safe_stat(meta, "era", 99.0)
        whip = _get_safe_stat(meta, "whip", 99.0)
        k = _get_safe_stat(meta, "strikeouts")
        bb = _get_safe_stat(meta, "walks_allowed")
        hbp = _get_safe_stat(meta, "hit_batters")
        hr = _get_safe_stat(meta, "home_runs_allowed")
        pa = _get_safe_stat(meta, "tbf", 0)

        fip_val = kbo_metrics.fip(hr, bb, hbp, k, ip, _LEAGUE_CONTEXT) or 99.0
        era_minus_val = kbo_metrics.era_minus(era, _LEAGUE_CONTEXT) or 999.0
        fip_minus_val = kbo_metrics.fip_minus(fip_val, _LEAGUE_CONTEXT) or 999.0
        kbb_pct = kbo_metrics.k_minus_bb_pct(k, bb, pa) or -99.0

        score = kbo_metrics.pitcher_rank_score(
            era_minus_val, fip_minus_val, kbb_pct, whip, ip
        )

        return {
            "name": meta.get("player_name", "N/A"),
            "team": _get_team_name(meta.get("team_name", "N/A")),
            "role": role,
            "ip": ip,
            "era": era,
            "whip": whip,
            "kbb_pct": kbb_pct,
            "era_minus": era_minus_val,
            "fip_minus": fip_minus_val,
            "score": score,
        }, None

    if source_table == "player_season_batting":
        pa = int(_get_safe_stat(meta, "plate_appearances", 0) or 0)
        if pa < MIN_PA_BATTER:
            return None, (
                f"'{meta.get('player_name', 'N/A')}' 선수는 표본 부족(PA < {MIN_PA_BATTER})으로 제외되었습니다."
            )

        wrc_plus = _get_safe_stat(meta, "wrc_plus")
        ops_plus = _get_safe_stat(meta, "ops_plus")
        war = _get_safe_stat(meta, "war")
        estimated_metrics: List[str] = []
        ops_val = _get_safe_stat(meta, "ops")
        obp = _get_safe_stat(meta, "obp")
        slg = _get_safe_stat(meta, "slg")
        avg = _get_safe_stat(meta, "avg")

        hits = _to_int(meta.get("hits"))
        doubles = _to_int(meta.get("doubles"))
        triples = _to_int(meta.get("triples"))
        home_runs = _to_int(meta.get("home_runs") or meta.get("hr"))
        walks = _to_int(meta.get("walks"))
        ibb = _to_int(meta.get("intentional_walks"))
        hbp = _to_int(meta.get("hbp"))
        sf = _to_int(meta.get("sacrifice_flies"))
        ab = _to_int(meta.get("at_bats"))
        rbi = _to_int(meta.get("rbi"))
        steals = _to_int(meta.get("stolen_bases"))

        if ops_val is None:
            ops_val = kbo_metrics.ops(
                hits,
                walks,
                hbp,
                ab,
                sf,
                doubles,
                triples,
                home_runs,
            )

        league_ops = (
            (_LEAGUE_CONTEXT.lg_OBP + _LEAGUE_CONTEXT.lg_SLG)
            if _LEAGUE_CONTEXT.lg_OBP and _LEAGUE_CONTEXT.lg_SLG
            else None
        )
        if ops_plus is None and ops_val and league_ops:
            ops_plus = (ops_val / league_ops) * 100
            estimated_metrics.append("OPS+")

        woba_val = kbo_metrics.woba(
            walks,
            ibb,
            hbp,
            hits,
            doubles,
            triples,
            home_runs,
            ab,
            sf,
            _LEAGUE_CONTEXT,
        )
        if wrc_plus is None and woba_val is not None and pa > 0:
            wrc_plus = kbo_metrics.wrc_plus(woba_val, pa, _LEAGUE_CONTEXT)
            if wrc_plus is not None:
                estimated_metrics.append("wRC+")

        if war is None and woba_val is not None:
            estimated_metrics.append("WAR")
            war = kbo_metrics.war_batter(
                woba_val,
                pa,
                baserunning_runs=0.0,
                fielding_runs=0.0,
                positional_runs=0.0,
                league_adj_runs=0.0,
                ctx=_LEAGUE_CONTEXT,
            )

        score = batter_rank_score(
            wrc_plus if wrc_plus is not None else 90,
            war if war is not None else 0,
        )

        return {
            "name": meta.get("player_name", "N/A"),
            "team": _get_team_name(meta.get("team_name", "N/A")),
            "pa": pa,
            "wrc_plus": wrc_plus,
            "ops_plus": ops_plus,
            "war": war,
            "ops": ops_val,
            "obp": obp,
            "slg": slg,
            "avg": avg,
            "home_runs": home_runs,
            "rbi": rbi,
            "steals": steals,
            "score": score,
            "estimated_metrics": sorted(set(estimated_metrics)),
            "metric_provenance": (
                kbo_metrics.metric_provenance(estimated_metrics, _LEAGUE_CONTEXT)
                if estimated_metrics
                else None
            ),
        }, None

    return None, None


def _history_for_messages(
    history: Optional[List[Dict[str, str]]],
) -> List[Dict[str, str]]:
    if not history:
        return []
    trimmed = history[-HISTORY_CONTEXT_LIMIT:]
    messages: List[Dict[str, str]] = []
    for item in trimmed:
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not content:
            continue
        text = content.strip()
        if not text:
            continue
        messages.append({"role": role, "content": text})
    return messages


def _history_context_block(history: Optional[List[Dict[str, str]]]) -> str:
    if not history:
        return ""
    lines: List[str] = []
    for item in history[-HISTORY_CONTEXT_LIMIT:]:
        role = "사용자" if item.get("role") == "user" else "BEGA"
        content = (item.get("content") or "").strip()
        if not content:
            continue
        snippet = content if len(content) < 400 else content[:400] + "…"
        lines.append(f"- {role}: {snippet}")
    if not lines:
        return ""
    return "### 이전 대화 맥락\n" + "\n".join(lines)


def _build_db_unavailable_context(query: str, entity_filter: Any, year: int) -> str:
    """DB 연결 불가 시 LLM 일반지식 모드에 전달할 컨텍스트를 생성합니다."""
    parts = [
        "### [시스템 안내]",
        "현재 KBO 통계 데이터베이스에 일시적으로 접속하지 못하고 있습니다.",
        "아래 질문에 대해 데이터베이스 조회 없이 LLM의 일반 야구 지식을 바탕으로 답변해주세요.",
        "",
        "**반드시 지켜야 할 사항:**",
        "- 답변 시작 부분에 다음 문구를 포함하세요:",
        "  '⚠️ 현재 KBO 통계 DB에 일시적으로 접속할 수 없어 정확한 수치를 확인하지 못했습니다. "
        "아래 내용은 일반 야구 지식 기반의 참고 답변입니다.'",
        "- 구체적인 수치(타율, ERA, 홈런수 등)를 단정적으로 제시하지 마세요.",
        "- 불확실한 정보는 '대략', '통상적으로' 등의 표현을 사용하세요.",
        "",
        "### 사용자 질문 분석",
    ]
    if entity_filter.season_year:
        parts.append(f"- 요청 연도: {entity_filter.season_year}년")
    if entity_filter.player_name:
        parts.append(f"- 선수명: {entity_filter.player_name}")
    if entity_filter.team_id:
        parts.append(f"- 팀: {entity_filter.team_id}")
    if entity_filter.stat_type:
        parts.append(f"- 통계 항목: {entity_filter.stat_type}")
    return "\n".join(parts)


def _build_embedding_failed_context(query: str, entity_filter: Any, year: int) -> str:
    """검색 임베딩 생성 실패 시 LLM에 전달할 제한 컨텍스트를 생성합니다."""
    parts = [
        "### [시스템 안내]",
        "검색용 임베딩 생성에 실패해 저장된 KBO 근거 문서를 확인하지 못했습니다.",
        "아래 질문에 대해 구체 수치를 단정하지 말고, 검색 근거 부재를 명확히 밝힌 뒤 제한적으로 답변하세요.",
        "",
        "**반드시 지켜야 할 사항:**",
        f"- 답변 시작 부분에 다음 문구를 포함하세요: '{EMBEDDING_FAILED_PREFIX}'",
        "- 저장된 RAG 근거를 확인했다고 표현하지 마세요.",
        "- 선수 기록, 순위, 규정 세부 조건처럼 변동 가능한 정보는 단정하지 마세요.",
        "",
        "### 사용자 질문 분석",
        f"- 질문: {query}",
        f"- 기준 연도: {year}년",
    ]
    if entity_filter.player_name:
        parts.append(f"- 선수명: {entity_filter.player_name}")
    if entity_filter.team_id:
        parts.append(f"- 팀: {entity_filter.team_id}")
    if entity_filter.stat_type:
        parts.append(f"- 통계 항목: {entity_filter.stat_type}")
    return "\n".join(parts)


def _observe_rag_total(coro_func):
    """RAG 코루틴 전체 소요시간을 ``total`` 스테이지로 관측하는 데코레이터."""

    @wraps(coro_func)
    async def _wrapper(*args, **kwargs):
        _start = _rag_perf_counter()
        try:
            return await coro_func(*args, **kwargs)
        finally:
            try:
                AI_RAG_STAGE_DURATION_SECONDS.labels(stage="total").observe(
                    _rag_perf_counter() - _start
                )
            except Exception:  # noqa: BLE001
                pass

    return _wrapper


def _observe_rag_total_stream(gen_func):
    """RAG 비동기 제너레이터 전체 소요시간을 ``total`` 스테이지로 관측하는 데코레이터."""

    @wraps(gen_func)
    async def _wrapper(*args, **kwargs):
        _start = _rag_perf_counter()
        try:
            async for item in gen_func(*args, **kwargs):
                yield item
        finally:
            try:
                AI_RAG_STAGE_DURATION_SECONDS.labels(stage="total").observe(
                    _rag_perf_counter() - _start
                )
            except Exception:  # noqa: BLE001
                pass

    return _wrapper


class RAGPipeline:
    """
    검색(Retrieval)과 생성(Generation)을 결합하여 답변을 생성하는 RAG 파이프라인을 관리합니다.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        connection: Optional[psycopg.AsyncConnection] = None,
        pool: Optional[AsyncConnectionPool] = None,
        rag_pool: Optional[Any] = None,
        baseball_pool: Optional[Any] = None,
        agent_runtime: BaseballAgentRuntime | None = None,
        context_formatter: Optional[ContextFormatter] = None,
        wpa_calculator: Optional["WPACalculator"] = None,
    ) -> None:
        if connection is None and pool is None:
            raise ValueError("RAGPipeline requires either 'connection' or 'pool'")
        self.settings = settings
        self.connection = connection
        self._pool = pool
        self._rag_pool = rag_pool
        self._baseball_pool = baseball_pool
        self._oracle_rag = getattr(rag_pool or pool, "backend", None) == "oracle"
        self.query_transformer = QueryTransformer(self._generate)
        self.context_formatter = context_formatter or ContextFormatter()
        self.agent_runtime = agent_runtime or initialize_shared_baseball_agent_runtime(
            settings
        )
        self.baseball_agent = self.agent_runtime.shared_agent
        self._agent_fast_path_enabled = agent_runtime is not None or pool is not None
        self.wpa_calculator = wpa_calculator or WPACalculator()

    @asynccontextmanager
    async def _checkout_conn(self) -> AsyncIterator[psycopg.AsyncConnection]:
        """풀이 있으면 매 호출마다 짧게 커넥션을 빌리고, 없으면 기존 단일 커넥션 사용."""
        if self._pool is not None:
            async with self._pool.connection() as conn:
                yield conn
        else:
            yield self.connection

    @asynccontextmanager
    async def _checkout_rag_conn(self) -> AsyncIterator[Any]:
        """Borrow the RAG-only pool while preserving the general AI DB pool."""
        pool = self._rag_pool or self._pool
        if pool is not None:
            async with pool.connection() as conn:
                yield conn
        else:
            yield self.connection

    @asynccontextmanager
    async def _checkout_baseball_conn(self) -> AsyncIterator[Any]:
        """Borrow the baseball-only pool for the agent's GameQueryTool.

        Mirrors ``_checkout_rag_conn`` — GameStrategist/MatchPredictor still
        read baseball through the shared general connection (see the comment
        in ``AgentRequestContext.create``), so this only affects GameQueryTool.
        """
        pool = self._baseball_pool or self._pool
        if pool is not None:
            async with pool.connection() as conn:
                yield conn
        else:
            yield self.connection

    async def _build_operator_or_static_kbo_result(
        self, query: str
    ) -> Optional[Dict[str, Any]]:
        if bool(getattr(self.settings, "operator_data_fast_path_enabled", False)):
            domain = get_operator_data_query_domain(query)
            if domain is not None:
                checkout = (
                    self._checkout_baseball_conn
                    if domain == "baseball"
                    else self._checkout_conn
                )
                try:
                    async with checkout() as conn:
                        result = await try_build_operator_fast_path_result(
                            conn, query, domain=domain
                        )
                    if result is not None:
                        logger.info(
                            "[RAG] Operator data fast-path query_chars=%d", len(query)
                        )
                        return result
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[RAG] Operator data fast-path skipped error_type=%s",
                        type(exc).__name__,
                    )
        static_result = _build_static_kbo_faq_result(query)
        if static_result is not None:
            return static_result
        if bool(
            getattr(self.settings, "operator_data_fast_path_enabled", False)
        ) and is_operator_data_query(query):
            return _build_manual_baseball_data_required_result(query)
        return None

    async def _process_and_enrich_docs(
        self, docs: List[Dict[str, Any]], year: int
    ) -> Dict[str, Any]:
        """
        검색된 문서를 필터링, 분류, 계산, 랭킹 매겨 LLM에 전달할 최종 컨텍스트를 생성합니다.
        """
        logger.info(f"[RAG] Processing {len(docs)} retrieved documents for year {year}")
        processed_pitchers = []
        processed_batters = []
        processed_games = []
        processed_awards = []
        processed_movements = []
        raw_docs = []
        warnings = set()
        filtered_playoff_count = 0

        for doc in docs:
            meta = doc.get("meta", {})
            if not meta:
                continue
            source_table = doc.get("source_table")

            # Filter out non-regular season data (playoffs, etc.)
            # league = meta.get("league", "")
            # if league and league != "정규시즌":
            #     filtered_playoff_count += 1
            #     continue

            # --- Pitcher / Batter Processing (cached) ---
            if source_table in {
                "player_season_pitching",
                "player_season_batting",
            }:
                league = meta.get("league", "N/A")
                if source_table == "player_season_pitching":
                    logger.info(
                        f"[RAG] Found pitcher: {meta.get('player_name')} - IP: {meta.get('innings_pitched')}, League: {league}"
                    )

                # [Optimized] Use MetaWrapper for efficient caching
                cache_meta = dict(meta)
                if doc.get("content_hash"):
                    cache_meta["content_hash"] = doc.get("content_hash")
                if doc.get("updated_at"):
                    cache_meta["updated_at"] = doc.get("updated_at")
                meta_wrapper = MetaWrapper(cache_meta)
                processed, warning = _process_stat_doc_cached(
                    source_table, meta_wrapper
                )
                if warning:
                    warnings.add(warning)
                    continue
                raw_docs.append(doc)
                if processed:
                    if source_table == "player_season_pitching":
                        processed_pitchers.append(processed)
                    else:
                        processed_batters.append(processed)
            else:
                raw_docs.append(doc)

            if source_table in [
                "game",
                "game_flow_summary",
                "game_metadata",
                "game_batting_stats",
                "game_pitching_stats",
            ]:
                processed_games.append(doc)
            elif source_table == "awards":
                processed_awards.append(doc)
            elif source_table == "player_movements":
                processed_movements.append(doc)

        # Sort by rank score (lower is better)
        processed_pitchers.sort(key=lambda p: p["score"])
        processed_batters.sort(key=lambda b: b["score"], reverse=True)

        # Check for ambiguous players (same name in batters and pitchers)
        batter_names = {p["name"] for p in processed_batters}
        pitcher_names = {p["name"] for p in processed_pitchers}
        ambiguous_names = batter_names.intersection(pitcher_names)

        if ambiguous_names:
            for name in ambiguous_names:
                warnings.add(
                    f"주의: '{name}'은(는) 투수와 타자 모두 존재합니다. "
                    "답변 시 이 모호성을 반드시 언급하고, 가능하다면 포지션(투수/타자)을 명시하여 혼동을 피하세요."
                )

        logger.info(f"[RAG] Filtered {filtered_playoff_count} playoff records")
        logger.info(
            f"[RAG] Final processed: {len(processed_pitchers)} pitchers, {len(processed_batters)} batters"
        )

        return {
            "pitchers": processed_pitchers,
            "batters": processed_batters,
            "games": processed_games,
            "awards": processed_awards,
            "movements": processed_movements,
            "raw_docs": raw_docs,
            "warnings": list(warnings),
            "context": _LEAGUE_CONTEXT,
        }

    async def retrieve(
        self,
        query: str,
        *,
        limit: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        entity_filter: Optional[Any] = None,
        use_hyde: bool = False,
        intent: str = "",
        retrieval_state: Optional[RetrievalState] = None,
    ) -> List[Dict[str, Any]]:
        search_query = query
        if use_hyde:
            hyde_prompt = HYDE_PROMPT.format(question=query)
            hyde_messages = [{"role": "user", "content": hyde_prompt}]

            try:
                hypothetical_document = await self._generate(hyde_messages)
                search_query = hypothetical_document
            except Exception:
                search_query = query

        limit = limit or self.settings.default_search_limit
        _embed_start = _rag_perf_counter()
        try:
            embedding = await async_embed_query(search_query, self.settings)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "[RAG] Query embedding failed; returning zero retrieval results error_type=%s",
                type(exc).__name__,
            )
            _record_retrieval_state_error(
                retrieval_state,
                error_type="embedding_failed",
                message=str(exc),
            )
            return []
        finally:
            try:
                AI_RAG_STAGE_DURATION_SECONDS.labels(stage="embed").observe(
                    _rag_perf_counter() - _embed_start
                )
            except Exception:  # noqa: BLE001
                pass
        if not embedding:
            _record_retrieval_state_error(
                retrieval_state,
                error_type="embedding_failed",
                message="empty embedding",
            )
            return []

        keyword = _build_rrf_keyword(query, entity_filter)
        logger.debug(
            "[RAG] RRF terms prepared keyword_chars=%d query_chars=%d",
            len(keyword),
            len(query),
        )
        _search_start = _rag_perf_counter()
        try:
            # 풀 모드: 매 호출마다 풀에서 짧게 커넥션을 빌림 (멀티 variation 병렬 가능)
            # 단일 커넥션 모드: 기존 방식 유지 (테스트/스크립트용)
            async with self._checkout_rag_conn() as conn:
                if self._oracle_rag:
                    docs = await oracle_similarity_search(
                        conn,
                        embedding,
                        limit=limit,
                        filters=filters,
                        keyword=keyword,
                        intent=intent,
                    )
                else:
                    docs = await similarity_search(
                        conn,
                        embedding,
                        limit=limit,
                        filters=filters,
                        keyword=keyword,
                        settings=self.settings,
                        embedding_model=(
                            resolve_embedding_model(self.settings)
                            if getattr(self.settings, "embed_provider", None)
                            else None
                        ),
                    )
        except DBRetrievalError as exc:
            logger.error(
                "[RAG] DB retrieval error in retrieve() error_type=%s",
                type(exc).__name__,
            )
            _record_retrieval_state_error(
                retrieval_state,
                error_type="db_unavailable",
                message=str(exc.cause),
            )
            return []
        finally:
            try:
                AI_RAG_STAGE_DURATION_SECONDS.labels(stage="search").observe(
                    _rag_perf_counter() - _search_start
                )
            except Exception:  # noqa: BLE001
                pass
        return docs

    async def retrieve_with_multi_query(
        self,
        query: str,
        entity_filter,
        *,
        filters: Optional[Dict[str, Any]] = None,
        use_llm_expansion: bool = False,
        limit: Optional[int] = None,
        intent: str = "",
        retrieval_state: Optional[RetrievalState] = None,
    ) -> List[Dict[str, Any]]:
        """
        Multi-query retrieval을 사용하여 검색 품질을 향상시킵니다.
        여러 쿼리 변형으로 검색하고 결과를 결합합니다.
        """
        logger.info("[RAG] Multi-query retrieval query_chars=%d", len(query))

        # 규칙 기반 쿼리 확장
        rule_variation_cap = max(
            1,
            int(
                getattr(
                    self.settings,
                    "retrieval_multi_query_rule_variation_max",
                    5,
                )
            ),
        )
        query_variations = self.query_transformer.expand_query_with_rules(
            query,
            entity_filter,
            max_variations=rule_variation_cap,
        )

        # LLM 기반 쿼리 확장 (선택적)
        if use_llm_expansion and len(query_variations) < 3:
            try:
                llm_variations = await self.query_transformer.llm_expand_query(query)
                query_variations.extend(llm_variations)
            except Exception as e:
                logger.warning(
                    "[RAG] LLM query expansion failed error_type=%s",
                    type(e).__name__,
                )

        # Multi-query retrieval 수행
        effective_limit = max(1, int(limit or self.settings.default_search_limit))
        effective_limit_per_query = max(
            int(self.settings.retrieval_multi_query_limit_per_query),
            effective_limit,
        )

        docs = await multi_query_retrieval(
            query_variations,
            self.retrieve,
            filters or {},
            entity_filter=entity_filter,
            limit_per_query=effective_limit_per_query,
            limit=effective_limit,
            intent=intent,
            retrieval_state=retrieval_state,
            settings=self.settings,
        )

        logger.info(f"[RAG] Multi-query retrieval returned {len(docs)} documents")
        return docs

    def _should_use_single_query_retrieval(
        self,
        *,
        query: str = "",
        search_strategy: Dict[str, Any],
        entity_filter: Any,
        final_filters: Dict[str, Any],
    ) -> bool:
        if not bool(
            getattr(self.settings, "retrieval_single_query_for_strict_entity", True)
        ):
            return False
        if bool(search_strategy.get("is_ranking_query")):
            return False
        if getattr(entity_filter, "player_name", None):
            query_lower = query.lower()
            return any(
                keyword in query_lower for keyword in _FORCE_PLAYER_FAST_PATH_KEYWORDS
            )
        if final_filters.get("source_table"):
            return True
        if getattr(entity_filter, "team_id", None):
            return True
        return False

    async def _guard_and_rerank(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        *,
        final_filters: Dict[str, Any],
        intent: str,
        is_regulation: bool,
        retrieval_state: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Drop chunks that contradict the asked player/team/season, then rerank."""
        info: Dict[str, Any] = {
            "relevance_guard_dropped": 0,
            "reranker": "none",
            "reranker_version": None,
            "reranker_degraded": False,
        }
        if docs and bool(getattr(self.settings, "rag_relevance_guard_enabled", True)):
            protected = protected_filter_keys(
                final_filters, intent=intent, is_regulation=is_regulation
            )
            constraints = {k: final_filters.get(k) for k in protected}
            guard = apply_relevance_guard(docs, constraints)
            if guard.dropped:
                logger.info(
                    "[RAG] relevance guard dropped %d/%d docs: %s",
                    len(guard.dropped),
                    len(docs),
                    guard.reasons[:3],
                )
                info["relevance_guard_dropped"] = len(guard.dropped)
                docs = guard.kept
        reranker = build_reranker(self.settings) if docs else None
        if reranker is not None:
            candidate_limit = max(
                1, int(getattr(self.settings, "rag_rerank_candidate_limit", 20) or 20)
            )
            context_limit = max(
                1, int(getattr(self.settings, "rag_context_limit", 10) or 10)
            )
            outcome = await reranker.rerank(
                query, docs[:candidate_limit], context_limit
            )
            docs = outcome.docs
            info.update(
                reranker=outcome.reranker,
                reranker_version=outcome.version,
                reranker_degraded=outcome.degraded,
            )
        if retrieval_state is not None:
            retrieval_state["retrieval_quality"] = info
        return docs

    def _rerank_docs(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """v1 rerank interface; disabled by default and uses existing scores only."""
        if not bool(getattr(self.settings, "rag_rerank_enabled", False)):
            return docs
        candidate_limit = max(
            1, int(getattr(self.settings, "rag_rerank_candidate_limit", 20) or 20)
        )
        context_limit = max(
            1, int(getattr(self.settings, "rag_context_limit", 10) or 10)
        )
        candidates = docs[:candidate_limit]
        candidates.sort(
            key=lambda doc: (
                float(doc.get("combined_score") or 0.0),
                float(doc.get("similarity") or 0.0),
                float(doc.get("quality_score") or 0.0),
            ),
            reverse=True,
        )
        return candidates[:context_limit]

    async def _record_retrieval_event(
        self,
        *,
        query: str,
        intent: Optional[str],
        final_filters: Dict[str, Any],
        docs: List[Dict[str, Any]],
        selected_docs: Optional[List[Dict[str, Any]]] = None,
        retrieval_started_at: float,
        success: bool,
        error_type: Optional[str],
        original_filters: Optional[Dict[str, Any]] = None,
        actual_filters: Optional[Dict[str, Any]] = None,
        fallback_used: bool = False,
        fallback_stage: Optional[str] = "none",
        quality_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        selected = selected_docs if selected_docs is not None else docs
        rewritten_queries = [
            str(doc.get("_source_query")) for doc in docs if doc.get("_source_query")
        ]
        seen_queries: set[str] = set()
        unique_rewritten_queries: List[str] = []
        for rewritten_query in rewritten_queries:
            if rewritten_query in seen_queries:
                continue
            seen_queries.add(rewritten_query)
            unique_rewritten_queries.append(rewritten_query)

        def _doc_id(doc: Dict[str, Any]) -> Any:
            return doc.get("id")

        scores = [
            {
                "id": _doc_id(doc),
                "similarity": doc.get("similarity"),
                "combined_score": doc.get("combined_score"),
                "keyword_rank_val": doc.get("keyword_rank_val"),
                "quality_score": doc.get("quality_score"),
            }
            for doc in docs
        ]
        if original_filters is None and actual_filters is None and not fallback_used:
            metadata_filter = final_filters
        else:
            metadata_filter = _build_retrieval_event_filter(
                original_filters or final_filters,
                actual_filters=(
                    actual_filters if actual_filters is not None else final_filters
                ),
                fallback_used=fallback_used,
                fallback_stage=fallback_stage,
            )
        if quality_info:
            metadata_filter = {**metadata_filter, **quality_info}
        latency_ms = int((_rag_perf_counter() - retrieval_started_at) * 1000)
        try:
            async with self._checkout_conn() as conn:
                await record_retrieval_event(
                    conn,
                    user_query=query,
                    intent=intent,
                    rewritten_queries=unique_rewritten_queries,
                    metadata_filter=metadata_filter,
                    retrieved_chunk_ids=[_doc_id(doc) for doc in docs],
                    selected_chunk_ids=[_doc_id(doc) for doc in selected],
                    scores=scores,
                    latency_ms=latency_ms,
                    success=success,
                    error_type=error_type,
                    settings=self.settings,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[RAG] Failed to record retrieval event error_type=%s",
                type(exc).__name__,
            )

    def _llm_router(self) -> ProviderRouter:
        return build_router(self.settings)

    def _account_usage(
        self, result: LLMResult, messages: Sequence[Dict[str, str]]
    ) -> Optional[Dict[str, Any]]:
        """Record provider-reported (or estimated) usage; never raises."""
        try:
            raw = getattr(self.settings, "chat_model_pricing_json", None)
            catalog = ModelPricingCatalog.from_json(raw) if raw else None
            row = account_llm_usage(result, messages=messages, catalog=catalog)
            publish_circuit_states(provider_health()["circuits"])
            return row
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "[RAG] usage accounting failed error_type=%s", type(exc).__name__
            )
            return None

    async def _generate(self, messages: Sequence[Dict[str, str]]) -> str:
        """Generate via the provider router (primary → fallback, circuit-aware)."""
        llm_start = _rag_perf_counter()
        try:
            result = await self._llm_router().complete(messages)
        except AllProvidersFailed as exc:
            logger.error(
                "[RAG] all LLM providers failed error_type=%s",
                type(exc).__name__,
            )
            raise RuntimeError(
                f"모든 LLM 제공자가 실패했습니다. 주 제공자({self.settings.llm_provider}): {exc}"
            ) from exc
        self._last_llm_result = result
        self._last_usage_account = self._account_usage(result, messages)
        try:
            AI_LLM_CALL_DURATION_SECONDS.labels(
                provider=result.provider,
                route="rag_fallback" if result.fallback_from else "rag",
            ).observe(_rag_perf_counter() - llm_start)
        except Exception:  # noqa: BLE001
            pass
        return result.text

    async def _generate_stream(
        self, messages: Sequence[Dict[str, str]]
    ) -> Iterator[str]:
        """스트리밍 모드로 답변을 생성합니다."""
        sink = UsageSink()
        self._last_stream_usage = sink
        streamed: List[str] = []
        try:
            async for chunk in self._llm_router().stream(messages, sink):
                streamed.append(chunk)
                yield chunk
            attr = sink.attribution
            self._last_usage_account = self._account_usage(
                LLMResult(
                    "".join(streamed),
                    (attr.actual_provider if attr else None)
                    or str(self.settings.llm_provider),
                    attr.actual_model if attr else None,
                    sink.usage,
                    attribution=attr,
                ),
                messages,
            )
        except Exception as e:
            logger.error(
                "[RAG] Stream generation failed error_type=%s; falling back to completion",
                type(e).__name__,
            )
            try:
                yield await self._generate(messages)
            except Exception as fe:
                logger.error(
                    "[RAG] Completion fallback also failed error_type=%s",
                    type(fe).__name__,
                )
                yield "죄송합니다. 답변 생성 중 오류가 발생했습니다."

    def _is_statistical_query(self, query: str, entity_filter) -> bool:
        """
        질문이 구체적인 통계 조회인지 판단합니다.
        통계 질문인 경우 야구 에이전트를 우선 사용해야 합니다.
        """
        query_lower = query.lower()

        # 1단계: 일반 대화인지 확인 (우선순위 높음)
        is_chitchat = any(keyword in query_lower for keyword in _STAT_CHITCHAT_KEYWORDS)
        if is_chitchat and not any(
            keyword in query_lower for keyword in _STATISTICAL_KEYWORDS
        ):
            return False  # 일반 대화이므로 통계 질문 아님

        # 2단계: 통계 키워드 확인
        has_stat_keywords = any(
            keyword in query_lower for keyword in _STATISTICAL_KEYWORDS
        )

        # 3단계: 구체적인 데이터 요청인지 확인
        has_specific_request = (
            entity_filter.player_name
            or entity_filter.stat_type
            or "년" in query
            or any(word in query_lower for word in _STAT_SPECIFIC_REQUEST_WORDS)
            or
            # 질문 형태나 통계 지표가 있으면 통계 질문으로 간주
            "?" in query
            or "몇" in query
            or "어떻게" in query
            or any(stat in query_lower for stat in _STAT_CORE_INDICATORS)
        )

        # 통계 키워드가 있고 구체적인 요청이면 통계 질문
        result = has_stat_keywords and has_specific_request

        # 디버깅용 로그는 DEBUG 레벨로 강등 (매 요청마다 평가되는 hot path).
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[RAG] _is_statistical_query debug: query_chars=%d, "
                "has_stat_keywords=%s, has_specific_request=%s, "
                "has_player_name=%s, has_stat_type=%s, result=%s",
                len(query),
                has_stat_keywords,
                has_specific_request,
                bool(entity_filter.player_name),
                bool(entity_filter.stat_type),
                result,
            )
        return result

    def _is_regulation_query(self, query: str) -> bool:
        """
        질문이 KBO 규정 관련인지 판단합니다.
        """
        return _is_regulation_query_text(query)

    def _is_game_query(self, query: str) -> bool:
        """
        질문이 경기 데이터 관련인지 판단합니다.
        """
        query_lower = query.lower()

        # 키워드 매칭
        has_game_keywords = any(keyword in query_lower for keyword in _GAME_KEYWORDS)

        # 날짜 패턴 매칭 (미리 컴파일된 패턴 사용)
        has_date_pattern = any(p.search(query_lower) for p in _GAME_DATE_PATTERNS)

        # 팀 vs 팀 패턴 (미리 컴파일된 case-insensitive 패턴)
        has_team_vs_pattern = bool(_GAME_TEAM_VS_PATTERN.search(query))

        return has_game_keywords or has_date_pattern or has_team_vs_pattern

    def _is_game_flow_narrative_query(self, query: str) -> bool:
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in _GAME_FLOW_NARRATIVE_KEYWORDS)

    def _should_force_agent_fast_path(self, query: str, entity_filter) -> bool:
        """Questions with dedicated DB tools should not pay the RAG embedding cost first."""
        if getattr(entity_filter, "stat_leader", None):
            return True
        query_lower = query.lower()
        if (
            getattr(entity_filter, "player_name", None)
            and not getattr(entity_filter, "team_id", None)
            and any(
                keyword in query_lower for keyword in _FORCE_PLAYER_FAST_PATH_KEYWORDS
            )
        ):
            return True
        if getattr(entity_filter, "team_id", None) and any(
            keyword in query_lower
            for keyword in _FORCE_TEAM_ANALYSIS_FAST_PATH_KEYWORDS
        ):
            return True
        return any(
            keyword in query_lower for keyword in _FORCE_AGENT_FAST_PATH_KEYWORDS
        )

    def _is_general_conversation(self, query: str) -> bool:
        """
        일반 대화인지 판단합니다.
        """
        query_lower = query.lower()

        # 야구 관련 질문이면 일반 대화가 아님
        if any(keyword in query_lower for keyword in _GENERAL_BASEBALL_KEYWORDS):
            return False  # 야구 관련 질문이므로 일반 대화가 아님

        # 야구/통계와 무관한 일반적인 대화만 일반 대화로 분류
        return any(keyword in query_lower for keyword in _GENERAL_CONVERSATION_KEYWORDS)

    async def _try_agent_first(
        self,
        query: str,
        *,
        intent: str = "freeform",
        filters: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        야구 에이전트를 우선 사용하여 통계 질문을 처리합니다.
        에이전트가 실패하면 기존 RAG 방식으로 폴백합니다.
        """
        logger.info("[RAG] Attempting agent-first approach query_chars=%d", len(query))

        try:
            # 야구 에이전트를 통한 처리 시도
            async with self._checkout_conn() as conn, self._checkout_baseball_conn() as baseball_conn:
                with self.agent_runtime.request_context(
                    conn, baseball_connection=baseball_conn
                ):
                    agent_result = await self.baseball_agent.process_query(
                        query,
                        {
                            "intent": intent,
                            "filters": filters,
                            "history": history,
                            "request_mode": "completion",
                            "persona": "chat",
                        },
                    )

            if agent_result["verified"] and not agent_result.get("error"):
                logger.info("[RAG] Agent successfully handled query with verified data")
                perf = agent_result.get("perf") or {}
                if not isinstance(perf, dict):
                    perf = {}
                planner_mode = agent_result.get("planner_mode") or "verified_agent"
                planner_cache_hit = bool(agent_result.get("planner_cache_hit", False))
                tool_execution_mode = (
                    agent_result.get("tool_execution_mode")
                    or perf.get("tool_execution_mode")
                    or "unknown"
                )
                if isinstance(perf, dict):
                    perf = {
                        **perf,
                        "planner_mode": perf.get("planner_mode") or planner_mode,
                        "planner_cache_hit": bool(
                            perf.get("planner_cache_hit", planner_cache_hit)
                        ),
                        "tool_execution_mode": tool_execution_mode,
                    }
                return {
                    "answer": agent_result["answer"],
                    "citations": [],  # 에이전트는 DB 직접 조회하므로 citations 불필요
                    "intent": intent,
                    "retrieved": agent_result.get("tool_results", []),
                    "strategy": "verified_agent",
                    "verified": True,
                    "tool_calls": agent_result.get("tool_calls", []),
                    "tool_results": agent_result.get("tool_results", []),
                    "data_sources": agent_result.get("data_sources", []),
                    "visualizations": agent_result.get("visualizations", []),
                    "planner_mode": planner_mode,
                    "planner_cache_hit": planner_cache_hit,
                    "tool_execution_mode": tool_execution_mode,
                    "fallback_triggered": bool(
                        agent_result.get("fallback_triggered", False)
                    ),
                    "fallback_answer_used": bool(
                        agent_result.get("fallback_answer_used", False)
                    ),
                    "grounding_mode": agent_result.get("grounding_mode"),
                    "source_tier": agent_result.get("source_tier"),
                    "answer_sources": agent_result.get("answer_sources", []),
                    "as_of_date": agent_result.get("as_of_date"),
                    "fallback_reason": agent_result.get("fallback_reason"),
                    "perf": perf,
                }
            else:
                logger.warning(
                    "[RAG] Agent failed or returned unverified data error_present=%s",
                    bool(agent_result.get("error")),
                )
                return None  # 폴백 신호

        except Exception as e:
            logger.error("[RAG] Agent processing error error_type=%s", type(e).__name__)
            return None  # 폴백 신호

    async def _handle_general_conversation(self, query: str) -> Dict[str, Any]:
        """
        일반 대화를 처리합니다.
        """
        logger.info("[RAG] Handling general conversation query_chars=%d", len(query))

        # 야구 지식 관련 질문 처리
        knowledge_responses = {
            "ops": "OPS는 출루율(OBP)과 장타율(SLG)을 더한 값입니다.\n- 계산법: OPS = 출루율 + 장타율\n- 좋은 OPS: 0.800 이상\n- 뛰어난 OPS: 0.900 이상\n- 최고 수준 OPS: 1.000 이상\n\nOPS는 타자의 종합적인 공격력을 나타내는 대표적인 지표입니다.",
            "wrc+": "wRC+는 가중출루율을 기반으로 한 공격력 지표입니다.\n- 100이 평균 (리그 평균 대비 100%)\n- 120이면 리그 평균보다 20% 우수\n- 80이면 리그 평균보다 20% 부족\n\nwRC+는 볼파크와 리그 환경을 보정한 정확한 공격력 지표입니다.",
            "war": "WAR(Wins Above Replacement)는 대체 선수 대비 승수 기여도입니다.\n- WAR 2: 평균 주전급\n- WAR 5: 올스타급\n- WAR 8+: MVP급\n\nWAR은 선수의 종합적인 가치를 하나의 숫자로 나타내는 가장 포괄적인 지표입니다.",
            "era": "ERA(자책점평균)는 투수가 9이닝당 내주는 자책점 수입니다.\n- 계산법: (자책점 × 9) ÷ 투구이닝\n- 좋은 ERA: 4.00 미만\n- 뛰어난 ERA: 3.00 미만\n- 최고 수준 ERA: 2.50 미만",
            "whip": "WHIP는 투수가 이닝당 내주는 안타와 볼넷의 합계입니다.\n- 계산법: (피안타 + 볼넷) ÷ 투구이닝\n- 좋은 WHIP: 1.30 미만\n- 뛰어난 WHIP: 1.20 미만\n- 최고 수준 WHIP: 1.10 미만",
        }

        # 간단한 대화 응답 패턴
        conversation_responses = {
            "안녕": "안녕하세요! 저는 KBO 리그 데이터 분석가 BEGA입니다. KBO 야구 통계에 대해 궁금한 것이 있으시면 언제든 물어보세요!",
            "누구": "저는 KBO 리그 전문 데이터 분석가 'BEGA'입니다. 한국 프로야구의 각종 통계와 기록을 정확하게 분석해드립니다.",
            "좋아": "네, 저는 야구를 정말 좋아합니다! 특히 KBO 리그의 흥미진진한 경기와 선수들의 기록을 분석하는 것이 제 전문 분야입니다.",
            "응원": "저는 모든 KBO 팀을 공정하게 분석합니다! 어떤 팀을 응원하시든 정확하고 객관적인 데이터를 제공해드릴게요.",
            "날씨": "죄송하지만 날씨 정보는 제공하지 않습니다. 저는 KBO 야구 통계 전문 분석가입니다. 야구 관련 질문이 있으시면 언제든 물어보세요!",
            "도움": "저는 다음과 같은 도움을 드릴 수 있습니다:\n- 선수 개인 통계 조회\n- 팀별 순위 및 기록 분석\n- 야구 지표 설명\n- KBO 리그 역사적 기록 비교\n\n궁금한 야구 통계가 있으시면 언제든 말씀해주세요!",
            "기능": "제 주요 기능은 다음과 같습니다:\n1. 선수 개인 성적 분석 (타율, 홈런, ERA 등)\n2. 팀 순위 및 리더보드 조회\n3. 고급 야구 지표 계산 및 설명\n4. 시즌별, 연도별 기록 비교\n\n구체적인 야구 통계 질문을 해보세요!",
        }

        query_lower = query.lower()

        # 야구 지식 질문 먼저 확인 (우선순위 높음)
        for keyword, response in knowledge_responses.items():
            if keyword in query_lower:
                return {
                    "answer": response,
                    "citations": [],
                    "intent": "knowledge_explanation",
                    "retrieved": [],
                    "strategy": "knowledge_handler",
                    "verified": True,
                }

        # 일반 대화 키워드 확인
        for keyword, response in conversation_responses.items():
            if keyword in query_lower:
                return {
                    "answer": response,
                    "citations": [],
                    "intent": "general_conversation",
                    "retrieved": [],
                    "strategy": "conversation_handler",
                    "verified": True,
                }

        # 기본 응답 (아무 키워드도 매칭되지 않을 때만)
        logger.info(
            "[RAG] _handle_general_conversation fallback query_chars=%d", len(query)
        )
        default_response = """안녕하세요! 저는 KBO 리그 데이터 분석가 'BEGA'입니다.

KBO 야구와 관련된 다음과 같은 질문들을 도와드릴 수 있습니다:
- "2025년 김도영 타율은?"
- "홈런왕 TOP 5는?"
- "LG 트윈스 주요 선수는?"
- "OPS가 뭐야?"

야구 통계에 대해 궁금한 것이 있으시면 언제든 물어보세요!"""

        return {
            "answer": default_response,
            "citations": [],
            "intent": "general_conversation",
            "retrieved": [],
            "strategy": "conversation_handler",
            "verified": True,
        }

    @_observe_rag_total_stream
    async def run_stream(
        self,
        query: str,
        *,
        intent: str = "freeform",
        filters: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        RAG 파이프라인을 스트리밍 모드로 실행합니다.

        Returns:
            각 단계별 진행 상황 및 최종 답변 조각을 포함하는 비동기 제너레이터
        """
        # 1. 전처리 및 검색 (run 메소드의 로직과 동일하게 진행하되 결과만 다르게 구성)
        query = full_normalize(query)
        logger.info("[RAG] Processing query (stream) query_chars=%d", len(query))
        entity_filter = extract_entities_from_query(query)
        if entity_filter.invalid_season_year is not None:
            answer = build_invalid_season_year_message(
                entity_filter.invalid_season_year
            )
            yield {
                "type": "metadata",
                "data": {
                    "intent": "season_year_clarification",
                    "strategy": "invalid_explicit_season_year",
                    "fallback_reason": "invalid_explicit_season_year",
                    "verified": False,
                    "entity_filter": {
                        "season_year": None,
                        "invalid_season_year": entity_filter.invalid_season_year,
                    },
                },
            }
            yield {"type": "answer_chunk", "content": answer}
            return

        retrieval_state = _new_retrieval_state()
        static_kbo_result = await self._build_operator_or_static_kbo_result(query)
        if static_kbo_result is not None:
            logger.info(
                "[RAG] Static KBO FAQ fast-path (stream) query_chars=%d", len(query)
            )
            yield {
                "type": "metadata",
                "data": {
                    key: value
                    for key, value in static_kbo_result.items()
                    if key != "answer"
                },
            }
            yield {
                "type": "answer_chunk",
                "content": static_kbo_result["answer"],
            }
            return

        if intent == "freeform":
            from ..ml.intent_router import predict_intent

            intent = predict_intent(query)
            logger.info(f"[RAG] Predicted intent: {intent}")

        _entity_extract_start = _rag_perf_counter()
        search_strategy = enhance_search_strategy(query)
        try:
            AI_RAG_STAGE_DURATION_SECONDS.labels(stage="entity_extract").observe(
                _rag_perf_counter() - _entity_extract_start
            )
        except Exception:  # noqa: BLE001
            pass
        entity_filter = search_strategy["entity_filter"]
        extracted_filters = search_strategy["db_filters"]

        is_game_query = self._is_game_query(query)
        is_game_flow_narrative = self._is_game_flow_narrative_query(query)
        is_regulation = self._is_regulation_query(query)
        force_agent_fast_path = self._should_force_agent_fast_path(query, entity_filter)

        if is_regulation and intent == "freeform":
            intent = "explanatory"

        # 메타데이터 이벤트 우선 발송
        yield {
            "type": "metadata",
            "data": {
                "intent": intent,
                "entity_filter": {
                    "season_year": entity_filter.season_year,
                    "team_id": entity_filter.team_id,
                    "player_name": entity_filter.player_name,
                    "stat_type": entity_filter.stat_type,
                    "position_type": entity_filter.position_type,
                },
            },
        }

        # 에이전트 우선 처리 로직 (스트리밍 지원하는 경우)
        # is_statistical 제외: 통계 게임 쿼리도 BaseballStatisticsAgent 경로를 사용
        if force_agent_fast_path or (
            not is_regulation and is_game_query and not is_game_flow_narrative
        ):
            # 경기 데이터 질문은 에이전트 스트리밍 시도
            # process_query_stream is on BaseballStatisticsAgent (self.baseball_agent),
            # not on BaseballAgentRuntime — use the correct reference and establish
            # request_context so DB resources resolve inside the agent.
            if hasattr(self.baseball_agent, "process_query_stream"):
                logger.info(
                    "[RAG] Agent fast-path query detected, trying agent stream first"
                )
                try:
                    async with self._checkout_conn() as conn, self._checkout_baseball_conn() as baseball_conn:
                        with self.agent_runtime.request_context(
                            conn, baseball_connection=baseball_conn
                        ):
                            async for event in self.baseball_agent.process_query_stream(
                                query,
                                context={
                                    "filters": filters,
                                    "history": history,
                                    "request_mode": "stream",
                                    "persona": "chat",
                                },
                            ):
                                yield event
                    return
                except Exception as e:
                    logger.error(
                        "[RAG] Agent stream error error_type=%s", type(e).__name__
                    )

        # 기존 RAG 방식으로 진행
        final_filters = {**extracted_filters, **(filters or {})}
        if is_game_query or entity_filter.game_date:
            final_filters.pop("team_id", None)
        if is_game_flow_narrative:
            final_filters["source_table"] = "game_flow_summary"

        year = (
            final_filters.get("season_year")
            or entity_filter.season_year
            or _resolve_default_season_year(self.settings)
        )

        search_limit = self.settings.default_search_limit
        if is_regulation:
            search_limit = max(search_limit, 20)
            logger.info(
                f"[RAG] Regulation query (stream): increasing search_limit to {search_limit}"
            )

        # 문서 검색 (규정 쿼리는 규정/일반 검색을 병렬 실행 후 병합)
        if is_regulation:
            reg_filters = {
                **final_filters,
                "source_table_in": list(_REGULATION_SOURCES),
            }
            _reg_result, _general_result = await asyncio.gather(
                self.retrieve(
                    query,
                    filters=reg_filters,
                    entity_filter=entity_filter,
                    limit=20,
                    retrieval_state=retrieval_state,
                ),
                self.retrieve(
                    query,
                    filters=final_filters,
                    entity_filter=entity_filter,
                    limit=search_limit,
                    retrieval_state=retrieval_state,
                ),
                return_exceptions=True,
            )
            reg_docs = _reg_result if not isinstance(_reg_result, BaseException) else []
            general_docs = (
                _general_result
                if not isinstance(_general_result, BaseException)
                else []
            )
            if len(reg_docs) >= 8:
                docs = reg_docs
            else:
                seen = {d["id"] for d in reg_docs}
                docs = reg_docs + [d for d in general_docs if d["id"] not in seen]
            logger.info(
                f"[RAG] Regulation parallel retrieval (stream): {len(docs)} docs (reg_docs={len(reg_docs)})"
            )
        else:
            docs = await self.retrieve(
                query,
                filters=final_filters,
                entity_filter=entity_filter,
                limit=search_limit,
                retrieval_state=retrieval_state,
            )

        # 검색 결과가 없으면 폴백 시도
        if not docs and final_filters:
            fallback_filters = dict(final_filters)
            if "source_table" in fallback_filters:
                fallback_filters.pop("source_table")
                docs = await self.retrieve(
                    query,
                    filters=fallback_filters,
                    limit=search_limit,
                    retrieval_state=retrieval_state,
                )

        docs = await self._guard_and_rerank(
            query,
            docs,
            final_filters=final_filters,
            intent=intent,
            is_regulation=is_regulation,
            retrieval_state=retrieval_state,
        )

        docs = _sort_docs_for_context(
            docs,
            is_regulation=is_regulation,
            query=query,
        )

        # 규정 쿼리: LLM에 전달 전 비규정 청크 제거로 환각 억제
        if is_regulation and docs:
            regulation_sources = _REGULATION_SOURCES
            filtered = [d for d in docs if d.get("source_table") in regulation_sources]
            if filtered:
                docs = filtered[:8]

        # --- DB 연결 장애 스트림 폴백 ---
        # run()과 동일한 Baseball Data Policy 적용: DB 장애 시 LLM 스트림을 생성하지 않는다.
        if retrieval_state.get("db_error") is not None and not docs:
            logger.warning(
                "[RAG] DB was unavailable during stream retrieval error_type=%s",
                type(retrieval_state.get("db_error")).__name__,
            )
            answer = (
                DB_UNAVAILABLE_PREFIX
                + "\n\n현재 KBO 통계 데이터베이스에 접속할 수 없어 답변을 제공할 수 없습니다. "
                "잠시 후 다시 시도해 주세요."
            )
            yield {"type": "answer_chunk", "content": answer}
            yield {
                "type": "metadata",
                "data": {"strategy": "db_unavailable", "citations": []},
            }
            return
        # --- DB 연결 장애 스트림 폴백 끝 ---

        _format_start = _rag_perf_counter()
        processed_data = await self._process_and_enrich_docs(docs, year)
        formatted_context = self.context_formatter.format_context(
            processed_data, intent, query, entity_filter, year
        )

        if not docs:
            formatted_context = self.context_formatter.format_zero_hit_guidance(
                query, entity_filter, year, final_filters
            )
        try:
            AI_RAG_STAGE_DURATION_SECONDS.labels(stage="format").observe(
                _rag_perf_counter() - _format_start
            )
        except Exception:  # noqa: BLE001
            pass

        history_block = _history_context_block(history)
        if history_block:
            formatted_context = history_block + "\n\n" + formatted_context

        prompt = FOLLOWUP_PROMPT.format(question=query, context=formatted_context)

        messages = [
            {
                "role": "system",
                "content": (
                    "당신은 KBO 리그 야구 전문가 'BEGA'입니다. "
                    "반드시 주어진 검색 컨텍스트만 근거로 답하십시오. "
                    "컨텍스트에 없는 내용을 추론하거나 생성하지 마십시오. "
                    "2026년 규정 변화(외국인 4명, 아시아 쿼터, 11회 연장, 수비 시프트 등)가 "
                    "컨텍스트에 있으면 그것을 최신 공식 정보로 간주하여 상세히 답하십시오. "
                    "정보가 없으면 '컨텍스트에서 확인되지 않습니다'라고만 답하십시오."
                ),
            }
        ]
        messages.extend(_history_for_messages(history))
        messages.append({"role": "user", "content": prompt})

        # 스트리밍 답변 생성
        streamed_parts: List[str] = []
        async for chunk in self._generate_stream(messages):
            streamed_parts.append(chunk)
            yield {
                "type": "answer_chunk",
                "content": chunk,
            }
        # claim ↔ rag_chunks id provenance for the streamed answer.
        yield {
            "type": "metadata",
            "data": {
                "intent": intent,
                "claim_grounding": build_runtime_grounding(
                    "".join(streamed_parts), docs
                ),
                "llm_attribution": _attribution_dict(),
            },
        }

    @_observe_rag_total
    async def run(
        self,
        query: str,
        *,
        intent: str = "freeform",
        filters: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        # 1. Enhanced Entity Extraction and Search Strategy
        query = full_normalize(query)  # 특수문자 제거, 한영 정규화, 공백 정리
        logger.info("[RAG] Processing query query_chars=%d", len(query))
        entity_filter = extract_entities_from_query(query)
        if entity_filter.invalid_season_year is not None:
            return _build_invalid_season_year_result(entity_filter.invalid_season_year)

        retrieval_state = _new_retrieval_state()
        static_kbo_result = await self._build_operator_or_static_kbo_result(query)
        if static_kbo_result is not None:
            logger.info("[RAG] Static KBO FAQ fast-path query_chars=%d", len(query))
            return static_kbo_result

        # 의도가 지정되지 않았거나 freeform이면 예측 시도
        if intent == "freeform":
            from ..ml.intent_router import predict_intent

            intent = predict_intent(query)
            logger.info(f"[RAG] Predicted intent: {intent}")

        # Extract entities and enhance search strategy
        _entity_extract_start = _rag_perf_counter()
        search_strategy = enhance_search_strategy(query)
        try:
            AI_RAG_STAGE_DURATION_SECONDS.labels(stage="entity_extract").observe(
                _rag_perf_counter() - _entity_extract_start
            )
        except Exception:  # noqa: BLE001
            pass
        entity_filter = search_strategy["entity_filter"]
        extracted_filters = search_strategy["db_filters"]
        raw_search_limit = search_strategy.get("search_limit")
        if raw_search_limit in (None, ""):
            search_limit = self.settings.default_search_limit
        else:
            search_limit = max(1, int(raw_search_limit))

        # 2. 통계/규정/게임 질문 여부 판별 (검색 전략에 영향)
        is_statistical = self._is_statistical_query(query, entity_filter)
        is_regulation = self._is_regulation_query(query)
        is_game_query = self._is_game_query(query)
        is_game_flow_narrative = self._is_game_flow_narrative_query(query)
        force_agent_fast_path = self._should_force_agent_fast_path(query, entity_filter)
        agent_fast_path_enabled = bool(getattr(self, "_agent_fast_path_enabled", False))
        if is_game_flow_narrative:
            force_agent_fast_path = False

        # 규정 질문이면 검색 제한을 늘려 관련 상세 조항들이 더 많이 포함되도록 함
        if is_regulation:
            search_limit = max(search_limit, 20)
            logger.info(
                f"[RAG] Regulation query: increasing search_limit to {search_limit}"
            )

        # 규정 질문이면 의도를 explanatory로 강화
        if is_regulation and intent == "freeform":
            intent = "explanatory"

        logger.info(
            f"[RAG] Path decision: is_statistical={is_statistical}, is_regulation={is_regulation}, is_game_query={is_game_query}, intent={intent}"
        )

        if force_agent_fast_path and agent_fast_path_enabled:
            logger.info(
                "[RAG] Dedicated DB fast-path query detected, trying agent first"
            )
            agent_result = await self._try_agent_first(
                query, intent=intent, filters=filters, history=history
            )
            if agent_result is not None:
                return agent_result
            logger.info("[RAG] Dedicated DB fast-path failed, falling back to RAG")

        if is_statistical:
            logger.info(
                "[RAG] Statistical query detected, using traditional RAG directly"
            )
            # 통계 질문이면 바로 RAG로 처리 (에이전트 건너뛰기)
            pass  # 6단계로 진행

        # 3. 일반 대화인지 확인
        elif self._is_general_conversation(query):
            logger.info("[RAG] General conversation detected")
            return await self._handle_general_conversation(query)

        # 4. 규정 질문인지 확인
        elif is_regulation:
            logger.info(
                "[RAG] Regulation query detected, using traditional RAG directly"
            )
            # 에이전트 대신 RAG를 직접 사용하여 벡터 검색 성능을 활용
            pass  # 6단계로 진행

        # 5. 경기 데이터 질문인지 확인
        elif is_game_query:
            if is_game_flow_narrative:
                logger.info(
                    "[RAG] Narrative game-flow query detected, skipping agent-first"
                )
            elif agent_fast_path_enabled:
                logger.info("[RAG] Game query detected, trying agent first")
                agent_result = await self._try_agent_first(
                    query, intent=intent, filters=filters, history=history
                )
                if agent_result is not None:
                    return agent_result
                else:
                    logger.info(
                        "[RAG] Game agent failed, falling back to traditional RAG"
                    )
            else:
                logger.info("[RAG] Game agent fast-path disabled, using RAG")

        # 6. 기존 RAG 방식으로 폴백 또는 일반 질문 처리

        # Merge user-provided filters with extracted filters
        # User-provided filters take precedence
        final_filters = {**extracted_filters, **(filters or {})}
        if is_game_query or entity_filter.game_date:
            final_filters.pop("team_id", None)
        if is_game_flow_narrative:
            final_filters["source_table"] = "game_flow_summary"

        # Determine year for analysis
        year = (
            final_filters.get("season_year")
            or entity_filter.season_year
            or _resolve_default_season_year(self.settings)
        )
        logger.info(f"[RAG] Analysis year: {year}")
        logger.info(
            "[RAG] Final filters prepared filter_keys=%s", sorted(final_filters)
        )

        # 2. Intelligent Multi-Strategy Retrieval
        docs = []
        actual_filters: Dict[str, Any] = dict(final_filters)
        fallback_used = False
        fallback_stage = "none"
        retrieval_started_at = _rag_perf_counter()

        _sig_retrieve = inspect.signature(self.retrieve).parameters
        _sig_multi_query = inspect.signature(self.retrieve_with_multi_query).parameters

        async def _run_retrieve(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            if "retrieval_state" in _sig_retrieve:
                kwargs["retrieval_state"] = retrieval_state
            if "intent" in _sig_retrieve:
                kwargs.setdefault("intent", intent)
            return await self.retrieve(*args, **kwargs)

        async def _run_multi_query(*args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
            if "retrieval_state" in _sig_multi_query:
                kwargs["retrieval_state"] = retrieval_state
            if "intent" in _sig_multi_query:
                kwargs.setdefault("intent", intent)
            return await self.retrieve_with_multi_query(*args, **kwargs)

        if is_regulation:
            # 규정 쿼리: 규정 소스 필터와 일반 필터를 병렬로 검색 후 병합
            reg_filters = {
                **final_filters,
                "source_table_in": list(_REGULATION_SOURCES),
            }
            _reg_result, _general_result = await asyncio.gather(
                _run_retrieve(
                    query,
                    filters=reg_filters,
                    entity_filter=entity_filter,
                    limit=search_limit,
                ),
                _run_retrieve(
                    query,
                    filters=final_filters,
                    entity_filter=entity_filter,
                    limit=search_limit,
                ),
                return_exceptions=True,
            )
            reg_docs = _reg_result if not isinstance(_reg_result, BaseException) else []
            general_docs = (
                _general_result
                if not isinstance(_general_result, BaseException)
                else []
            )
            if len(reg_docs) >= 5:
                docs = reg_docs
            else:
                seen = {d["id"] for d in reg_docs}
                docs = reg_docs + [d for d in general_docs if d["id"] not in seen]
            actual_filters = reg_filters
            logger.info("[RAG] Regulation parallel retrieval (run): %d docs", len(docs))

        elif search_strategy["is_ranking_query"]:
            logger.info("[RAG] Ranking query detected - using multi-query retrieval")

            # For ranking queries, use multi-query retrieval for better coverage
            if not entity_filter.position_type:
                # 투수와 타자 멀티쿼리를 병렬 실행 (풀 모드에서는 DB 호출도 병렬)
                pitcher_filters = dict(final_filters)
                pitcher_filters["source_table"] = "player_season_pitching"
                batter_filters = dict(final_filters)
                batter_filters["source_table"] = "player_season_batting"

                _results = await asyncio.gather(
                    _run_multi_query(
                        query,
                        entity_filter,
                        filters=pitcher_filters,
                        limit=search_limit,
                    ),
                    _run_multi_query(
                        query,
                        entity_filter,
                        filters=batter_filters,
                        limit=search_limit,
                    ),
                    return_exceptions=True,
                )
                actual_filters = {"branch_filters": [pitcher_filters, batter_filters]}
                docs_pitchers = (
                    _results[0] if not isinstance(_results[0], BaseException) else []
                )
                docs_batters = (
                    _results[1] if not isinstance(_results[1], BaseException) else []
                )
                if isinstance(_results[0], BaseException):
                    logger.warning(
                        "[RAG] Pitcher multi-query failed error_type=%s",
                        type(_results[0]).__name__,
                    )
                if isinstance(_results[1], BaseException):
                    logger.warning(
                        "[RAG] Batter multi-query failed error_type=%s",
                        type(_results[1]).__name__,
                    )

                docs = docs_pitchers + docs_batters
                logger.info(
                    f"[RAG] Multi-query ranking search: {len(docs_pitchers)} pitchers + {len(docs_batters)} batters"
                )
            else:
                # Position-specific multi-query search
                docs = await _run_multi_query(
                    query,
                    entity_filter,
                    filters=final_filters,
                    limit=search_limit,
                )
                actual_filters = dict(final_filters)

        elif (not is_game_flow_narrative) and self._should_use_single_query_retrieval(
            query=query,
            search_strategy=search_strategy,
            entity_filter=entity_filter,
            final_filters=final_filters,
        ):
            single_query_filters = dict(final_filters)
            if entity_filter.player_name:
                logger.info(
                    "[RAG] Player-specific strict-entity query detected (single-query retrieval)"
                )
                single_query_filters.pop("source_table", None)
            elif single_query_filters.get("source_table"):
                logger.info(
                    "[RAG] Source-table constrained strict query: %s (single-query retrieval)",
                    single_query_filters.get("source_table"),
                )
            else:
                logger.info(
                    "[RAG] Team/entity strict query detected - using single-query retrieval"
                )
            docs = await _run_retrieve(
                query,
                filters=single_query_filters,
                entity_filter=entity_filter,
                limit=search_limit,
            )
            actual_filters = dict(single_query_filters)

        else:
            logger.info("[RAG] General search strategy with multi-query")
            # Use multi-query for general searches to improve coverage
            docs = await _run_multi_query(
                query,
                entity_filter,
                filters=final_filters,
                limit=search_limit,
            )
            actual_filters = dict(final_filters)

        # 3. Fallback Strategy
        if not docs and final_filters:
            logger.info("[RAG] No results with filters, attempting fallback search")
            # Remove restrictive filters one by one
            fallback_filters = dict(final_filters)

            # Try removing source_table first
            if "source_table" in fallback_filters:
                fallback_filters.pop("source_table")
                docs = await _run_retrieve(
                    query,
                    filters=fallback_filters,
                    limit=max(
                        search_limit,
                        int(self.settings.retrieval_fallback_limit_relaxed),
                    ),
                    use_hyde=False,
                )
                actual_filters = dict(fallback_filters)
                fallback_used = True
                fallback_stage = "without_source_table"
                logger.info(f"[RAG] Fallback without source_table: {len(docs)} docs")

            # If still no results, try without team filter — only for queries
            # that are not about a specific team (core entity guard).
            if (
                not docs
                and "team_id" in fallback_filters
                and "team_id"
                not in protected_filter_keys(
                    final_filters,
                    intent=intent,
                    is_regulation=is_regulation,
                )
            ):
                fallback_filters.pop("team_id")
                docs = await _run_retrieve(
                    query,
                    filters=fallback_filters,
                    limit=max(
                        search_limit,
                        int(self.settings.retrieval_fallback_limit_relaxed),
                    ),
                    use_hyde=False,
                )
                actual_filters = dict(fallback_filters)
                fallback_used = True
                fallback_stage = "without_team_id"
                logger.info(f"[RAG] Fallback without team filter: {len(docs)} docs")

            # Final fallback: only keep year and league filters
            if not docs:
                minimal_filters = {
                    key: final_filters[key]
                    for key in protected_filter_keys(
                        final_filters,
                        intent=intent,
                        is_regulation=is_regulation,
                    )
                }
                if "season_year" in final_filters:
                    minimal_filters["season_year"] = final_filters["season_year"]
                if "meta.league" in final_filters:
                    minimal_filters["meta.league"] = final_filters["meta.league"]
                docs = await _run_retrieve(
                    query,
                    filters=minimal_filters,
                    limit=max(
                        search_limit,
                        int(self.settings.retrieval_fallback_limit_minimal),
                    ),
                    use_hyde=False,
                )
                actual_filters = dict(minimal_filters)
                fallback_used = True
                fallback_stage = "minimal"
                logger.info(f"[RAG] Minimal fallback: {len(docs)} docs")

        logger.info(f"[RAG] Final retrieval result: {len(docs)} documents")

        # 규정 쿼리 top-up: 일반 검색 경로를 탄 경우에만 필요 (병렬 경로는 이미 처리됨)
        # is_regulation=True 인 경우 위의 병렬 블록에서 이미 처리되었으므로 스킵
        pass

        # --- DB 연결 장애 폴백 ---
        # docs가 있으면 일부 검색이 성공한 것이므로 에러가 있어도 폴백하지 않음
        if retrieval_state.get("db_error") is not None and not docs:
            logger.warning(
                "[RAG] DB was unavailable during retrieval error_type=%s",
                type(retrieval_state.get("db_error")).__name__,
            )
            db_unavailable_context = _build_db_unavailable_context(
                query, entity_filter, year
            )
            history_block = _history_context_block(history)
            if history_block:
                db_unavailable_context = history_block + "\n\n" + db_unavailable_context
            prompt = FOLLOWUP_PROMPT.format(
                question=query, context=db_unavailable_context
            )
            db_unavailable_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            db_unavailable_messages.extend(_history_for_messages(history))
            db_unavailable_messages.append({"role": "user", "content": prompt})
            answer = await self._generate(db_unavailable_messages)
            answer = _ensure_answer_prefix(answer, DB_UNAVAILABLE_PREFIX)
            asyncio.create_task(
                self._record_retrieval_event(
                    query=query,
                    intent=intent,
                    final_filters=final_filters,
                    docs=[],
                    retrieval_started_at=retrieval_started_at,
                    success=False,
                    error_type="db_unavailable",
                    original_filters=final_filters,
                    actual_filters=actual_filters,
                    fallback_used=fallback_used,
                    fallback_stage=fallback_stage,
                )
            )
            return {
                "answer": answer,
                "citations": [],
                "intent": intent,
                "retrieved": [],
                "strategy": "llm_knowledge_db_unavailable",
                "entity_filter": {
                    "season_year": entity_filter.season_year,
                    "team_id": entity_filter.team_id,
                    "player_name": entity_filter.player_name,
                    "stat_type": entity_filter.stat_type,
                    "position_type": entity_filter.position_type,
                },
            }
        # --- DB 연결 장애 폴백 끝 ---

        if retrieval_state.get("embedding_error") is not None and not docs:
            logger.warning(
                "[RAG] Query embedding failed during retrieval; using limited fallback error_type=%s",
                type(retrieval_state.get("embedding_error")).__name__,
            )
            embedding_failed_context = _build_embedding_failed_context(
                query, entity_filter, year
            )
            history_block = _history_context_block(history)
            if history_block:
                embedding_failed_context = (
                    history_block + "\n\n" + embedding_failed_context
                )
            prompt = FOLLOWUP_PROMPT.format(
                question=query, context=embedding_failed_context
            )
            embedding_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            embedding_messages.extend(_history_for_messages(history))
            embedding_messages.append({"role": "user", "content": prompt})
            answer = await self._generate(embedding_messages)
            answer = _ensure_answer_prefix(answer, EMBEDDING_FAILED_PREFIX)
            asyncio.create_task(
                self._record_retrieval_event(
                    query=query,
                    intent=intent,
                    final_filters=final_filters,
                    docs=[],
                    retrieval_started_at=retrieval_started_at,
                    success=False,
                    error_type="embedding_failed",
                    original_filters=final_filters,
                    actual_filters=actual_filters,
                    fallback_used=fallback_used,
                    fallback_stage=fallback_stage,
                )
            )
            return {
                "answer": answer,
                "citations": [],
                "intent": intent,
                "retrieved": [],
                "strategy": "llm_knowledge_embedding_failed",
                "entity_filter": {
                    "season_year": entity_filter.season_year,
                    "team_id": entity_filter.team_id,
                    "player_name": entity_filter.player_name,
                    "stat_type": entity_filter.stat_type,
                    "position_type": entity_filter.position_type,
                },
            }

        docs = await self._guard_and_rerank(
            query,
            docs,
            final_filters=final_filters,
            intent=intent,
            is_regulation=is_regulation,
            retrieval_state=retrieval_state,
        )
        retrieved_docs = list(docs)
        asyncio.create_task(
            self._record_retrieval_event(
                query=query,
                intent=intent,
                final_filters=final_filters,
                docs=retrieved_docs,
                selected_docs=docs,
                retrieval_started_at=retrieval_started_at,
                success=bool(retrieved_docs),
                error_type=(
                    None
                    if retrieved_docs
                    else retrieval_state.get("error_type") or "zero_hit"
                ),
                original_filters=final_filters,
                actual_filters=actual_filters,
                fallback_used=fallback_used,
                fallback_stage=fallback_stage,
                quality_info=retrieval_state.get("retrieval_quality"),
            )
        )

        docs = _sort_docs_for_context(
            docs,
            is_regulation=is_regulation,
            query=query,
        )

        # 규정 쿼리: LLM에 전달 전 비규정 청크 제거로 환각 억제
        if is_regulation and docs:
            regulation_sources = _REGULATION_SOURCES
            filtered = [d for d in docs if d.get("source_table") in regulation_sources]
            if filtered:
                docs = filtered[:8]

        # 2. 데이터 처리 및 보강
        _format_start = _rag_perf_counter()
        processed_data = await self._process_and_enrich_docs(docs, year)

        # 3. 의도별 컨텍스트 생성 (새로운 컨텍스트 포맷터 사용)
        formatted_context = self.context_formatter.format_context(
            processed_data, intent, query, entity_filter, year
        )

        # Zero-hit 오버라이드: 모든 폴백 후에도 문서가 없으면 풍부한 가이드 컨텍스트 사용
        if not docs:
            logger.info(
                "[RAG] Zero documents after all fallbacks — using zero-hit guidance context"
            )
            formatted_context = self.context_formatter.format_zero_hit_guidance(
                query, entity_filter, year, final_filters
            )
        try:
            AI_RAG_STAGE_DURATION_SECONDS.labels(stage="format").observe(
                _rag_perf_counter() - _format_start
            )
        except Exception:  # noqa: BLE001
            pass

        # 대화 기록 컨텍스트 추가
        history_block = _history_context_block(history)
        if history_block:
            formatted_context = history_block + "\n\n" + formatted_context

        # 4. LLM 프롬프트 구성
        prompt = FOLLOWUP_PROMPT.format(question=query, context=formatted_context)

        # DEBUG: 컨텍스트 로깅
        logger.info(
            "[RAG_DEBUG] Prompt inputs prepared query_chars=%d context_chars=%d history_attached=%s",
            len(query),
            len(formatted_context),
            bool(history_block),
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "당신은 KBO 리그 야구 전문가 'BEGA'입니다. "
                    "반드시 주어진 검색 컨텍스트만 근거로 답하십시오. "
                    "컨텍스트에 없는 내용을 추론하거나 생성하지 마십시오. "
                    "2026년 규정 변화(외국인 4명, 아시아 쿼터, 11회 연장, 수비 시프트 등)가 "
                    "컨텍스트에 있으면 그것을 최신 공식 정보로 간주하여 상세히 답하십시오. "
                    "정보가 없으면 '컨텍스트에서 확인되지 않습니다'라고만 답하십시오."
                ),
            }
        ]
        messages.extend(_history_for_messages(history))
        messages.append({"role": "user", "content": prompt})

        # 5. LLM을 호출하여 답변 생성
        answer = await self._generate(messages)
        if not docs:
            answer = _ensure_zero_hit_answer_prefix(answer)

        # 6. 최종 결과 구성
        return {
            "answer": answer,
            "citations": _build_citations(docs),
            "claim_grounding": build_runtime_grounding(answer, docs),
            "llm_attribution": _attribution_dict(),
            "intent": intent,
            "retrieved": docs,
            "strategy": "rag_v3_enhanced",  # 업데이트된 버전 명시
            "entity_filter": {
                "season_year": entity_filter.season_year,
                "team_id": entity_filter.team_id,
                "player_name": entity_filter.player_name,
                "stat_type": entity_filter.stat_type,
                "position_type": entity_filter.position_type,
            },
        }

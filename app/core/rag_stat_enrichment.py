"""RAG 통계 문서 스코어링·분류·히스토리 및 폴백 컨텍스트 헬퍼 모듈."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import kbo_metrics
from .rag_postprocess import TEAM_MAP

logger = logging.getLogger(__name__)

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


def _meta_cache_key(meta: Dict[str, Any]) -> str:
    try:
        return json.dumps(
            meta, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str
        )
    except (TypeError, ValueError):
        return str(meta)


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


def score_stat_doc(
    source_table: str,
    meta: Dict[str, Any],
    *,
    metrics_module: Any = kbo_metrics,
    league_context: Any = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """투수/타자 시즌 통계 문서를 표본 필터링 및 랭킹 점수화합니다."""
    if "score" in meta:
        return meta, None

    ctx = (
        league_context if league_context is not None else metrics_module.LeagueContext()
    )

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

        fip_val = metrics_module.fip(hr, bb, hbp, k, ip, ctx) or 99.0
        era_minus_val = metrics_module.era_minus(era, ctx) or 999.0
        fip_minus_val = metrics_module.fip_minus(fip_val, ctx) or 999.0
        kbb_pct = metrics_module.k_minus_bb_pct(k, bb, pa) or -99.0

        score = metrics_module.pitcher_rank_score(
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
            ops_val = metrics_module.ops(
                hits,
                walks,
                hbp,
                ab,
                sf,
                doubles,
                triples,
                home_runs,
            )

        league_ops = (ctx.lg_OBP + ctx.lg_SLG) if ctx.lg_OBP and ctx.lg_SLG else None
        if ops_plus is None and ops_val and league_ops:
            ops_plus = (ops_val / league_ops) * 100
            estimated_metrics.append("OPS+")

        woba_val = metrics_module.woba(
            walks,
            ibb,
            hbp,
            hits,
            doubles,
            triples,
            home_runs,
            ab,
            sf,
            ctx,
        )
        if wrc_plus is None and woba_val is not None and pa > 0:
            wrc_plus = metrics_module.wrc_plus(woba_val, pa, ctx)
            if wrc_plus is not None:
                estimated_metrics.append("wRC+")

        if war is None and woba_val is not None:
            estimated_metrics.append("WAR")
            war = metrics_module.war_batter(
                woba_val,
                pa,
                baserunning_runs=0.0,
                fielding_runs=0.0,
                positional_runs=0.0,
                league_adj_runs=0.0,
                ctx=ctx,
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
                metrics_module.metric_provenance(estimated_metrics, ctx)
                if estimated_metrics
                else None
            ),
        }, None

    return None, None


def process_and_enrich_docs(
    docs: List[Dict[str, Any]],
    year: int,
    *,
    stat_doc_processor: Callable[
        [str, MetaWrapper], Tuple[Optional[Dict[str, Any]], Optional[str]]
    ],
    league_context: Any,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """검색된 문서를 필터링·분류·점수화·정렬해 컨텍스트 딕셔너리를 생성합니다."""
    active_logger = log or logger
    active_logger.info(
        f"[RAG] Processing {len(docs)} retrieved documents for year {year}"
    )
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

        if source_table in {
            "player_season_pitching",
            "player_season_batting",
        }:
            league = meta.get("league", "N/A")
            if source_table == "player_season_pitching":
                active_logger.info(
                    f"[RAG] Found pitcher: {meta.get('player_name')} - IP: {meta.get('innings_pitched')}, League: {league}"
                )

            cache_meta = dict(meta)
            if doc.get("content_hash"):
                cache_meta["content_hash"] = doc.get("content_hash")
            if doc.get("updated_at"):
                cache_meta["updated_at"] = doc.get("updated_at")
            meta_wrapper = MetaWrapper(cache_meta)
            processed, warning = stat_doc_processor(source_table, meta_wrapper)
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

    processed_pitchers.sort(key=lambda p: p["score"])
    processed_batters.sort(key=lambda b: b["score"], reverse=True)

    batter_names = {p["name"] for p in processed_batters}
    pitcher_names = {p["name"] for p in processed_pitchers}
    ambiguous_names = batter_names.intersection(pitcher_names)

    if ambiguous_names:
        for name in ambiguous_names:
            warnings.add(
                f"주의: '{name}'은(는) 투수와 타자 모두 존재합니다. "
                "답변 시 이 모호성을 반드시 언급하고, 가능하다면 포지션(투수/타자)을 명시하여 혼동을 피하세요."
            )

    active_logger.info(f"[RAG] Filtered {filtered_playoff_count} playoff records")
    active_logger.info(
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
        "context": league_context,
    }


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

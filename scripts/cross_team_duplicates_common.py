"""Shared rules for the cross-team duplicate workflow (decide, retire, re-audit).

Depends only on psycopg so the nightly guard can run with requirements-guard.txt.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import psycopg
from psycopg.rows import dict_row

GAME_STATS_TABLES: Dict[str, str] = {
    "player_season_batting": "game_batting_stats",
    "player_season_pitching": "game_pitching_stats",
}
SEASON_TABLES: Tuple[str, ...] = tuple(GAME_STATS_TABLES)

# Keep in sync with kbo_normalize_franchise_code() in migration 012.
# SL (Ssangbangwool) is a separate, dissolved franchise and is deliberately absent.
LEGACY_TO_MODERN_TEAM: Dict[str, str] = {
    "OB": "DB",
    "DO": "DB",
    "HT": "KIA",
    "SK": "SSG",
    "WO": "KH",
    "NX": "KH",
    "KI": "KH",
    "KW": "KH",
    "MBC": "LG",
    "BE": "HH",
    "LOT": "LT",
}

# Everything else on a season row is a statistic whose loss must be detected.
NON_STAT_COLUMNS: Set[str] = {
    "id",
    "player_id",
    "canonical_player_id",
    "season",
    "season_id",
    "league",
    "level",
    "source",
    "team_code",
    "canonical_team_code",
    "franchise_id",
    "created_at",
    "updated_at",
}

# Matches app.core.retrieval_policy: a chunk is retrievable only when both hold.
ACTIVE_CHUNK_SQL = (
    "COALESCE(is_active, true) AND "
    "COALESCE(index_status, 'ACTIVE') IN ('ACTIVE', 'INDEXED')"
)
_PART_SUFFIX_RE = re.compile(r"#part\d+$")
# Fabricated "representative" players such as 타자대표_1983.
_PLACEHOLDER_NAME_RE = re.compile(r"^(?:타자|투수)대표_\d{4}$")
_SOURCE_ROW_ID_RE = re.compile(r"^(?:(?:id=)?\d+|\d+_\d+_[A-Za-z]+_[A-Z_]+)$")


@dataclass(frozen=True)
class SeasonRow:
    row_id: str
    table_name: str
    player_id: Any
    season: int
    league: str
    level: str
    team_code: str
    canonical_team_code: str
    effective_team: str
    franchise_id: Optional[int]
    stats: Dict[str, Any]
    group_size: int = 2

    def chunk_keys(self) -> List[str]:
        return chunk_source_keys(
            self.row_id, self.player_id, self.season, self.team_code, self.league
        )


def norm_code(value: Any) -> str:
    return str(value or "").strip().upper()


def effective_team(canonical_team_code: Any, team_code: Any) -> str:
    """Raw team_code first: canonical_team_code names the wrong club on traded players."""
    return norm_code(team_code) or norm_code(canonical_team_code)


def franchise_code(code: Any) -> str:
    normalized = norm_code(code)
    return LEGACY_TO_MODERN_TEAM.get(normalized, normalized)


def is_same_franchise(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    code = franchise_code(a["effective_team"])
    return bool(code) and code == franchise_code(b["effective_team"])


def chunk_source_keys(
    row_id: Any, player_id: Any, season: Any, team_code: Any, league: Any
) -> List[str]:
    """Every ``rag_chunks.source_row_id`` base that refers to one season row.

    This repo's ingest writes ``id=123``; the crawler's indexer writes
    ``{player_id}_{season}_{team_code}_{league}``, with ``NA`` for a missing team.
    """
    team = norm_code(team_code) or "NA"
    natural = f"{player_id}_{season}_{team}_{norm_code(league)}"
    return [f"id={row_id}", str(row_id), natural]


def strip_part(source_row_id: str) -> str:
    return _PART_SUFFIX_RE.sub("", source_row_id)


def is_known_source_row_id(source_row_id: Any) -> bool:
    return bool(_SOURCE_ROW_ID_RE.match(strip_part(str(source_row_id or ""))))


def is_placeholder_player(name: Any) -> bool:
    return bool(_PLACEHOLDER_NAME_RE.match(str(name or "").strip()))


def fetch_player_names(
    conn: psycopg.Connection, player_ids: Set[Any]
) -> Dict[Any, str]:
    rows = conn.execute(
        "SELECT player_id, name FROM player_basic WHERE player_id = ANY(%s)",
        (sorted(player_ids),),
    ).fetchall()
    return {row["player_id"]: row["name"] for row in rows}


def stat_differences(
    survivor: Mapping[str, Any], retire: Mapping[str, Any]
) -> Tuple[str, List[str]]:
    """Classify stat drift between two rows and name the differing columns."""
    keys = sorted((set(survivor) | set(retire)) - NON_STAT_COLUMNS)
    if not keys:
        return "N/A", []
    differing: List[str] = []
    survivor_missing = retire_missing = conflict = False
    for key in keys:
        kept, dropped = survivor.get(key), retire.get(key)
        if kept == dropped:
            continue
        differing.append(key)
        if kept is None:
            survivor_missing = True
        elif dropped is None:
            retire_missing = True
        else:
            conflict = True
    if not differing:
        return "EXACT", []
    if conflict or (survivor_missing and retire_missing):
        return "CONFLICT", differing
    return ("RETIRE_SUPERSET" if survivor_missing else "SURVIVOR_SUPERSET"), differing


def connect(db_url: str, *, readonly: bool) -> psycopg.Connection:
    return psycopg.connect(
        db_url,
        row_factory=dict_row,
        options="-c default_transaction_read_only=on" if readonly else None,
    )


def table_columns(conn: psycopg.Connection, table_name: str) -> List[str]:
    rows = conn.execute(
        """
        SELECT attname AS column_name
          FROM pg_attribute
         WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped
         ORDER BY attnum
        """,
        (table_name,),
    ).fetchall()
    return [row["column_name"] for row in rows]


def require_season_table(conn: psycopg.Connection, table_name: str) -> List[str]:
    columns = table_columns(conn, table_name)
    missing = {"id", "player_id", "season", "league", "level", "team_code"} - set(
        columns
    )
    if missing:
        # An absent table must not read as "zero duplicates".
        raise RuntimeError(
            f"MANUAL_BASEBALL_DATA_REQUIRED: {table_name} is missing or lacks "
            f"columns {sorted(missing)}; check the baseball DB URL"
        )
    return columns


def load_franchise_map(conn: psycopg.Connection) -> Dict[str, int]:
    if not {"team_id", "franchise_id"} <= set(table_columns(conn, "teams")):
        return {}
    mapping = {
        norm_code(row["team_id"]): int(row["franchise_id"])
        for row in conn.execute(
            "SELECT team_id, franchise_id FROM teams WHERE franchise_id IS NOT NULL"
        ).fetchall()
    }
    for legacy, modern in LEGACY_TO_MODERN_TEAM.items():
        if legacy not in mapping and modern in mapping:
            mapping[legacy] = mapping[modern]
    return mapping


def fetch_duplicate_pairs(
    conn: psycopg.Connection, table_name: str, franchise_map: Mapping[str, int]
) -> List[Tuple[SeasonRow, SeasonRow]]:
    """Return every pair of rows with different team codes in one player-season."""
    if table_name not in SEASON_TABLES:
        raise ValueError(f"Unsupported season table: {table_name!r}")
    columns = require_season_table(conn, table_name)
    effective_sql = "UPPER(BTRIM(team_code))"
    if "canonical_team_code" in columns:
        effective_sql = (
            "UPPER(COALESCE(NULLIF(BTRIM(team_code), ''), BTRIM(canonical_team_code)))"
        )
    rows = conn.execute(f"""
        WITH keyed AS (
            SELECT t.*,
                   COALESCE(NULLIF(BTRIM(league), ''), 'REGULAR') AS league_key,
                   COALESCE(NULLIF(BTRIM(level), ''), 'KBO1') AS level_key,
                   UPPER(BTRIM(team_code)) AS raw_key,
                   {effective_sql} AS effective_key
              FROM {table_name} t
        ), grouped AS (
            SELECT player_id, season, league_key, level_key,
                   COUNT(*)::int AS group_size
              FROM keyed
             GROUP BY player_id, season, league_key, level_key
            HAVING COUNT(DISTINCT COALESCE(raw_key, '')) > 1
                OR COUNT(DISTINCT COALESCE(effective_key, '')) > 1
        )
        SELECT k.*, g.group_size
          FROM keyed k
          JOIN grouped g USING (player_id, season, league_key, level_key)
         ORDER BY k.season, k.player_id, k.team_code, k.id
        """).fetchall()

    groups: Dict[Tuple[Any, ...], List[SeasonRow]] = defaultdict(list)
    for raw in rows:
        team = norm_code(raw["team_code"])
        canonical = norm_code(raw.get("canonical_team_code"))
        effective = effective_team(canonical, team)
        row = SeasonRow(
            row_id=str(raw["id"]),
            table_name=table_name,
            player_id=raw["player_id"],
            season=int(raw["season"]),
            league=raw["league_key"],
            level=raw["level_key"],
            team_code=team,
            canonical_team_code=canonical,
            effective_team=effective,
            franchise_id=franchise_map.get(effective, franchise_map.get(team)),
            stats={c: raw[c] for c in columns if c not in NON_STAT_COLUMNS},
            group_size=raw["group_size"],
        )
        groups[(row.player_id, row.season, row.league, row.level)].append(row)

    return [
        (a, b)
        for members in groups.values()
        for index, a in enumerate(members)
        for b in members[index + 1 :]
        if (a.team_code, a.effective_team) != (b.team_code, b.effective_team)
    ]


def fetch_regular_game_teams(
    conn: psycopg.Connection,
    game_stats_table: str,
    player_seasons: Set[Tuple[Any, int]],
) -> Dict[Tuple[Any, int], Set[str]]:
    """Teams each player appeared for in regular-season games (league code 0)."""
    if not player_seasons:
        return {}
    if game_stats_table not in GAME_STATS_TABLES.values():
        raise ValueError(f"Unsupported game stats table: {game_stats_table!r}")
    rows = conn.execute(
        f"""
        SELECT DISTINCT gs.player_id, ks.season_year AS season, gs.team_code AS team
          FROM {game_stats_table} gs
          JOIN game g ON g.game_id = gs.game_id
          JOIN kbo_seasons ks ON ks.season_id = g.season_id
         WHERE ks.league_type_code = 0
           AND gs.player_id = ANY(%s)
           AND ks.season_year = ANY(%s)
        """,
        (
            sorted({player for player, _ in player_seasons}),
            sorted({season for _, season in player_seasons}),
        ),
    ).fetchall()
    result: Dict[Tuple[Any, int], Set[str]] = defaultdict(set)
    for row in rows:
        key = (row["player_id"], int(row["season"]))
        if key in player_seasons and norm_code(row["team"]):
            result[key].add(norm_code(row["team"]))
    return dict(result)


def evidence_bucket(
    a: Mapping[str, Any], b: Mapping[str, Any], game_teams: Set[str]
) -> Tuple[str, List[str]]:
    """Return the bucket and which rows ("A"/"B") regular-season games support."""
    if is_same_franchise(a, b):
        return "same_franchise", []
    matched: List[str] = []
    # Regular KBO1 games say nothing about postseason or Futures season rows.
    if a["league"] == "REGULAR" and a["level"] == "KBO1":
        played_for = {franchise_code(team) for team in game_teams}
        for label, row in (("A", a), ("B", b)):
            if franchise_code(row["effective_team"]) in played_for:
                matched.append(label)
    bucket = ("no_evidence", "one_game_team", "multi_game_team")[len(matched)]
    return bucket, matched


def count_active_chunks(
    rag_conn: psycopg.Connection, table_name: str, keys_by_row: Mapping[str, List[str]]
) -> Dict[str, int]:
    """Count retrievable chunks per season row id."""
    row_by_key = {key: row for row, keys in keys_by_row.items() for key in keys}
    counts: Dict[str, int] = defaultdict(int)
    if not row_by_key:
        return counts
    rows = rag_conn.execute(
        f"""
        SELECT source_row_id
          FROM rag_chunks
         WHERE source_table = %s
           AND regexp_replace(source_row_id, '#part[0-9]+$', '') = ANY(%s)
           AND {ACTIVE_CHUNK_SQL}
        """,
        (table_name, list(row_by_key)),
    ).fetchall()
    for row in rows:
        counts[row_by_key[strip_part(row["source_row_id"])]] += 1
    return counts

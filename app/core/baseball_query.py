"""Small dialect boundary for authoritative baseball database reads."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from psycopg.rows import dict_row

from .oracle_baseball import is_oracle_baseball_connection
from .oracle_rag import acquire_cursor


def _oracle_query_and_params(
    query: str, params: Sequence[Any] = ()
) -> tuple[str, dict[str, Any]]:
    values = tuple(params)

    if "information_schema.columns" in query.lower():
        if not values:
            raise ValueError("Oracle table-column query requires a table name")
        return (
            "SELECT column_name FROM user_tab_columns WHERE table_name = :p1",
            {"p1": str(values[-1]).upper()},
        )

    position = 0
    named_params: dict[str, Any] = {}

    def bind(_match: re.Match[str]) -> str:
        nonlocal position
        if position >= len(values):
            raise ValueError("Baseball query has more placeholders than parameters")
        position += 1
        name = f"p{position}"
        named_params[name] = values[position - 1]
        return f":{name}"

    oracle_query = re.sub(r"%s", bind, query)
    if position != len(values):
        raise ValueError("Baseball query has more parameters than placeholders")

    def expand_array(match: re.Match[str]) -> str:
        column = match.group("column")
        bind_name = match.group("bind")[1:]
        array_values = named_params.pop(bind_name)
        if not isinstance(array_values, (list, tuple)):
            raise TypeError("Oracle team filters must be a list or tuple")
        if not array_values:
            return "1 = 0"
        expanded_names = []
        for index, value in enumerate(array_values, start=1):
            expanded_name = f"{bind_name}_{index}"
            named_params[expanded_name] = value
            expanded_names.append(f":{expanded_name}")
        return f"{column} IN ({', '.join(expanded_names)})"

    oracle_query = re.sub(
        r"(?P<column>[A-Za-z_][\w.]*)\s*=\s*ANY\s*\((?P<bind>:p\d+)\)",
        expand_array,
        oracle_query,
        flags=re.IGNORECASE,
    )
    oracle_query = re.sub(
        r"\bNULL\s*::\s*text\b",
        "CAST(NULL AS VARCHAR2(4000))",
        oracle_query,
        flags=re.IGNORECASE,
    )
    oracle_query = re.sub(
        r"\bNULL\s*::\s*integer\b",
        "CAST(NULL AS NUMBER(10))",
        oracle_query,
        flags=re.IGNORECASE,
    )
    # Oracle NUMBER division is fractional without an explicit floating cast.
    # These casts only select PostgreSQL numeric types and do not change scale.
    oracle_query = re.sub(
        r"::\s*(?:double\s+precision|numeric|decimal|float)\b",
        "",
        oracle_query,
        flags=re.IGNORECASE,
    )
    oracle_query = re.sub(
        r"make_date\(\s*(?P<year>:p\d+(?:\s*\+\s*1)?)\s*,\s*1\s*,\s*1\s*\)",
        lambda match: (
            "TO_DATE(TO_CHAR("
            + match.group("year")
            + ", 'FM0000') || '-01-01', 'YYYY-MM-DD')"
        ),
        oracle_query,
        flags=re.IGNORECASE,
    )
    oracle_query = re.sub(
        r"(?P<expression>COALESCE\([^)]*\)|[A-Za-z_][\w.]*)\s+ILIKE\s+(?P<bind>:p\d+)",
        r"LOWER(\g<expression>) LIKE LOWER(\g<bind>)",
        oracle_query,
        flags=re.IGNORECASE,
    )
    oracle_query = re.sub(
        r"\bLIMIT\s+(:p\d+|\d+)\b",
        r"FETCH FIRST \1 ROWS ONLY",
        oracle_query,
        flags=re.IGNORECASE,
    )
    return oracle_query, named_params


class _OracleBaseballCursor:
    """Psycopg-shaped async cursor facade over the Oracle baseball cursor."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self._cursor: Any = None

    @property
    def description(self) -> Any:
        return getattr(self._cursor, "description", None)

    async def execute(self, query: str, params: Sequence[Any] | None = None) -> None:
        if self._cursor is None:
            self._cursor = await acquire_cursor(self._connection)
        oracle_query, named_params = _oracle_query_and_params(query, params or ())
        result = self._cursor.execute(oracle_query, named_params)
        if hasattr(result, "__await__"):
            await result

    async def fetchone(self) -> dict[str, Any] | None:
        if self._cursor is None:
            raise RuntimeError("Oracle cursor has not executed a query")
        return _oracle_row_to_dict(self._cursor, await self._cursor.fetchone())

    async def fetchall(self) -> list[dict[str, Any]]:
        if self._cursor is None:
            raise RuntimeError("Oracle cursor has not executed a query")
        rows = await self._cursor.fetchall()
        return [
            mapped_row
            for row in rows
            if (mapped_row := _oracle_row_to_dict(self._cursor, row)) is not None
        ]

    async def close(self) -> None:
        if self._cursor is None:
            return
        close = getattr(self._cursor, "close", None)
        if callable(close):
            result = close()
            if hasattr(result, "__await__"):
                await result

    async def __aenter__(self) -> "_OracleBaseballCursor":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        await self.close()


class _OracleBaseballConnection:
    """Accept psycopg cursor options without forwarding them to python-oracledb."""

    backend = "oracle"

    def __init__(self, connection: Any) -> None:
        self.raw_connection = getattr(connection, "raw_connection", connection)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw_connection, name)

    def cursor(self, *, row_factory: Any = None) -> _OracleBaseballCursor:
        del row_factory
        return _OracleBaseballCursor(self.raw_connection)


def adapt_baseball_connection(connection: Any) -> Any:
    """Keep psycopg unchanged and adapt Oracle reads to DatabaseQueryTool's cursor API."""
    if not is_oracle_baseball_connection(connection):
        return connection
    if isinstance(connection, _OracleBaseballConnection):
        return connection
    return _OracleBaseballConnection(connection)


def _oracle_row_to_dict(cursor: Any, row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return {str(key).lower(): value for key, value in row.items()}

    column_names = []
    for column in cursor.description or ():
        name = getattr(column, "name", None)
        if name is None:
            name = column[0]
        column_names.append(str(name).lower())
    return dict(zip(column_names, row, strict=False))


async def fetch_baseball_one(
    connection: Any, query: str, params: Sequence[Any] = ()
) -> dict[str, Any] | None:
    """Execute one parameterized query and normalize its first row."""
    if not is_oracle_baseball_connection(connection):
        async with connection.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(query, tuple(params))
            row = await cursor.fetchone()
        return dict(row) if row is not None else None

    cursor = await acquire_cursor(connection)
    try:
        oracle_query, named_params = _oracle_query_and_params(query, params)
        await cursor.execute(oracle_query, named_params)
        return _oracle_row_to_dict(cursor, await cursor.fetchone())
    finally:
        close = getattr(cursor, "close", None)
        if callable(close):
            result = close()
            if hasattr(result, "__await__"):
                await result


async def fetch_baseball_all(
    connection: Any, query: str, params: Sequence[Any] = ()
) -> list[dict[str, Any]]:
    """Execute one parameterized query and normalize all returned rows."""
    if not is_oracle_baseball_connection(connection):
        async with connection.cursor(row_factory=dict_row) as cursor:
            await cursor.execute(query, tuple(params))
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    cursor = await acquire_cursor(connection)
    try:
        oracle_query, named_params = _oracle_query_and_params(query, params)
        await cursor.execute(oracle_query, named_params)
        return [
            mapped_row
            for row in await cursor.fetchall()
            if (mapped_row := _oracle_row_to_dict(cursor, row)) is not None
        ]
    finally:
        close = getattr(cursor, "close", None)
        if callable(close):
            result = close()
            if hasattr(result, "__await__"):
                await result

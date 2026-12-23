from pathlib import Path

AGENTS_DIR = Path(__file__).resolve().parents[1] / "app" / "agents"


def test_split_modules_resolve_clock_through_agent_module() -> None:
    """분리 모듈이 kst_today 를 직접 import 하면 테스트의 날짜 고정이 빠져나간다."""
    offenders = [
        path.name
        for path in sorted(AGENTS_DIR.glob("baseball_agent_*.py"))
        if "from ..core.time import" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []

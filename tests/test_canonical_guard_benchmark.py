import pytest

from bench_canonical_guard_cli import stable_result, validate_disposable_url


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://test:pass@127.0.0.1:54321/guardtest",
        "postgres://test@localhost:54321/guardtest",
        "postgresql://test@[::1]:54321/guardtest",
    ],
)
def test_disposable_url_accepts_loopback_guardtest(url):
    assert validate_disposable_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "postgresql://test@db.example:5432/guardtest",
        "postgresql://test@127.0.0.1:5432/production",
        "postgresql://test@localhost/guardtest",
        "postgresql://test@localhost:5432/guardtest?host=db.example",
        "postgresql://test@localhost:5432/guardtest#fragment",
        "https://localhost:5432/guardtest",
    ],
)
def test_disposable_url_rejects_other_targets(url):
    with pytest.raises(ValueError, match="loopback"):
        validate_disposable_url(url)


def test_stable_result_ignores_timing_but_preserves_errors():
    report = {
        "outside_regression": {
            "total_cases": 3,
            "error_diff_count": 1,
            "runtime_seconds": 4,
            "profile": {"seconds": 2},
        }
    }
    assert stable_result(report) == {"total_cases": 3, "error_diff_count": 1}

from __future__ import annotations

from app.core.runtime_feature_audit import scan_code_usage


def test_tstring_usage_ignores_plain_strings_and_comments(tmp_path) -> None:
    source = tmp_path / "sample.py"
    source.write_text(
        """args = ["-t", "tree"]
flags = {"t": True}
text = 't"literal'
# t"comment
""",
        encoding="utf-8",
    )

    report = scan_code_usage(tmp_path)

    assert report["tstring_usage"] == 0


def test_tstring_usage_counts_tstring_tokens(tmp_path) -> None:
    source = tmp_path / "sample.py"
    source.write_text('value = t"Hello {name}"\n', encoding="utf-8")

    report = scan_code_usage(tmp_path)

    assert report["tstring_usage"] == 1

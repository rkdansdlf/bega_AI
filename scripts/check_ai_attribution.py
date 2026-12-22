#!/usr/bin/env python3
"""Check pull request metadata and commits for forbidden AI attribution."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

IDENTITY_RE = re.compile(
    r"(?:^|[^a-z0-9])claude(?:[^a-z0-9]|$)|anthropic", re.IGNORECASE
)
TRAILER_RE = re.compile(
    r"^\s*(?:"
    r"co-authored-by:.*(?:claude|anthropic)"
    r"|claude-session:"
    r"|(?:\U0001f916\s*)?generated\s+(?:with|by)[^a-z0-9]*(?:\[)?claude"
    r")",
    re.IGNORECASE,
)


def find_forbidden_message_lines(text: str | None) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if TRAILER_RE.search(line):
            hits.append(line)
    return hits


def find_forbidden_identity(
    label: str, name: str | None, email: str | None
) -> list[str]:
    combined = f"{name or ''} {email or ''}".strip()
    if not combined:
        return []
    if IDENTITY_RE.search(combined):
        return [f"{label}: {name or ''} <{email or ''}>"]
    return []


def check_pull_request_metadata(title: str | None, body: str | None) -> list[str]:
    findings = [f"pr title: {line}" for line in find_forbidden_message_lines(title)]
    findings.extend(f"pr body: {line}" for line in find_forbidden_message_lines(body))
    return findings


def check_commits(commits: list[dict[str, str]]) -> list[str]:
    findings: list[str] = []
    for commit in commits:
        short_sha = (commit.get("sha") or "unknown")[:9]
        for hit in find_forbidden_identity(
            "author", commit.get("author_name"), commit.get("author_email")
        ):
            findings.append(f"{short_sha} {hit}")
        for hit in find_forbidden_identity(
            "committer", commit.get("committer_name"), commit.get("committer_email")
        ):
            findings.append(f"{short_sha} {hit}")
        for line in find_forbidden_message_lines(commit.get("message")):
            findings.append(f"{short_sha} message: {line}")
    return findings


def read_commits_from_git(
    base_sha: str, head_sha: str, cwd: str | None = None
) -> list[dict[str, str]]:
    raw = subprocess.check_output(
        [
            "git",
            "log",
            "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e",
            f"{base_sha}..{head_sha}",
        ],
        cwd=cwd,
    ).decode("utf-8", errors="replace")
    commits: list[dict[str, str]] = []
    for entry in raw.split("\x1e"):
        cleaned = entry.lstrip("\r\n")
        if not cleaned.strip():
            continue
        parts = cleaned.split("\x00", 5)
        while len(parts) < 6:
            parts.append("")
        sha, an, ae, cn, ce, msg = parts
        commits.append(
            {
                "sha": sha,
                "author_name": an,
                "author_email": ae,
                "committer_name": cn,
                "committer_email": ce,
                "message": msg,
            }
        )
    return commits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reject AI attribution in PR metadata and commits."
    )
    parser.add_argument("--base", help="Base commit SHA for git log range")
    parser.add_argument("--head", help="Head commit SHA for git log range")
    args = parser.parse_args(argv)

    findings: list[str] = []
    base_sha = args.base
    head_sha = args.head

    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not base_sha and not head_sha and event_path:
        with open(event_path, encoding="utf-8") as fh:
            event = json.load(fh)
        pr = event.get("pull_request")
        if isinstance(pr, dict):
            findings.extend(
                check_pull_request_metadata(pr.get("title"), pr.get("body"))
            )
            base_sha = (pr.get("base") or {}).get("sha")
            head_sha = (pr.get("head") or {}).get("sha")

    if base_sha and head_sha:
        findings.extend(check_commits(read_commits_from_git(base_sha, head_sha)))

    if findings:
        print(
            "[ai-attribution-policy] Forbidden AI attribution or identity found:",
            file=sys.stderr,
        )
        for finding in findings:
            print(f"  - {finding}", file=sys.stderr)
        print(
            "Remove AI attribution lines and use operator commit identity.",
            file=sys.stderr,
        )
        return 1

    print("[ai-attribution-policy] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

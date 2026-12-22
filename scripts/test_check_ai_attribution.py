#!/usr/bin/env python3
"""Tests for AI attribution commit-msg hook and PR/commit policy checker."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HOOK_DIR = os.path.join(SCRIPT_DIR, "git-hooks")
HOOK = os.path.join(HOOK_DIR, "commit-msg")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import check_ai_attribution as policy  # noqa: E402


def _run_hook(
    message: str, env_overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    tmpdir = tempfile.mkdtemp(prefix="commit-msg-hook-")
    try:
        msg_path = os.path.join(tmpdir, "COMMIT_EDITMSG")
        with open(msg_path, "w", encoding="utf-8") as fh:
            fh.write(message)
        env = dict(os.environ)
        for key in (
            "GIT_AUTHOR_NAME",
            "GIT_AUTHOR_EMAIL",
            "GIT_COMMITTER_NAME",
            "GIT_COMMITTER_EMAIL",
        ):
            env.pop(key, None)
        env.update(
            {
                "GIT_AUTHOR_NAME": "Operator",
                "GIT_AUTHOR_EMAIL": "operator@example.com",
                "GIT_COMMITTER_NAME": "Operator",
                "GIT_COMMITTER_EMAIL": "operator@example.com",
            }
        )
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            ["sh", HOOK, msg_path], capture_output=True, text=True, env=env
        )
    finally:
        shutil.rmtree(tmpdir)


class AiAttributionPolicyTest(unittest.TestCase):
    def test_checker_message_lines(self) -> None:
        text = "\n".join(
            [
                "docs: update CLAUDE.md routing table",
                "The Claude agent opened this draft; operator reviewed it.",
                "# Co-Authored-By: Claude <noreply@anthropic.com>",
                "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>",
                "  co-authored-by: assistant <noreply@anthropic.com>",
                "Claude-Session: https://claude.ai/code/session_01abc",
                "\U0001f916 Generated with [Claude Code](https://claude.com/claude-code)",
            ]
        )
        self.assertEqual(len(policy.find_forbidden_message_lines(text)), 4)

    def test_checker_identities(self) -> None:
        self.assertEqual(
            len(
                policy.find_forbidden_identity(
                    "author", "Claude", "operator@example.com"
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                policy.find_forbidden_identity(
                    "committer", "Operator", "noreply@anthropic.com"
                )
            ),
            1,
        )
        self.assertEqual(
            policy.find_forbidden_identity(
                "author", "강문일", "ansdlf000616e@gmail.com"
            ),
            [],
        )
        self.assertEqual(
            policy.find_forbidden_identity("committer", "GitHub", "noreply@github.com"),
            [],
        )

    def test_checker_pr_metadata(self) -> None:
        self.assertEqual(
            policy.check_pull_request_metadata("fix: ok", "## Changes\n- none"), []
        )
        dirty = policy.check_pull_request_metadata(
            "feat: x",
            "Summary\n\n\U0001f916 Generated with [Claude Code](https://claude.com/claude-code)\n"
            "Claude-Session: https://claude.ai/code/session_01x",
        )
        self.assertEqual(len(dirty), 2)

    def test_checker_commits(self) -> None:
        clean = policy.check_commits(
            [
                {
                    "sha": "123456789abcdef",
                    "author_name": "강문일",
                    "author_email": "ansdlf000616e@gmail.com",
                    "committer_name": "GitHub",
                    "committer_email": "noreply@github.com",
                    "message": "fix: clean\n\nCo-authored-by: Kim Minsu <minsu@example.com>\n",
                }
            ]
        )
        self.assertEqual(clean, [])
        dirty = policy.check_commits(
            [
                {
                    "sha": "abcdef123456789",
                    "author_name": "Claude",
                    "author_email": "noreply@anthropic.com",
                    "committer_name": "Claude",
                    "committer_email": "noreply@anthropic.com",
                    "message": "fix: x\n\nCo-Authored-By: Claude <noreply@anthropic.com>\n",
                }
            ]
        )
        self.assertEqual(len(dirty), 3)

    def test_hook_blocks_trailers_and_identities(self) -> None:
        blocked = [
            "fix: x\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>\n",
            "fix: x\n\nco-authored-by: claude <noreply@anthropic.com>\n",
            "fix: x\n\n  Co-authored-by: Claude Opus 5 <x@y.z>\n",
            "fix: x\n\nCo-Authored-By: Assistant <noreply@anthropic.com>\n",
            "fix: x\n\n\U0001f916 Generated with [Claude Code](https://claude.com/claude-code)\n",
            "fix: x\n\nClaude-Session: https://claude.ai/code/session_01abc\n",
        ]
        for message in blocked:
            result = _run_hook(message)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("not allowed", result.stderr)

        blocked_ids = [
            {"GIT_AUTHOR_NAME": "Claude"},
            {"GIT_AUTHOR_EMAIL": "noreply@anthropic.com"},
            {"GIT_COMMITTER_NAME": "Claude"},
            {"GIT_COMMITTER_EMAIL": "noreply@anthropic.com"},
        ]
        for env_over in blocked_ids:
            result = _run_hook("fix: x\n", env_over)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("not allowed", result.stderr)

    def test_hook_allows_operator_and_prose(self) -> None:
        allowed = [
            "fix(ui): clean message\n\nBody\n",
            "feat: x\n\nCo-authored-by: Kim Minsu <minsu@example.com>\n",
            "docs: update CLAUDE.md routing table\n",
            "fix: x\n\n# Co-Authored-By: Claude <noreply@anthropic.com>\n",
            "fix: x\n\nThe Claude agent opened this change; the operator reviewed it.\n",
        ]
        for message in allowed:
            result = _run_hook(message)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_hook_end_to_end_with_git_commit(self) -> None:
        repo = tempfile.mkdtemp(prefix="commit-msg-e2e-")
        try:

            def run_git(
                args: list[str], env_over: dict[str, str] | None = None
            ) -> subprocess.CompletedProcess[str]:
                env = dict(os.environ)
                if env_over:
                    env.update(env_over)
                return subprocess.run(
                    ["git", "-C", repo, *args], capture_output=True, text=True, env=env
                )

            run_git(["init", "-q"])
            run_git(["config", "user.email", "operator@example.com"])
            run_git(["config", "user.name", "Operator"])
            run_git(["config", "core.hooksPath", HOOK_DIR])
            with open(os.path.join(repo, "a.txt"), "w", encoding="utf-8") as fh:
                fh.write("a\n")
            run_git(["add", "a.txt"])

            self.assertNotEqual(
                run_git(
                    [
                        "commit",
                        "-m",
                        "chore: x",
                        "-m",
                        "Co-Authored-By: Claude <noreply@anthropic.com>",
                    ]
                ).returncode,
                0,
            )
            self.assertNotEqual(
                run_git(
                    [
                        "commit",
                        "-m",
                        "chore: x",
                        "-m",
                        "Claude-Session: https://claude.ai/code/session_01abc",
                    ]
                ).returncode,
                0,
            )
            self.assertNotEqual(
                run_git(
                    [
                        "-c",
                        "user.name=Claude",
                        "-c",
                        "user.email=noreply@anthropic.com",
                        "commit",
                        "-m",
                        "chore: x",
                    ]
                ).returncode,
                0,
            )
            self.assertNotEqual(
                run_git(
                    ["commit", "-m", "chore: x"],
                    {
                        "GIT_COMMITTER_NAME": "Claude",
                        "GIT_COMMITTER_EMAIL": "noreply@anthropic.com",
                    },
                ).returncode,
                0,
            )
            accepted = run_git(["commit", "-m", "chore: x"])
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
        finally:
            shutil.rmtree(repo)


if __name__ == "__main__":
    unittest.main()

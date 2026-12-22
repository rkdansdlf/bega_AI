"""Korean particle selection and chatbot answer text cleanup."""

from __future__ import annotations

import re
from typing import List, Optional


class ChatbotAnswerTextMixin:
    def _format_chatbot_table_row(self, cells: List[str]) -> Optional[str]:
        normalized = [str(cell).strip() for cell in cells if str(cell).strip()]
        if not normalized:
            return None
        label = normalized[0]
        particle = self._select_topic_particle(label)
        if len(normalized) >= 3:
            return (
                f"{label}{particle} {normalized[1]}이고, "
                f"{normalized[2]} 정도로 보면 됩니다."
            )
        if len(normalized) == 2:
            return f"{label}{particle} {normalized[1]}입니다."
        return normalized[0]

    def _extract_particle_target(self, text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
            cleaned = cleaned[2:-2].strip()
        cleaned = re.sub(r"[`*_~]+", "", cleaned)
        return cleaned.strip()

    def _has_batchim(self, text: str) -> bool:
        cleaned = self._extract_particle_target(text)
        if not cleaned:
            return False
        last_char = cleaned[-1]
        if "가" <= last_char <= "힣":
            return (ord(last_char) - ord("가")) % 28 != 0
        return False

    def _select_topic_particle(self, text: str) -> str:
        return "은" if self._has_batchim(text) else "는"

    def _select_subject_particle(self, text: str) -> str:
        return "이" if self._has_batchim(text) else "가"

    def _select_direction_particle(self, text: str) -> str:
        cleaned = self._extract_particle_target(text)
        if not cleaned:
            return "로"
        last_char = cleaned[-1]
        if "가" <= last_char <= "힣":
            final_consonant = (ord(last_char) - ord("가")) % 28
            if final_consonant == 0 or final_consonant == 8:
                return "로"
            return "으로"
        return "로"

    def _postprocess_chatbot_answer_text(self, text: str) -> str:
        normalized = text.strip()
        if not normalized:
            return normalized

        normalized = re.sub(
            r"(^|\n)\s*##\s+[^\n]+",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*\*\*분석 결과:\*\*\s*",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*분석 결과:\s*",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"^\s*안녕하세요[!,. ]*(?:저는 [^.!\n]+입니다[!.]?)?\s*",
            "",
            normalized,
            count=1,
        )
        normalized = re.sub(
            r"^\s*질문하신\s+`?[^`\n]+`?\s*(?:기준으로 보면|관련해서는)?\s*",
            "",
            normalized,
            count=1,
        )
        normalized = re.sub(
            r"^\s*(?:\*\*)?분석 결과(?:\*\*)?\s*[:：]\s*",
            "",
            normalized,
            count=1,
        )
        normalized = re.sub(
            r"^\s*규정은 이렇게 이해하면 됩니다\.?\s*",
            "",
            normalized,
            count=1,
        )
        normalized = re.sub(
            r"(^|\n)\s*(?:KBO\s+)?[^.\n]{0,80}?(?:개요|해설|스토리라인)\s*$",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*(?:[-*]\s*)?(?:\*\*)?[A-Za-z0-9_./-]+\.md(?:\*\*)?\s*[:：]\s*",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*(?:[-*]\s*)?(?:\*\*)?[A-Za-z0-9_./-]+\.md(?:\*\*)?\s*$",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*(?:[-*]\s*)?(?:출처|source)\s*[:：].*$",
            r"\1",
            normalized,
            flags=re.IGNORECASE | re.MULTILINE,
        )
        normalized = re.sub(
            r"(^|\n)\s*근거 요약\s*$",
            r"\1",
            normalized,
            flags=re.MULTILINE,
        )

        normalized = re.sub(
            r"^(.*?는) 타선은 ([^,]+), 마운드는 ([^.]+) 기준으로 현재 전력의 방향성은 확인 가능합니다\.$",
            r"\1 \2의 타선과 \3의 마운드를 보면 지금 전력 흐름은 읽힙니다.",
            normalized,
            count=1,
            flags=re.MULTILINE,
        )

        def replace_bold_particle(match: re.Match[str]) -> str:
            token = match.group(1)
            particle = match.group(2)
            if particle in {"은", "는"}:
                fixed = self._select_topic_particle(token)
            elif particle in {"이", "가"}:
                fixed = self._select_subject_particle(token)
            else:
                fixed = self._select_direction_particle(token)
            return f"{token}{fixed}"

        normalized = re.sub(
            r"(\*\*[^*]+\*\*)(은|는|이|가|로)(?=[\s,.)!?]|$)",
            replace_bold_particle,
            normalized,
        )
        normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
        return normalized

    def _normalize_chatbot_answer_text(self, text: str) -> str:
        if not text:
            return ""

        paragraphs: List[str] = []
        table_rows: List[List[str]] = []
        table_headers: List[str] = []

        def flush_table() -> None:
            nonlocal table_rows, table_headers
            if not table_rows:
                return
            table_sentences: List[str] = []
            for row in table_rows[:4]:
                sentence = self._format_chatbot_table_row(row)
                if sentence:
                    table_sentences.append(sentence)
            if table_sentences:
                paragraphs.append(" ".join(table_sentences))
            table_rows = []
            table_headers = []

        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                flush_table()
                continue

            lowered = stripped.lower()
            if stripped.startswith("## ") or stripped.startswith("### "):
                flush_table()
                continue
            if stripped.startswith("질문하신 "):
                flush_table()
                continue
            if stripped.startswith("분석 결과:") or stripped.startswith(
                "**분석 결과:**"
            ):
                flush_table()
                continue
            if lowered.startswith("출처:") or lowered.startswith("- 출처:"):
                flush_table()
                continue
            if lowered.startswith("source:") or lowered.startswith("- source:"):
                flush_table()
                continue
            if re.fullmatch(
                r"(?:[-*]\s*)?(?:\*\*)?[A-Za-z0-9_./-]+\.md(?:\*\*)?",
                stripped,
            ):
                flush_table()
                continue

            if stripped.startswith("|"):
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                is_divider = all(
                    cell and set(cell) <= {"-", ":", " "} for cell in cells
                )
                if is_divider:
                    continue
                if not table_headers:
                    table_headers = cells
                else:
                    table_rows.append(cells)
                continue

            flush_table()

            if stripped.startswith("- ") or stripped.startswith("* "):
                stripped = stripped[2:].strip()
            if stripped:
                paragraphs.append(stripped)

        flush_table()
        normalized = "\n\n".join(part for part in paragraphs if part).strip()
        return self._postprocess_chatbot_answer_text(normalized or text.strip())

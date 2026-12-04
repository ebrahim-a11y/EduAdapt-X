"""Synthetic demonstration question bank mapped to ASSISTments skill IDs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from src.config import Settings

VALID_DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class Question:
    """Single practice question from the demonstration question bank."""

    question_id: str
    skill_id: str
    skill_name: str
    difficulty: str
    question_text: str
    options: tuple[str, ...]
    correct_answer: str
    explanation: str
    source: str = "synthetic_demonstration"

    def to_public_dict(self) -> dict[str, Any]:
        """Return student-facing question payload without exposing answer or explanation."""
        return {
            "question_id": self.question_id,
            "skill_id": self.skill_id,
            "skill_name": self.skill_name,
            "difficulty": self.difficulty,
            "question_text": self.question_text,
            "options": list(self.options),
            "source": self.source,
        }


class QuestionBank:
    """Loads and indexes the separate synthetic demonstration question bank."""

    def __init__(self, bank_path: Path | None = None) -> None:
        self.bank_path = bank_path or (Settings.BASE_DIR / "data" / "demo_question_bank.json")
        if not self.bank_path.exists():
            raise FileNotFoundError(f"Question bank not found at {self.bank_path}")

        with open(self.bank_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.metadata: dict[str, Any] = raw.get("metadata", {})
        self._questions: dict[str, Question] = {}
        self._by_skill: dict[str, list[Question]] = {}

        for item in raw.get("questions", []):
            diff = str(item["difficulty"]).lower()
            if diff not in VALID_DIFFICULTIES:
                raise ValueError(f"Invalid difficulty '{diff}' for {item['question_id']}")
            q = Question(
                question_id=str(item["question_id"]),
                skill_id=str(item["skill_id"]),
                skill_name=str(item["skill_name"]),
                difficulty=diff,
                question_text=str(item["question_text"]),
                options=tuple(str(o) for o in item.get("options", [])),
                correct_answer=str(item["correct_answer"]),
                explanation=str(item["explanation"]),
                source=str(item.get("source", "synthetic_demonstration")),
            )
            if q.question_id in self._questions:
                raise ValueError(f"Duplicate question_id: {q.question_id}")
            self._questions[q.question_id] = q
            self._by_skill.setdefault(q.skill_id, []).append(q)

    def get_question(self, question_id: str) -> Question:
        if question_id not in self._questions:
            raise KeyError(f"Unknown question_id: {question_id}")
        return self._questions[question_id]

    def get_public_question(self, question_id: str) -> dict[str, Any]:
        return self.get_question(question_id).to_public_dict()

    def get_questions_for_skill(
        self, skill_id: str, difficulty: str | None = None
    ) -> list[Question]:
        qs = self._by_skill.get(str(skill_id), [])
        if difficulty is not None:
            qs = [q for q in qs if q.difficulty == difficulty]
        return list(qs)

    def list_skill_ids(self) -> list[str]:
        return sorted(self._by_skill.keys())

    def get_skill_name(self, skill_id: str) -> str:
        qs = self._by_skill.get(str(skill_id), [])
        return qs[0].skill_name if qs else f"Skill {skill_id}"

    def list_all_questions(self) -> list[Question]:
        return list(self._questions.values())

    def check_answer(
        self, question_id: str, submitted_answer: str
    ) -> tuple[bool, str, str]:
        """Grade a submitted answer and return (is_correct, correct_answer, explanation)."""
        q = self.get_question(question_id)
        is_correct = str(submitted_answer).strip().lower() == q.correct_answer.strip().lower()
        return is_correct, q.correct_answer, q.explanation

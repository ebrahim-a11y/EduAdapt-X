"""Persistent SQLite storage for student attempts and recommendation history."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from src.config import Settings


class DuplicateAttemptError(ValueError):
    """Raised when an attempt_id has already been recorded."""


class PracticeStore:
    """Student-isolated SQLite store for practice attempts and recommendation history."""

    def __init__(self, db_path: Path | None = None, timeout: float = 30.0) -> None:
        self.db_path = db_path or (Settings.BASE_DIR / "instance" / "practice_history.db")
        self.timeout = float(timeout)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with explicit transaction rollback and guaranteed close."""
        conn = sqlite3.connect(self.db_path, timeout=self.timeout)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id TEXT PRIMARY KEY,
                    student_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    skill_id TEXT NOT NULL,
                    submitted_answer TEXT NOT NULL,
                    correct INTEGER NOT NULL CHECK (correct IN (0, 1)),
                    difficulty TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    dkt_prob REAL,
                    calibrated_prob REAL,
                    is_calibrated INTEGER NOT NULL DEFAULT 0,
                    cold_start INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    skill_id TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_attempts_student ON attempts (student_id, timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rec_student ON recommendation_history (student_id, id)"
            )

    def record_attempt(
        self,
        attempt_id: str,
        student_id: str,
        question_id: str,
        skill_id: str,
        submitted_answer: str,
        correct: bool,
        difficulty: str,
        dkt_prob: float | None = None,
        calibrated_prob: float | None = None,
        is_calibrated: bool = False,
        cold_start: bool = False,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Persist a validated student attempt; rejects duplicate attempt_id."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO attempts (
                        attempt_id, student_id, question_id, skill_id,
                        submitted_answer, correct, difficulty, timestamp,
                        dkt_prob, calibrated_prob, is_calibrated, cold_start
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt_id,
                        student_id,
                        question_id,
                        skill_id,
                        submitted_answer,
                        1 if correct else 0,
                        difficulty,
                        ts,
                        dkt_prob,
                        calibrated_prob,
                        1 if is_calibrated else 0,
                        1 if cold_start else 0,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            err_msg = str(exc).lower()
            if "unique constraint failed: attempts.attempt_id" in err_msg or (
                "primary key" in err_msg and "attempt_id" in err_msg
            ):
                raise DuplicateAttemptError(
                    f"Attempt '{attempt_id}' has already been recorded."
                ) from exc
            raise

        return {
            "attempt_id": str(attempt_id),
            "student_id": str(student_id),
            "question_id": str(question_id),
            "skill_id": str(skill_id),
            "submitted_answer": str(submitted_answer),
            "correct": 1 if correct else 0,
            "difficulty": str(difficulty),
            "timestamp": ts,
            "dkt_prob": dkt_prob,
            "calibrated_prob": calibrated_prob,
            "is_calibrated": bool(is_calibrated),
            "cold_start": bool(cold_start),
        }

    def get_student_attempts(self, student_id: str) -> list[dict[str, Any]]:
        """Return chronological attempts strictly for the requested student_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT attempt_id, student_id, question_id, skill_id,
                       submitted_answer, correct, difficulty, timestamp,
                       dkt_prob, calibrated_prob, is_calibrated, cold_start
                FROM attempts
                WHERE student_id = ?
                ORDER BY timestamp ASC, rowid ASC
                """,
                (str(student_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_student_interaction_history(self, student_id: str) -> list[tuple[str, int]]:
        """Return chronological (skill_id, correct) tuples for live DKT-LSTM inference."""
        attempts = self.get_student_attempts(student_id)
        return [(a["skill_id"], int(a["correct"])) for a in attempts]

    def record_recommendation(
        self,
        student_id: str,
        question_id: str,
        skill_id: str,
        difficulty: str,
        reason: str,
        timestamp: str | None = None,
    ) -> None:
        """Record a presented recommendation separately from submitted attempts."""
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO recommendation_history (
                    student_id, question_id, skill_id, difficulty, timestamp, reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(student_id),
                    str(question_id),
                    str(skill_id),
                    str(difficulty),
                    ts,
                    str(reason),
                ),
            )

    def get_recent_recommendations(
        self, student_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Return most recent recommendations for a student (newest first)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, student_id, question_id, skill_id, difficulty, timestamp, reason
                FROM recommendation_history
                WHERE student_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(student_id), int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

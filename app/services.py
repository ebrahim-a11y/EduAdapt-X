"""Application service layer integrating Phase 5/6 ML and recommendation modules."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from src.config import Settings
from src.inference.predict import (
    load_dkt_artifacts,
    predict_dkt_with_uncertainty_and_explanation,
)
from src.recommender import (
    AdaptiveRecommender,
    PracticeStore,
    QuestionBank,
    compute_student_mastery,
    identify_weak_topics,
)


class EduAdaptServices:
    """Container managing QuestionBank, PracticeStore, and lazy-loaded AdaptiveRecommender."""

    def __init__(
        self,
        practice_db_path: Path | None = None,
        question_bank_path: Path | None = None,
        dkt_model: Any | None = None,
        metadata: dict[str, Any] | None = None,
        temperature_path: Path | None = None,
    ) -> None:
        self.question_bank = QuestionBank(bank_path=question_bank_path)
        self.store = PracticeStore(db_path=practice_db_path)
        self._dkt_model = dkt_model
        self._metadata = metadata
        self._temperature_path = temperature_path or (
            Settings.SAVED_MODELS_DIR / "dkt_temperature.json"
        )
        self._recommender: AdaptiveRecommender | None = None

    def get_recommender(self) -> AdaptiveRecommender:
        """Lazily initialize AdaptiveRecommender with the real saved DKT-LSTM model."""
        if self._recommender is None:
            if self._dkt_model is None or self._metadata is None:
                try:
                    self._dkt_model, self._metadata = load_dkt_artifacts()
                except (FileNotFoundError, OSError, ValueError, RuntimeError):
                    logger.exception(
                        "Failed to load DKT-LSTM artifacts; continuing with mastery-only fallback."
                    )
                    self._dkt_model, self._metadata = None, None
            self._recommender = AdaptiveRecommender(
                question_bank=self.question_bank,
                store=self.store,
                dkt_model=self._dkt_model,
                metadata=self._metadata,
                temperature_path=self._temperature_path,
                allow_missing_model=True,
            )
        return self._recommender

    def get_student_analytics(self, student_key: str) -> dict[str, Any]:
        """Compute live student dashboard statistics directly from PracticeStore."""
        attempts = self.store.get_student_attempts(student_key)
        total = len(attempts)
        correct = sum(int(a["correct"]) for a in attempts)
        incorrect = total - correct
        accuracy = round((correct / total) * 100.0, 1) if total > 0 else None

        available_skills = {
            sid: self.question_bank.get_skill_name(sid)
            for sid in self.question_bank.list_skill_ids()
        }
        mastery_states = compute_student_mastery(attempts, available_skills)
        weak_topics = identify_weak_topics(mastery_states)

        weak_list = [t for t in weak_topics if t["status"] == "weak"]
        developing_list = [t for t in weak_topics if t["status"] == "developing"]
        mastered_list = [t for t in weak_topics if t["status"] == "mastered"]
        insufficient_list = [t for t in weak_topics if t["status"] == "insufficient_data"]

        recent_attempts = list(reversed(attempts[-10:]))
        for item in recent_attempts:
            item["skill_name"] = self.question_bank.get_skill_name(item["skill_id"])

        return {
            "cold_start": total == 0,
            "total_attempts": total,
            "correct_count": correct,
            "incorrect_count": incorrect,
            "accuracy_pct": accuracy,
            "skills_ranked": weak_topics,
            "weak_skills": weak_list,
            "developing_skills": developing_list,
            "mastered_skills": mastered_list,
            "insufficient_skills": insufficient_list,
            "recent_attempts": recent_attempts,
        }

    def get_prediction_insights(
        self,
        student_key: str,
        target_skill_id: str,
        n_mc_passes: int = 15,
        ig_steps: int = 30,
    ) -> dict[str, Any]:
        """Compute Phase 5 calibrated prediction, MC Dropout uncertainty, and IG explanation."""
        rec = self.get_recommender()
        history = self.store.get_student_interaction_history(student_key)
        if len(history) == 0:
            return {
                "cold_start": True,
                "target_skill_id": str(target_skill_id),
                "target_skill_name": self.question_bank.get_skill_name(target_skill_id),
                "message": "Complete at least one practice question to unlock DKT-LSTM predictions, uncertainty, and explanations.",
            }

        if rec.dkt_model is None or rec.metadata is None:
            return {
                "cold_start": False,
                "model_unavailable": True,
                "target_skill_id": str(target_skill_id),
                "target_skill_name": self.question_bank.get_skill_name(target_skill_id),
                "message": "DKT-LSTM model artifact is currently unavailable; predictions, uncertainty, and explanations cannot be generated.",
            }

        try:
            res = predict_dkt_with_uncertainty_and_explanation(
                history=history,
                next_skill_id=str(target_skill_id),
                model=rec.dkt_model,
                metadata=rec.metadata,
                temperature=rec.temperature if rec.temperature is not None else 1.0,
                n_mc_passes=n_mc_passes,
                include_explanation=True,
                ig_steps=ig_steps,
            )
        except Exception:
            logger.exception(
                "DKT-LSTM inference or Integrated Gradients failed for student=%s skill=%s.",
                student_key,
                target_skill_id,
            )
            return {
                "cold_start": False,
                "model_unavailable": True,
                "target_skill_id": str(target_skill_id),
                "target_skill_name": self.question_bank.get_skill_name(target_skill_id),
                "message": "DKT-LSTM inference or explainability failed unexpectedly; no fabricated prediction is displayed.",
            }
        res["model_unavailable"] = False
        res["is_calibrated"] = rec.temperature is not None
        return res

"""Adaptive question recommendation engine integrating mastery, difficulty, and DKT-LSTM."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from src.config import Settings
from src.inference.predict import load_dkt_artifacts, predict_next_correctness
from src.recommender.mastery import (
    SkillMasteryState,
    compute_student_mastery,
    identify_weak_topics,
)
from src.recommender.question_bank import Question, QuestionBank
from src.recommender.storage import PracticeStore
from src.uncertainty.calibration import (
    apply_temperature_scaling,
    load_temperature_config,
    probs_to_logits,
)

DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}


@dataclass(frozen=True)
class DifficultyConfig:
    """Configurable thresholds for gradual, evidence-based difficulty adaptation."""

    initial_difficulty: str = "medium"
    min_attempts_to_adapt: int = 2
    min_attempts_for_hard: int = 3
    hard_mastery_threshold: float = 0.75
    hard_recent_acc_threshold: float = 0.67
    hard_dkt_threshold: float = 0.70
    easy_mastery_threshold: float = 0.50
    easy_recent_acc_threshold: float = 0.34
    easy_dkt_threshold: float = 0.45
    recent_window: int = 3


def select_target_difficulty(
    mastery_state: SkillMasteryState,
    recent_skill_outcomes: list[int],
    dkt_prob: float | None,
    config: DifficultyConfig = DifficultyConfig(),
) -> tuple[str, str]:
    """Choose difficulty ('easy' | 'medium' | 'hard') and return (difficulty, rationale)."""
    n_attempts = mastery_state.attempts
    if n_attempts < config.min_attempts_to_adapt:
        return (
            config.initial_difficulty,
            f"Selected {config.initial_difficulty} initial difficulty due to limited prior attempts on this skill.",
        )

    window = recent_skill_outcomes[-config.recent_window :]
    recent_acc = float(np.mean(window)) if window else mastery_state.mastery

    # Increase to hard only with sufficient evidence of strong performance
    dkt_supports_hard = (dkt_prob is None) or (dkt_prob >= config.hard_dkt_threshold)
    if (
        n_attempts >= config.min_attempts_for_hard
        and mastery_state.mastery >= config.hard_mastery_threshold
        and recent_acc >= config.hard_recent_acc_threshold
        and dkt_supports_hard
    ):
        return (
            "hard",
            "Increased difficulty to hard because mastery and recent performance are consistently strong.",
        )

    # Reduce to easy when repeated mistakes indicate the current level is too challenging
    dkt_indicates_struggle = (
        dkt_prob is not None
        and dkt_prob < config.easy_dkt_threshold
        and mastery_state.mastery < 0.60
    )
    if (
        mastery_state.mastery < config.easy_mastery_threshold
        or recent_acc <= config.easy_recent_acc_threshold
        or dkt_indicates_struggle
    ):
        return (
            "easy",
            "An easier question was selected because recent attempts indicate difficulty.",
        )

    return (
        "medium",
        "This question provides additional practice at your current medium difficulty level.",
    )


class AdaptiveRecommender:
    """Personalized question recommender powered by Beta-Binomial mastery and DKT-LSTM."""

    def __init__(
        self,
        question_bank: QuestionBank | None = None,
        store: PracticeStore | None = None,
        dkt_model: Any | None = None,
        metadata: dict[str, Any] | None = None,
        temperature_path: Path | None = None,
        cooldown_steps: int = 3,
        difficulty_config: DifficultyConfig | None = None,
        allow_missing_model: bool = False,
    ) -> None:
        self.question_bank = question_bank or QuestionBank()
        self.store = store or PracticeStore()
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.difficulty_config = difficulty_config or DifficultyConfig()

        if dkt_model is None or metadata is None:
            if allow_missing_model:
                self.dkt_model = dkt_model
                self.metadata = metadata
            else:
                self.dkt_model, self.metadata = load_dkt_artifacts()
        else:
            self.dkt_model = dkt_model
            self.metadata = metadata

        # Load Phase 5 calibration artifact if available and valid
        t_path = temperature_path or (Settings.SAVED_MODELS_DIR / "dkt_temperature.json")
        self.temperature: float | None = None
        if t_path is not None and Path(t_path).is_file():
            try:
                self.temperature = load_temperature_config(Path(t_path))
            except (ValueError, KeyError, OSError):
                self.temperature = None

    def _predict_skill_probability(
        self, history: list[tuple[str, int]], skill_id: str
    ) -> dict[str, Any]:
        """Run live DKT-LSTM inference; never treat cold-start fallback as a genuine prediction."""
        if len(history) == 0:
            return {
                "cold_start": True,
                "model_unavailable": self.dkt_model is None or self.metadata is None,
                "raw_probability": None,
                "calibrated_probability": None,
                "effective_probability": None,
                "is_calibrated": False,
                "temperature": self.temperature,
                "model_name": "DKT-LSTM",
            }

        if self.dkt_model is None or self.metadata is None:
            return {
                "cold_start": False,
                "model_unavailable": True,
                "raw_probability": None,
                "calibrated_probability": None,
                "effective_probability": None,
                "is_calibrated": False,
                "temperature": None,
                "model_name": "DKT-LSTM",
            }

        try:
            pred = predict_next_correctness(
                history=history,
                next_skill_id=skill_id,
                model=self.dkt_model,
                metadata=self.metadata,
            )
            raw_prob = float(pred["predicted_probability"])
        except Exception:
            logger.exception(
                "DKT-LSTM inference failed for skill_id=%s; falling back to mastery-only recommendation.",
                skill_id,
            )
            return {
                "cold_start": False,
                "model_unavailable": True,
                "raw_probability": None,
                "calibrated_probability": None,
                "effective_probability": None,
                "is_calibrated": False,
                "temperature": None,
                "model_name": "DKT-LSTM",
            }
        if self.temperature is not None:
            logits = probs_to_logits(np.array([raw_prob]))
            cal_prob = float(apply_temperature_scaling(logits, self.temperature)[0])
            return {
                "cold_start": False,
                "raw_probability": round(raw_prob, 4),
                "calibrated_probability": round(cal_prob, 4),
                "effective_probability": round(cal_prob, 4),
                "is_calibrated": True,
                "temperature": round(self.temperature, 4),
                "model_name": "DKT-LSTM",
            }

        return {
            "cold_start": False,
            "raw_probability": round(raw_prob, 4),
            "calibrated_probability": None,
            "effective_probability": round(raw_prob, 4),
            "is_calibrated": False,
            "temperature": None,
            "model_name": "DKT-LSTM",
        }

    def _select_question_for_skill(
        self,
        skill_id: str,
        target_difficulty: str,
        attempts: list[dict[str, Any]],
        recent_rec_ids: set[str],
    ) -> tuple[Question, bool, str | None]:
        """Select best question with repetition prevention, cooldowns, and documented fallback."""
        candidates = self.question_bank.get_questions_for_skill(skill_id)
        if not candidates:
            raise ValueError(f"No questions available in question bank for skill_id '{skill_id}'.")

        answered_ids = {a["question_id"] for a in attempts}
        target_ord = DIFFICULTY_ORDER[target_difficulty]

        def _rank_key(q: Question) -> tuple[int, str]:
            return (abs(DIFFICULTY_ORDER[q.difficulty] - target_ord), q.question_id)

        # Tier 0: Unanswered AND not in cooldown
        tier0 = [
            q for q in candidates
            if q.question_id not in answered_ids and q.question_id not in recent_rec_ids
        ]
        if tier0:
            tier0.sort(key=_rank_key)
            return tier0[0], False, None

        # Fallback 1: Unanswered even if recently recommended (cooldown relaxed)
        tier1 = [q for q in candidates if q.question_id not in answered_ids]
        if tier1:
            tier1.sort(key=_rank_key)
            return tier1[0], False, "cooldown_relaxed"

        # Fallback 2: Previously answered incorrectly (oldest first)
        last_outcome: dict[str, tuple[int, int]] = {}
        for idx, a in enumerate(attempts):
            last_outcome[a["question_id"]] = (int(a["correct"]), idx)

        incorrect_qs = [
            q for q in candidates
            if q.question_id in last_outcome and last_outcome[q.question_id][0] == 0
        ]
        if incorrect_qs:
            incorrect_qs.sort(
                key=lambda q: (
                    last_outcome[q.question_id][1],
                    abs(DIFFICULTY_ORDER[q.difficulty] - target_ord),
                    q.question_id,
                )
            )
            return incorrect_qs[0], True, "repeat_incorrect"

        # Fallback 3: Oldest previously seen question
        candidates.sort(
            key=lambda q: (
                last_outcome.get(q.question_id, (1, -1))[1],
                abs(DIFFICULTY_ORDER[q.difficulty] - target_ord),
                q.question_id,
            )
        )
        return candidates[0], True, "repeat_oldest"

    def recommend_next(
        self,
        student_id: str,
        skill_filter: str | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """Recommend the next personalized practice question with evidence-based explanation."""
        attempts = self.store.get_student_attempts(student_id)
        history = [(a["skill_id"], int(a["correct"])) for a in attempts]
        available_skills = {
            sid: self.question_bank.get_skill_name(sid)
            for sid in self.question_bank.list_skill_ids()
        }
        mastery_states = compute_student_mastery(attempts, available_skills)
        weak_topics = identify_weak_topics(mastery_states)

        # Filter candidate topics to skills that have at least one question in QuestionBank
        # while preserving all skills (including unmapped ones) inside weak_topics.
        mapped_topics = [
            t for t in weak_topics if len(self.question_bank.get_questions_for_skill(t["skill_id"])) > 0
        ]
        candidate_topics = (
            [t for t in mapped_topics if t["skill_id"] == str(skill_filter)]
            if skill_filter is not None
            else mapped_topics
        )
        if not candidate_topics:
            reason = (
                f"No eligible questions are available for requested skill '{skill_filter}'."
                if skill_filter is not None
                else "No eligible questions are available in the question bank."
            )
            return {
                "student_id": str(student_id),
                "question": None,
                "no_recommendation": True,
                "target_difficulty": None,
                "recommendation_score": None,
                "is_repeat": False,
                "fallback_reason": "no_eligible_questions",
                "explanation": reason,
                "prediction": None,
                "skill_mastery": None,
                "weak_topics": weak_topics,
            }

        recent_recs = self.store.get_recent_recommendations(
            student_id, limit=self.cooldown_steps
        )
        recent_rec_ids = {r["question_id"] for r in recent_recs}

        # Deterministically score candidate skills using weakness priority + DKT prediction
        best_choice: dict[str, Any] | None = None
        for topic in candidate_topics:
            sid = topic["skill_id"]
            state = mastery_states[sid]
            skill_outcomes = [int(a["correct"]) for a in attempts if a["skill_id"] == sid]
            pred_info = self._predict_skill_probability(history, sid)
            eff_prob = pred_info["effective_probability"]

            target_diff, diff_rationale = select_target_difficulty(
                mastery_state=state,
                recent_skill_outcomes=skill_outcomes,
                dkt_prob=eff_prob,
                config=self.difficulty_config,
            )
            question, is_repeat, fallback_reason = self._select_question_for_skill(
                skill_id=sid,
                target_difficulty=target_diff,
                attempts=attempts,
                recent_rec_ids=recent_rec_ids,
            )

            # Deterministic composite score
            diff_match = 1.0 - 0.5 * abs(
                DIFFICULTY_ORDER[question.difficulty] - DIFFICULTY_ORDER[target_diff]
            )
            # Prefer skills where DKT sees room for improvement (1 - p)
            dkt_need = (1.0 - eff_prob) if eff_prob is not None else 0.5
            repeat_penalty = 0.25 if is_repeat else 0.0
            score = (
                0.55 * topic["priority_score"]
                + 0.25 * dkt_need
                + 0.20 * diff_match
                - repeat_penalty
            )

            candidate_entry = {
                "score": round(score, 6),
                "topic": topic,
                "question": question,
                "target_difficulty": target_diff,
                "diff_rationale": diff_rationale,
                "prediction": pred_info,
                "is_repeat": is_repeat,
                "fallback_reason": fallback_reason,
            }
            if best_choice is None or (
                -candidate_entry["score"],
                DIFFICULTY_ORDER[candidate_entry["question"].difficulty],
                candidate_entry["question"].question_id,
            ) < (
                -best_choice["score"],
                DIFFICULTY_ORDER[best_choice["question"].difficulty],
                best_choice["question"].question_id,
            ):
                best_choice = candidate_entry

        assert best_choice is not None
        q: Question = best_choice["question"]
        topic = best_choice["topic"]
        pred = best_choice["prediction"]

        # Build evidence-based human-readable explanation
        explanation_parts: list[str] = []
        if topic["status"] == "weak":
            explanation_parts.append(
                f"Recommended because your estimated mastery in {q.skill_name} is low "
                f"({topic['mastery']:.0%} across {topic['attempts']} attempts)."
            )
        elif topic["status"] == "insufficient_data":
            explanation_parts.append(
                f"Recommended to build an initial baseline in {q.skill_name} "
                f"({topic['attempts']} prior attempts)."
            )
        else:
            explanation_parts.append(
                f"Recommended to continue strengthening {q.skill_name} "
                f"(estimated mastery {topic['mastery']:.0%})."
            )

        explanation_parts.append(best_choice["diff_rationale"])

        if not pred["cold_start"] and pred["effective_probability"] is not None:
            cal_label = "calibrated" if pred["is_calibrated"] else "uncalibrated"
            explanation_parts.append(
                f"DKT-LSTM ({cal_label}) predicts a {pred['effective_probability'] * 100:.1f}% "
                f"chance of answering a {q.skill_name} question correctly."
            )
        elif pred.get("model_unavailable"):
            explanation_parts.append(
                "DKT-LSTM prediction is currently unavailable; recommendation is based on your mastery and practice history."
            )
        else:
            explanation_parts.append(
                "No prior practice history is available yet, so DKT-LSTM prediction will begin after your first attempt."
            )

        if best_choice["is_repeat"]:
            if best_choice["fallback_reason"] == "repeat_incorrect":
                explanation_parts.append(
                    "All new questions for this skill were exhausted; revisiting a previously missed question for reinforcement."
                )
            else:
                explanation_parts.append(
                    "All questions for this skill have been practiced; revisiting your oldest attempt for review."
                )

        explanation_text = " ".join(explanation_parts)

        if record_history:
            self.store.record_recommendation(
                student_id=student_id,
                question_id=q.question_id,
                skill_id=q.skill_id,
                difficulty=q.difficulty,
                reason=explanation_text,
            )

        return {
            "student_id": str(student_id),
            "question": q.to_public_dict(),
            "no_recommendation": False,
            "target_difficulty": best_choice["target_difficulty"],
            "recommendation_score": best_choice["score"],
            "is_repeat": best_choice["is_repeat"],
            "fallback_reason": best_choice["fallback_reason"],
            "explanation": explanation_text,
            "prediction": pred,
            "skill_mastery": topic,
            "weak_topics": weak_topics,
        }

    def submit_attempt(
        self,
        student_id: str,
        attempt_id: str,
        question_id: str,
        submitted_answer: str,
        record_next_recommendation: bool = True,
    ) -> dict[str, Any]:
        """Validate, grade, persist an attempt, update mastery, and return next recommendation."""
        q = self.question_bank.get_question(question_id)
        if not str(submitted_answer).strip():
            raise ValueError("submitted_answer must not be empty.")

        # Compute pre-attempt prediction from history BEFORE recording this attempt
        prior_history = self.store.get_student_interaction_history(student_id)
        pre_pred = self._predict_skill_probability(prior_history, q.skill_id)

        is_correct, correct_answer, item_explanation = self.question_bank.check_answer(
            question_id, submitted_answer
        )

        recorded = self.store.record_attempt(
            attempt_id=attempt_id,
            student_id=student_id,
            question_id=q.question_id,
            skill_id=q.skill_id,
            submitted_answer=submitted_answer,
            correct=is_correct,
            difficulty=q.difficulty,
            dkt_prob=pre_pred["raw_probability"],
            calibrated_prob=pre_pred["calibrated_probability"],
            is_calibrated=pre_pred["is_calibrated"],
            cold_start=pre_pred["cold_start"],
        )

        next_rec = self.recommend_next(
            student_id=student_id, record_history=record_next_recommendation
        )

        return {
            "attempt": recorded,
            "is_correct": is_correct,
            "correct_answer": correct_answer,
            "question_explanation": item_explanation,
            "updated_weak_topics": next_rec["weak_topics"],
            "next_recommendation": next_rec,
        }

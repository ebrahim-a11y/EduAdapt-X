"""Beta-Binomial topic mastery estimation and weak-topic identification."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass
class SkillMasteryState:
    """Independent Beta-Binomial mastery estimate for a single (student, skill)."""

    skill_id: str
    skill_name: str
    alpha_prior: float = 2.0
    beta_prior: float = 2.0
    attempts: int = 0
    correct: int = 0
    incorrect: int = 0

    @property
    def alpha(self) -> float:
        return self.alpha_prior + self.correct

    @property
    def beta(self) -> float:
        return self.beta_prior + self.incorrect

    @property
    def mastery(self) -> float:
        """Posterior mean of Beta(alpha, beta)."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def posterior_std(self) -> float:
        """Posterior standard deviation of Beta(alpha, beta)."""
        total = self.alpha + self.beta
        return math.sqrt((self.alpha * self.beta) / (total * total * (total + 1.0)))

    def update(self, is_correct: bool) -> None:
        self.attempts += 1
        if is_correct:
            self.correct += 1
        else:
            self.incorrect += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "skill_name": self.skill_name,
            "attempts": self.attempts,
            "correct": self.correct,
            "incorrect": self.incorrect,
            "alpha": self.alpha,
            "beta": self.beta,
            "mastery": round(self.mastery, 4),
            "posterior_std": round(self.posterior_std, 4),
        }


def compute_student_mastery(
    attempts: list[dict[str, Any]],
    available_skills: dict[str, str],
    alpha_prior: float = 2.0,
    beta_prior: float = 2.0,
) -> dict[str, SkillMasteryState]:
    """Compute per-skill Beta-Binomial mastery independently from chronological attempts."""
    if alpha_prior <= 0 or beta_prior <= 0:
        raise ValueError("Beta prior parameters alpha_prior and beta_prior must be > 0.")

    states: dict[str, SkillMasteryState] = {
        str(sid): SkillMasteryState(
            skill_id=str(sid),
            skill_name=str(name),
            alpha_prior=alpha_prior,
            beta_prior=beta_prior,
        )
        for sid, name in available_skills.items()
    }

    for row in attempts:
        sid = str(row["skill_id"])
        if sid not in states:
            states[sid] = SkillMasteryState(
                skill_id=sid,
                skill_name=str(row.get("skill_name", f"Skill {sid}")),
                alpha_prior=alpha_prior,
                beta_prior=beta_prior,
            )
        states[sid].update(bool(int(row["correct"]) == 1))

    return states


def identify_weak_topics(
    mastery_states: dict[str, SkillMasteryState],
    weak_threshold: float = 0.65,
    mastered_threshold: float = 0.80,
    min_attempts_confident: int = 2,
) -> list[dict[str, Any]]:
    """Rank skills by improvement priority without treating zero-attempt skills as failed."""
    ranked: list[dict[str, Any]] = []
    for sid, state in mastery_states.items():
        if state.attempts < min_attempts_confident:
            status = "insufficient_data"
            # Moderate exploration priority so new skills get practiced without being labeled failed
            priority = 0.45 + 0.15 * (1.0 - state.mastery)
        elif state.mastery < weak_threshold:
            status = "weak"
            # Confirmed low mastery gets highest priority, weighted by evidence strength
            evidence_weight = min(state.attempts / 5.0, 1.0)
            priority = 0.65 + (1.0 - state.mastery) * (0.35 + 0.15 * evidence_weight)
        elif state.mastery >= mastered_threshold and state.attempts >= 3:
            status = "mastered"
            priority = 0.10 * (1.0 - state.mastery)
        else:
            status = "developing"
            priority = 0.30 + 0.30 * (1.0 - state.mastery)

        ranked.append(
            {
                **state.to_dict(),
                "status": status,
                "priority_score": round(priority, 4),
            }
        )

    ranked.sort(key=lambda item: (-item["priority_score"], item["mastery"], item["skill_id"]))
    return ranked

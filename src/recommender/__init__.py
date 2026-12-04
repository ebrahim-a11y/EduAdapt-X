"""Adaptive recommendation engine package for EduAdapt-X."""

from .engine import AdaptiveRecommender, DifficultyConfig, select_target_difficulty
from .mastery import SkillMasteryState, compute_student_mastery, identify_weak_topics
from .question_bank import Question, QuestionBank
from .storage import DuplicateAttemptError, PracticeStore

__all__ = [
    "AdaptiveRecommender",
    "DifficultyConfig",
    "DuplicateAttemptError",
    "PracticeStore",
    "Question",
    "QuestionBank",
    "SkillMasteryState",
    "compute_student_mastery",
    "identify_weak_topics",
    "select_target_difficulty",
]

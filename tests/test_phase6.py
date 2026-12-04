"""Comprehensive automated tests for Phase 6 Adaptive Recommendation Engine."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.config import Settings
from src.recommender import (
    AdaptiveRecommender,
    DifficultyConfig,
    DuplicateAttemptError,
    PracticeStore,
    QuestionBank,
    SkillMasteryState,
    compute_student_mastery,
    identify_weak_topics,
    select_target_difficulty,
)


@pytest.fixture(scope="module")
def real_dkt_artifacts():
    """Load the actual trained DKT-LSTM model and metadata once for integration tests."""
    from src.inference.predict import load_dkt_artifacts

    return load_dkt_artifacts()


def test_mastery_initialization_and_updates():
    skills = {"165": "Algebraic Simplification", "12": "Mean"}
    states = compute_student_mastery([], skills, alpha_prior=2.0, beta_prior=2.0)
    assert states["165"].attempts == 0
    assert states["165"].mastery == pytest.approx(0.5)

    # Correct attempt increases mastery: (2+1)/(2+1+2) = 0.6
    states_after_ok = compute_student_mastery(
        [{"skill_id": "165", "correct": 1}], skills
    )
    assert states_after_ok["165"].correct == 1
    assert states_after_ok["165"].incorrect == 0
    assert states_after_ok["165"].mastery == pytest.approx(0.6)

    # Incorrect attempt decreases mastery: 2/(2+2+1) = 0.4
    states_after_err = compute_student_mastery(
        [{"skill_id": "165", "correct": 0}], skills
    )
    assert states_after_err["165"].incorrect == 1
    assert states_after_err["165"].mastery == pytest.approx(0.4)


def test_weak_topic_identification_and_insufficient_data():
    skills = {"165": "Algebraic Simplification", "12": "Mean", "13": "Median"}
    attempts = [
        {"skill_id": "165", "correct": 0},
        {"skill_id": "165", "correct": 0},
        {"skill_id": "165", "correct": 0},
        {"skill_id": "12", "correct": 1},
        {"skill_id": "12", "correct": 1},
        {"skill_id": "12", "correct": 1},
        {"skill_id": "12", "correct": 1},
        {"skill_id": "12", "correct": 1},
    ]
    states = compute_student_mastery(attempts, skills)
    ranked = identify_weak_topics(states)
    by_id = {r["skill_id"]: r for r in ranked}

    assert ranked[0]["skill_id"] == "165"
    assert by_id["165"]["status"] == "weak"
    assert by_id["13"]["status"] == "insufficient_data"
    assert by_id["12"]["status"] in ("developing", "mastered")


def test_question_bank_mapping_and_answer_hiding():
    qb = QuestionBank()
    assert qb.metadata.get("source") == "synthetic_demonstration"
    assert qb.metadata.get("is_assistments_original") is False

    skill_ids = qb.list_skill_ids()
    assert len(skill_ids) >= 6
    with open(Settings.PROCESSED_DATA_DIR / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    for sid in skill_ids:
        assert sid in meta["skill_to_idx"]
        qs = qb.get_questions_for_skill(sid)
        assert len(qs) == 6
        pub = qs[0].to_public_dict()
        assert "correct_answer" not in pub
        assert "explanation" not in pub
        assert pub["source"] == "synthetic_demonstration"


def test_difficulty_adaptation_rules():
    cfg = DifficultyConfig()

    # Cold-start / single attempt -> medium
    s_new = SkillMasteryState("165", "Algebraic Simplification", attempts=1, correct=0, incorrect=1)
    diff, _ = select_target_difficulty(s_new, [0], dkt_prob=0.3, config=cfg)
    assert diff == "medium"

    # Repeated mistakes -> easy
    s_low = SkillMasteryState("165", "Algebraic Simplification", attempts=3, correct=0, incorrect=3)
    diff, rationale = select_target_difficulty(s_low, [0, 0, 0], dkt_prob=0.35, config=cfg)
    assert diff == "easy"
    assert "easier" in rationale.lower()

    # Consistent strong performance -> hard
    s_high = SkillMasteryState("165", "Algebraic Simplification", attempts=6, correct=6, incorrect=0)
    diff, _ = select_target_difficulty(s_high, [1, 1, 1], dkt_prob=0.85, config=cfg)
    assert diff == "hard"


def test_storage_persistence_student_isolation_and_duplicate_prevention(tmp_path):
    store = PracticeStore(tmp_path / "test_practice.db")
    store.record_attempt(
        attempt_id="att-1",
        student_id="stu-A",
        question_id="DEMO-165-M1",
        skill_id="165",
        submitted_answer="5x + 8",
        correct=True,
        difficulty="medium",
    )
    with pytest.raises(DuplicateAttemptError):
        store.record_attempt(
            attempt_id="att-1",
            student_id="stu-A",
            question_id="DEMO-165-M1",
            skill_id="165",
            submitted_answer="5x + 8",
            correct=True,
            difficulty="medium",
        )

    assert len(store.get_student_attempts("stu-A")) == 1
    assert len(store.get_student_attempts("stu-B")) == 0


def test_cold_start_and_calibrated_vs_uncalibrated_dkt_integration(tmp_path, real_dkt_artifacts):
    model, meta = real_dkt_artifacts
    store = PracticeStore(tmp_path / "cal_test.db")
    qb = QuestionBank()

    # With calibration artifact present
    rec_cal = AdaptiveRecommender(
        question_bank=qb,
        store=store,
        dkt_model=model,
        metadata=meta,
        temperature_path=Settings.SAVED_MODELS_DIR / "dkt_temperature.json",
    )
    # Cold start: no attempts yet -> cold_start=True, raw_probability=None
    cold = rec_cal.recommend_next("stu-cold", record_history=False)
    assert cold["prediction"]["cold_start"] is True
    assert cold["prediction"]["raw_probability"] is None
    assert "no prior practice history" in cold["explanation"].lower()

    # Submit 1 attempt -> genuine DKT-LSTM calibrated prediction
    q_id = cold["question"]["question_id"]
    q_obj = qb.get_question(q_id)
    sub = rec_cal.submit_attempt("stu-cold", "att-c1", q_id, q_obj.correct_answer)
    assert sub["is_correct"] is True
    next_pred = sub["next_recommendation"]["prediction"]
    assert next_pred["cold_start"] is False
    assert next_pred["is_calibrated"] is True
    assert 0.0 <= next_pred["raw_probability"] <= 1.0
    assert 0.0 <= next_pred["calibrated_probability"] <= 1.0

    # Without calibration artifact -> explicitly uncalibrated
    rec_uncal = AdaptiveRecommender(
        question_bank=qb,
        store=store,
        dkt_model=model,
        metadata=meta,
        temperature_path=tmp_path / "nonexistent_temp.json",
    )
    uncal_rec = rec_uncal.recommend_next("stu-cold", record_history=False)
    assert uncal_rec["prediction"]["is_calibrated"] is False
    assert uncal_rec["prediction"]["calibrated_probability"] is None
    assert 0.0 <= uncal_rec["prediction"]["raw_probability"] <= 1.0
    assert "uncalibrated" in uncal_rec["explanation"].lower()


def test_repetition_prevention_cooldown_and_fallback(tmp_path, real_dkt_artifacts):
    model, meta = real_dkt_artifacts
    store = PracticeStore(tmp_path / "rep_test.db")
    qb = QuestionBank()
    rec = AdaptiveRecommender(
        question_bank=qb,
        store=store,
        dkt_model=model,
        metadata=meta,
        cooldown_steps=3,
    )

    # Cooldown prevents recommending the same question back-to-back without submission
    r1 = rec.recommend_next("stu-rep", skill_filter="165", record_history=True)
    r2 = rec.recommend_next("stu-rep", skill_filter="165", record_history=True)
    r3 = rec.recommend_next("stu-rep", skill_filter="165", record_history=True)
    assert len({r1["question"]["question_id"], r2["question"]["question_id"], r3["question"]["question_id"]}) == 3

    # Answer all 6 questions for skill 165 (mark first one wrong, rest correct)
    all_165 = qb.get_questions_for_skill("165")
    for idx, q in enumerate(all_165):
        ans = "WRONG_ANSWER" if idx == 0 else q.correct_answer
        store.record_attempt(
            attempt_id=f"rep-att-{idx}",
            student_id="stu-rep",
            question_id=q.question_id,
            skill_id=q.skill_id,
            submitted_answer=ans,
            correct=(idx != 0),
            difficulty=q.difficulty,
        )

    # All alternatives exhausted -> documented fallback to previously missed question
    fb = rec.recommend_next("stu-rep", skill_filter="165", record_history=False)
    assert fb["is_repeat"] is True
    assert fb["fallback_reason"] == "repeat_incorrect"
    assert fb["question"]["question_id"] == all_165[0].question_id
    assert "revisiting" in fb["explanation"].lower()


def test_full_practice_workflow_and_test_data_isolation(tmp_path, real_dkt_artifacts):
    model, meta = real_dkt_artifacts
    store = PracticeStore(tmp_path / "workflow.db")
    qb = QuestionBank()
    rec = AdaptiveRecommender(question_bank=qb, store=store, dkt_model=model, metadata=meta)

    # Verify new student starts with zero history (never seeded from test split)
    assert store.get_student_attempts("live-student-1") == []

    # Step 1: Recommend on skill 166
    rec1 = rec.recommend_next("live-student-1", skill_filter="166", record_history=True)
    q1_id = rec1["question"]["question_id"]

    # Step 2: Submit incorrect answer -> mastery drops, next recommendation does not repeat q1_id
    res1 = rec.submit_attempt("live-student-1", "wf-1", q1_id, "WRONG")
    assert res1["is_correct"] is False
    assert res1["attempt"]["question_id"] == q1_id
    assert res1["next_recommendation"]["question"]["question_id"] != q1_id

    # Step 3: Verify recommender source files never reference test dataset files
    recommender_dir = Settings.BASE_DIR / "src" / "recommender"
    for py_file in recommender_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "sequences_test.npz" not in content
        assert "test_interactions.csv" not in content


def test_unmapped_skills_and_no_eligible_questions(tmp_path, real_dkt_artifacts):
    model, meta = real_dkt_artifacts
    store = PracticeStore(tmp_path / "unmapped.db")
    qb = QuestionBank()
    rec = AdaptiveRecommender(question_bank=qb, store=store, dkt_model=model, metadata=meta)

    # Record 3 failed attempts on an unmapped skill ('99999') not in QuestionBank
    for i in range(3):
        store.record_attempt(
            attempt_id=f"unmap-{i}",
            student_id="stu-unmapped",
            question_id=f"EXT-Q-{i}",
            skill_id="99999",
            submitted_answer="wrong",
            correct=False,
            difficulty="medium",
        )

    # Mixed mapped/unmapped: must NOT crash, preserves '99999' in weak_topics, recommends a mapped skill
    res = rec.recommend_next("stu-unmapped", record_history=False)
    assert res["no_recommendation"] is False
    assert res["question"] is not None
    assert res["question"]["skill_id"] in qb.list_skill_ids()
    weak_ids = [t["skill_id"] for t in res["weak_topics"]]
    assert "99999" in weak_ids

    # Filtering specifically to an unmapped skill returns documented no-recommendation payload
    no_rec = rec.recommend_next("stu-unmapped", skill_filter="99999", record_history=False)
    assert no_rec["no_recommendation"] is True
    assert no_rec["question"] is None
    assert no_rec["fallback_reason"] == "no_eligible_questions"
    assert "99999" in [t["skill_id"] for t in no_rec["weak_topics"]]


def test_sqlite_connection_cleanup_wal_rollback_and_concurrency(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import sqlite3

    db_path = tmp_path / "concurrent.db"
    store = PracticeStore(db_path)

    # Verify WAL journal mode enabled on init
    with store._connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    # Verify non-duplicate IntegrityError (NOT NULL violation) is NOT misclassified as DuplicateAttemptError
    with pytest.raises(sqlite3.IntegrityError) as exc_info:
        store.record_attempt(
            attempt_id="att-null",
            student_id=None,  # violates NOT NULL
            question_id="DEMO-165-E1",
            skill_id="165",
            submitted_answer="8x",
            correct=True,
            difficulty="easy",
        )
    assert not isinstance(exc_info.value, DuplicateAttemptError)
    # Rollback ensures partial row was not committed
    assert store.get_student_attempts("None") == []

    # Concurrent writes from multiple threads
    def _write(idx: int) -> None:
        store.record_attempt(
            attempt_id=f"conc-{idx}",
            student_id="stu-conc",
            question_id=f"Q-{idx}",
            skill_id="165",
            submitted_answer="8x",
            correct=(idx % 2 == 0),
            difficulty="easy",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_write, range(12)))

    # Reopen database and verify persistence
    reopened = PracticeStore(db_path)
    assert len(reopened.get_student_attempts("stu-conc")) == 12


def test_non_default_initial_difficulty_rationale():
    cfg_easy = DifficultyConfig(initial_difficulty="easy")
    s_new = SkillMasteryState("165", "Algebraic Simplification", attempts=0)
    diff, rationale = select_target_difficulty(s_new, [], dkt_prob=None, config=cfg_easy)
    assert diff == "easy"
    assert "easy" in rationale.lower()
    assert "medium" not in rationale.lower()

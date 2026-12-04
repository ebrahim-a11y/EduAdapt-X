# EduAdapt-X — Phase 6: Adaptive Recommendation Engine Technical Report

## 1. Architecture Overview

Phase 6 implements a modular adaptive practice and recommendation engine inside `src/recommender/`:
- `src/recommender/question_bank.py` + `data/demo_question_bank.json`: Separate synthetic demonstration question bank (`36` questions across `6` ASSISTments `skill_id`s, `3` difficulty levels).
- `src/recommender/mastery.py`: Independent Beta-Binomial topic mastery estimator and weak-topic prioritization.
- `src/recommender/storage.py`: Student-isolated SQLite store (`PracticeStore`) for persistent attempts, duplicate-submission prevention, and separate recommendation history.
- `src/recommender/engine.py`: `AdaptiveRecommender` integrating mastery, gradual difficulty adaptation, repetition/cooldown controls, live DKT-LSTM predictions, optional Phase 5 temperature calibration, and evidence-based explanations.

---

## 2. Topic Mastery Estimation (Beta-Binomial)

Mastery is computed independently of DKT-LSTM probabilities using a conjugate Beta-Binomial model per `(student_id, skill_id)`:
- **Prior:** $\alpha_0 = 2.0, \beta_0 = 2.0$ (symmetric prior centered at $0.50$).
- **Updates:** Correct attempt increments $\alpha$ by $1$; incorrect attempt increments $\beta$ by $1$.
- **Posterior Mean Mastery:** $\hat{m} = \frac{\alpha_0 + c}{\alpha_0 + \beta_0 + n}$
- **Posterior Std. Dev.:** $\sqrt{\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}}$
- **Limitation:** Treats all historical attempts on a skill equally without exponential time decay; temporal dynamics are captured separately by DKT-LSTM.

---

## 3. Weak-Topic Identification

Skills are categorized and ranked using configurable thresholds (`weak_threshold = 0.65`, `mastered_threshold = 0.80`, `min_attempts_confident = 2`):
- **`weak`:** `attempts >= 2` and `mastery < 0.65` (highest priority, weighted by evidence strength).
- **`insufficient_data`:** `attempts < 2` (moderate exploration priority; never treated as mastered or failed).
- **`developing`:** `mastery >= 0.65` and not yet `mastered`.
- **`mastered`:** `mastery >= 0.80` and `attempts >= 3` (lowest priority).

---

## 4. Difficulty Adaptation & Repetition Controls

### 4.1 Gradual Difficulty Adaptation (`DifficultyConfig`)
- **Initial (`attempts < 2`):** Safe `"medium"` difficulty so a single attempt never causes an aggressive jump.
- **Increase to `"hard"`:** Requires `attempts >= 3`, `mastery >= 0.75`, recent accuracy (last 3) `>= 0.67`, and DKT probability `>= 0.70` (when available).
- **Reduce to `"easy"`:** Requires `attempts >= 2` and (`mastery < 0.50` OR recent accuracy `<= 0.34` OR DKT probability `< 0.45` with `mastery < 0.60`).
- **Otherwise:** `"medium"`.

### 4.2 Repetition Prevention, Cooldowns & Fallbacks
- Excludes previously answered questions and questions recommended within the last `cooldown_steps = 3` recommendations.
- Documented fallback order when candidates are exhausted:
  1. `cooldown_relaxed`: unanswered questions even if recently recommended.
  2. `repeat_incorrect`: previously missed questions (oldest first), flagged with `is_repeat = True` and explained to the student.
  3. `repeat_oldest`: oldest previously seen question for review.

---

## 5. Demonstration Question Bank & Dataset Separation

- **Question Bank Source:** `data/demo_question_bank.json` (`source = "synthetic_demonstration"`, `is_assistments_original = false`).
- **Skills Covered:** `165` (Algebraic Simplification), `166` (Algebraic Solving), `12` (Mean), `13` (Median), `163` (Absolute Value), `18` (Probability of a Single Event) — 6 questions per skill (`2 easy`, `2 medium`, `2 hard`).
- **Answer Security:** `Question.to_public_dict()` strips `correct_answer` and `explanation` before submission.
- **Strict Test-Data Isolation:** Verified by automated tests that no module in `src/recommender/` reads `sequences_test.npz` or `test_interactions.csv`, and live student histories start empty in SQLite.

---

## 6. DKT-LSTM & Phase 5 Integration

- Loads `models/saved/dkt_lstm.keras` and `data/processed/metadata.json` via `src.inference.predict.load_dkt_artifacts()`.
- Loads `models/saved/dkt_temperature.json` (`T = 0.9965`) if present; marks `is_calibrated = True` only when loaded validly, otherwise falls back to uncalibrated probabilities with `is_calibrated = False`.
- Cold-start students (`0` attempts) receive `cold_start = True` and `raw_probability = None` so fallback priors are never mistaken for genuine DKT predictions.

---

## 7. Automated Test Results & Audit Corrections

### Audit Corrections Applied
1. **Unmapped-Skill Handling (`engine.py`):** Filtered `candidate_topics` to skills with available questions while preserving unmapped skills in `weak_topics` and returning a documented `no_recommendation: True` payload when no eligible questions exist.
2. **SQLite Lifecycle & Concurrency (`storage.py`):** Wrapped `_connect()` in a `@contextmanager` with `timeout=30.0`, explicit commit/rollback, guaranteed `conn.close()`, and WAL journal mode enabled once at initialization.
3. **Narrow `DuplicateAttemptError` (`storage.py`):** Restricted `DuplicateAttemptError` to `attempt_id` uniqueness violations only, re-raising other `sqlite3.IntegrityError`s untouched.
4. **Dynamic Initial Difficulty Rationale & Consistent Tie-Breaking (`engine.py`):** Interpolated `config.initial_difficulty` in rationale text and aligned ascending `question_id` tie-breaking across `recommend_next` and `_select_question_for_skill`.

### Test Results
- `.\.venv\Scripts\python.exe -m pytest tests/test_phase6.py -v`: **11 passed, 0 failed** (`57.68s`).
- Full project suite (`.\.venv\Scripts\python.exe -m pytest -v`): **37 passed, 0 failed** (Phases 1–6).

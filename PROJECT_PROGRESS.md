# EduAdapt-X — Project Progress Report

## Current Status
- **Active Phase:** Phase 8 — End-to-End Integration, System Validation & QA (Completed — All 3 Verification Levels PASS)
- **Next Phase:** Phase 9 — Final Documentation and GitHub Preparation

---

## Phase 1: Workspace Inspection and Project Foundation

### 1. Environment Information
- **OS:** Windows 11
- **Hardware:** 8 GB RAM (`TotalVisibleMemorySize: 7,271,760 KB`, ~6.93 GB usable; no dedicated GPU)
- **Python:** Python 3.11.9 (`C:\Users\ebrah\AppData\Local\Programs\Python\Python311\python.exe`)
- **Virtual Environment:** `.venv` created in workspace (`pip 24.0`)
- **Git:** `git version 2.56.1.windows.2` (initialized local repository)
- **Installed Key Packages:**
  - `tensorflow==2.17.1` (CPU-compatible on Windows)
  - `numpy==1.26.4`
  - `pandas==2.2.3`
  - `scikit-learn==1.5.2`
  - `matplotlib==3.9.4`
  - `flask==3.1.3`, `flask-sqlalchemy==3.1.1`, `flask-login==0.6.3`, `flask-wtf==1.2.2`
  - `python-dotenv==1.0.1`, `pytest==8.4.2`

### 2. Dataset Inspection (`data/raw/skill_builder_data_corrected_collapsed.csv`)
- **Original Location:** Found in workspace root (`skill_builder_data_corrected_collapsed.csv`), moved intact to `data/raw/skill_builder_data_corrected_collapsed.csv`.
- **File Size:** 61.43 MB (64,412,812 bytes)
- **Encoding:** `latin-1` (UTF-8 decoding failed at byte `0x80`, position 81139)
- **Dimensions:** 346,860 rows × 31 columns
- **Columns:** `Unnamed: 0`, `order_id`, `assignment_id`, `user_id`, `assistment_id`, `problem_id`, `original`, `correct`, `attempt_count`, `ms_first_response`, `tutor_mode`, `answer_type`, `sequence_id`, `student_class_id`, `position`, `type`, `base_sequence_id`, `skill_id`, `skill_name`, `teacher_id`, `school_id`, `hint_count`, `hint_total`, `overlap_time`, `template_id`, `answer_id`, `answer_text`, `first_action`, `bottom_hint`, `opportunity`, `opportunity_original`
- **Unique Students (`user_id`):** 4,217
- **Unique Questions (`problem_id`):** 26,688
- **Unique `skill_id` Tags:** 149 (includes collapsed multi-skill tags such as `"1_13"`)
- **Unique `skill_name` Values:** 101
- **Correctness (`correct`):** `1` = 223,818 (64.53%), `0` = 123,042 (35.47%), 0 missing
- **Missing Values:**
  - `skill_id`: 63,755 (18.38%)
  - `skill_name`: 72,270 (20.84%)
  - `answer_id`: 306,818 (88.46%)
  - `answer_text`: 77,630 (22.38%)
  - `bottom_hint`: 287,003 (82.74%)
  - `opportunity_original`: 71,402 (20.59%)

### 3. Files Created / Moved
- Moved `skill_builder_data_corrected_collapsed.csv` -> `data/raw/skill_builder_data_corrected_collapsed.csv`
- Created modular directory tree (`app/`, `data/`, `docs/`, `models/`, `notebooks/`, `reports/`, `src/`, `tests/`)
- Created `.gitignore`, `.env.example`, `requirements.txt`, `README.md`, `PROJECT_PROGRESS.md`
- Created `src/config/settings.py`, `src/data/inspect_dataset.py`, package `__init__.py` files, and `tests/test_environment.py`

### 4. Test Results & Known Problems
- **`src.data.inspect_dataset`:** PASSED (successfully inspected `data/raw/skill_builder_data_corrected_collapsed.csv` using `latin-1` fallback).
- **`pytest -v` (`tests/test_environment.py`):** **3 passed, 1 failed**:
  - `test_project_directories_exist`: PASSED
  - `test_core_files_exist`: PASSED
  - `test_raw_dataset_present`: PASSED
  - `test_essential_packages_importable`: FAILED — `ImportError: Could not find the DLL(s) 'msvcp140_1.dll'` when importing `tensorflow` (both `msvcp140.dll` and `msvcp140_1.dll` are absent from `C:\Windows\System32`).
- **Action Required (Administrator UAC):** Installing `Microsoft.VCRedist.2015+.x64` via `winget` failed with exit code 50 because it requires Windows Administrator elevation. Run `winget install --id Microsoft.VCRedist.2015+.x64 -e` in an **Administrator** PowerShell (or run the Microsoft Visual C++ 2015–2022 Redistributable x64 installer), then re-run `.\.venv\Scripts\python.exe -m pytest -v` to verify 4/4 pass before starting Phase 2.
- **Python was not pre-installed:** Installed Python 3.11.9 (user scope, without AllUsers launcher) via `winget` so TensorFlow 2.17.1 and all scientific packages work cleanly.
- **CSV Encoding:** The raw ASSISTments CSV uses `latin-1` encoding rather than `utf-8`; `inspect_dataset.py` handles this with a fallback.
- **Low Free RAM at Inspection Time:** ~544 MB free physical memory out of ~6.93 GB usable; we will keep batch sizes (`32`) and sequence lengths (`50`) small and avoid holding duplicate DataFrames in memory during Phase 2+.

---

## Phase 2: Data Preprocessing and Exploration

### 1. Implemented Pipeline
- **`src/data/preprocess.py`:**
  - `load_raw_dataset`: `utf-8` / `latin-1` fallback, drops `Unnamed: 0`.
  - `analyze_missing_and_duplicates`: audits raw nulls and duplicate rows (0 exact duplicates, 0 key duplicates).
  - `clean_interactions`: drops rows missing required fields (`user_id`, `order_id`, `problem_id`, `skill_id`, `correct`), enforces binary `{0,1}` correctness, sorts chronologically per student by `order_id`, and filters students with `< 2` interactions.
  - `split_students`: student-level 70% / 15% / 15% split (`seed=42`).
  - `build_vocabularies`: fits `skill_to_idx` (`1..149`, `0` reserved for `<PAD_OR_UNK>`) on training split only.
  - `add_causal_features`: computes strictly causal `prior_attempts`, `prior_correct_rate`, `prior_skill_attempts`, and `prior_skill_correct_rate` using only past interactions (`t' < t`).
  - `build_sequences`: slices student histories into padded next-step prediction windows (`MAX_SEQ_LEN=50`).
  - `verify_no_leakage`: asserts zero student overlap across splits and monotonic `order_id` per student.
- **`src/data/eda.py`:** generates 4 exploratory plots in `reports/figures/` and `reports/dataset_report.md`.

### 2. Processed Dataset Summary (Actual Output)
- **Cleaned Rows:** 282,969 (from 346,860 raw rows)
- **Unique Students:** 4,027 | **Unique Skill Tags:** 149 | **Unique Questions (`problem_id`):** 17,748
- **Train:** 2,819 students | 201,799 interactions | 65.72% correct | 5,770 sequences | 198,980 valid targets | 0 unseen skills
- **Val:** 604 students | 44,791 interactions | 66.80% correct | 1,262 sequences | 44,187 valid targets | 0 unseen skills
- **Test:** 604 students | 36,379 interactions | 65.24% correct | 1,108 sequences | 35,775 valid targets | 0 unseen skills
- **Leakage Checks:** All 6 checks (`disjoint_train_val`, `disjoint_train_test`, `disjoint_val_test`, `chronological_train`, `chronological_val`, `chronological_test`) = `True`

### 3. Files Created
- `src/data/preprocess.py`
- `src/data/eda.py`
- `tests/test_preprocessing.py`
- `data/processed/{train,val,test}_interactions.csv`, `data/processed/sequences_{train,val,test}.npz`, `data/processed/metadata.json`
- `reports/dataset_report.md` and `reports/figures/eda_*.png` (4 figures)

### 4. Test Results & Known Problems
- **`pytest tests/test_preprocessing.py -v`:** **5 passed** (`1.52s`).
- **`pytest tests/test_environment.py -v`:** **3 passed, 1 failed** (`test_essential_packages_importable` still fails on `tensorflow` due to missing `msvcp140_1.dll` — VC++ Redistributable not yet installed by Administrator).

---

## Phase 3: Baseline and DKT

### 1. Implemented Models & Modules
- **Logistic Regression Baseline (`src/models/baseline.py`, `src/models/train_baseline.py`):**
  - Uses pre-attempt causal features only (`skill_idx` one-hot encoded + `prior_attempts`, `prior_correct_rate`, `prior_skill_attempts`, `prior_skill_correct_rate`), avoiding target leakage.
  - Tuned `C` (`0.1, 1.0, 10.0`) on the validation split (`44,187` samples); `C = 1.0` achieved best validation ROC-AUC (`0.7353`).
  - Saved to `models/saved/baseline_logreg.joblib`.
- **Deep Knowledge Tracing — DKT-LSTM (`src/models/dkt_model.py`, `src/models/train_dkt.py`):**
  - Interaction encoding (`2 * 149 + 1 = 299` tokens, `0` = padding) -> `Embedding(64)` -> `LSTM(64, return_sequences=True, dropout=0.2)` -> `Dense(150, sigmoid)` -> `TargetSkillGather`.
  - Trained with `Adam(lr=1e-3)`, `batch_size=32`, masked BCE via `sample_weight=mask`, and `EarlyStopping(patience=3)`.
  - Stopped early at Epoch 13, restoring Epoch 10 weights (`best_val_loss = 0.3744`, `best_val_auc = 0.7548`).
  - Saved to `models/saved/dkt_lstm.keras`.
- **Evaluation & Visualizations (`src/models/evaluate.py`, `reports/model_evaluation.md`):**
  - Evaluated both models on `35,775` valid next-step test targets:
    - Logistic Regression: Accuracy `0.7132`, Precision `0.7317`, Recall `0.8876`, F1 `0.8021`, ROC-AUC `0.7240`, Log Loss `0.5684`.
    - DKT-LSTM: Accuracy `0.7263`, Precision `0.7471`, Recall `0.8801`, F1 `0.8082`, ROC-AUC `0.7482`, Log Loss `0.5480`.
  - Generated 5 evaluation plots in `reports/figures/` and `reports/test_metrics.json`.
- **Inference (`src/inference/predict.py`):**
  - Loads `dkt_lstm.keras` and `metadata.json`, handles cold-start histories, and predicts next-question correctness probability.

### 2. Test Results
- **`pytest -v` (Full Suite):** **14 passed** in `45.37s` (`tests/test_environment.py`: 4, `tests/test_preprocessing.py`: 5, `tests/test_models.py`: 5).

---

## Phase 4: Self-Attentive Knowledge Tracing (SAKT)

### 1. Implemented Architecture & Leakage Prevention
- **`src/models/sakt_model.py` & `src/models/train_sakt.py`:**
  - **Q/K/V Alignment:** Queries ($Q$) use `ExerciseEmbedding(target_skills)` + `PositionalEmbedding`; Keys ($K$) and Values ($V$) use `InteractionEmbedding(interaction_tokens)` + `PositionalEmbedding`. Target correctness is never exposed to the model.
  - **Causal & Padding Masking:** `CausalPaddingAttentionMask` combines a lower-triangular causal mask (`k <= t`) with a non-padding key mask (`interaction_tokens != 0`) and passes it to `MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.2)`.
  - **Training:** `Adam(lr=1e-3)`, `batch_size=32`, masked BCE via `sample_weight=mask`, `EarlyStopping(patience=3)`. Ran `20 / 20` epochs, restoring Epoch 17 (`best_val_loss = 0.3824`, `best_val_auc = 0.7406`). Saved to `models/saved/sakt.keras`.
- **Evaluation (`src/models/evaluate_sakt.py`, `reports/sakt_evaluation.md`):**
  - Held-out test set (`n = 35,775` valid targets): Accuracy `0.7174`, Precision `0.7323`, Recall `0.8960`, F1 `0.8060`, ROC-AUC `0.7324`, Log Loss `0.5613`.
  - Generated 5 SAKT & 3-model comparison plots in `reports/figures/` and `reports/test_metrics_3models.json`.
- **Inference (`src/inference/predict.py`):**
  - Added `load_sakt_artifacts` and `predict_next_correctness_sakt` while preserving all DKT inference functions.
- **AKT Status:** Not implemented in Phase 4 to prioritize a thoroughly verified SAKT implementation within CPU/RAM constraints; documented as future work.

### 2. Test Results
- **`pytest -v` (Full Suite):** **19 passed** in `41.40s` (`test_environment.py`: 4, `test_preprocessing.py`: 5, `test_models.py`: 5, `test_sakt.py`: 5).

---

## Phase 5: Uncertainty, Calibration, and Explainability

### 1. Implemented Modules
- **Monte Carlo Dropout (`src/uncertainty/mc_dropout.py`):** 30 stochastic forward passes (`training=True`, weights unchanged) computing mean probability, std. dev., predictive entropy, mean entropy, and mutual information.
- **Temperature Scaling (`src/uncertainty/calibration.py`):** Scalar temperature fitted on validation logits only (`T = 0.9965`, saved to `models/saved/dkt_temperature.json`) with Log Loss, Brier Score, and ECE.
- **Integrated Gradients (`src/explainability/integrated_gradients.py`):** 50-step trapezoidal integration w.r.t. continuous `interaction_embedding` vectors with zero-embedding baseline, padding masking, and completeness verification.
- **Inference & Evaluation (`src/inference/predict.py`, `src/uncertainty/evaluate_phase5.py`):** Added `predict_dkt_with_uncertainty_and_explanation` and generated 4 Phase 5 plots + `reports/phase5_metrics.json` + `reports/phase5_uncertainty_calibration_explainability.md`.

### 2. Test Results
- **`pytest tests/test_phase5.py -v`:** **7 passed** (including input validation, boundary warnings, and validation-only fitting checks; full suite **26/26**).

---

## Phase 6: Adaptive Recommendation Engine

### 1. Implemented Modules
- **Synthetic Demonstration Question Bank (`data/demo_question_bank.json`, `src/recommender/question_bank.py`):** 36 synthetic questions across 6 ASSISTments skill IDs (`165`, `166`, `12`, `13`, `163`, `18`), 3 difficulty levels (`easy`, `medium`, `hard`), clearly labeled `synthetic_demonstration` (`is_assistments_original=False`), with `to_public_dict()` hiding answers before submission.
- **Topic Mastery & Weak-Topic Identification (`src/recommender/mastery.py`):** Independent Beta-Binomial estimator ($\alpha_0=2.0, \beta_0=2.0$) and priority ranking distinguishing `weak`, `insufficient_data`, `developing`, and `mastered`.
- **Persistent Practice Storage (`src/recommender/storage.py`):** Student-isolated SQLite `PracticeStore` with duplicate `attempt_id` prevention (`DuplicateAttemptError`) and separate recommendation history.
- **Adaptive Recommender (`src/recommender/engine.py`):** Integrates Beta-Binomial mastery, gradual difficulty adaptation (`DifficultyConfig`), cooldown/repetition prevention with documented fallbacks, live DKT-LSTM inference, optional Phase 5 temperature calibration, and evidence-based explanations.

### 2. Test Results & Audit Corrections
- Applied Phase 6 audit corrections: unmapped-skill filtering with documented `no_recommendation` fallback, explicit SQLite connection closing + WAL mode + 30s timeout, narrowed `DuplicateAttemptError`, dynamic `initial_difficulty` rationale, and consistent ascending `question_id` tie-breaking.
- **`pytest tests/test_phase6.py -v`:** **11 passed** in `57.68s`.
- **Full Project Suite (`pytest -v`):** **37 passed, 0 failed** across Phases 1–6.

---

## Phase 7: Full-Stack Flask Application and Database

### 1. Implemented Architecture & Modules
- **Application Factory & Extensions (`app/__init__.py`, `app/extensions.py`, `run.py`):**
  - Modular Flask factory with `Flask-SQLAlchemy`, `Flask-Login`, `Flask-WTF` (`CSRFProtect`), `HttpOnly`/`SameSite=Lax` session cookies, environment-based `SECRET_KEY`, custom `403`/`404`/`500` error pages, and secure CLI commands (`flask create-teacher`, `flask assign-student`) with no hardcoded default passwords.
- **Database Models (`app/models.py`):**
  - `User` (hashed passwords via Werkzeug, `student` and `teacher` roles) and `TeacherStudentAssignment` (explicit teacher-to-student authorization).
  - Reuses Phase 6 SQLite `PracticeStore` (`src/recommender/storage.py`) for chronological attempts and recommendation history without duplicating tables.
- **Blueprints & Service Layer (`app/services.py`, `app/blueprints/`):**
  - `auth.py`: Student registration, student/teacher login, CSRF-protected POST logout, `@role_required`.
  - `student.py`: Real-data Student Dashboard (Chart.js mastery chart, topic status, cold-start notice, recent attempts) and AI Insights page (DKT-LSTM calibrated probability, MC Dropout uncertainty, Integrated Gradients top contributors).
  - `practice.py`: Interactive adaptive practice reusing Phase 6 `AdaptiveRecommender`, hiding answers prior to submission, server-side `pending_attempt` verification preventing tampering/duplicate submissions, and immediate mastery/history updates.
  - `teacher.py`: Teacher Dashboard restricted to assigned students (`TeacherStudentAssignment`), class accuracy & topic-wise mastery summaries, search filter, and individual student telemetry (`403` for unassigned students).
- **Frontend (`app/templates/`, `app/static/css/style.css`):** Responsive Bootstrap 5 + Chart.js templates where every button, link, and form performs its advertised action.

### 2. Test Results & Audit Corrections
- Applied Phase 7 audit corrections:
  1. Added `record_next_recommendation=False` in `practice.submit_answer()` so submitting an answer does not burn an unseen recommendation in cooldown.
  2. Replaced `redirect(...), 400` with a styled `errors/400.html` response.
  3. Set `session.permanent = True` on login to enforce `PERMANENT_SESSION_LIFETIME` (4 hours).
  4. Replaced hardcoded `debug=True` in `run.py` with environment-controlled `get_debug_mode()` (defaults to `False`).
  5. Guarded `int(user_id)` in `load_user()` against malformed session IDs.
- **`pytest tests/test_phase6.py tests/test_phase7_app.py -v`:** **17 passed, 0 failed** (11 Phase 6 + 6 Phase 7 tests including recommendation-history integrity, styled 400, permanent session, CSRF enforcement, defensive `load_user`, CLI commands, teacher search/aggregation, and incorrect/empty submissions).
- **Full Project Suite (`pytest -v`):** **43 passed, 0 failed** across Phases 1–7.

---

## Phase 8: End-to-End Integration, System Validation & QA

### 1. Validation Evidence & Fixes
- **Branch:** `phase8-end-to-end-validation` (based on `phase7-fullstack-app` commit `e3f321b`).
- **Critical Resilience & Logging Fix:** Added graceful degradation + diagnostic `logger.exception(...)` logging when `dkt_lstm.keras` is unavailable or inference/Integrated Gradients raises an exception (`src/recommender/engine.py`, `app/services.py`, `insights.html`, `student_detail.html`) so the app never crashes with 500, leaks tracebacks, or fabricates predictions.
- **Level 1 (Automated):** `pytest -v` → **47 passed, 0 failed, 0 skipped** (including `tests/test_phase8_e2e.py` verifying Flask application/service reinitialization persistence against the same SQLite databases, missing-artifact and runtime inference/IG failure fallbacks, role-escalation protection, 3-model availability, and no forbidden research/test dataset filename references in live application and recommender source).
- **Level 2 (Live Runtime HTTP):** Started live Flask server on `127.0.0.1:5055` and verified real HTTP `200` flow across `/`, `/register`, `/login`, `/student/dashboard`, `/practice/`, `/practice/submit`, `/student/insights`, and `/logout`.
- **Level 3 (Manual Browser):** **PASS** — Verified student registration/login, dashboard & mastery, hidden-answer practice, correct/incorrect grading & updates, AI Insights, logout/login persistence, CLI teacher creation (`teacher1`), assignment of `ahmee` to `teacher1`, teacher dashboard/search/details, and access denial for unassigned student `ali`.
- **Report:** `reports/phase8_end_to_end_validation.md`.

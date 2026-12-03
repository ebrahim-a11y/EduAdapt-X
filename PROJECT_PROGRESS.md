# EduAdapt-X — Project Progress Report

## Current Status
- **Active Phase:** Phase 1 — Workspace Inspection and Project Foundation (Blocked on VC++ Redistributable for TensorFlow)
- **Next Phase:** Phase 2 — Data Preprocessing and Exploration (after Phase 1 `pytest` passes 4/4)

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

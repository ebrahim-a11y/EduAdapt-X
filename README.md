# EduAdapt-X

**An Explainable, Uncertainty-Aware and Adaptive Knowledge Tracing System Using Deep Learning**

## Overview

EduAdapt-X is an AI-powered adaptive learning platform that analyzes students' historical question-answer interactions to:
- Track learning progress and estimate topic-level mastery
- Predict the probability of answering future questions correctly (Logistic Regression baseline, DKT with LSTM, SAKT)
- Quantify prediction uncertainty and calibrate probabilities (Monte Carlo Dropout, Temperature Scaling)
- Explain predictions using feature attribution (Integrated Gradients)
- Recommend personalized practice questions and adapt difficulty
- Provide student and teacher dashboards via a Flask + SQLite web application

## Hardware & Environment Target

- **OS:** Windows 11
- **RAM:** 8 GB (CPU-optimized training with configurable batch sizes and sequence lengths)
- **Python:** 3.11 (virtual environment `.venv`)

## Project Structure

```text
EduAdapt-X/
├── app/                    # Flask web application (blueprints, templates, static assets)
├── data/
│   ├── raw/                # Original ASSISTments CSV (preserved untouched)
│   └── processed/          # Cleaned datasets and sequence splits
├── docs/                   # Architecture, ER/use-case diagrams, reports
├── models/
│   └── saved/              # Trained model weights and artifacts
├── notebooks/              # Exploratory notebooks
├── reports/
│   └── figures/            # Evaluation and EDA plots
├── src/
│   ├── config/             # Environment and hyperparameter configuration
│   ├── data/               # Dataset inspection and preprocessing pipeline
│   ├── models/             # Baseline, DKT, SAKT implementations
│   ├── uncertainty/        # MC Dropout and Temperature Scaling
│   ├── explainability/     # Integrated Gradients and attribution
│   ├── recommender/        # Adaptive question recommendation engine
│   └── utils/              # Shared helpers
├── tests/                  # Automated pytest suite
├── .env.example            # Example environment variables
├── .gitignore
├── PROJECT_PROGRESS.md     # Phase-by-phase development log
└── requirements.txt
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
pytest
```

## Dataset

Place the ASSISTments 2009–2010 Skill Builder (Corrected, Collapsed Version) CSV at:
`data/raw/skill_builder_data_corrected_collapsed.csv`

## Running the Web Application (Phase 7)

1. Activate the virtual environment and copy `.env.example` to `.env`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   Copy-Item .env.example .env
   ```
2. Create a teacher account securely via CLI (no default hardcoded password):
   ```powershell
   $env:FLASK_APP = "app:create_app"
   flask create-teacher --username prof_ada --email ada@example.com --name "Prof. Ada"
   ```
3. Register a student via `/register`, then assign the student to the teacher:
   ```powershell
   flask assign-student --teacher prof_ada --student <student_username>
   ```
4. Launch the Flask application:
   ```powershell
   .\.venv\Scripts\python.exe run.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

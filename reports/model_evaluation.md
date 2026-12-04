# EduAdapt-X — Phase 3 Model Evaluation Report

## 1. Overview & Problem Formulation

In Knowledge Tracing, the goal is to model a student's evolving mastery over time from their chronological interaction sequence $((s_1, c_1), (s_2, c_2), \dots, (s_t, c_t))$ and predict the probability $P(c_{t+1} = 1 \mid s_{t+1}, \text{history}_{\le t})$ that the student will answer the next question on skill $s_{t+1}$ correctly.

All models in Phase 3 were trained on the **same student-level split** created in Phase 2 (2,819 train students / 604 validation students / 604 test students, `seed=42`, zero student overlap) and evaluated on the exact same **35,775 valid next-step test targets**.

---

## 2. Models Implemented

### 2.1 Baseline: Logistic Regression (`src/models/baseline.py`)
- **How it works:** Logistic Regression models the log-odds of a correct response as a linear combination of pre-attempt features passed through a sigmoid function.
- **Causal Features Used (No Target Leakage):**
  - `skill_idx` (one-hot encoded across the 149 training skill tokens; `handle_unknown="ignore"`).
  - `prior_attempts`: total prior interactions by the student before step $t$.
  - `prior_correct_rate`: student's cumulative accuracy before step $t$ (`0.5` prior at step 0).
  - `prior_skill_attempts`: student's prior attempts on the current `skill_id`.
  - `prior_skill_correct_rate`: student's cumulative accuracy on the current `skill_id`.
- **Excluded Features:** `attempt_count`, `ms_first_response`, and `hint_count` were excluded because they are observed *during/after* the current attempt.
- **Hyperparameter Tuning:** Regularization strength $C \in \{0.1, 1.0, 10.0\}$ was tuned on the validation set (`44,187` next-step interactions). `C = 1.0` achieved the highest validation ROC-AUC (`0.7353`).

### 2.2 Deep Knowledge Tracing: DKT-LSTM (`src/models/dkt_model.py`)
- **How it works:** DKT uses a Long Short-Term Memory (LSTM) recurrent neural network to maintain a continuous hidden state representing the student's latent knowledge state across time. Unlike Logistic Regression (which only sees summary counts), the LSTM learns sequential patterns such as forgetting, skill transfer, and recent streaks.
- **Architecture & Hyperparameters (CPU-Friendly):**
  - **Input Encoding:** Each past interaction $(s_t, c_t)$ is encoded as token $x_t = s_t + 149 \cdot c_t$ for $s_t > 0$ (`0` reserved for padding), giving an interaction vocabulary of `299`.
  - **Embedding Layer:** `Embedding(input_dim=299, output_dim=64)`
  - **Recurrent Layer:** `LSTM(units=64, return_sequences=True, dropout=0.2)`
  - **Output Projection:** `Dense(units=150, activation="sigmoid")` predicting mastery probabilities across all skills at each timestep.
  - **Target Gathering:** `TargetSkillGather` extracts the predicted probability for `target_skills[t]` as shape `(batch, 50, 1)`.
- **Training Procedure:**
  - **Loss:** Masked Binary Cross-Entropy via `sample_weight=mask` so padded positions (`mask = 0.0`) contribute zero loss and zero gradient.
  - **Optimizer:** `Adam(learning_rate=1e-3)`
  - **Batch Size & Epochs:** `batch_size=32`, max `epochs=20`, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`.
  - **Actual Training Run:** Stopped early at **Epoch 13**, restoring best weights from **Epoch 10** (`best_val_loss = 0.3744`, `best_val_auc = 0.7548`).

---

## 3. Held-Out Test Set Results (`n = 35,775` valid targets)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (`C=1.0`) | 0.7132 | 0.7317 | **0.8876** | 0.8021 | 0.7240 | 0.5684 |
| **DKT-LSTM** | **0.7263** | **0.7471** | 0.8801 | **0.8082** | **0.7482** | **0.5480** |

---

## 4. Observations & Limitations

1. **DKT Outperforms Baseline:** DKT-LSTM improves test ROC-AUC by **+0.0243** (`0.7482` vs `0.7240`) and reduces Log Loss by **-0.0204** (`0.5480` vs `0.5684`), demonstrating that sequential hidden-state modeling captures temporal learning dynamics beyond cumulative summary statistics.
2. **High Recall / Class Imbalance:** Both models show higher recall (`~0.88`) than precision (`~0.73–0.75`) because the dataset has ~65% positive (`correct=1`) responses.
3. **Limitations:**
   - Sequences longer than `MAX_SEQ_LEN=50` are split into 50-step windows for 8 GB RAM CPU efficiency, so cross-window memory is reset.
   - Predictions are not yet calibrated (Temperature Scaling) or uncertainty-quantified (Monte Carlo Dropout); these are scheduled for Phase 5.
   - Skill-level representations use collapsed `skill_id` tokens rather than question-level difficulty embeddings.

---

## 5. Generated Visualizations (`reports/figures/`)
- `dkt_training_loss.png` — DKT training vs. validation masked BCE loss across epochs
- `dkt_training_auc.png` — DKT training vs. validation ROC-AUC across epochs
- `test_confusion_matrices.png` — Test set confusion matrices for both models
- `test_roc_curves.png` — Test set ROC curve comparison
- `model_comparison.png` — Side-by-side metric comparison bar chart

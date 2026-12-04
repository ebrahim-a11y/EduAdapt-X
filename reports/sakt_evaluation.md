# EduAdapt-X — Phase 4 SAKT Evaluation Report

## 1. SAKT Architecture & Information Flow

Self-Attentive Knowledge Tracing (SAKT) models a student's learning history using scaled dot-product multi-head self-attention rather than a recurrent hidden state.

### 1.1 Query, Key, and Value Alignment (Zero Target Leakage)
Using the Phase 2 sequence arrays (`input_skills`, `input_correct`, `target_skills`, `target_correct`, `mask`):
- **Keys ($K$) and Values ($V$):** Derived from `interaction_tokens` at positions $0 \dots T-1$, where each token encodes a *historical* `(skill_t, correct_t)` pair ($x_t = s_t + 149 \cdot c_t$ for $s_t > 0$, and `0` for padding), summed with a learnable `PositionalEmbedding`.
- **Queries ($Q$):** Derived from `target_skills` at positions $0 \dots T-1$ (representing $s_{t+1}$, the skill of the *next* question to be predicted), summed with the same `PositionalEmbedding`.
- **No Target Leakage:** The query at timestep $t$ only knows *which* skill $s_{t+1}$ is being asked; it never receives the target correctness $c_{t+1}$.

### 1.2 Causal & Padding Attention Masking
Implemented in `CausalPaddingAttentionMask` (`src/models/sakt_model.py`) and passed directly to `keras.layers.MultiHeadAttention(..., attention_mask=attn_mask)`:
- **Causal Mask:** Lower-triangular boolean matrix of shape `(1, T, T)` so query $t$ can only attend to historical keys $k \le t$ (blocking future positions $k > t$).
- **Padding Mask:** Boolean key mask `interaction_tokens != 0` of shape `(B, 1, T)` so padded key positions never contribute to attention weights.
- **Combined Mask:** Logical AND of both masks (`(B, T, T)`), verified by automated future-leakage and padding-mask unit tests in `tests/test_sakt.py`.

---

## 2. Training Configuration & Results

- **Hyperparameters:** `d_model=64`, `num_heads=4` (`key_dim=16`), `dropout_rate=0.2`, `Adam(learning_rate=1e-3)`, `batch_size=32`, `max_seq_len=50`.
- **Loss:** Masked Binary Cross-Entropy via `sample_weight=mask`.
- **Early Stopping:** `monitor="val_loss"`, `patience=3`, `restore_best_weights=True`.
- **Actual Training Run:** Ran `20 / 20` epochs, restoring best weights from **Epoch 17** (`best_val_loss = 0.3824`, `best_val_auc = 0.7406`).
- **Saved Artifacts:** `models/saved/sakt.keras`, `models/saved/sakt_history.json`, `models/saved/sakt_config.json`.

---

## 3. Held-Out Test Set Comparison (`n = 35,775` valid targets)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (`C=1.0`) | 0.7132 | 0.7317 | 0.8876 | 0.8021 | 0.7240 | 0.5684 |
| **SAKT** | 0.7174 | 0.7323 | **0.8960** | 0.8060 | 0.7324 | 0.5613 |
| **DKT-LSTM** | **0.7263** | **0.7471** | 0.8801 | **0.8082** | **0.7482** | **0.5480** |

---

## 4. Observations, Limitations & Future Work (AKT)

- **Observations:** SAKT outperforms the Logistic Regression baseline on Accuracy (`+0.0042`), F1 (`+0.0039`), ROC-AUC (`+0.0084`), and Log Loss (`-0.0071`), while DKT-LSTM remains the strongest model overall on this 50-step CPU configuration (`ROC-AUC = 0.7482`).
- **Limitations:**
  - Single-block Transformer (`1` attention block, `d_model=64`) chosen for 8 GB RAM CPU efficiency; deeper stacks or longer context windows (`> 50`) were not explored.
  - `PositionalEmbedding` emits a benign Keras 3 `build()` warning on load, though inference and evaluation run cleanly.
- **AKT Status:** Attentive Knowledge Tracing (AKT) was **not** implemented in Phase 4 to prioritize a thoroughly verified SAKT implementation within CPU/RAM constraints; AKT is documented as future work.

---

## 5. Generated Visualizations (`reports/figures/`)
- `sakt_training_loss.png`
- `sakt_training_auc.png`
- `test_confusion_matrices_3models.png`
- `test_roc_curves_3models.png`
- `model_comparison_3models.png`

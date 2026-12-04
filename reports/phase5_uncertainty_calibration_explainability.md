# EduAdapt-X — Phase 5: Uncertainty, Calibration, and Explainability Report

## 1. Overview

Phase 5 adds reliability and interpretability to the **DKT-LSTM** model without modifying or retraining the saved Phase 3 weights (`models/saved/dkt_lstm.keras`):
1. **Monte Carlo Dropout** (`src/uncertainty/mc_dropout.py`): Quantifies epistemic uncertainty via stochastic forward passes.
2. **Temperature Scaling** (`src/uncertainty/calibration.py`): Calibrates predicted probabilities using a scalar temperature fitted strictly on the validation set.
3. **Integrated Gradients** (`src/explainability/integrated_gradients.py`): Attributes next-question predictions to historical student interactions.

---

## 2. Monte Carlo Dropout — Prediction Uncertainty

- **Method:** Runs `n_passes = 30` forward passes through `dkt_lstm.keras` with `training=True` (activating `LSTM(dropout=0.2)`) without updating any weights.
- **Metrics Computed:**
  - **Mean Predicted Probability** ($\bar{p}$)
  - **Standard Deviation** ($\sigma_p$) across passes
  - **Predictive Entropy** ($H(\bar{p})$)
  - **Mean Entropy** ($\frac{1}{K}\sum H(p_k)$)
  - **Mutual Information** ($I = H(\bar{p}) - \frac{1}{K}\sum H(p_k)$)
- **Actual Test Set Results (`n = 35,775` valid targets, `30` passes):**
  - Mean Std. Dev.: `0.0200` (Max: `0.0924`)
  - Mean Predictive Entropy: `0.5442` nats
  - Mean Mutual Information: `0.0013` nats

---

## 3. Temperature Scaling — Probability Calibration

- **Method:** Converts sigmoid probabilities to logits $z = \log(p / (1 - p))$ and optimizes a positive scalar $T > 0$ on the **validation split only** (`44,187` valid targets) to minimize masked Binary Cross-Entropy:
  $$\hat{p}_{\text{cal}} = \sigma(z / T)$$
- **Fitted Temperature:** `T = 0.9965` (saved in `models/saved/dkt_temperature.json`).
- **Actual Held-Out Test Set Comparison (`n = 35,775` valid targets):**

| Metric | Original DKT-LSTM | Temperature-Scaled (`T = 0.9965`) |
| --- | ---: | ---: |
| Log Loss | **0.548017** | 0.548044 |
| Brier Score | **0.183934** | 0.183939 |
| ECE (10 bins) | **0.011412** | 0.011596 |

- **Observation:** Because `T = 0.9965 ≈ 1.0`, the original DKT-LSTM model (trained with EarlyStopping on validation loss) was already well-calibrated (`ECE ≈ 0.0114`), so temperature scaling essentially preserved calibration rather than improving it.

---

## 4. Integrated Gradients — Explainability

- **Method:** Computes gradients of the target-step prediction with respect to the continuous `interaction_embedding` vectors over `n_steps = 50` linear interpolation steps from a zero-embedding baseline (`baseline_emb = 0`) to the actual input embeddings, using trapezoidal integration.
- **Padding & Leakage:** Padded positions (`token == 0`) and future positions (`> target_step`) are masked to `0.0`.
- **Completeness Verification:** On the example test sequence, `completeness_error = 0.000011` (`1.1e-5`), confirming the attributions sum to $f(x) - f(x')$.
- **Interpretation Note:** Integrated Gradients measures *model sensitivity* to historical interactions, not causal proof of learning.

---

## 5. Generated Visualizations (`reports/figures/`)
- `phase5_reliability_diagram.png`
- `phase5_calibration_comparison.png`
- `phase5_mc_uncertainty_dist.png`
- `phase5_integrated_gradients.png`

# EduAdapt-X — ASSISTments Dataset Preprocessing & EDA Report

## 1. Raw Dataset Audit
- **Encoding:** `latin-1`
- **Raw Rows:** 346,860
- **Raw Columns (excluding unnamed index):** 30
- **Exact Duplicate Rows:** 0
- **Key Duplicate Rows (`user_id`, `order_id`, `problem_id`):** 0

### Missing Values in Raw Dataset
- `skill_id`: 63,755 (18.38%)
- `skill_name`: 72,270 (20.84%)
- `answer_id`: 306,818 (88.46%)
- `answer_text`: 77,630 (22.38%)
- `bottom_hint`: 287,003 (82.74%)
- `opportunity_original`: 71,402 (20.59%)

## 2. Cleaning & Filtering Summary
- **After exact deduplication:** 346,860
- **After dropping missing required fields (`user_id`, `order_id`, `problem_id`, `skill_id`, `correct`):** 283,105
- **After binary correctness filter (`0`/`1`):** 283,105
- **After key deduplication (`user_id`, `order_id`, `problem_id`):** 283,105
- **After filtering students with `< 2` interactions:** 282,969
- **Cleaned Unique Students:** 4,027
- **Cleaned Unique Skill Tags:** 149
- **Cleaned Unique Questions (`problem_id`):** 17,748

### Handling Multiple Skill Tags
The collapsed ASSISTments 2009–2010 CSV encodes multi-skill problems as underscore-separated `skill_id` strings (e.g., `1_13`, `2_37_70`). Each collapsed `skill_id` string is preserved as a single skill-combination token rather than exploding rows, which avoids duplicating correctness labels and preserves exact 1-to-1 chronological interaction order.

## 3. Student-Level Split & Leakage Verification
- **Split Strategy:** Student-level 70% Train / 15% Validation / 15% Test (`random_seed=42`)
- **Sequence Window Length (`MAX_SEQ_LEN`):** 50
- **Training Skill Vocabulary Size:** 149 (plus index `0` for padding/`<UNK>`)
- **Leakage Checks:** `{'disjoint_train_val': True, 'disjoint_train_test': True, 'disjoint_val_test': True, 'chronological_train': True, 'chronological_val': True, 'chronological_test': True}`

| Split | Students | Interactions | Correct Rate | Padded Sequences | Valid Targets | Unseen Skill Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 2,819 | 201,799 | 0.6572 | 5,770 | 198,980 | 0 |
| Val | 604 | 44,791 | 0.6680 | 1,262 | 44,187 | 0 |
| Test | 604 | 36,379 | 0.6524 | 1,108 | 35,775 | 0 |

## 4. Exploratory Figures
- `reports/figures/eda_correctness_distribution.png`
- `reports/figures/eda_sequence_length_distribution.png`
- `reports/figures/eda_top_skills.png`
- `reports/figures/eda_split_summary.png`
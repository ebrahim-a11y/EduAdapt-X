"""Exploratory data analysis (EDA) plots and dataset report generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Settings


def generate_eda_artifacts(
    processed_dir: Path | None = None,
    figures_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, str]:
    """Generate actual EDA figures and a markdown dataset report from processed data."""
    proc_dir = processed_dir or Settings.PROCESSED_DATA_DIR
    fig_dir = figures_dir or Settings.FIGURES_DIR
    rep_path = report_path or (Settings.REPORTS_DIR / "dataset_report.md")

    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    with open(proc_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_df = pd.read_csv(proc_dir / "train_interactions.csv")
    val_df = pd.read_csv(proc_dir / "val_interactions.csv")
    test_df = pd.read_csv(proc_dir / "test_interactions.csv")
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # 1. Correctness distribution
    fig1_path = fig_dir / "eda_correctness_distribution.png"
    counts = all_df["correct"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Incorrect (0)", "Correct (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#d9534f", "#5cb85c"])
    ax.set_title("Cleaned Dataset Correctness Distribution")
    ax.set_ylabel("Number of Interactions")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{int(h):,}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # 2. Sequence length distribution per student
    fig2_path = fig_dir / "eda_sequence_length_distribution.png"
    seq_lens = all_df.groupby("user_id").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(seq_lens.clip(upper=300), bins=40, color="#337ab7", edgecolor="white")
    ax.set_title("Student Interaction Sequence Lengths (Clipped at 300)")
    ax.set_xlabel("Interactions per Student")
    ax.set_ylabel("Number of Students")
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    # 3. Top 15 skills by interaction count & accuracy
    fig3_path = fig_dir / "eda_top_skills.png"
    skill_stats = (
        all_df.groupby("skill_id")
        .agg(count=("correct", "size"), accuracy=("correct", "mean"))
        .sort_values("count", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    labels = [
        f"{sid} ({meta['skill_id_to_name'].get(str(sid), 'Unknown')[:22]})"
        for sid in skill_stats.index
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, skill_stats["count"], color="#5bc0de")
    ax.set_title("Top 15 Skill Tags by Interaction Count")
    ax.set_xlabel("Number of Interactions")
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)

    # 4. Student-level split summary
    fig4_path = fig_dir / "eda_split_summary.png"
    splits = ["train", "val", "test"]
    student_counts = [meta["splits"][s]["students"] for s in splits]
    interaction_counts = [meta["splits"][s]["interactions"] for s in splits]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax1.bar(["Train (70%)", "Val (15%)", "Test (15%)"], student_counts, color=["#337ab7", "#f0ad4e", "#5cb85c"])
    ax1.set_title("Students per Split")
    ax1.set_ylabel("Unique Students")
    for i, v in enumerate(student_counts):
        ax1.text(i, v + max(student_counts) * 0.01, f"{v:,}", ha="center")

    ax2.bar(["Train (70%)", "Val (15%)", "Test (15%)"], interaction_counts, color=["#337ab7", "#f0ad4e", "#5cb85c"])
    ax2.set_title("Interactions per Split")
    ax2.set_ylabel("Interactions")
    for i, v in enumerate(interaction_counts):
        ax2.text(i, v + max(interaction_counts) * 0.01, f"{v:,}", ha="center")

    fig.tight_layout()
    fig.savefig(fig4_path, dpi=150)
    plt.close(fig)

    # 5. Markdown dataset report
    raw_audit = meta["raw_audit"]
    clean_stats = meta["clean_stats"]
    report_lines = [
        "# EduAdapt-X — ASSISTments Dataset Preprocessing & EDA Report",
        "",
        "## 1. Raw Dataset Audit",
        f"- **Encoding:** `{meta['encoding_used']}`",
        f"- **Raw Rows:** {raw_audit['total_rows']:,}",
        f"- **Raw Columns (excluding unnamed index):** {raw_audit['total_columns']}",
        f"- **Exact Duplicate Rows:** {raw_audit['exact_duplicate_rows']:,}",
        f"- **Key Duplicate Rows (`user_id`, `order_id`, `problem_id`):** {raw_audit['key_duplicate_rows']:,}",
        "",
        "### Missing Values in Raw Dataset",
    ]
    for col, cnt in raw_audit["missing_counts"].items():
        pct = (cnt / raw_audit["total_rows"]) * 100
        report_lines.append(f"- `{col}`: {cnt:,} ({pct:.2f}%)")

    report_lines.extend([
        "",
        "## 2. Cleaning & Filtering Summary",
        f"- **After exact deduplication:** {clean_stats['after_exact_dedup']:,}",
        f"- **After dropping missing required fields (`user_id`, `order_id`, `problem_id`, `skill_id`, `correct`):** {clean_stats['after_required_notnull']:,}",
        f"- **After binary correctness filter (`0`/`1`):** {clean_stats['after_binary_correct_filter']:,}",
        f"- **After key deduplication (`user_id`, `order_id`, `problem_id`):** {clean_stats['after_key_dedup']:,}",
        f"- **After filtering students with `< 2` interactions:** {clean_stats['after_min_seq_filter']:,}",
        f"- **Cleaned Unique Students:** {clean_stats['unique_students_cleaned']:,}",
        f"- **Cleaned Unique Skill Tags:** {clean_stats['unique_skills_cleaned']:,}",
        f"- **Cleaned Unique Questions (`problem_id`):** {clean_stats['unique_problems_cleaned']:,}",
        "",
        "### Handling Multiple Skill Tags",
        "The collapsed ASSISTments 2009–2010 CSV encodes multi-skill problems as underscore-separated `skill_id` strings (e.g., `1_13`, `2_37_70`). Each collapsed `skill_id` string is preserved as a single skill-combination token rather than exploding rows, which avoids duplicating correctness labels and preserves exact 1-to-1 chronological interaction order.",
        "",
        "## 3. Student-Level Split & Leakage Verification",
        f"- **Split Strategy:** Student-level 70% Train / 15% Validation / 15% Test (`random_seed={meta['random_seed']}`)",
        f"- **Sequence Window Length (`MAX_SEQ_LEN`):** {meta['max_seq_len']}",
        f"- **Training Skill Vocabulary Size:** {meta['num_skills_vocab']} (plus index `0` for padding/`<UNK>`)",
        f"- **Leakage Checks:** `{meta['leakage_checks']}`",
        "",
        "| Split | Students | Interactions | Correct Rate | Padded Sequences | Valid Targets | Unseen Skill Rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split_name in ["train", "val", "test"]:
        s = meta["splits"][split_name]
        report_lines.append(
            f"| {split_name.capitalize()} | {s['students']:,} | {s['interactions']:,} | {s['correct_rate']:.4f} | {s['sequences']:,} | {s['valid_targets']:,} | {s['unseen_skill_rows']:,} |"
        )

    report_lines.extend([
        "",
        "## 4. Exploratory Figures",
        "- `reports/figures/eda_correctness_distribution.png`",
        "- `reports/figures/eda_sequence_length_distribution.png`",
        "- `reports/figures/eda_top_skills.png`",
        "- `reports/figures/eda_split_summary.png`",
    ])

    rep_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "fig_correctness": str(fig1_path),
        "fig_seq_len": str(fig2_path),
        "fig_top_skills": str(fig3_path),
        "fig_split_summary": str(fig4_path),
        "report": str(rep_path),
    }


if __name__ == "__main__":
    outputs = generate_eda_artifacts()
    print("=== Phase 2 EDA Artifacts Generated ===")
    for k, v in outputs.items():
        print(f"  {k}: {v}")

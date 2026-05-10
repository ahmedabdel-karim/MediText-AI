"""
============================================================
MediText AI — MILESTONE 1: DATA COLLECTION & PREPROCESSING
============================================================
Dataset: PQA-L (PubMed QA Labelled)
Author : MediText AI Engineering Team
"""

# ── Standard Imports ─────────────────────────────────────────────────────────
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── Seaborn / Matplotlib Theme ───────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="Blues_d", font_scale=1.05)
MEDICAL_BLUE  = "#1a56db"
MEDICAL_RED   = "#ef4444"
MEDICAL_GREEN = "#10b981"
MEDICAL_AMBER = "#f59e0b"
PALETTE       = [MEDICAL_BLUE, MEDICAL_RED, MEDICAL_GREEN, MEDICAL_AMBER,
                 "#8b5cf6", "#06b6d4"]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 ── DATA LOADING & UNDERSTANDING
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load PQA-L JSON files → flat pandas DataFrames.
    Each record key is a PubMed ID (PMID).

    Dataset fields:
        QUESTION           – the yes/no/maybe medical research question
        CONTEXTS           – list[str] of abstract paragraphs
        LABELS             – list[str] section tags matching each context
        MESHES             – list[str] Medical Subject Headings
        YEAR               – publication year
        reasoning_required_pred  – crowd label requiring reasoning
        reasoning_free_pred      – crowd label not requiring reasoning
        final_decision     – gold label: yes | no | maybe
        LONG_ANSWER        – expert-written answer paragraph
    """
    def _flatten(raw: dict) -> pd.DataFrame:
        rows = []
        for pmid, rec in raw.items():
            rows.append({
                "pmid":                   pmid,
                "question":               rec["QUESTION"],
                "contexts":               rec["CONTEXTS"],           # keep as list
                "labels":                 rec["LABELS"],
                "meshes":                 rec["MESHES"],
                "year":                   int(rec.get("YEAR") or 0),
                "reasoning_required":     rec.get("reasoning_required_pred", ""),
                "reasoning_free":         rec.get("reasoning_free_pred", ""),
                "final_decision":         rec["final_decision"].upper(),  # YES/NO/MAYBE
                "long_answer":            rec["LONG_ANSWER"],
                # Derived convenience fields
                "combined_context":       " ".join(rec["CONTEXTS"]),
                "context_count":          len(rec["CONTEXTS"]),
                "mesh_count":             len(rec["MESHES"]),
            })
        return pd.DataFrame(rows)

    with open(train_path) as f:
        train_raw = json.load(f)
    with open(test_path) as f:
        test_raw  = json.load(f)

    train_df = _flatten(train_raw)
    test_df  = _flatten(test_raw)
    print(f"✅ Loaded  train={len(train_df):,}  test={len(test_df):,}  records")
    return train_df, test_df


def dataset_overview(df: pd.DataFrame) -> None:
    """Print rich structural summary of the dataset."""
    print("\n" + "═"*60)
    print(" DATASET OVERVIEW")
    print("═"*60)
    print(df.dtypes.to_string())
    print(f"\nRows: {len(df):,}  |  Columns: {df.shape[1]}")
    print(f"\nMissing values:\n{df.isnull().sum().to_string()}")
    print(f"\nLabel distribution:\n{df['final_decision'].value_counts().to_string()}")
    print("═"*60)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 ── EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add word-count and character-count columns for EDA."""
    df = df.copy()
    df["q_word_len"]       = df["question"].apply(lambda x: len(x.split()))
    df["q_char_len"]       = df["question"].apply(len)
    df["ctx_word_len"]     = df["combined_context"].apply(lambda x: len(x.split()))
    df["ctx_char_len"]     = df["combined_context"].apply(len)
    df["answer_word_len"]  = df["long_answer"].apply(lambda x: len(x.split()))
    return df


def plot_eda(df: pd.DataFrame, save_path: str = "milestone1_eda.png") -> None:
    """
    6-panel EDA figure:
      [0] Label distribution (bar)
      [1] Label distribution (pie)
      [2] Question length distribution by label
      [3] Context total length distribution by label
      [4] Top-20 MeSH terms
      [5] Section label frequency
    """
    label_colors = {"YES": MEDICAL_GREEN, "NO": MEDICAL_RED, "MAYBE": MEDICAL_AMBER}
    ordered      = ["YES", "NO", "MAYBE"]
    counts       = df["final_decision"].value_counts().reindex(ordered)

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("MediText AI · Exploratory Data Analysis\n(PQA-L Dataset)",
                 fontsize=17, fontweight="bold", y=0.98, color="#0f1e3d")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    # ── Panel 0: Bar chart ───────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    bars = ax0.bar(counts.index, counts.values,
                   color=[label_colors[l] for l in ordered],
                   width=0.5, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 str(val), ha="center", va="bottom", fontweight="600", fontsize=12)
    ax0.set_title("Label Distribution", fontweight="bold", pad=10)
    ax0.set_ylabel("Count")
    ax0.set_ylim(0, counts.max() * 1.18)
    ax0.spines[["top","right"]].set_visible(False)

    # ── Panel 1: Pie chart ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    wedges, texts, autotexts = ax1.pie(
        counts.values,
        labels=ordered,
        autopct="%1.1f%%",
        colors=[label_colors[l] for l in ordered],
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
        at.set_color("white")
    ax1.set_title("Class Proportions", fontweight="bold", pad=10)

    # ── Panel 2: Question length by label ────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    for label in ordered:
        subset = df.loc[df["final_decision"] == label, "q_word_len"]
        ax2.hist(subset, bins=20, alpha=0.65,
                 color=label_colors[label], label=label, edgecolor="white")
    ax2.set_title("Question Length (words)", fontweight="bold", pad=10)
    ax2.set_xlabel("Word count")
    ax2.set_ylabel("Frequency")
    ax2.legend(frameon=False)
    ax2.spines[["top","right"]].set_visible(False)

    # ── Panel 3: Context length violin ───────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    parts = ax3.violinplot(
        [df.loc[df["final_decision"] == l, "ctx_word_len"].values for l in ordered],
        positions=[1, 2, 3], showmedians=True, showextrema=True,
    )
    for pc, label in zip(parts["bodies"], ordered):
        pc.set_facecolor(label_colors[label])
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("white")
    parts["cmedians"].set_linewidth(2)
    ax3.set_xticks([1, 2, 3])
    ax3.set_xticklabels(ordered)
    ax3.set_title("Context Length by Label (words)", fontweight="bold", pad=10)
    ax3.set_ylabel("Word count")
    ax3.spines[["top","right"]].set_visible(False)

    # ── Panel 4: Top-20 MeSH terms ───────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    all_meshes = [m for row in df["meshes"] for m in row]
    mesh_freq  = Counter(all_meshes).most_common(20)
    mesh_terms, mesh_vals = zip(*mesh_freq)
    colors = plt.cm.Blues_r(np.linspace(0.3, 0.85, 20))
    ax4.barh(list(reversed(mesh_terms)), list(reversed(mesh_vals)),
             color=list(reversed(colors)), edgecolor="white")
    ax4.set_title("Top-20 MeSH Terms", fontweight="bold", pad=10)
    ax4.set_xlabel("Frequency")
    ax4.tick_params(axis="y", labelsize=8)
    ax4.spines[["top","right"]].set_visible(False)

    # ── Panel 5: Section label frequency ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    all_section_labels = [l for row in df["labels"] for l in row]
    sec_freq = Counter(all_section_labels).most_common(10)
    sec_names, sec_vals = zip(*sec_freq)
    ax5.barh(list(reversed(sec_names)), list(reversed(sec_vals)),
             color=MEDICAL_BLUE, alpha=0.80, edgecolor="white")
    ax5.set_title("Top-10 Section Labels", fontweight="bold", pad=10)
    ax5.set_xlabel("Frequency")
    ax5.tick_params(axis="y", labelsize=9)
    ax5.spines[["top","right"]].set_visible(False)

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"📊 EDA figure saved → {save_path}")
    plt.close()


def print_eda_summary(df: pd.DataFrame) -> None:
    """Print descriptive stats for text length features."""
    print("\n" + "─"*55)
    print("  TEXT LENGTH STATISTICS")
    print("─"*55)
    cols = ["q_word_len", "ctx_word_len", "answer_word_len", "mesh_count", "context_count"]
    print(df[cols].describe().round(1).to_string())

    print("\n  CLASS IMBALANCE ANALYSIS")
    counts = df["final_decision"].value_counts()
    total  = len(df)
    for label, cnt in counts.items():
        bar = "█" * int(cnt / total * 40)
        print(f"  {label:6s} {cnt:4d} ({cnt/total*100:5.1f}%)  {bar}")
    print("─"*55)
    print("  ⚠️  Class imbalance detected! YES>>NO>>MAYBE")
    print("  Strategy: class_weight='balanced' + oversampling MAYBE")
    print("─"*55)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 ── DATA PREPROCESSING & SPLITTING
# ══════════════════════════════════════════════════════════════════════════════

def create_input_text(row: pd.Series) -> str:
    """
    Combine QUESTION + CONTEXTS into a single input string.
    Format: [Q] question [SEP] context1 [SEP] context2 ...
    This mirrors the format used for BioBERT fine-tuning.
    """
    question  = row["question"].strip()
    contexts  = " [SEP] ".join(c.strip() for c in row["contexts"])
    return f"[Q] {question} [SEP] {contexts}"


def split_train_val(
    train_df: pd.DataFrame,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/validation split.
    Stratification ensures each split mirrors the original class proportions.
    Val size = 15% of train (≈75 samples from 500).
    """
    train, val = train_test_split(
        train_df,
        test_size=val_size,
        stratify=train_df["final_decision"],
        random_state=random_state,
    )
    print(f"\n✅ Split → train={len(train):,}  val={len(val):,}")
    print("  Train label dist:", dict(train["final_decision"].value_counts()))
    print("  Val   label dist:", dict(val["final_decision"].value_counts()))
    return train.reset_index(drop=True), val.reset_index(drop=True)


def label_encode(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map YES→2, NO→0, MAYBE→1 (alphabetical for sklearn compatibility)."""
    label_map = {"MAYBE": 0, "NO": 1, "YES": 2}
    df = df.copy()
    df["label_id"] = df["final_decision"].map(label_map)
    return df, label_map


def preprocess_pipeline(
    train_path: str  = "pqal_train_dev_set.json",
    test_path:  str  = "pqal_test_set.json",
    eda_output: str  = "milestone1_eda.png",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    End-to-end Milestone 1 pipeline.
    Returns: (train_df, val_df, test_df, label_map)
    """
    # 1. Load
    train_df, test_df = load_dataset(train_path, test_path)

    # 2. Overview
    dataset_overview(train_df)

    # 3. Feature enrichment for EDA
    train_df = compute_text_features(train_df)
    test_df  = compute_text_features(test_df)

    # 4. EDA
    print_eda_summary(train_df)
    plot_eda(train_df, save_path=eda_output)

    # 5. Build combined input text
    train_df["input_text"] = train_df.apply(create_input_text, axis=1)
    test_df["input_text"]  = test_df.apply(create_input_text,  axis=1)

    # 6. Label encoding
    train_df, label_map = label_encode(train_df)
    test_df,  _         = label_encode(test_df)

    # 7. Stratified split
    train_split, val_split = split_train_val(train_df)

    print("\n✅ Milestone 1 complete — data ready for feature engineering\n")
    return train_split, val_split, test_df, label_map


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train, val, test, label_map = preprocess_pipeline(
        train_path="pqal_train_dev_set.json",
        test_path ="pqal_test_set.json",
    )
    print(f"Label map: {label_map}")
    print(train[["pmid","final_decision","label_id","q_word_len"]].head(5).to_string())

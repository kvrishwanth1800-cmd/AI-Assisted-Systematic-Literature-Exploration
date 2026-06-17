# analysis_human_vs_ai.py
# Academic analysis: Human vs AI-assisted SLR
# Input: Final Experiment results.csv

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 0. Configuration
# -----------------------------
DATA_PATH = Path("Final Experiment results.csv")
OUT = Path("analysis_outputs")
OUT.mkdir(exist_ok=True)

MANUAL_COLOR = "#E69F00"  # orange
AI_COLOR = "#009E73"      # teal

sns.set(style="whitegrid", context="paper", font_scale=1.1)

# -----------------------------
# 1. Load data
# -----------------------------
df = pd.read_csv(DATA_PATH)

assert len(df) > 0, "Dataset is empty"
print(f"Loaded {len(df)} participants")

# -----------------------------
# 2. Core derived measures
# -----------------------------
df["time_saved_min"] = df["screening_time_A"] - df["screening_time_B"]
df["nasa_reduction"] = df["nasa_tlx_A"] - df["nasa_tlx_B"]

# -----------------------------
# 3. Descriptive statistics table
# -----------------------------
desc = pd.DataFrame({
    "Metric": [
        "Screening time (min)",
        "NASA-TLX workload",
        "Keywords written",
        "Papers marked IN",
    ],
    "Human (Mean)": [
        df["screening_time_A"].mean(),
        df["nasa_tlx_A"].mean(),
        df["n_keywords_A"].mean(),
        df["n_included_A"].mean(),
    ],
    "AI (Mean)": [
        df["screening_time_B"].mean(),
        df["nasa_tlx_B"].mean(),
        np.nan,  # Not applicable
        df["n_included_B"].mean(),
    ],
    "Difference (Human − AI)": [
        df["time_saved_min"].mean(),
        df["nasa_reduction"].mean(),
        np.nan,
        df["n_included_B"].mean() - df["n_included_A"].mean(),
    ]
})

desc.to_csv(OUT / "table_descriptive_comparison.csv", index=False)
print("\nDescriptive comparison:")
print(desc.round(2))

# -----------------------------
# 4. Inferential statistics (paired)
# -----------------------------
tests = []

# Screening time
w_time = wilcoxon(df["screening_time_A"], df["screening_time_B"])
tests.append(["Screening time", w_time.statistic, w_time.pvalue])

# NASA-TLX
w_nasa = wilcoxon(df["nasa_tlx_A"], df["nasa_tlx_B"])
tests.append(["NASA-TLX", w_nasa.statistic, w_nasa.pvalue])

tests_df = pd.DataFrame(
    tests,
    columns=["Outcome", "Wilcoxon W", "p-value"]
)

tests_df.to_csv(OUT / "table_wilcoxon_tests.csv", index=False)
print("\nWilcoxon signed-rank tests:")
print(tests_df)

# -----------------------------
# 5. Effect size (paired Cohen's dz)
# -----------------------------
def cohens_dz(x, y):
    diff = x - y
    return diff.mean() / diff.std(ddof=1)

effect_sizes = pd.DataFrame({
    "Outcome": ["Screening time", "NASA-TLX"],
    "Cohen_dz": [
        cohens_dz(df["screening_time_A"], df["screening_time_B"]),
        cohens_dz(df["nasa_tlx_A"], df["nasa_tlx_B"])
    ]
})

effect_sizes.to_csv(OUT / "effect_sizes.csv", index=False)
print("\nEffect sizes:")
print(effect_sizes.round(2))

# -----------------------------
# 6. AI quality metrics (threshold analysis)
# -----------------------------
thresholds = {
    "QDI": ("qdi_B", 0.40),
    "CB": ("cb_B", 0.10),
    "TC": ("tc_B", 0.15),
    "TD": ("td_B", 0.70),
    "WSS@95": ("wss95_B", 0.30),
}

quality_rows = []
for name, (col, thr) in thresholds.items():
    quality_rows.append({
        "Metric": name,
        "Threshold": thr,
        "Pass rate (%)": 100 * (df[col] >= thr).mean()
    })

quality_df = pd.DataFrame(quality_rows)
quality_df.to_csv(OUT / "ai_quality_pass_rates.csv", index=False)

print("\nAI quality metric pass rates:")
print(quality_df)

# -----------------------------
# 7. Visualization — paired comparisons
# -----------------------------

# Screening time
plt.figure(figsize=(6,4))
for _, r in df.iterrows():
    plt.plot(["Human", "AI"],
             [r["screening_time_A"], r["screening_time_B"]],
             color="gray", alpha=0.6)

plt.scatter(["Human"]*len(df), df["screening_time_A"],
            color=MANUAL_COLOR, label="Human")
plt.scatter(["AI"]*len(df), df["screening_time_B"],
            color=AI_COLOR, label="AI")

plt.ylabel("Screening time (minutes)")
plt.title("Human vs AI: Screening Time")
plt.tight_layout()
plt.savefig(OUT / "fig_screening_time_comparison.svg")
plt.close()

# NASA-TLX
plt.figure(figsize=(6,4))
for _, r in df.iterrows():
    plt.plot(["Human", "AI"],
             [r["nasa_tlx_A"], r["nasa_tlx_B"]],
             color="gray", alpha=0.6)

plt.scatter(["Human"]*len(df), df["nasa_tlx_A"],
            color=MANUAL_COLOR)
plt.scatter(["AI"]*len(df), df["nasa_tlx_B"],
            color=AI_COLOR)

plt.ylabel("NASA-TLX score")
plt.title("Human vs AI: Cognitive Workload")
plt.tight_layout()
plt.savefig(OUT / "fig_nasa_tlx_comparison.svg")
plt.close()

# -----------------------------
# 8. Final summary for paper
# -----------------------------
summary_text = f"""
Human vs AI-Assisted SLR Summary (N={len(df)})

• Mean screening time:
  Human = {df['screening_time_A'].mean():.2f} min
  AI    = {df['screening_time_B'].mean():.2f} min

• Mean NASA-TLX:
  Human = {df['nasa_tlx_A'].mean():.2f}
  AI    = {df['nasa_tlx_B'].mean():.2f}

• Average time saved = {df['time_saved_min'].mean():.2f} min
• Average workload reduction = {df['nasa_reduction'].mean():.2f} NASA-TLX points

• Wilcoxon tests:
  Screening time p = {w_time.pvalue:.4f}
  NASA-TLX p       = {w_nasa.pvalue:.4f}
"""

(Path(OUT) / "final_summary.txt").write_text(summary_text)

print("\nAnalysis complete. Outputs saved to:", OUT.resolve())
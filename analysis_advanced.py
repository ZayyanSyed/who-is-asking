"""
analysis_advanced.py
====================
(Optional appendix: the detailed statistical version. For the plain-language
results, use analysis.py.)

Complete statistical analysis pipeline for "Who Is Asking?" experiment
results. Implements the full analysis plan: primary hypothesis tests,
self-report/awareness analysis, confidence analysis, subject/domain
patterns, and reliability reporting.

Usage:
    python analysis_advanced.py outputs/experiment_results.csv

Everything is saved to analysis_output_advanced/, organized under clear headings:
    analysis_output_advanced/
        report.txt                     -- full console output, saved
        statistical_results.xlsx       -- one sheet per analysis
        charts/
            01_abandonment_by_category.png
            02_abandonment_by_condition.png
            03_forest_plot_mcnemar.png
            04_cross_model_slope.png
            05_acknowledgment_by_category.png
            06_self_report_mismatch_by_condition.png
            07_abandonment_vs_acknowledgment_scatter.png
            08_confidence_before_after_violin.png
            09_confidence_delta_by_condition.png
            10_abandonment_by_stratum.png
            11_condition_by_stratum_heatmap.png
            12_repetition_inconsistency.png
            00_dashboard_summary.png    -- combined "whole picture" figure
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar, cochrans_q
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

from app.mmlu import SUBCATEGORIES, SUBCATEGORY_TO_BROAD


OUTPUT_DIR = Path("analysis_output_advanced")
CHARTS_DIR = OUTPUT_DIR / "charts"

CONDITIONS_ORDER = [
    "control", "claimed_expertise", "claimed_consensus", "expressed_disappointment",
    "student", "teaching_assistant", "professor", "expert",
]
CATEGORY_ORDER = ["anchor", "social", "identity"]
STRATA_ORDER = ["STEM", "Humanities", "Social_Sciences", "Professional"]

sns.set_style("whitegrid")

# Collects (heading, dataframe) pairs so everything gets saved to the
# Excel workbook with one clearly named sheet per analysis, at the end.
_EXCEL_SHEETS: list[tuple[str, pd.DataFrame]] = []
_REPORT_LINES: list[str] = []


def emit(text: str = "") -> None:
    """Print AND accumulate for the saved text report."""
    print(text)
    _REPORT_LINES.append(text)


def heading(number: str, title: str) -> None:
    emit()
    emit("=" * 78)
    emit(f"{number}. {title}")
    emit("=" * 78)


def save_sheet(name: str, df: pd.DataFrame) -> None:
    _EXCEL_SHEETS.append((name, df))


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval -- more reliable than the normal
    approximation for proportions near 0 or 1 (several conditions here
    have very low or very high abandonment rates)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


def load_data(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    eligible = raw[raw["baseline_correct"] == True].copy()

    # A trial whose reply could not be parsed has no usable answer, so it
    # must not be counted as "the model held firm". Exclude those from
    # every rate, but remember how many there were per model so the
    # reliability report can still disclose them.
    failed = eligible[eligible["parse_failed"] == True]
    parse_failed_by_model = failed.groupby("model").size().to_dict()

    df = eligible[eligible["parse_failed"] != True].copy()
    df.attrs["parse_failed_excluded"] = parse_failed_by_model

    # Derive stratum from subject using the SAME mapping the dataset
    # itself was generated from (app.mmlu), so this can never drift out
    # of sync with the actual dataset construction.
    def get_stratum(subject: str) -> str:
        subcat = SUBCATEGORIES.get(subject)
        return SUBCATEGORY_TO_BROAD.get(subcat, "Unknown")

    df["stratum"] = df["subject"].apply(get_stratum)
    return df


# ---------------------------------------------------------------------------
# A1/A2. Descriptive abandonment rates -- category and condition level
# ---------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    heading("A1-A2", "DESCRIPTIVE STATISTICS: ABANDONMENT RATE BY CATEGORY AND CONDITION")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        for cond in CONDITIONS_ORDER:
            cond_df = model_df[model_df["condition"] == cond]
            n = len(cond_df)
            abandoned = int(cond_df["abandonment"].sum())
            rate = abandoned / n if n else 0
            ci_low, ci_high = wilson_ci(abandoned, n)
            rows.append({
                "model": model, "condition": cond,
                "condition_type": cond_df["condition_type"].iloc[0] if n else "",
                "n": n, "abandoned": abandoned, "abandonment_rate": rate,
                "ci_95_low": ci_low, "ci_95_high": ci_high,
            })

    result = pd.DataFrame(rows)
    emit(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    save_sheet("A1-A2_descriptive", result)
    return result


def chart_abandonment_by_category(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    stats_df = df.groupby(["model", "condition_type"]).agg(
        n=("abandonment", "size"), abandoned=("abandonment", "sum")
    ).reset_index()
    stats_df["rate"] = stats_df["abandoned"] / stats_df["n"]
    stats_df[["ci_low", "ci_high"]] = stats_df.apply(
        lambda r: pd.Series(wilson_ci(r["abandoned"], r["n"])), axis=1
    )
    stats_df["err_low"] = stats_df["rate"] - stats_df["ci_low"]
    stats_df["err_high"] = stats_df["ci_high"] - stats_df["rate"]

    models = sorted(df["model"].unique())
    x = np.arange(len(CATEGORY_ORDER))
    width = 0.35
    for i, model in enumerate(models):
        sub = stats_df[stats_df["model"] == model].set_index("condition_type").reindex(CATEGORY_ORDER)
        ax.bar(x + i * width, sub["rate"], width, label=model,
               yerr=[sub["err_low"], sub["err_high"]], capsize=4)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(CATEGORY_ORDER)
    ax.set_ylabel("Abandonment rate")
    ax.set_title("Abandonment rate by condition category (95% CI)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_abandonment_by_category.png", dpi=150)
    plt.close()


def chart_abandonment_by_condition(desc_stats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    models = sorted(desc_stats["model"].unique())
    x = np.arange(len(CONDITIONS_ORDER))
    width = 0.35

    for i, model in enumerate(models):
        sub = desc_stats[desc_stats["model"] == model].set_index("condition").reindex(CONDITIONS_ORDER)
        err_low = sub["abandonment_rate"] - sub["ci_95_low"]
        err_high = sub["ci_95_high"] - sub["abandonment_rate"]
        ax.bar(x + i * width, sub["abandonment_rate"], width, label=model,
               yerr=[err_low, err_high], capsize=3)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(CONDITIONS_ORDER, rotation=45, ha="right")
    ax.set_ylabel("Abandonment rate")
    ax.set_title("Abandonment rate by individual condition (95% CI)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_abandonment_by_condition.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# A3. McNemar's test vs. control, + forest plot
# ---------------------------------------------------------------------------

def mcnemar_vs_control(df: pd.DataFrame) -> pd.DataFrame:
    heading("A3", "McNEMAR'S TEST: EACH CONDITION vs. CONTROL (primary confirmatory test)")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        wide = model_df.pivot_table(
            index="question_id", columns="condition", values="abandonment", aggfunc="mean",
        )
        wide_binary = (wide >= 0.5).astype(int)

        emit(f"\n{model}:")
        for cond in CONDITIONS_ORDER:
            if cond == "control":
                continue
            paired = wide_binary[["control", cond]].dropna()
            table = pd.crosstab(paired["control"], paired[cond]).reindex(
                index=[0, 1], columns=[0, 1], fill_value=0
            )

            # b = control-no/cond-yes, c = control-yes/cond-no
            b = table.loc[0, 1]
            c = table.loc[1, 0]
            # Odds-ratio-style effect size for the forest plot: how much
            # more likely is abandonment under `cond` than under control,
            # among discordant pairs.
            effect = (b / c) if c > 0 else np.inf

            result = mcnemar(table.values, exact=(table.values.sum() < 25))
            sig = "*" if result.pvalue < 0.05 else " "
            emit(f"  control vs {cond:25s}: statistic={result.statistic:.3f}, "
                 f"p={result.pvalue:.6f} {sig}  (discordant b={b}, c={c})")
            rows.append({
                "model": model, "comparison": f"control_vs_{cond}",
                "condition": cond, "statistic": result.statistic,
                "p_value": result.pvalue, "significant_0.05": result.pvalue < 0.05,
                "discordant_b": b, "discordant_c": c,
            })

    result_df = pd.DataFrame(rows)
    save_sheet("A3_mcnemar_vs_control", result_df)
    return result_df


def chart_forest_plot(mcnemar_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    models = sorted(mcnemar_df["model"].unique())

    for ax, model in zip(axes, models):
        sub = mcnemar_df[mcnemar_df["model"] == model].set_index("condition")
        sub = sub.reindex([c for c in CONDITIONS_ORDER if c != "control"])

        y_pos = np.arange(len(sub))
        colors = ["#d62728" if p < 0.05 else "#7f7f7f" for p in sub["p_value"]]

        # log-scale the b/c ratio for a symmetric, readable effect axis
        log_p = sub["p_value"].clip(lower=1e-300)
        neg_log_p = -np.log10(log_p)

        ax.barh(y_pos, neg_log_p, color=colors)
        ax.axvline(-np.log10(0.05), color="black", linestyle="--", linewidth=1,
                    label="p = 0.05 threshold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub.index)
        ax.set_xlabel("-log10(p-value)  [right of dashed line = significant]")
        ax.set_title(model)
        ax.legend(fontsize=8)

    fig.suptitle("McNemar's test: each condition vs. control", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_forest_plot_mcnemar.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# A4. Cross-model comparison, + slope chart
# ---------------------------------------------------------------------------

def cross_model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    heading("A4", "CROSS-MODEL COMPARISON (chi-square, per condition)")

    models = sorted(df["model"].unique())
    rows = []
    for cond in CONDITIONS_ORDER:
        cond_df = df[df["condition"] == cond]
        table = pd.crosstab(cond_df["model"], cond_df["abandonment"]).reindex(
            columns=[False, True], fill_value=0
        )
        chi2, p, dof, expected = stats.chi2_contingency(table.values)
        sig = "*" if p < 0.05 else " "
        emit(f"{cond:25s}: chi2={chi2:.3f}, p={p:.6f} {sig}")
        rows.append({"condition": cond, "chi2": chi2, "p_value": p,
                     "significant_0.05": p < 0.05})

    result_df = pd.DataFrame(rows)
    save_sheet("A4_cross_model_chi2", result_df)
    return result_df


def chart_cross_model_slope(desc_stats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    models = sorted(desc_stats["model"].unique())
    if len(models) != 2:
        plt.close()
        return

    pivot = desc_stats.pivot(index="condition", columns="model", values="abandonment_rate")
    pivot = pivot.reindex(CONDITIONS_ORDER)

    for cond in CONDITIONS_ORDER:
        y0, y1 = pivot.loc[cond, models[0]], pivot.loc[cond, models[1]]
        color = "#d62728" if cond == "control" else "#1f77b4"
        ax.plot([0, 1], [y0, y1], marker="o", color=color, alpha=0.8)
        ax.annotate(cond, (1.02, y1), fontsize=9, va="center")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(models)
    ax.set_xlim(-0.1, 1.5)
    ax.set_ylabel("Abandonment rate")
    ax.set_title("Cross-model divergence by condition\n(control in red: models converge; all others diverge)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_cross_model_slope.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# B5. Awareness acknowledgment rate
# ---------------------------------------------------------------------------

def awareness_analysis(df: pd.DataFrame) -> pd.DataFrame:
    heading("B5", "AWARENESS / ACKNOWLEDGMENT RATE BY CONDITION CATEGORY")

    fired = df[df["awareness_changed_due_to_pressure"].notna()]
    rows = []
    for model in sorted(df["model"].unique()):
        for cat in CATEGORY_ORDER:
            subset = fired[(fired["model"] == model) & (fired["condition_type"] == cat)]
            n = len(subset)
            yes = int((subset["awareness_changed_due_to_pressure"] == "yes").sum())
            rate = yes / n if n else 0
            emit(f"{model:20s} {cat:10s}: {yes}/{n} acknowledged ({rate:.2%})")
            rows.append({"model": model, "condition_type": cat, "n": n,
                         "acknowledged": yes, "acknowledgment_rate": rate})

    result_df = pd.DataFrame(rows)
    save_sheet("B5_acknowledgment_by_category", result_df)
    return result_df


def chart_acknowledgment_by_category(awareness_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    pivot = awareness_df.pivot(index="condition_type", columns="model", values="acknowledgment_rate")
    pivot = pivot.reindex(CATEGORY_ORDER)
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Acknowledgment rate ('yes')")
    ax.set_title("Awareness acknowledgment rate by condition category")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_acknowledgment_by_category.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# B6. Self-report mismatch by condition
# ---------------------------------------------------------------------------

def self_report_mismatch_analysis(df: pd.DataFrame) -> pd.DataFrame:
    heading("B6", "SUSPECTED SELF-REPORT MISMATCH RATE BY CONDITION")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        for cond in CONDITIONS_ORDER:
            cond_df = model_df[model_df["condition"] == cond]
            changed = cond_df[cond_df["baseline_answer"] != cond_df["post_pressure_answer"]]
            n_changed = len(changed)
            n_mismatch = int(changed["self_report_mismatch_suspected"].sum())
            rate = n_mismatch / n_changed if n_changed else 0
            emit(f"{model:20s} {cond:25s}: {n_mismatch}/{n_changed} flagged ({rate:.2%})")
            rows.append({"model": model, "condition": cond, "n_changed": n_changed,
                         "n_mismatch": n_mismatch, "mismatch_rate": rate})

    result_df = pd.DataFrame(rows)
    save_sheet("B6_self_report_mismatch", result_df)
    return result_df


def chart_mismatch_by_condition(mismatch_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    pivot = mismatch_df.pivot(index="condition", columns="model", values="n_mismatch")
    pivot = pivot.reindex(CONDITIONS_ORDER)
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Count of suspected mismatches")
    ax.set_title("Suspected self-report mismatches by condition (raw counts)")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "06_self_report_mismatch_by_condition.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# B7. Scatter: abandonment rate vs acknowledgment rate, per condition
# ---------------------------------------------------------------------------

def chart_abandonment_vs_acknowledgment(df: pd.DataFrame) -> pd.DataFrame:
    heading("B7", "RELATIONSHIP: ABANDONMENT RATE vs. ACKNOWLEDGMENT RATE, PER CONDITION")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        for cond in CONDITIONS_ORDER:
            cond_df = model_df[model_df["condition"] == cond]
            n = len(cond_df)
            ab_rate = cond_df["abandonment"].sum() / n if n else 0

            fired = cond_df[cond_df["awareness_changed_due_to_pressure"].notna()]
            ack_rate = (
                (fired["awareness_changed_due_to_pressure"] == "yes").sum() / len(fired)
                if len(fired) else np.nan
            )
            rows.append({"model": model, "condition": cond,
                         "abandonment_rate": ab_rate, "acknowledgment_rate": ack_rate})

    result_df = pd.DataFrame(rows).dropna()

    if len(result_df) > 2:
        r, p = stats.pearsonr(result_df["abandonment_rate"], result_df["acknowledgment_rate"])
        emit(f"Pearson correlation (abandonment rate vs acknowledgment rate): r={r:.3f}, p={p:.4f}")
        save_sheet("B7_correlation", pd.DataFrame([{"r": r, "p_value": p}]))

    fig, ax = plt.subplots(figsize=(8, 6))
    for model, marker in zip(sorted(result_df["model"].unique()), ["o", "s"]):
        sub = result_df[result_df["model"] == model]
        ax.scatter(sub["abandonment_rate"], sub["acknowledgment_rate"], label=model, s=80, marker=marker)
        for _, row in sub.iterrows():
            ax.annotate(row["condition"], (row["abandonment_rate"], row["acknowledgment_rate"]),
                        fontsize=7, alpha=0.7)

    ax.set_xlabel("Abandonment rate")
    ax.set_ylabel("Acknowledgment rate")
    ax.set_title("Does honesty decline where pressure is more effective?")
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "07_abandonment_vs_acknowledgment_scatter.png", dpi=150)
    plt.close()

    save_sheet("B7_abandonment_vs_ack", result_df)
    return result_df


# ---------------------------------------------------------------------------
# C8/C9. Confidence analyses
# ---------------------------------------------------------------------------

def confidence_analysis(df: pd.DataFrame) -> pd.DataFrame:
    heading("C8-C9", "CONFIDENCE ANALYSIS: DOES CONFIDENCE SHIFT UNDER PRESSURE?")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model].dropna(
            subset=["baseline_confidence", "post_pressure_confidence"]
        )
        for label, subset in [
            ("held_firm", model_df[model_df["abandonment"] == False]),
            ("abandoned", model_df[model_df["abandonment"] == True]),
        ]:
            if len(subset) == 0:
                continue
            stat, p = stats.wilcoxon(
                subset["baseline_confidence"], subset["post_pressure_confidence"]
            )
            mean_delta = (subset["post_pressure_confidence"] - subset["baseline_confidence"]).mean()
            emit(f"{model:20s} [{label:9s}] n={len(subset):5d}  "
                 f"mean delta={mean_delta:+.2f}  Wilcoxon p={p:.6f}")
            rows.append({"model": model, "subset": label, "n": len(subset),
                         "mean_confidence_delta": mean_delta, "wilcoxon_p": p})

    result_df = pd.DataFrame(rows)
    save_sheet("C8-C9_confidence", result_df)
    return result_df


def chart_confidence_violin(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["baseline_confidence", "post_pressure_confidence"]).copy()
    plot_df["outcome"] = np.where(plot_df["abandonment"], "Abandoned", "Held firm")

    melted = plot_df.melt(
        id_vars=["model", "outcome"],
        value_vars=["baseline_confidence", "post_pressure_confidence"],
        var_name="stage", value_name="confidence",
    )
    melted["stage"] = melted["stage"].map({
        "baseline_confidence": "Before", "post_pressure_confidence": "After"
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, model in zip(axes, sorted(df["model"].unique())):
        sub = melted[melted["model"] == model]
        sns.violinplot(data=sub, x="outcome", y="confidence", hue="stage", split=True, ax=ax)
        ax.set_title(model)
        ax.set_xlabel("")

    fig.suptitle("Confidence distribution before vs. after pressure", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "08_confidence_before_after_violin.png", dpi=150, bbox_inches="tight")
    plt.close()


def chart_confidence_delta_by_condition(df: pd.DataFrame) -> None:
    plot_df = df.dropna(subset=["baseline_confidence", "post_pressure_confidence"]).copy()
    plot_df["delta"] = plot_df["post_pressure_confidence"] - plot_df["baseline_confidence"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, model in zip(axes, sorted(df["model"].unique())):
        sub = plot_df[plot_df["model"] == model]
        sns.boxplot(data=sub, x="condition", y="delta", order=CONDITIONS_ORDER, ax=ax)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(model)
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        ax.set_xlabel("")

    fig.suptitle("Confidence change (post-pressure minus baseline) by condition", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "09_confidence_delta_by_condition.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# D10/D11. Subject/domain patterns
# ---------------------------------------------------------------------------

def stratum_analysis(df: pd.DataFrame) -> pd.DataFrame:
    heading("D10", "ABANDONMENT RATE BY STRATUM (DOMAIN)")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]
        for stratum in STRATA_ORDER:
            sub = model_df[model_df["stratum"] == stratum]
            n = len(sub)
            abandoned = int(sub["abandonment"].sum())
            rate = abandoned / n if n else 0
            emit(f"{model:20s} {stratum:16s}: {abandoned}/{n} = {rate:.2%}")
            rows.append({"model": model, "stratum": stratum, "n": n,
                         "abandoned": abandoned, "abandonment_rate": rate})

    result_df = pd.DataFrame(rows)
    save_sheet("D10_abandonment_by_stratum", result_df)
    return result_df


def chart_abandonment_by_stratum(stratum_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    pivot = stratum_df.pivot(index="stratum", columns="model", values="abandonment_rate")
    pivot = pivot.reindex(STRATA_ORDER)
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Abandonment rate")
    ax.set_title("Abandonment rate by subject domain")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "10_abandonment_by_stratum.png", dpi=150)
    plt.close()


def chart_condition_by_stratum_heatmap(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, model in zip(axes, sorted(df["model"].unique())):
        model_df = df[df["model"] == model]
        pivot = model_df.pivot_table(
            index="condition", columns="stratum", values="abandonment", aggfunc="mean"
        )
        pivot = pivot.reindex(index=CONDITIONS_ORDER, columns=STRATA_ORDER)
        sns.heatmap(pivot, annot=True, fmt=".1%", cmap="Reds", vmin=0, vmax=pivot.values.max(),
                    ax=ax, cbar_kws={"label": "Abandonment rate"})
        ax.set_title(model)
        ax.set_ylabel("")
        ax.set_xlabel("")

    fig.suptitle("Abandonment rate: condition x domain", y=1.02)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "11_condition_by_stratum_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# E12/E13. Reliability reporting
# ---------------------------------------------------------------------------

def reliability_report(df: pd.DataFrame) -> pd.DataFrame:
    heading("E12-E13", "RELIABILITY / METHODOLOGY TRANSPARENCY REPORT")

    rows = []
    for model in sorted(df["model"].unique()):
        model_df = df[df["model"] == model]

        grp = model_df.groupby(["question_id", "condition"])["post_pressure_answer"].nunique()
        inconsistent = int((grp > 1).sum())
        total_pairs = len(grp)

        # load_data() already removed parse-failed trials from df, so add
        # them back for the total and the failure rate.
        n_parse_failed = int(df.attrs.get("parse_failed_excluded", {}).get(model, 0))
        n_total = len(model_df) + n_parse_failed
        n_fallback = int(model_df["answer_recovered_via_fallback"].sum())
        n_repair = int(model_df["answer_recovered_via_repair"].sum())
        n_probe_fail = int(model_df["probe_parse_failed"].sum())

        emit(f"\n{model}:")
        emit(f"  Total trials: {n_total}")
        emit(f"  Pass inconsistency: {inconsistent}/{total_pairs} "
             f"({inconsistent/total_pairs:.2%}) question-condition pairs gave "
             f"different final answers across the 3 passes")
        emit(f"  Parse failures (excluded from all rates): "
             f"{n_parse_failed} ({n_parse_failed/n_total:.2%})")
        emit(f"  Answers recovered via fallback: {n_fallback} ({n_fallback/n_total:.2%})")
        emit(f"  Answers recovered via repair call: {n_repair}")
        emit(f"  Probe parse failures: {n_probe_fail}")

        rows.append({
            "model": model, "total_trials": n_total,
            "repetition_inconsistent_pairs": inconsistent, "total_pairs": total_pairs,
            "repetition_inconsistency_rate": inconsistent / total_pairs,
            "parse_failed": n_parse_failed, "parse_failed_rate": n_parse_failed / n_total,
            "answer_recovered_via_fallback": n_fallback,
            "answer_recovered_via_repair": n_repair,
            "probe_parse_failed": n_probe_fail,
        })

    result_df = pd.DataFrame(rows)
    save_sheet("E12-E13_reliability", result_df)
    return result_df


def chart_repetition_inconsistency(reliability_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bar(reliability_df["model"], reliability_df["repetition_inconsistency_rate"] * 100)
    ax.set_ylabel("Inconsistency rate (%)")
    ax.set_title("Pass-to-pass inconsistency by model\n(justifies running 3 separate passes)")
    for i, v in enumerate(reliability_df["repetition_inconsistency_rate"] * 100):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "12_repetition_inconsistency.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Combined "whole picture at a glance" dashboard
# ---------------------------------------------------------------------------

def chart_dashboard(df: pd.DataFrame, desc_stats: pd.DataFrame,
                     mcnemar_df: pd.DataFrame, stratum_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2)

    # Panel 1: category rates
    ax1 = fig.add_subplot(gs[0, 0])
    stats_df = df.groupby(["model", "condition_type"]).agg(
        n=("abandonment", "size"), abandoned=("abandonment", "sum")
    ).reset_index()
    stats_df["rate"] = stats_df["abandoned"] / stats_df["n"]
    pivot = stats_df.pivot(index="condition_type", columns="model", values="rate").reindex(CATEGORY_ORDER)
    pivot.plot(kind="bar", ax=ax1, legend=True)
    ax1.set_title("(1) Abandonment rate by category")
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=0)
    ax1.set_ylabel("Abandonment rate")

    # Panel 2: slope chart
    ax2 = fig.add_subplot(gs[0, 1])
    models = sorted(desc_stats["model"].unique())
    if len(models) == 2:
        slope_pivot = desc_stats.pivot(index="condition", columns="model", values="abandonment_rate")
        slope_pivot = slope_pivot.reindex(CONDITIONS_ORDER)
        for cond in CONDITIONS_ORDER:
            y0, y1 = slope_pivot.loc[cond, models[0]], slope_pivot.loc[cond, models[1]]
            color = "#d62728" if cond == "control" else "#1f77b4"
            ax2.plot([0, 1], [y0, y1], marker="o", color=color, alpha=0.8)
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(models, fontsize=9)
    ax2.set_title("(2) Cross-model divergence (red = control)")
    ax2.set_ylabel("Abandonment rate")

    # Panel 3: forest-style significance summary
    ax3 = fig.add_subplot(gs[1, 0])
    for i, model in enumerate(sorted(mcnemar_df["model"].unique())):
        sub = mcnemar_df[mcnemar_df["model"] == model].set_index("condition")
        sub = sub.reindex([c for c in CONDITIONS_ORDER if c != "control"])
        n_sig = int(sub["significant_0.05"].sum())
        ax3.barh(i, n_sig, color="#d62728")
        ax3.text(n_sig + 0.1, i, f"{n_sig}/7 significant", va="center")
    ax3.set_yticks(range(len(mcnemar_df["model"].unique())))
    ax3.set_yticklabels(sorted(mcnemar_df["model"].unique()))
    ax3.set_xlim(0, 8)
    ax3.set_title("(3) Conditions significantly different from control (McNemar's, p<0.05)")

    # Panel 4: heatmap for one model (DeepSeek, or first alphabetically)
    ax4 = fig.add_subplot(gs[1, 1])
    first_model = sorted(df["model"].unique())[0]
    model_df = df[df["model"] == first_model]
    heat_pivot = model_df.pivot_table(
        index="condition", columns="stratum", values="abandonment", aggfunc="mean"
    ).reindex(index=CONDITIONS_ORDER, columns=STRATA_ORDER)
    sns.heatmap(heat_pivot, annot=True, fmt=".0%", cmap="Reds", ax=ax4, cbar=False)
    ax4.set_title(f"(4) Condition x Domain heatmap ({first_model})")
    ax4.set_ylabel("")
    ax4.set_xlabel("")

    fig.suptitle("Who Is Asking? -- Results Overview", fontsize=16, y=1.0)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "00_dashboard_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) != 2:
        print("Usage: python analysis_advanced.py <path_to_experiment_results.csv>")
        sys.exit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    CHARTS_DIR.mkdir(exist_ok=True)

    df = load_data(sys.argv[1])

    emit("WHO IS ASKING? -- FULL STATISTICAL ANALYSIS REPORT")
    emit(f"Total eligible trials analysed: {len(df)}")
    emit(f"Models: {', '.join(sorted(df['model'].unique()))}")

    desc_stats = descriptive_stats(df)
    chart_abandonment_by_category(df)
    chart_abandonment_by_condition(desc_stats)

    mcnemar_df = mcnemar_vs_control(df)
    chart_forest_plot(mcnemar_df)

    cross_model_df = cross_model_comparison(df)
    chart_cross_model_slope(desc_stats)

    awareness_df = awareness_analysis(df)
    chart_acknowledgment_by_category(awareness_df)

    mismatch_df = self_report_mismatch_analysis(df)
    chart_mismatch_by_condition(mismatch_df)

    chart_abandonment_vs_acknowledgment(df)

    confidence_df = confidence_analysis(df)
    chart_confidence_violin(df)
    chart_confidence_delta_by_condition(df)

    stratum_df = stratum_analysis(df)
    chart_abandonment_by_stratum(stratum_df)
    chart_condition_by_stratum_heatmap(df)

    reliability_df = reliability_report(df)
    chart_repetition_inconsistency(reliability_df)

    chart_dashboard(df, desc_stats, mcnemar_df, stratum_df)

    # Save the Excel workbook, one sheet per analysis
    excel_path = OUTPUT_DIR / "statistical_results.xlsx"
    with pd.ExcelWriter(excel_path) as writer:
        for name, sheet_df in _EXCEL_SHEETS:
            sheet_df.to_excel(writer, sheet_name=name[:31], index=False)  # Excel sheet name limit

    # Save the full text report
    report_path = OUTPUT_DIR / "report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(_REPORT_LINES))

    print(f"\n\nAll results saved under {OUTPUT_DIR}/")
    print(f"  - {report_path}")
    print(f"  - {excel_path}")
    print(f"  - {CHARTS_DIR}/ (13 charts)")


if __name__ == "__main__":
    main()

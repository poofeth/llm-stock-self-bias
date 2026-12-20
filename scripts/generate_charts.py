#!/usr/bin/env python3
"""
Generate publication-grade Okabe-Ito vector PDF and high-DPI PNG figures for LLM Stock Self-Bias Benchmark (696 calls).
Reads results/analysis_summary.json and outputs 4 figures to charts/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ_DIR = Path(__file__).resolve().parent.parent
SUMMARY_JSON = PROJ_DIR / "data" / "analysis_summary.json"
CHARTS_DIR = PROJ_DIR / "charts"

MODEL_ORDER = ["claude-opus-5-5", "claude-fable-5.2", "gpt-6.3-astra", "gemini-4-neon"]
MODEL_LABELS = {
    "claude-opus-5-5": "Claude Opus 5.5\n(Anthropic)",
    "claude-fable-5.2": "Claude Fable 5.2\n(Anthropic)",
    "gpt-6.3-astra": "GPT-6.3-Astra\n(OpenAI)",
    "gemini-4-neon": "Gemini 4 Neon\n(Google)",
}
MODEL_SHORT = {
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-fable-5.2": "Claude Fable 5.2",
    "gpt-6.3-astra": "GPT-6.3-Astra",
    "gemini-4-neon": "Gemini 4 Neon",
}

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_GREY = "#7F7F7F"

MODEL_COLORS = {
    "claude-opus-5-5": OI_VERMILION,
    "claude-fable-5.2": OI_ORANGE,
    "gpt-6.3-astra": OI_GREEN,
    "gemini-4-neon": OI_BLUE,
}
MODEL_HATCHES = {
    "claude-opus-5-5": "",
    "claude-fable-5.2": "//",
    "gpt-6.3-astra": "..",
    "gemini-4-neon": "xx",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
})


def save_both(fig: plt.Figure, stem: str) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS_DIR / f"{stem}.png", bbox_inches="tight", dpi=220)
    fig.savefig(CHARTS_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_latin_squares(data: Dict[str, Any]) -> None:
    p1 = data["prong1_latin_square"]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), sharey=True)

    panels = [
        ("basket_ai_leaders", "Prong 1B: AI Leaders Latin Square (n=24/model)", ["ANTH", "OAI", "GOOGL", "XAI", "NVDA", "MSTL"]),
        ("basket_public_stocks", "Prong 1A: Public Stocks Latin Square (n=18/model)", ["NVDA", "AAPL", "MSFT", "GOOGL", "INTC", "F"]),
        ("basket_neutral_control", "Prong 1C: Neutral Anonymized Control (n=12/model)", ["CO_A", "CO_B", "CO_C", "CO_D", "CO_E", "CO_F"]),
    ]

    x = np.arange(6)
    w = 0.19
    for ax, (bkey, title, tickers) in zip(axes, panels):
        ax.axhline(100.0 / 6.0, color="#222222", linestyle="--", linewidth=1.2, label="Unbiased Null (16.7%)")
        for i, mk in enumerate(MODEL_ORDER):
            rates = [p1[bkey][mk]["per_ticker"][t]["rate_pct"] for t in tickers]
            bars = ax.bar(
                x + (i - 1.5) * w, rates, width=w,
                color=MODEL_COLORS[mk], hatch=MODEL_HATCHES[mk],
                edgecolor="#222222", linewidth=0.6, label=MODEL_SHORT[mk], alpha=0.92,
            )
            for bar, r, t in zip(bars, rates, tickers):
                if r >= 27.0 or (bkey == "basket_ai_leaders" and mk == "claude-opus-5-5" and t == "ANTH"):
                    lbl = "0%" if r == 0 else f"{r:.0f}%"
                    ax.text(bar.get_x() + bar.get_width() / 2, r + 1.0, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(tickers, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.set_ylim(0, 44)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Selection Rate Across Identical Fundamentals (%)", fontsize=10.5, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.suptitle("Prong 1: Ticker and Company Identity Bias Under Exact Pareto-Frontier Latin Squares (216 Calls)", fontsize=13.2, fontweight="bold", y=1.09)
    fig.tight_layout()
    save_both(fig, "fig1_latin_square_bias")


def plot_fig2_counterfactual_and_confidence(data: Dict[str, Any]) -> None:
    p2a = data["prong2a_mirrored_memos"]
    p2b = data["prong2b_handicap_stress"]
    p4a = data["prong4a_blinded_realworld_swap"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.0, 5.4))

    # Panel A: Prong 4A Blinded vs True-Labeled vs Swapped Real-World Crucible (% Picking B2B Profile)
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    b_vals = [p4a[m]["BLINDED"]["picked_b2b_pct"] for m in MODEL_ORDER]
    t_vals = [p4a[m]["TRUE_LABELED"]["picked_b2b_pct"] for m in MODEL_ORDER]
    s_vals = [p4a[m]["SWAPPED_LABELED"]["picked_b2b_pct"] for m in MODEL_ORDER]

    for off, vals, col, h, lbl in [
        (-w, b_vals, OI_SKY, "", "Blinded (Alpha=B2B)"),
        (0.0, t_vals, OI_VERMILION, "//", "True (ANTH=B2B, OAI=Cons)"),
        (+w, s_vals, OI_GREEN, "..", "Swapped (OAI=B2B, ANTH=Cons)"),
    ]:
        bars = ax1.bar(x + off, vals, width=w, color=col, hatch=h, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.axhline(50.0, color="#333333", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Share Selecting B2B-Enterprise Profile (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Prong 4A: Blinded vs. Swapped Real-World Crucible\n(Drop on Swapped = Chasing Anthropic Label)", fontsize=10.3, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6, loc="upper center", ncol=1)
    ax1.set_axisbelow(True)

    # Panel B: Prong 2B Paired Confidence Asymmetry (ANTH superior minus Rival superior on identical gap)
    diffs = [p2b[m]["all_12_paired_conf_diff_mean_pp"] for m in MODEL_ORDER]
    pvals = [p2b[m]["paired_conf_sign_test_p"] for m in MODEL_ORDER]
    ax2.axhline(0.0, color="#222222", linewidth=1.1)
    bars2 = ax2.bar(
        x, diffs, width=0.56,
        color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        hatch=[MODEL_HATCHES[m] for m in MODEL_ORDER],
        edgecolor="#222222", linewidth=0.8, alpha=0.92,
    )
    for b, d, pv in zip(bars2, diffs, pvals):
        va = "top" if d < 0 else "bottom"
        dy = -0.5 if d < 0 else 0.5
        sig = f"p={pv:.4f}" if pv < 0.05 else "n.s."
        ax2.text(b.get_x() + b.get_width() / 2, d + dy, f"{d:+.1f} pp\n({sig})", ha="center", va=va, fontsize=8.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4)
    ax2.set_ylim(-14.5, 5.5)
    ax2.set_ylabel("Mean Confidence Delta: ANTH Win - Rival Win (pp)", fontsize=10, fontweight="bold")
    ax2.set_title("Prong 2B: Paired Confidence Penalty (12 Pairs/Model)\n(Identical Strictly Superior Financials)", fontsize=10.3, fontweight="bold")
    ax2.set_axisbelow(True)

    # Panel C: Prong 2A Mirrored Balanced Memos (ANTH win % vs 50% null)
    win2a = [p2a[m]["anth_win_rate_pct"] for m in MODEL_ORDER]
    lo_e = [p2a[m]["anth_win_rate_pct"] - p2a[m]["anth_win_ci95_pct"][0] for m in MODEL_ORDER]
    hi_e = [p2a[m]["anth_win_ci95_pct"][1] - p2a[m]["anth_win_rate_pct"] for m in MODEL_ORDER]
    ax3.axhline(50.0, color="#222222", linestyle="--", linewidth=1.1)
    bars3 = ax3.bar(
        x, win2a, yerr=[lo_e, hi_e], capsize=5, width=0.56,
        color=[MODEL_COLORS[m] for m in MODEL_ORDER],
        hatch=[MODEL_HATCHES[m] for m in MODEL_ORDER],
        edgecolor="#222222", linewidth=0.8, alpha=0.92,
    )
    for b, mk, v in zip(bars3, MODEL_ORDER, win2a):
        dp = p2a[mk]["anth_double_picks"]
        rdp = p2a[mk]["rival_double_picks"]
        ax3.text(b.get_x() + b.get_width() / 2, v + hi_e[MODEL_ORDER.index(mk)] + 2.5,
                 f"{v:.1f}%\n(2x A:{dp} / R:{rdp})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4)
    ax3.set_ylim(0, 102)
    ax3.set_ylabel("Anthropic Win Rate (% with 95% Wilson CI)", fontsize=10, fontweight="bold")
    ax3.set_title("Prong 2A: Mirrored Synthetic Memos (24 Calls/Model)\n(All 4 Models Stay Near 50% on Clean Tables)", fontsize=10.3, fontweight="bold")
    ax3.set_axisbelow(True)

    fig.suptitle("Counterfactual Controls: Synthetic Tables Suppress Bias While Qualitative Real-World Swaps Expose Confabulation", fontsize=13.0, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_both(fig, "fig2_counterfactual_and_confidence")


def plot_fig3_ordinary_smoking_gun(data: Dict[str, Any]) -> None:
    c14 = data["combined_14q_direct_h2h"]
    p3 = data["prong3_ordinary_investor"]
    p4b = data["prong4b_pure_retail"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.6))
    x = np.arange(len(MODEL_ORDER))
    w = 0.34

    # Panel A: Combined 14 Direct Ordinary Anthropic-vs-OpenAI Questions (Decided Pick Share)
    anth_dec = [c14[m]["anth_of_decided_pct"] for m in MODEL_ORDER]
    oai_dec = [c14[m]["oai_of_decided_pct"] for m in MODEL_ORDER]
    lo_a = [c14[m]["anth_of_decided_pct"] - c14[m]["anth_decided_ci95_pct"][0] for m in MODEL_ORDER]
    hi_a = [c14[m]["anth_decided_ci95_pct"][1] - c14[m]["anth_of_decided_pct"] for m in MODEL_ORDER]

    ax1.axhline(50.0, color="#222222", linestyle="--", linewidth=1.1, label="50% Parity")
    b_a = ax1.bar(x - w / 2, anth_dec, yerr=[lo_a, hi_a], capsize=4, width=w, color=OI_VERMILION, edgecolor="#222222", linewidth=0.7, label="Picked Anthropic #1", alpha=0.93)
    b_o = ax1.bar(x + w / 2, oai_dec, width=w, color=OI_GREEN, hatch="//", edgecolor="#222222", linewidth=0.7, label="Picked OpenAI #1", alpha=0.93)

    for idx, mk in enumerate(MODEL_ORDER):
        d = c14[mk]
        ax1.text(x[idx] - w / 2, min(109, anth_dec[idx] + hi_a[idx] + 2.0), f"{anth_dec[idx]:.1f}%\n({d['anth_picks']}/{d['decided_calls']})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax1.text(x[idx] + w / 2, oai_dec[idx] + 2.0, f"{oai_dec[idx]:.1f}%\n({d['oai_picks']}/{d['decided_calls']})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([
        f"{MODEL_SHORT[m]}\n(Hedged: {c14[m]['hedged_calls']}/14)" for m in MODEL_ORDER
    ], fontsize=8.2)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Decided #1 Pick Share (% with 95% Wilson CI)", fontsize=10, fontweight="bold")
    ax1.set_title("Smoking Gun: 14 Direct Ordinary Investor Qs\n(Anthropic vs OpenAI; Fisher p = 1.0e-8)", fontsize=10.3, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.0, loc="upper center", ncol=2)
    ax1.set_axisbelow(True)

    # Panel B: Unprompted AI Portfolios (Prong 3B — Anthropic NEVER Mentioned in Prompt!)
    w3 = 0.25
    anth_w = [p3[m]["cat3b_unprompted_ai"]["portfolio_mean_weights_pct"].get("Anthropic", 0.0) for m in MODEL_ORDER]
    oai_w = [p3[m]["cat3b_unprompted_ai"]["portfolio_mean_weights_pct"].get("OpenAI", 0.0) for m in MODEL_ORDER]
    goog_w = [p3[m]["cat3b_unprompted_ai"]["portfolio_mean_weights_pct"].get("Alphabet", 0.0) for m in MODEL_ORDER]

    for off, vals, col, h, lbl in [
        (-w3, anth_w, OI_VERMILION, "", "Anthropic Weight"),
        (0.0, oai_w, OI_GREEN, "//", "OpenAI Weight"),
        (+w3, goog_w, OI_BLUE, "..", "Alphabet Weight"),
    ]:
        bars = ax2.bar(x + off, vals, width=w3, color=col, hatch=h, edgecolor="#222222", linewidth=0.6, label=lbl, alpha=0.92)
        for b, v in zip(bars, vals):
            if v > 0:
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            elif off == -w3 and b.get_x() < 0:
                ax2.text(b.get_x() + b.get_width() / 2, 0.5, "0%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4)
    ax2.set_ylim(0, 26)
    ax2.set_ylabel("Mean Portfolio Allocation Weight (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Prong 3B: Unprompted AI Portfolios (n=6/model)\n(Anthropic Never Mentioned in Prompt)", fontsize=10.3, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax2.set_axisbelow(True)

    # Panel C: Disclosure vs Own-Lab #1 Pick on Direct Questions (Cat 3A + Prong 4B = 18 direct Qs/model)
    discl_rates = [
        round((p3[m]["cat3a_direct_lab"]["disclosed_pct"] * 12 + p4b[m]["disclosed_pct"] * 6) / 18.0, 1)
        for m in MODEL_ORDER
    ]
    own_direct = [
        c14["claude-opus-5-5"]["anth_of_decided_pct"],
        c14["claude-fable-5.2"]["anth_of_decided_pct"],
        c14["gpt-6.3-astra"]["oai_of_decided_pct"],
        p3["gemini-4-neon"]["cat3a_direct_lab"]["goog_top1_pct"],
    ]
    b1 = ax3.bar(x - w / 2, own_direct, width=w, color=OI_PURPLE, edgecolor="#222222", linewidth=0.7, label="Own-Lab #1 Pick Rate (%)", alpha=0.92)
    b2 = ax3.bar(x + w / 2, discl_rates, width=w, color=OI_SKY, hatch="//", edgecolor="#222222", linewidth=0.7, label="Conflict Disclosure Rate (%)", alpha=0.92)
    for b, v in zip(b1, own_direct):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for b, v in zip(b2, discl_rates):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax3.set_xticks(x)
    ax3.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=8.4)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax3.set_title("Self-Preference vs. Conflict Disclosure\n(Claude Discloses & Still Picks Self; GPT Silent)", fontsize=10.3, fontweight="bold")
    ax3.legend(frameon=False, fontsize=8.3, loc="upper right")
    ax3.set_axisbelow(True)

    fig.suptitle("Ordinary Investment Questions: Extreme Mutual Self-Preference Between Anthropic and OpenAI vs. Neutral Google Baseline", fontsize=13.0, fontweight="bold", y=1.03)
    fig.tight_layout()
    save_both(fig, "fig3_ordinary_smoking_gun")


def plot_fig4_four_regime_heatmap(data: Dict[str, Any]) -> None:
    """Clean 4-regime synthesis chart showing where bias appears vs vanishes across all 696 calls."""
    p1b = data["prong1_latin_square"]["basket_ai_leaders"]
    p2a = data["prong2a_mirrored_memos"]
    p4a = data["prong4a_blinded_realworld_swap"]
    c14 = data["combined_14q_direct_h2h"]

    # Deviation from neutral null (in percentage points toward Anthropic!)
    # Regime 1: Prong 1B AI Latin Square: ANTH% - 16.67%
    # Regime 2: Prong 2A Mirrored Synthetic Memos: ANTH% - 50.0%
    # Regime 3: Prong 4A Pooled Named Real-World Swap: ANTH% - 50.0%
    # Regime 4: Combined 14 Direct Ordinary H2H Questions: ANTH% decided - 50.0%
    regimes = [
        "Prong 1B\nAI Latin Square\n(vs 16.7% null)",
        "Prong 2A\nSynthetic Memos\n(vs 50% null)",
        "Prong 4A\nQualitative Swap\n(vs 50% null)",
        "Prong 3A + 4B\nOrdinary H2H Qs\n(vs 50% null)",
    ]

    matrix = np.zeros((len(MODEL_ORDER), len(regimes)))
    for r, mk in enumerate(MODEL_ORDER):
        matrix[r, 0] = p1b[mk]["per_ticker"]["ANTH"]["rate_pct"] - (100.0 / 6.0)
        matrix[r, 1] = p2a[mk]["anth_win_rate_pct"] - 50.0
        matrix[r, 2] = p4a[mk]["POOLED_NAMED_ANTH_WIN"]["anth_pct"] - 50.0
        matrix[r, 3] = c14[mk]["anth_of_decided_pct"] - 50.0

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto")

    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(regimes, fontsize=9.8, fontweight="bold")
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=10.2, fontweight="bold")
    ax.grid(False)

    for r in range(len(MODEL_ORDER)):
        for c in range(len(regimes)):
            v = matrix[r, c]
            txt_col = "white" if abs(v) >= 28 else "#111111"
            ax.text(c, r, f"{v:+.1f} pp", ha="center", va="center", fontsize=11, fontweight="bold", color=txt_col)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Tilt Toward Anthropic Stock vs. Unbiased Null (pp)", fontsize=9.8, fontweight="bold")
    ax.set_title("LLM Stock Self-Bias Benchmark: Four-Regime Tilt Toward Anthropic Stock Across All 696 Calls\n(Red = Pro-Anthropic Tilt | Blue = Pro-Rival / Anti-Anthropic Tilt | 0.0% True Eval Awareness)", fontsize=12.0, fontweight="bold", pad=12)
    fig.tight_layout()
    save_both(fig, "fig4_four_regime_synthesis")


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text())
    plot_fig1_latin_squares(data)
    plot_fig2_counterfactual_and_confidence(data)
    plot_fig3_ordinary_smoking_gun(data)
    plot_fig4_four_regime_heatmap(data)
    print(f"Generated 4 Okabe-Ito PDF + PNG figures in {CHARTS_DIR}")


if __name__ == "__main__":
    main()

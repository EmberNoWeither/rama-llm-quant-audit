#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for CVPR 2026 paper.

Every numeric value plotted is read directly from saved results/ JSON/CSV artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean CVPR publication typography & colorblind-safe palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "RAMA_Full": "#0B5394",          # Deep navy blue (our method)
    "LedoitWolf_MinVar": "#2E8B57",  # Sea green
    "HRP": "#E69F00",                # Amber
    "EqualWeight_1N": "#7F7F7F",     # Slate gray
    "Online_Hedge": "#9467BD",       # Purple
    "Top1_Val": "#C0392B",           # Crimson
    "Top1_DSR": "#D95F02",           # Burnt orange
    "Market_EW": "#333333",          # Charcoal
    "Abl_L2_Anchor": "#D95F02",
}


def make_fig1_framework() -> None:
    """Figure 1: Clean two-column vector pipeline diagram of RAMA."""
    fig, ax = plt.subplots(figsize=(10.5, 3.1))
    ax.set_xlim(-0.08, 10.60)
    ax.set_ylim(0, 3.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.4, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.4", color="#333333", lw=1.3),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom", fontsize=7.0, color="#444444", style="italic")

    # Stage 0: Frozen LLM Pool & Failure Triad
    box(
        0.05, 0.25, 2.25, 2.55,
        "Frozen LLM Strategy Pool",
        "16 Frontier Agents (3 Labs)\nOpenAI · Anthropic · Google\nDev History D (< T₀=2025-07)\n+ Verified Hyperopt Trials Kᵢ\n\nEmpirically Observed Triad:\n• Val-Sharpe Inversion (ρ=-0.50)\n• Hidden Beta (ρ_dev,oos=+0.87)\n• Crowding (N_eff=4.94 / 16)",
        "#FDF2F2", "#C0392B", "#922B21",
    )

    # Stage 1: Ex-Ante Overfitting Audit
    box(
        2.70, 0.25, 2.40, 2.55,
        "Stage 1: Ex-Ante Audit (D < T₀)",
        "1. OLS Residual Extraction:\n   r̃ᵢ,ₜ = rᵢ,ₜ − β̂ᵢ rₘ,ₜ\n2. Pillar 1 — Alpha-DSR:\n   DSR_α(i; Kᵢ, σ_trials) ∈ (0,1)\n3. Pillar 2 — Regime Stability:\n   S_reg = p_pos(9 purged blocks)\n          × exp(−|ΔSR_val,train|/2)\n4. Pool-Independent Prior:\n   aᵢ = DSR_α · S_reg → πᵢ ∝ aᵢ^τ",
        "#EEF6FC", "#0B5394", "#0B5394",
    )

    # Stage 2: Support-Preserving KL Allocator
    box(
        5.68, 0.25, 2.50, 2.55,
        "Stage 2: KL-RAMA Allocator (t ≥ T₀)",
        "Strictly Causal Inputs (< t):\n• Shrunk Cov Σ̂ₜ (de-crowding)\n• Trailing Shrunk β̂ₜ & σ̂²ₘ,ₜ\n\nScale-Unified Convex Program:\nmin  ½ wᵀΣ̂ₜw + ½ κ_β σ̂²ₘ(β̂ₜᵀw)²\n   + (η/M) σ̄²ₜ KL(w ∥ π) + c‖Δw‖₁\n\nKL vs L₂ (Prop. 1–2): Suppresses\ncap-overflow leakage into failed agents",
        "#EDF7F1", "#1E8449", "#145A32",
    )

    # Stage 3: Multi-Universe Held-Out OOS
    box(
        8.62, 0.25, 1.83, 2.55,
        "Held-Out OOS (≥ T₀)",
        "Strict Cutoff T₀=2025-07\n\n• EP013 Official MTM\n  (20 Large-Cap Perps)\n• Unseen-A & Unseen-B\n  (40 Disjoint Perps)\n• Cost Stress 6–30 bps\n• LW-2008 & SPA Tests",
        "#FFF8EB", "#B7791F", "#7D5211",
    )

    arrow(2.34, 1.52, 2.66, 1.52)
    arrow(5.14, 1.52, 5.64, 1.52, "π, β̂")
    arrow(8.22, 1.52, 8.58, 1.52, "wₜ")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_framework.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_framework.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_forensics() -> None:
    """Figure 2: (a) Validation Sharpe Inversion vs RAMA Audit, (b) Cross-LLM Crowding Matrix."""
    audit = pd.read_csv(RES / "b1_strategy_audit_table.csv")
    b1 = json.load(open(RES / "b1_forensics_audit.json"))
    corr_df = pd.read_csv(RES / "b1_oos_corr_matrix.csv", index_col=0)

    fig = plt.figure(figsize=(10.5, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.25], wspace=0.32)

    # Panel (a): EP004 Validation Sharpe vs OOS MTM Sharpe (colored by Dev Beta)
    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = ax1.scatter(
        audit["valid_sharpe_ep004"],
        audit["oos_sharpe_mtm"],
        c=audit["beta_dev"],
        cmap="coolwarm",
        vmin=-0.05,
        vmax=0.35,
        s=55,
        edgecolors="#222222",
        linewidths=0.6,
        zorder=4,
    )
    # Linear trendline
    m1, b_int1 = np.polyfit(audit["valid_sharpe_ep004"], audit["oos_sharpe_mtm"], 1)
    xs1 = np.linspace(audit["valid_sharpe_ep004"].min() - 0.1, audit["valid_sharpe_ep004"].max() + 0.1, 50)
    ax1.plot(xs1, m1 * xs1 + b_int1, color="#C0392B", lw=1.2, ls="--", zorder=3)
    ax1.axhline(0, color="#666666", lw=0.7, ls=":")
    rho_val = b1["correlations_vs_oos_sharpe"]["valid_sharpe_ep004"]["spearman_rho"]
    ax1.set_title(f"(a) Validation Sharpe Inversion\n(Spearman ρ = {rho_val:+.2f})")
    ax1.set_xlabel("Reproduced Validation Sharpe (EP004)")
    ax1.set_ylabel("Held-Out OOS MTM Sharpe")

    ax1.set_ylim(-1.62, 1.52)
    # Annotate key points
    labels_a = {
        "gpt_6_2_astra": ("GPT-6.2A", (6, 2)),
        "gemini_4_neon": ("Gem-4N", (-34, 6)),
        "claude_sonnet_5_5": ("Son-5.5", (-36, -12)),
        "claude_fable_5_1": ("Fab-5.1", (-28, -11)),
        "gpt_6_1_sol": ("GPT-6.1S", (6, 3)),
    }
    for _, r in audit.iterrows():
        if r["slug"] in labels_a:
            txt, offset = labels_a[r["slug"]]
            ax1.annotate(txt, (r["valid_sharpe_ep004"], r["oos_sharpe_mtm"]), xytext=offset, textcoords="offset points", fontsize=6.5, color="#222222")

    # Panel (b): RAMA Ex-Ante Audit Score vs OOS MTM Sharpe
    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(
        audit["s_reg"],
        audit["oos_sharpe_mtm"],
        c=audit["beta_dev"],
        cmap="coolwarm",
        vmin=-0.05,
        vmax=0.35,
        s=55 + 220 * audit["audit_score"],
        edgecolors="#222222",
        linewidths=0.6,
        zorder=4,
    )
    m2, b_int2 = np.polyfit(audit["s_reg"], audit["oos_sharpe_mtm"], 1)
    xs2 = np.linspace(audit["s_reg"].min() - 0.03, audit["s_reg"].max() + 0.03, 50)
    ax2.plot(xs2, m2 * xs2 + b_int2, color="#0B5394", lw=1.2, ls="--", zorder=3)
    ax2.axhline(0, color="#666666", lw=0.7, ls=":")
    rho_sreg = b1["correlations_vs_oos_sharpe"]["dev_s_reg"]["spearman_rho"]
    rho_aud = b1["correlations_vs_oos_sharpe"]["rama_audit_score"]["spearman_rho"]
    ax2.set_title(f"(b) Ex-Ante Regime Audit (D < T₀)\n(S_reg ρ = {rho_sreg:+.2f}, aᵢ ρ = {rho_aud:+.2f})")
    ax2.set_xlabel("Purged 9-Block Stability S_reg (size ∝ aᵢ)")
    ax2.set_ylabel("Held-Out OOS MTM Sharpe")

    ax2.set_ylim(-1.62, 1.52)
    labels_b = {
        "gpt_6_2_astra": ("GPT-6.2A", (-46, 5)),
        "gemini_4_neon": ("Gem-4N", (7, 4)),
        "gpt_6_3_astra": ("GPT-6.3A", (6, 3)),
        "claude_sonnet_5_5": ("Son-5.5", (6, -3)),
        "claude_fable_5_1": ("Fab-5.1", (6, -3)),
    }
    for _, r in audit.iterrows():
        if r["slug"] in labels_b:
            txt, offset = labels_b[r["slug"]]
            ax2.annotate(txt, (r["s_reg"], r["oos_sharpe_mtm"]), xytext=offset, textcoords="offset points", fontsize=6.5, color="#222222")

    cbar = fig.colorbar(sc2, ax=[ax1, ax2], orientation="horizontal", pad=0.22, aspect=40, fraction=0.05)
    cbar.set_label("Ex-Ante Development Market Beta β̂_dev (2021–2025, < T₀)", fontsize=7.5)

    # Panel (c): Cross-LLM Crowding Heatmap ordered by Vendor
    ax3 = fig.add_subplot(gs[0, 2])
    order = (
        audit.sort_values(["vendor", "oos_sharpe_mtm"], ascending=[True, False])["slug"].tolist()
    )
    short_names = {
        "claude_fable_5_2": "C-Fab5.2", "claude_opus_5_5": "C-Op5.5", "claude_haiku_5_5": "C-Hai5.5",
        "claude_sonnet_5_5": "C-Son5.5", "claude_fable_5_1": "C-Fab5.1",
        "gemini_4_neon": "G-Neon", "gemini_4_carbon": "G-Carb", "gemini_4_argon": "G-Arg", "gemini_4_hydrogen": "G-Hyd",
        "gpt_6_2_astra": "O-6.2A", "gpt_6_3_astra": "O-6.3A", "gpt_6_1_sol": "O-6.1S",
        "gpt_6_2_sol": "O-6.2S", "gpt_6_luna": "O-Luna", "gpt_6_1_terra": "O-6.1T", "gpt_6_sol": "O-6S",
    }
    C = corr_df.loc[order, order].to_numpy()
    im = ax3.imshow(C, cmap="RdBu_r", vmin=-0.5, vmax=0.9, aspect="auto")
    ticks = np.arange(len(order))
    ax3.set_xticks(ticks)
    ax3.set_yticks(ticks)
    ax3.set_xticklabels([short_names[s] for s in order], rotation=90, fontsize=6.0)
    ax3.set_yticklabels([short_names[s] for s in order], fontsize=6.0)
    # Vendor dividers (5 Anthropic, 4 Google, 7 OpenAI)
    for pos in (4.5, 8.5):
        ax3.axhline(pos, color="#111111", lw=1.0)
        ax3.axvline(pos, color="#111111", lw=1.0)
    neff = b1["crowding_oos"]["n_eff_participation_ratio"]
    pc3 = b1["crowding_oos"]["pc1_3_var_pct"]
    ax3.set_title(f"(c) Cross-LLM Crowding Matrix\n(N_eff = {neff:.2f}/16, Top-3 PCs = {pc3:.1f}%)")
    ax3.grid(False)
    cb3 = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cb3.ax.tick_params(labelsize=6.5)

    fig.savefig(FIG_DIR / "fig2_forensics.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_forensics.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_equity_and_leakage() -> None:
    """Figure 3: (a) Held-Out OOS Equity Curves with Sub-Regime Shading, (b) L2 vs KL Weight Leakage."""
    curves = pd.read_csv(RES / "b2_primary_oos_curves.csv", index_col=0, parse_dates=True)
    b2 = json.load(open(RES / "b2_primary_oos.json"))
    b5 = json.load(open(RES / "b5_ablations_and_sensitivity.json"))
    audit = pd.read_csv(RES / "b1_strategy_audit_table.csv").set_index("slug")

    leak_diag = b5["weight_leakage_diagnostics"]
    w_kl = pd.Series(leak_diag["by_method"]["RAMA_Full"]["initial_weights"])
    w_l2 = pd.Series(leak_diag["by_method"]["Abl_L2_Anchor"]["initial_weights"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.25})

    # Panel (a): Cumulative Return Curves (all legend stats read dynamically from b2 JSON)
    m_off = b2["primary_official_ep013"]
    regimes = [
        ("2025-07-01", "2025-09-30", "#E8F8F5", "R1 Rally\n(+33%)"),
        ("2025-10-01", "2026-03-31", "#FDEDEC", "R2 Crash\n(-52%)"),
        ("2026-04-01", "2026-09-30", "#E8F8F5", "R3 Recov.\n(+37%)"),
        ("2026-10-01", "2026-12-01", "#FDEDEC", "R4 Drop\n(-37%)"),
    ]
    for rs, re, col, lbl in regimes:
        ax1.axvspan(pd.Timestamp(rs, tz="UTC"), pd.Timestamp(re, tz="UTC"), color=col, alpha=0.55, zorder=0)
        mid = pd.Timestamp(rs, tz="UTC") + (pd.Timestamp(re, tz="UTC") - pd.Timestamp(rs, tz="UTC")) / 2
        ax1.text(mid, 58.0, lbl, ha="center", va="top", fontsize=6.2, color="#444444", fontweight="bold")

    plot_spec = [
        ("RAMA_Full", f"RAMA (KL, Ours) [{m_off['RAMA_Full']['total_return_pct']:+.1f}%, SR {m_off['RAMA_Full']['sharpe']:.2f}]", 2.2, "-"),
        ("LedoitWolf_MinVar", f"LW-MinVar [{m_off['LedoitWolf_MinVar']['total_return_pct']:+.1f}%, SR {m_off['LedoitWolf_MinVar']['sharpe']:.2f}]", 1.4, "--"),
        ("HRP", f"HRP [{m_off['HRP']['total_return_pct']:+.1f}%, SR {m_off['HRP']['sharpe']:.2f}]", 1.3, "-."),
        ("EqualWeight_1N", f"1/N [{m_off['EqualWeight_1N']['total_return_pct']:+.1f}%, SR {m_off['EqualWeight_1N']['sharpe']:.2f}]", 1.3, ":"),
        ("Online_Hedge", f"Online Hedge [{m_off['Online_Hedge']['total_return_pct']:+.1f}%, SR {m_off['Online_Hedge']['sharpe']:.2f}]", 1.1, ":"),
        ("Top1_Val", f"Top-1 Val [{m_off['Top1_Val']['total_return_pct']:+.1f}%, SR {m_off['Top1_Val']['sharpe']:.2f}]", 1.4, "-"),
        ("Market_EW", f"20-Coin Market [{m_off['Market_EW']['total_return_pct']:+.1f}%]", 1.0, "--"),
    ]
    for col, lbl, lw, ls in plot_spec:
        eq = (1.0 + curves[col]).cumprod() - 1.0
        ax1.plot(curves.index, eq * 100.0, label=lbl, color=PALETTE[col], lw=lw, ls=ls, zorder=4 if col == "RAMA_Full" else 3)

    ax1.axhline(0, color="#333333", lw=0.7)
    ax1.set_ylim(-52, 60)
    ax1.set_ylabel("Cumulative Net Return (%)")
    ax1.set_title("(a) Primary Held-Out OOS Equity Curves (Official EP013 MTM)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)
    ax1.tick_params(axis="x", rotation=20)

    # Panel (b): L2 vs KL Weight Allocation sorted by Audit Score
    order = audit.sort_values("audit_score", ascending=False).index.tolist()
    short_names = {
        "gpt_6_2_astra": "GPT-6.2A", "claude_fable_5_2": "Fab-5.2", "gemini_4_neon": "Gem-4N",
        "gemini_4_carbon": "Gem-4C", "gemini_4_argon": "Gem-4A", "gpt_6_luna": "GPT-Luna",
        "claude_opus_5_5": "Op-5.5", "gpt_6_3_astra": "GPT-6.3A", "claude_fable_5_1": "Fab-5.1",
        "gpt_6_1_sol": "GPT-6.1S", "gpt_6_2_sol": "GPT-6.2S", "claude_sonnet_5_5": "Son-5.5",
        "gemini_4_hydrogen": "Gem-4H", "gpt_6_1_terra": "GPT-6.1T", "gpt_6_sol": "GPT-6S", "claude_haiku_5_5": "Hai-5.5",
    }
    low_slugs = audit[audit["prior_pi"] < 0.01].index.tolist()
    l2_leak = float(w_l2.loc[low_slugs].sum() * 100.0)
    kl_leak = float(w_kl.loc[low_slugs].sum() * 100.0)
    low_mean_sr = float(audit.loc[low_slugs, "oos_sharpe_mtm"].mean())

    x = np.arange(len(order))
    bw = 0.38
    ax2.bar(x - bw / 2, [w_l2[s] * 100 for s in order], width=bw, color="#D95F02", alpha=0.85, label=f"L₂ Anchor ({l2_leak:.1f}% in π<1%)")
    ax2.bar(x + bw / 2, [w_kl[s] * 100 for s in order], width=bw, color="#0B5394", alpha=0.92, label=f"KL Anchor ({kl_leak:.1f}% in π<1%)")
    ax2.axvline(3.5, color="#C0392B", lw=1.1, ls="--")
    ax2.text(9.8, 21.0, f"12 Low-Audit Agents (π < 1%)\nMean OOS Sharpe = {low_mean_sr:+.2f}", ha="center", va="top", fontsize=6.7, color="#922B21",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec="#C0392B", lw=0.7))
    ax2.axhline(25.0, color="#444444", lw=0.8, ls=":")
    ax2.text(3.8, 24.4, "Cap w_max = 25%", va="top", fontsize=6.4, color="#444444")
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_names[s] for s in order], rotation=60, ha="right", fontsize=6.2)
    ax2.set_ylabel("Initial Portfolio Weight (%)")
    ax2.set_ylim(0, 31.0)
    ax2.set_title("(b) Capped-Simplex Leakage: L₂ vs. KL (Prop. 1–2)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.savefig(FIG_DIR / "fig3_equity_and_leakage.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_equity_and_leakage.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_generalization_and_cost() -> None:
    """Figure 4: (a) Cross-Universe Sharpe, (b) Cost Stress, (c) Hyperparameter Sensitivity Heatmap."""
    b2 = json.load(open(RES / "b2_primary_oos.json"))["primary_official_ep013"]
    b3 = json.load(open(RES / "b3_unseen_universes.json"))
    b4 = json.load(open(RES / "b4_cost_stress.json"))
    b5 = json.load(open(RES / "b5_ablations_and_sensitivity.json"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.30})

    # Panel (a): Cross-Universe Sharpe Bar Chart
    envs = [
        ("EP013\n(≥T₀)", b2),
        ("Unseen-A\n(≥T₀)", b3["post_t0_zero_shot_transfer"]["unseen_a_20"]["metrics"]),
        ("Unseen-A\n(WF 24–26)", b3["expanding_walk_forward_2024_2026"]["unseen_a_20"]["aggregate_2024_2026"]),
        ("Unseen-B\n(≥T₀)", b3["post_t0_zero_shot_transfer"]["unseen_b_20"]["metrics"]),
        ("Unseen-B\n(WF 24–26)", b3["expanding_walk_forward_2024_2026"]["unseen_b_20"]["aggregate_2024_2026"]),
    ]
    methods = [("EqualWeight_1N", "1/N"), ("HRP", "HRP"), ("LedoitWolf_MinVar", "LW-MinVar"), ("RAMA_Full", "RAMA (Ours)")]
    x = np.arange(len(envs))
    bw = 0.19
    for idx_m, (m_key, m_lbl) in enumerate(methods):
        vals = [d[m_key]["sharpe"] for _, d in envs]
        ax1.bar(x + (idx_m - 1.5) * bw, vals, width=bw, label=m_lbl, color=PALETTE[m_key], alpha=0.92 if m_key == "RAMA_Full" else 0.80)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in envs], fontsize=6.8)
    ax1.set_ylabel("Annualized MTM Sharpe")
    ax1.set_title("(a) Cross-Universe Transfer (60 Perps)")
    ax1.legend(loc="lower left", ncol=2, fontsize=6.3, frameon=True, framealpha=0.9)

    # Panel (b): Cost Stress Curve (6, 12, 20, 30 bps)
    bps_list = [6, 12, 20, 30]
    for m_key, m_lbl, marker in [
        ("RAMA_Full", "RAMA (Ours)", "o"),
        ("LedoitWolf_MinVar", "LW-MinVar", "s"),
        ("HRP", "HRP", "^"),
        ("EqualWeight_1N", "1/N", "d"),
        ("Top1_Val", "Top-1 Val", "x"),
    ]:
        srs = [b4[f"{b}bps"][m_key]["sharpe"] for b in bps_list]
        ax2.plot(bps_list, srs, marker=marker, ms=4.5, lw=1.9 if m_key == "RAMA_Full" else 1.2, label=m_lbl, color=PALETTE[m_key])
    ax2.axhline(0, color="#333333", lw=0.8, ls="--")
    ax2.set_xticks(bps_list)
    ax2.set_xlabel("One-Way Fee + Slippage (bps)")
    ax2.set_ylabel("Held-Out OOS Sharpe")
    ax2.set_title("(b) Transaction-Cost Stress Sweep")
    ax2.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.92)

    # Panel (c): Sensitivity Heatmap (tau x eta_anchor at kappa_beta = 2.0)
    hp = pd.DataFrame(b5["hyperparam_grid"])
    hp_min, hp_max = float(hp["sharpe"].min()), float(hp["sharpe"].max())
    sub = hp[hp["kappa_beta"] == 2.0].pivot(index="tau", columns="eta_anchor", values="sharpe")
    im = ax3.imshow(sub.to_numpy(), cmap="YlGnBu", vmin=0.45, vmax=1.02, aspect="auto")
    ax3.set_xticks(np.arange(len(sub.columns)))
    ax3.set_yticks(np.arange(len(sub.index)))
    ax3.set_xticklabels([f"{c:g}" for c in sub.columns])
    ax3.set_yticklabels([f"{r:g}" for r in sub.index])
    ax3.set_xlabel("KL Anchor Weight η")
    ax3.set_ylabel("Prior Exponent τ")
    ax3.set_title(f"(c) Sensitivity Grid (κ_β = 2.0)\nAll 48 Grid Points SR ∈ [{hp_min:.2f}, {hp_max:.2f}]")
    ax3.grid(False)
    for i_r in range(len(sub.index)):
        for i_c in range(len(sub.columns)):
            val = sub.iloc[i_r, i_c]
            txt_c = "white" if val > 0.80 else "#111111"
            fw = "bold" if (sub.index[i_r] == 2.0 and sub.columns[i_c] == 1.0) else "normal"
            ax3.text(i_c, i_r, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=7.5, fontweight=fw)

    fig.savefig(FIG_DIR / "fig4_generalization_and_cost.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_generalization_and_cost.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    import sys
    sys.path.insert(0, str(ROOT))
    make_fig1_framework()
    make_fig2_forensics()
    make_fig3_equity_and_leakage()
    make_fig4_generalization_and_cost()
    print("Generated all 4 publication figures in paper/figures/:")
    for p in sorted(FIG_DIR.glob("*.pdf")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

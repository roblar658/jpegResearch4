import os
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

from codec import CompressionResult, IMPROVEMENT_COMBOS
from constants import ALL_BLOCK_SIZES
from predictors import MODE_SHORT

SIZE_COLORS = {
    4: "#d62728",   # Rød: 4x4 (fineste detaljer + DST-VII)
    8: "#ff7f0e",   # Oransje: 8x8
    16: "#2ca02c",  # Grønn: 16x16 (glattet referanse)
    32: "#1f77b4",  # Blå: 32x32 (glattet referanse)
}
SIZE_CMAP = ListedColormap([SIZE_COLORS[s] for s in ALL_BLOCK_SIZES])

MODE_CMAP = ListedColormap([
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
])

# Fast farge-, linje- og markørpalett for alle 8 kombinasjoner (000..111)
COMBO_STYLES: dict[str, tuple[str, str, str, float]] = {
    # code: (color, linestyle, marker, linewidth)
    "000": ("#475569", "--", "o", 2.0),   # Base (QT+Intra) — skifergrå stiplet
    "100": ("#2563eb", "--", "^", 1.8),   # + CCLM — blå
    "010": ("#d97706", "--", "v", 1.8),   # + RDOQ — rav
    "001": ("#0891b2", "-",  "s", 2.0),   # + CABAC — cyan heltrukken
    "110": ("#7c3aed", "--", "D", 1.9),   # + CCLM + RDOQ — lilla
    "101": ("#0d9488", "-",  "^", 2.1),   # + CCLM + CABAC — blågrønn heltrukken
    "011": ("#c026d3", "-",  "v", 2.1),   # + RDOQ + CABAC — magenta heltrukken
    "111": ("#15803d", "-",  "P", 2.8),   # Alle 3 — dyp smaragdgrønn (beste!)
}

COMBO_SHORT_LABELS: dict[str, str] = {code: short for code, short, *_ in IMPROVEMENT_COMBOS}


def _safe_psnr_values(psnrs: list[float]) -> tuple[list[float], list[str]]:
    finite = [p for p in psnrs if np.isfinite(p)]
    cap = (max(finite) + 4.0) if finite else 60.0
    vals = [p if np.isfinite(p) else cap for p in psnrs]
    labels = [f"{p:.2f} dB" if np.isfinite(p) else "∞ dB" for p in psnrs]
    return vals, labels


# ---------------------------------------------------------------------------
# Figur 1: Alle 8 kombinasjoner — Bitrate, PSNR og BD-Rate side om side
# ---------------------------------------------------------------------------
def build_combinations_comparison_fig(
    combo_results: dict[str, CompressionResult],
    bd_rates: dict[str, float] | None = None,
    bd_psnrs: dict[str, float] | None = None,
    baseline_8: CompressionResult | None = None,
) -> Figure:
    """
    Figur 1: Komplett sammenligning av alle 2^3 = 8 kombinasjoner av forbedringene
    (CCLM, RDOQ, CABAC) oppå Kvadtre (4–32) + Intra:
      - Panel 1: Bitrate (bpp) & filstørrelse-endring vs Base (000) ved valgt Q
      - Panel 2: Bildekvalitet (PSNR dB) ved valgt Q
      - Panel 3: Bjøntegaard BD-Rate (%) over hele kvalitetsområdet (Q = 15..90)
    """
    codes = [c for c, *_ in IMPROVEMENT_COMBOS if c in combo_results]
    base = combo_results["000"]
    n_c = len(codes)
    y = np.arange(n_c, dtype=np.float64)

    labels = [COMBO_SHORT_LABELS[c] for c in codes]
    colors = [COMBO_STYLES[c][0] for c in codes]
    bpps = [combo_results[c].bpp for c in codes]
    byt_list = [combo_results[c].total_bytes for c in codes]
    savs = [(1.0 - combo_results[c].total_bytes / max(1, base.total_bytes)) * 100.0 for c in codes]
    psnr_vals, psnr_lbls = _safe_psnr_values([combo_results[c].psnr_db for c in codes])

    has_bd = bool(bd_rates) and any(np.isfinite(bd_rates.get(c, float("nan"))) for c in codes if c != "000")

    fig = Figure(figsize=(13.6 if has_bd else 11.2, 5.8), dpi=96, constrained_layout=True)
    if has_bd:
        gs = fig.add_gridspec(2, 3, height_ratios=[0.14, 1.0], width_ratios=[1.25, 0.95, 1.15])
        ax_hdr = fig.add_subplot(gs[0, :])
        ax1 = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)
        ax3 = fig.add_subplot(gs[1, 2], sharey=ax1)
    else:
        gs = fig.add_gridspec(2, 2, height_ratios=[0.14, 1.0], width_ratios=[1.25, 1.0])
        ax_hdr = fig.add_subplot(gs[0, :])
        ax1 = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)
        ax3 = None

    ax_hdr.axis("off")
    best = combo_results.get("111", base)
    sav_vs_base = (1.0 - best.total_bytes / max(1, base.total_bytes)) * 100.0
    sub_extra = ""
    if baseline_8 is not None:
        sav_vs_j8 = (1.0 - best.total_bytes / max(1, baseline_8.total_bytes)) * 100.0
        sub_extra = (
            f"   |   Total vs. Baseline JPEG 8×8 ({baseline_8.total_bytes:,} B, {baseline_8.psnr_db:.2f} dB): "
            f"{-sav_vs_j8:+.1f}% bytes, {best.psnr_db - baseline_8.psnr_db:+.2f} dB"
        )
    ax_hdr.text(
        0.5,
        0.72,
        f"Alle 8 forbedringskombinasjoner på Kvadtre {base.min_block_size}–{base.max_block_size} + Intra (Q={base.quality})",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0f172a",
    )
    ax_hdr.text(
        0.5,
        0.22,
        f"1) CCLM (Krysskanal Y→Cb, (Y,Cb)→Cr)   •   2) RDOQ (Trellis-kvantisering + EOB)   •   3) CABAC (Aritmetisk koding + CBF){sub_extra}",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#334155",
    )

    # --- Panel 1: Bitrate & Bytes ---
    bars1 = ax1.barh(y, bpps, height=0.62, color=colors, edgecolor="#1e293b", linewidth=0.65, alpha=0.92)
    max_bpp = max(max(bpps), 1e-4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    for tick_lbl, code in zip(ax1.get_yticklabels(), codes):
        if code in ("000", "111"):
            tick_lbl.set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max_bpp * 1.62)
    ax1.set_xlabel("Bitrate (bpp — lavere er bedre)", fontsize=8.6)
    ax1.set_title(f"Filstørrelse & Bitrate (Q={base.quality})", fontsize=9.4, pad=6)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, code, bpp, b_cnt, sav in zip(bars1, codes, bpps, byt_list, savs):
        txt = f"{bpp:.3f} ({b_cnt:,} B, ref)" if code == "000" else f"{bpp:.3f} ({-sav:+.1f}%, {b_cnt:,} B)"
        ax1.text(
            bar.get_width() + max_bpp * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if code == "111" else "normal",
            color="#14532d" if code == "111" else "#1e293b",
        )

    # --- Panel 2: PSNR ---
    bars2 = ax2.barh(y, psnr_vals, height=0.62, color=colors, edgecolor="#1e293b", linewidth=0.65, alpha=0.92)
    p_min, p_max = min(psnr_vals), max(psnr_vals)
    span = max(0.8, p_max - p_min)
    x_lo = max(0.0, p_min - span * 0.65)
    x_hi = p_max + span * 0.95
    ax2.set_xlim(x_lo, x_hi)
    ax2.axvline(psnr_vals[0], color="#475569", linestyle=":", linewidth=1.1, alpha=0.8)
    ax2.set_xlabel("PSNR (dB — høyere er bedre)", fontsize=8.6)
    ax2.set_title(f"Bildekvalitet (Q={base.quality})", fontsize=9.4, pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    for bar, code, val, lbl in zip(bars2, codes, psnr_vals, psnr_lbls):
        dp = val - psnr_vals[0]
        txt = lbl if code == "000" else f"{lbl} ({dp:+.2f})"
        ax2.text(
            val + (x_hi - x_lo) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold" if code == "111" else "normal",
            color="#14532d" if code == "111" else "#1e293b",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.82),
            zorder=4,
        )

    # --- Panel 3: BD-Rate (%) ---
    if ax3 is not None and bd_rates is not None:
        bdrs = [0.0 if c == "000" else float(bd_rates.get(c, 0.0)) for c in codes]
        bdps = [0.0 if c == "000" else float((bd_psnrs or {}).get(c, 0.0)) for c in codes]
        # Plot magnitude of bitrate savings (-BD-Rate) so longer right-going bar = BETTER compression!
        gains = [-v if np.isfinite(v) else 0.0 for v in bdrs]
        bars3 = ax3.barh(y, gains, height=0.62, color=colors, edgecolor="#1e293b", linewidth=0.65, alpha=0.92)
        g_min = min(0.0, min(gains))
        g_max = max(5.0, max(gains))
        ax3.set_xlim(g_min - g_max * 0.08, g_max * 1.56)
        ax3.axvline(0.0, color="#334155", linewidth=0.9)
        ax3.set_xlabel("BD-Rate besparelse (% ved lik PSNR — høyere er bedre)", fontsize=8.3)
        ax3.set_title("Bjøntegaard BD-Rate (Q=15..90)", fontsize=9.4, pad=6)
        ax3.grid(axis="x", linestyle="--", alpha=0.35)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)
        ax3.tick_params(axis="y", left=False, labelleft=False)

        for bar, code, bdr, bdp, g in zip(bars3, codes, bdrs, bdps, gains):
            if code == "000":
                txt = "0.0% (ref)"
            elif np.isfinite(bdp):
                txt = f"{bdr:+.1f}% ({bdp:+.2f} dB)"
            else:
                txt = f"{bdr:+.1f}%"
            x_txt = max(0.0, g) + g_max * 0.03
            ax3.text(
                x_txt,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold" if code == "111" else "normal",
                color="#14532d" if code == "111" else "#1e293b",
            )

    return fig


# ---------------------------------------------------------------------------
# Figur 2: Rate-Distortion-kurver for ALLE 8 kombinasjoner
# ---------------------------------------------------------------------------
def build_combinations_rd_fig(
    rd_by_combo: dict[str, list[CompressionResult]],
    bd_rates: dict[str, float] | None = None,
    baseline_8_rd: list[CompressionResult] | None = None,
) -> Figure:
    """
    Figur 2: Rate-Distortion-kurver (PSNR vs Bitrate bpp) for alle 8 forbedringskombinasjoner
    over Q = {15, 30, 50, 75, 90}. Stiplet = Huffman, heltrukken = CABAC.
    """
    fig = Figure(figsize=(11.2, 5.8), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.42])
    ax = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")

    codes = [c for c, *_ in IMPROVEMENT_COMBOS if c in rd_by_combo]
    all_res = [r for c in codes for r in rd_by_combo[c]]
    if baseline_8_rd:
        all_res_ref = all_res + baseline_8_rd
    else:
        all_res_ref = all_res

    finite_p = [r.psnr_db for r in all_res_ref if np.isfinite(r.psnr_db)]
    psnr_cap = (max(finite_p) + 4.0) if finite_p else 60.0

    # Valgfri lettgrå prikket kurve for klassisk JPEG 8x8 uten Intra dersom tilgjengelig
    if baseline_8_rd:
        b8_bpp = [r.bpp for r in baseline_8_rd]
        b8_psnr = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in baseline_8_rd]
        ax.plot(
            b8_bpp,
            b8_psnr,
            linestyle=":",
            marker="x",
            color="#94a3b8",
            linewidth=1.4,
            markersize=4.5,
            label="Ref: Baseline JPEG 8×8 (uten Intra)",
            zorder=1,
        )

    all_bpps: list[float] = []
    all_psnrs: list[float] = []
    if baseline_8_rd:
        all_bpps.extend([r.bpp for r in baseline_8_rd])
        all_psnrs.extend([r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in baseline_8_rd])

    for code in codes:
        res_list = rd_by_combo[code]
        bpps = [r.bpp for r in res_list]
        psnrs = [r.psnr_db if np.isfinite(r.psnr_db) else psnr_cap for r in res_list]
        all_bpps.extend(bpps)
        all_psnrs.extend(psnrs)

        col, ls, mk, lw = COMBO_STYLES[code]
        bdr = (bd_rates or {}).get(code, float("nan"))
        if code == "000":
            lbl = f"{COMBO_SHORT_LABELS[code]}  [ref]"
        elif np.isfinite(bdr):
            lbl = f"{COMBO_SHORT_LABELS[code]}  ({bdr:+.1f}%)"
        else:
            lbl = COMBO_SHORT_LABELS[code]

        z = 5 if code == "111" else (4 if code == "000" else 3)
        ax.plot(
            bpps,
            psnrs,
            linestyle=ls,
            marker=mk,
            color=col,
            linewidth=lw,
            markersize=6.2 if code == "111" else 4.8,
            label=lbl,
            zorder=z,
        )

        if code == "000":
            for r, p_plot in zip(res_list, psnrs):
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(6, -12),
                    ha="center",
                    fontsize=7.2,
                    color=col,
                )
        elif code == "111":
            for r, p_plot in zip(res_list, psnrs):
                ax.annotate(
                    f"Q{r.quality}",
                    (r.bpp, p_plot),
                    textcoords="offset points",
                    xytext=(-6, 8),
                    ha="center",
                    fontsize=7.4,
                    fontweight="bold",
                    color=col,
                )

    b_lo, b_hi = min(all_bpps), max(all_bpps)
    p_lo, p_hi = min(all_psnrs), max(all_psnrs)
    b_pad = max(0.04, (b_hi - b_lo) * 0.09)
    p_pad = max(0.5, (p_hi - p_lo) * 0.14)
    ax.set_xlim(max(0.0, b_lo - b_pad), b_hi + b_pad)
    ax.set_ylim(p_lo - p_pad, p_hi + p_pad)

    ax.set_xlabel("Bitrate (bits per piksel — venstre er bedre)", fontsize=8.8)
    ax.set_ylabel("PSNR (dB — opp er bedre)", fontsize=8.8)
    ax.set_title("Rate-Distortion-kurver for alle 8 forbedringskombinasjoner (Kvadtre + Intra)", fontsize=9.8, pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, leg_labels = ax.get_legend_handles_labels()
    leg = ax_leg.legend(
        handles,
        leg_labels,
        loc="center left",
        frameon=True,
        framealpha=0.96,
        edgecolor="#cbd5e1",
        fontsize=8.0,
        title="Kombinasjon (BD-Rate vs. Base)",
        title_fontsize=8.5,
    )
    leg.get_title().set_fontweight("bold")
    ax_leg.text(
        0.02,
        0.06,
        "Stiplet linje = Huffman\nHeltrukken linje = CABAC",
        transform=ax_leg.transAxes,
        fontsize=7.7,
        color="#475569",
    )
    return fig


# ---------------------------------------------------------------------------
# Figur 3: 2x2x2 Faktoriell matrise + Enkeltvis vs. Kombinert synergi
# ---------------------------------------------------------------------------
def build_synergy_matrix_fig(
    combo_results: dict[str, CompressionResult],
    bd_rates: dict[str, float],
    bd_psnrs: dict[str, float] | None = None,
) -> Figure:
    """
    Figur 3: Faktoriell 2×2×2-matrise (CCLM × RDOQ × CABAC) + individuell vs. kombinert
    synergi-analyse over alle 8 kombinasjoner.
    """
    fig = Figure(figsize=(13.0, 5.6), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.12, 1.0], width_ratios=[1.0, 1.0, 1.38])
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_huff = fig.add_subplot(gs[1, 0])
    ax_cab = fig.add_subplot(gs[1, 1])
    ax_syn = fig.add_subplot(gs[1, 2])

    base = combo_results["000"]
    ax_title.text(
        0.5,
        0.55,
        f"2×2×2 Faktoriell kombinasjonsanalyse og synergi (Kvadtre {base.min_block_size}–{base.max_block_size} + Intra, Q={base.quality})",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#0f172a",
    )

    # Bygg 2x2 matriser for CABAC=0 (Huffman) og CABAC=1 (CABAC): rader=RDOQ (0,1), kol=CCLM (0,1)
    all_gains = [max(0.0, -float(bd_rates.get(c, 0.0))) for c, *_ in IMPROVEMENT_COMBOS]
    vmax = max(10.0, max(all_gains) * 1.08)

    for ax, cab_flag, panel_title in (
        (ax_huff, 0, "Entropi: Huffman (CABAC AV)"),
        (ax_cab, 1, "Entropi: CABAC (CABAC PÅ)"),
    ):
        grid = np.zeros((2, 2), dtype=np.float64)
        for rdoq_f in (0, 1):
            for cclm_f in (0, 1):
                code = f"{cclm_f}{rdoq_f}{cab_flag}"
                bdr = 0.0 if code == "000" else float(bd_rates.get(code, 0.0))
                grid[rdoq_f, cclm_f] = -bdr  # positiv = forbedring (%)

        ax.imshow(grid, cmap="YlGn", vmin=0.0, vmax=vmax, aspect="equal")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CCLM AV", "CCLM PÅ"], fontsize=8.8, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["RDOQ AV", "RDOQ PÅ"], fontsize=8.8, fontweight="bold")
        ax.set_title(panel_title, fontsize=9.4, fontweight="bold", pad=8)

        for rdoq_f in (0, 1):
            for cclm_f in (0, 1):
                code = f"{cclm_f}{rdoq_f}{cab_flag}"
                res = combo_results[code]
                bdr = 0.0 if code == "000" else float(bd_rates.get(code, 0.0))
                g = -bdr
                txt_col = "white" if g > vmax * 0.56 else "#0f172a"
                sav50 = (res.total_bytes / max(1, base.total_bytes) - 1.0) * 100.0
                cell_txt = (
                    f"[{code}] {COMBO_SHORT_LABELS[code].replace(' (CCLM+RDOQ+CABAC)', '')}\n"
                    f"BD-Rate: {bdr:+.1f}%\n"
                    f"{res.total_bytes:,} B ({sav50:+.1f}%)\n"
                    f"{res.psnr_db:.2f} dB"
                )
                ax.text(
                    cclm_f,
                    rdoq_f,
                    cell_txt,
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold" if code in ("000", "111") else "normal",
                    color=txt_col,
                )

        # Hvite rutenettlinjer mellom celler
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    # --- Høyre panel: Enkeltvis, parvis og samlet BD-Rate + uavhengighetsmodell ---
    order = ["100", "010", "001", "110", "011", "101", "111"]
    short_x = ["CCLM", "RDOQ", "CABAC", "CCLM+\nRDOQ", "RDOQ+\nCABAC", "CCLM+\nCABAC", "ALLE 3"]
    vals = [-float(bd_rates.get(c, 0.0)) for c in order]
    cols = [COMBO_STYLES[c][0] for c in order]

    x = np.arange(len(order))
    bars = ax_syn.bar(x, vals, width=0.62, color=cols, edgecolor="#1e293b", linewidth=0.7, alpha=0.93)

    # Teoretisk multiplikativ forventning dersom de 3 forbedringene var 100 % uavhengige:
    r_cclm = float(bd_rates.get("100", 0.0)) / 100.0
    r_rdoq = float(bd_rates.get("010", 0.0)) / 100.0
    r_cab = float(bd_rates.get("001", 0.0)) / 100.0
    exp_indep = (1.0 - (1.0 + r_cclm) * (1.0 + r_rdoq) * (1.0 + r_cab)) * 100.0
    ax_syn.axhline(
        exp_indep,
        color="#334155",
        linestyle="--",
        linewidth=1.2,
        label=f"Uavhengig produkt ({exp_indep:.1f}%)",
    )

    # Skillelinjer mellom 1, 2 og 3 aktive forbedringer
    ax_syn.axvline(2.5, color="#cbd5e1", linestyle=":", linewidth=1.2)
    ax_syn.axvline(5.5, color="#cbd5e1", linestyle=":", linewidth=1.2)

    y_hi = max(max(vals), exp_indep, 10.0) * 1.24
    ax_syn.set_ylim(0.0, y_hi)
    ax_syn.text(1.0, y_hi * 0.94, "1 forbedring", ha="center", va="top", fontsize=7.8, color="#475569", fontweight="bold")
    ax_syn.text(4.0, y_hi * 0.94, "2 forbedringer", ha="center", va="top", fontsize=7.8, color="#475569", fontweight="bold")
    ax_syn.text(6.0, y_hi * 0.94, "Alle 3", ha="center", va="top", fontsize=7.8, color="#14532d", fontweight="bold")

    for bar, v, c in zip(bars, vals, order):
        ax_syn.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(0.0, v) + y_hi * 0.018,
            f"-{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if c == "111" else "normal",
            color="#14532d" if c == "111" else "#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88),
            zorder=6,
        )

    ax_syn.set_xticks(x)
    ax_syn.set_xticklabels(short_x, fontsize=7.8)
    ax_syn.set_ylabel("BD-Rate reduksjon (% — høyere er bedre)", fontsize=8.5)
    ax_syn.set_title("Enkeltvis, parvis og samlet forbedring", fontsize=9.4, fontweight="bold", pad=8)
    ax_syn.grid(axis="y", linestyle="--", alpha=0.35)
    ax_syn.spines["top"].set_visible(False)
    ax_syn.spines["right"].set_visible(False)
    ax_syn.legend(loc="upper left", bbox_to_anchor=(0.0, 0.87), fontsize=7.5, frameon=True, framealpha=0.92)
    return fig


# ---------------------------------------------------------------------------
# Figur 4: Visuell sammenligning — Base (QT+Intra) vs. Beste (Alle 3)
# ---------------------------------------------------------------------------
def _draw_quadtree_overlay(ax, img_rec: np.ndarray, block_list: list[tuple[int, int, int, int]], h: int, w: int):
    """Tegner hele kvadtre-rutenettet i én batch med LineCollection."""
    ax.imshow(img_rec)
    segs_by_size: dict[int, list] = {s: [] for s in ALL_BLOCK_SIZES}
    for lr, lc, lsz, _ in block_list:
        if lr >= h or lc >= w:
            continue
        x0 = lc - 0.5
        y0 = lr - 0.5
        x1 = x0 + min(lsz, w - lc)
        y1 = y0 + min(lsz, h - lr)
        segs = segs_by_size[lsz]
        segs.append(((x0, y0), (x1, y0)))
        segs.append(((x1, y0), (x1, y1)))
        segs.append(((x1, y1), (x0, y1)))
        segs.append(((x0, y1), (x0, y0)))

    for s in ALL_BLOCK_SIZES:
        segs = segs_by_size[s]
        if segs:
            lc_obj = LineCollection(
                segs,
                colors=SIZE_COLORS[s],
                linewidths=0.80 if s >= 16 else 0.48,
                alpha=0.90,
            )
            ax.add_collection(lc_obj)

    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")


def build_visual_improvement_fig(
    original: np.ndarray,
    base_res: CompressionResult,
    best_res: CompressionResult,
    bd_rate_best: float | None = None,
) -> Figure:
    """
    Figur 4: Visuell sammenligning av beste grunnløsning (Kvadtre + Intra) vs.
    Kvadtre + Intra med alle 3 forbedringer (CCLM + RDOQ + CABAC).
    """
    fig = Figure(figsize=(12.2, 7.2), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.11])
    axes = np.empty((2, 3), dtype=object)
    for r in range(2):
        for c in range(3):
            axes[r, c] = fig.add_subplot(gs[r, c])
    ax_leg = fig.add_subplot(gs[2, :])
    ax_leg.axis("off")

    h, w = original.shape[:2]

    # Rad 1: Original | Base QT+Intra | Beste Alle 3
    axes[0, 0].imshow(original)
    axes[0, 0].set_title(f"Original ({w}×{h}, Q={base_res.quality})", fontsize=8.8, pad=4)
    axes[0, 0].axis("off")

    p_b = f"{base_res.psnr_db:.2f} dB" if np.isfinite(base_res.psnr_db) else "∞ dB"
    axes[0, 1].imshow(base_res.reconstructed)
    axes[0, 1].set_title(
        f"Base: Kvadtre + Intra [000]\n"
        f"{base_res.total_bytes:,} B | {base_res.bpp:.3f} bpp | {p_b}",
        fontsize=8.3,
        pad=4,
    )
    axes[0, 1].axis("off")

    d_bytes = (best_res.total_bytes / max(1, base_res.total_bytes) - 1.0) * 100.0
    p_best = f"{best_res.psnr_db:.2f} dB" if np.isfinite(best_res.psnr_db) else "∞ dB"
    bdr_txt = f" | BD-Rate {bd_rate_best:+.1f}%" if (bd_rate_best is not None and np.isfinite(bd_rate_best)) else ""
    axes[0, 2].imshow(best_res.reconstructed)
    axes[0, 2].set_title(
        f"Beste: + CCLM + RDOQ + CABAC [111]\n"
        f"{best_res.total_bytes:,} B ({d_bytes:+.1f}%) | {p_best}{bdr_txt}",
        fontsize=8.2,
        fontweight="bold",
        color="#14532d",
        pad=4,
    )
    axes[0, 2].axis("off")

    # Rad 2, kol 1: Kvadtre-rutenett for Beste (111)
    _draw_quadtree_overlay(axes[1, 0], best_res.reconstructed, best_res.y_block_list, h, w)
    pi = best_res.y_size_area_pct
    axes[1, 0].set_title(
        f"Kvadtre-rutenett [111] ({len(best_res.y_block_list)} Y-bl.)\n"
        f"4:{pi[4]:.0f}%  8:{pi[8]:.0f}%  16:{pi[16]:.0f}%  32:{pi[32]:.0f}%",
        fontsize=8.0,
        pad=4,
    )

    # Rad 2, kol 2: Absolutt feilkart |Orig - Beste| (forsterket)
    err_base = np.abs(original.astype(np.float64) - base_res.reconstructed.astype(np.float64)).mean(axis=2)
    err_best = np.abs(original.astype(np.float64) - best_res.reconstructed.astype(np.float64)).mean(axis=2)
    vmax = max(8.0, float(np.percentile(err_base, 99)))
    im_e = axes[1, 1].imshow(err_best, cmap="inferno", vmin=0.0, vmax=vmax)
    axes[1, 1].set_title(
        f"Rekonstruksjonsfeil |Orig − Beste|\n"
        f"MAE: {float(err_best.mean()):.2f} (Base: {float(err_base.mean()):.2f}) | CCLM: {best_res.chroma_cclm_pct:.0f}% krom.",
        fontsize=8.0,
        pad=4,
    )
    axes[1, 1].axis("off")
    cbar_e = fig.colorbar(im_e, ax=axes[1, 1], fraction=0.052, pad=0.03, shrink=0.84)
    cbar_e.ax.tick_params(labelsize=7.2)

    # Rad 2, kol 3: Intra-moduskart (Y) for Beste (111)
    im_m = axes[1, 2].imshow(best_res.y_mode_map, cmap=MODE_CMAP, vmin=-0.5, vmax=7.5, interpolation="nearest")
    axes[1, 2].set_title("Intra-moduskart (Y, Beste 111)", fontsize=8.2, pad=4)
    axes[1, 2].axis("off")
    cbar_m = fig.colorbar(im_m, ax=axes[1, 2], ticks=range(8), fraction=0.055, pad=0.03, shrink=0.86)
    cbar_m.ax.set_yticklabels(
        [f"{MODE_SHORT[i]} {best_res.y_mode_area_pct[i]:.0f}%" for i in range(8)],
        fontsize=7.0,
    )

    size_handles = [
        Patch(facecolor="none", edgecolor=SIZE_COLORS[s], linewidth=1.6, label=f"Blokk {s}×{s}")
        for s in ALL_BLOCK_SIZES
    ]
    ax_leg.legend(handles=size_handles, loc="center", ncol=4, frameon=False, fontsize=8.3)
    return fig


# ---------------------------------------------------------------------------
# Figur 5: Flerscene-validering av alle 8 kombinasjoner (generalisering)
# ---------------------------------------------------------------------------
def build_multiscene_combinations_fig(
    scene_bd_rates: dict[str, dict[str, float]],
) -> Figure:
    """
    Figur 5: Generalisering av alle 8 forbedringskombinasjoner på tvers av flere ulike
    testscener (Syntetisk, Naturlig lys/tekstur, Fargerik/krominans, Grafikk/plott) + snitt.
    """
    scene_names = list(scene_bd_rates.keys())
    codes = [c for c, *_ in IMPROVEMENT_COMBOS if c != "000"]
    n_scenes = len(scene_names)
    n_combos = len(codes)

    fig = Figure(figsize=(12.6, 5.8), dpi=96, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.13, 1.0], width_ratios=[1.55, 1.0])
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis("off")
    ax_grp = fig.add_subplot(gs[1, 0])
    ax_avg = fig.add_subplot(gs[1, 1])

    ax_hdr.text(
        0.5,
        0.60,
        f"Generalisering på tvers av {n_scenes} ulike testscener — BD-Rate for alle forbedringskombinasjoner (vs. Base QT+Intra)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#0f172a",
    )

    # Venstre: Grupperte søyler per kombinasjon (én søyle per scene)
    scene_colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
    x = np.arange(n_combos, dtype=np.float64)
    bar_w = 0.78 / max(1, n_scenes)
    for si, sname in enumerate(scene_names):
        vals = [-float(scene_bd_rates[sname].get(c, 0.0)) for c in codes]
        offset = (si - (n_scenes - 1) / 2.0) * bar_w
        ax_grp.bar(
            x + offset,
            vals,
            width=bar_w * 0.92,
            color=scene_colors[si % len(scene_colors)],
            edgecolor="#1e293b",
            linewidth=0.45,
            label=sname,
        )

    short_labels = [
        COMBO_SHORT_LABELS[c].replace(" (CCLM+RDOQ+CABAC)", "").replace(" + ", "+\n")
        for c in codes
    ]
    ax_grp.set_xticks(x)
    ax_grp.set_xticklabels(short_labels, fontsize=7.9)
    ax_grp.set_ylabel("BD-Rate besparelse (% — høyere er bedre)", fontsize=8.6)
    ax_grp.set_title("Per testscene (Q = 15..90)", fontsize=9.4, fontweight="bold", pad=6)
    ax_grp.grid(axis="y", linestyle="--", alpha=0.35)
    ax_grp.spines["top"].set_visible(False)
    ax_grp.spines["right"].set_visible(False)
    ax_grp.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Høyre: Gjennomsnittlig BD-Rate (med min–maks spenn) over alle scener
    y_pos = np.arange(n_combos, dtype=np.float64)
    means, mins, maxs = [], [], []
    for c in codes:
        g_vals = [-float(scene_bd_rates[s].get(c, 0.0)) for s in scene_names]
        means.append(float(np.mean(g_vals)))
        mins.append(float(np.min(g_vals)))
        maxs.append(float(np.max(g_vals)))

    cols_c = [COMBO_STYLES[c][0] for c in codes]
    bars_avg = ax_avg.barh(y_pos, means, height=0.60, color=cols_c, edgecolor="#1e293b", linewidth=0.65, alpha=0.93)
    xerr_lo = [m - lo for m, lo in zip(means, mins)]
    xerr_hi = [hi - m for m, hi in zip(means, maxs)]
    ax_avg.errorbar(
        means,
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="none",
        ecolor="#0f172a",
        elinewidth=1.2,
        capsize=3.2,
        zorder=5,
    )

    m_max = max(max(maxs), 10.0)
    ax_avg.set_xlim(0.0, m_max * 1.38)
    ax_avg.set_yticks(y_pos)
    ax_avg.set_yticklabels(
        [COMBO_SHORT_LABELS[c].replace(" (CCLM+RDOQ+CABAC)", "") for c in codes],
        fontsize=8.2,
    )
    ax_avg.invert_yaxis()
    ax_avg.set_xlabel("Gjennomsnittlig BD-Rate besparelse (%)", fontsize=8.5)
    ax_avg.set_title("Snitt (med min–maks spenn)", fontsize=9.4, fontweight="bold", pad=6)
    ax_avg.grid(axis="x", linestyle="--", alpha=0.35)
    ax_avg.spines["top"].set_visible(False)
    ax_avg.spines["right"].set_visible(False)

    for bar, m, hi, c in zip(bars_avg, means, maxs, codes):
        ax_avg.text(
            hi + m_max * 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"-{m:.1f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if c == "111" else "normal",
            color="#14532d" if c == "111" else "#0f172a",
        )

    return fig


def save_all_figures(figs: dict[str, Figure], out_dir: str) -> list[str]:
    """Lagre alle figurer som PNG-filer i valgt mappe."""
    saved = []
    for filename, fig in figs.items():
        path = os.path.join(out_dir, filename)
        fig.savefig(path, dpi=150)
        saved.append(path)
    return saved

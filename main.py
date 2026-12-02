import os

# Hindre OpenBLAS/MKL tråd-synkronisering på små matriser (gir 3–5x høyere fart)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time
import numpy as np

from codec import (
    IMPROVEMENT_COMBOS,
    compress_image,
    compute_bd_psnr,
    compute_bd_rate,
)
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import get_benchmark_suite, load_image
from visualize import (
    build_combinations_comparison_fig,
    build_combinations_rd_fig,
    build_multiscene_combinations_fig,
    build_synergy_matrix_fig,
    build_visual_improvement_fig,
    save_all_figures,
)

RD_QUALITIES = [15, 30, 50, 75, 90]


def print_combinations_table(
    combo_results: dict,
    bd_rates: dict[str, float],
    bd_psnrs: dict[str, float],
    baseline_8=None,
) -> None:
    base = combo_results["000"]
    header = (
        f"{'Kode':<5} | {'Kombinasjon (Kvadtre+Intra)':<26} | {'Bytes':>7} | {'BPP':>6} | "
        f"{'vs Base':>8} | {'PSNR':>7} | {'BD-Rate':>8} | {'BD-PSNR':>8} | {'CCLM%':>6} | {'OK'}"
    )
    print("\n" + header)
    print("-" * len(header))
    if baseline_8 is not None:
        sav_j8 = (baseline_8.total_bytes / max(1, base.total_bytes) - 1.0) * 100.0
        print(
            f"{'J8':<5} | {'Ref: Baseline JPEG 8×8':<26} | {baseline_8.total_bytes:>7,} | "
            f"{baseline_8.bpp:>6.3f} | {sav_j8:+7.2f}% | {baseline_8.psnr_db:>7.2f} | "
            f"{'—':>8} | {'—':>8} | {'—':>6} | {'OK' if baseline_8.roundtrip_verified else 'FEIL'}"
        )
        print("-" * len(header))

    for code, short, *_ in IMPROVEMENT_COMBOS:
        r = combo_results[code]
        chg = (r.total_bytes / max(1, base.total_bytes) - 1.0) * 100.0
        chg_str = "ref" if code == "000" else f"{chg:+7.2f}%"
        psnr_str = f"{r.psnr_db:>7.2f}" if np.isfinite(r.psnr_db) else f"{'inf':>7}"
        bdr = bd_rates.get(code, 0.0)
        bdp = bd_psnrs.get(code, 0.0)
        bdr_str = "ref" if code == "000" else (f"{bdr:+7.2f}%" if np.isfinite(bdr) else "n/a")
        bdp_str = "ref" if code == "000" else (f"{bdp:+7.2f}" if np.isfinite(bdp) else "n/a")
        ok_str = "OK" if r.roundtrip_verified else "FEIL"
        print(
            f"{code:<5} | {short:<26} | {r.total_bytes:>7,} | {r.bpp:>6.3f} | "
            f"{chg_str:>8} | {psnr_str} | {bdr_str:>8} | {bdp_str:>8} | {r.chroma_cclm_pct:>5.1f}% | {ok_str}"
        )


def evaluate_all_combinations(
    img: np.ndarray,
    quality: int,
    min_block_size: int = 4,
    max_block_size: int = 32,
    verify_at_q: bool = True,
):
    """Evaluerer alle 2^3 = 8 forbedringskombinasjoner på Kvadtre + Intra (inkl. full 5-punkts RD-kurve)."""
    combo_at_q = {}
    for code, _short, _full, use_cclm, use_rdoq, use_cabac in IMPROVEMENT_COMBOS:
        combo_at_q[code] = compress_image(
            img,
            quality=quality,
            min_block_size=min_block_size,
            max_block_size=max_block_size,
            use_prediction=True,
            use_cclm=use_cclm,
            use_rdoq=use_rdoq,
            use_cabac=use_cabac,
            verify_roundtrip=verify_at_q,
            need_maps=(code in ("000", "111")),
        )

    rd_by_combo = {}
    for code, _short, _full, use_cclm, use_rdoq, use_cabac in IMPROVEMENT_COMBOS:
        pts = []
        for q in RD_QUALITIES:
            if q == quality:
                pts.append(combo_at_q[code])
            else:
                pts.append(
                    compress_image(
                        img,
                        quality=q,
                        min_block_size=min_block_size,
                        max_block_size=max_block_size,
                        use_prediction=True,
                        use_cclm=use_cclm,
                        use_rdoq=use_rdoq,
                        use_cabac=use_cabac,
                        verify_roundtrip=False,
                        need_maps=False,
                    )
                )
        rd_by_combo[code] = pts

    base_rd = rd_by_combo["000"]
    bd_rates = {code: (0.0 if code == "000" else compute_bd_rate(base_rd, rd_by_combo[code])) for code, *_ in IMPROVEMENT_COMBOS}
    bd_psnrs = {code: (0.0 if code == "000" else compute_bd_psnr(base_rd, rd_by_combo[code])) for code, *_ in IMPROVEMENT_COMBOS}
    return combo_at_q, rd_by_combo, bd_rates, bd_psnrs


def run_cli(
    image_path: str | None,
    quality: int,
    min_block_size: int = 4,
    max_block_size: int = 32,
    max_size: int = 384,
    run_multiscene: bool = False,
) -> None:
    warmup_predictor_cache()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "syntetisk testbilde"
    print(
        f"Kjører alle 8 forbedringskombinasjoner på Kvadtre ({min_block_size}–{max_block_size}) + Intra "
        f"for {label} ({img.shape[1]}x{img.shape[0]}) ved Q={quality} ..."
    )

    t0 = time.perf_counter()
    baseline_8 = compress_image(img, quality, 8, 8, use_prediction=False, verify_roundtrip=True, need_maps=False)
    baseline_8_rd = [
        baseline_8 if q == quality else compress_image(img, q, 8, 8, use_prediction=False, verify_roundtrip=False, need_maps=False)
        for q in RD_QUALITIES
    ]

    combo_at_q, rd_by_combo, bd_rates, bd_psnrs = evaluate_all_combinations(
        img, quality, min_block_size, max_block_size, verify_at_q=True
    )

    print_combinations_table(combo_at_q, bd_rates, bd_psnrs, baseline_8=baseline_8)

    all_ok = all(r.roundtrip_verified for r in combo_at_q.values()) and baseline_8.roundtrip_verified
    print(f"\nBit-eksakt rundtur verifisert: {'ALLE OK (9/9)' if all_ok else 'FEIL!'}")

    figs = {
        "fig1_combinations_comparison.png": build_combinations_comparison_fig(
            combo_at_q, bd_rates, bd_psnrs, baseline_8=baseline_8
        ),
        "fig2_combinations_rd_curve.png": build_combinations_rd_fig(
            rd_by_combo, bd_rates, baseline_8_rd=None
        ),
        "fig3_improvement_synergy.png": build_synergy_matrix_fig(
            combo_at_q, bd_rates, bd_psnrs
        ),
        "fig4_visual_best_vs_base.png": build_visual_improvement_fig(
            img, combo_at_q["000"], combo_at_q["111"], bd_rate_best=bd_rates["111"]
        ),
    }

    if run_multiscene:
        print("\nKjører flerscene-validering på 4 ulike testbilder (alle 8 kombinasjoner × 5 Q) ...")
        suite = get_benchmark_suite(size=256)
        scene_bdrs: dict[str, dict[str, float]] = {}
        for sname, simg in suite.items():
            if image_path is None and sname == "Syntetisk" and img.shape == simg.shape:
                scene_bdrs[sname] = dict(bd_rates)
            else:
                _, _, sbdr, _ = evaluate_all_combinations(
                    simg, quality, min_block_size, max_block_size, verify_at_q=True
                )
                scene_bdrs[sname] = sbdr
            print(
                f"  {sname:<24}: CCLM={scene_bdrs[sname]['100']:+6.2f}% | "
                f"RDOQ={scene_bdrs[sname]['010']:+6.2f}% | "
                f"CABAC={scene_bdrs[sname]['001']:+6.2f}% | "
                f"Alle 3={scene_bdrs[sname]['111']:+6.2f}%"
            )

        print("\nGjennomsnittlig BD-Rate på tvers av alle 4 scener:")
        for code, short, *_ in IMPROVEMENT_COMBOS:
            mean_v = float(np.mean([scene_bdrs[s][code] for s in scene_bdrs]))
            print(f"  [{code}] {short:<26}: {mean_v:+7.2f}%")

        figs["fig5_multiscene_combinations.png"] = build_multiscene_combinations_fig(scene_bdrs)

    saved = save_all_figures(figs, out_dir)
    elapsed = time.perf_counter() - t0
    print(f"\nFerdig på {elapsed:.2f} s — lagret {len(saved)} PNG-diagrammer:")
    for f in saved:
        print(f"  - {os.path.basename(f)}")


def main():
    parser = argparse.ArgumentParser(
        description="Kvadtre (4x4..32x32) + Intra-JPEG med 3 kompresjonsforbedringer (CCLM, RDOQ, CABAC) — alle 8 kombinasjoner."
    )
    parser.add_argument("file", nargs="?", default=None, help="Valgfri bildefil direkte som posisjonelt argument.")
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde (valgfritt).")
    parser.add_argument("--quality", type=int, default=50, help="JPEG-kvalitet 1..100 (standard: 50).")
    parser.add_argument(
        "--min-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=4,
        help="Minste blokkstørrelse i kvadtre: 4, 8, 16 eller 32 (standard: 4).",
    )
    parser.add_argument(
        "--max-block",
        type=int,
        choices=ALL_BLOCK_SIZES,
        default=32,
        help="Største blokkstørrelse i kvadtre: 4, 8, 16 eller 32 (standard: 32).",
    )
    parser.add_argument("--max-size", type=int, default=384, help="Maks bredde/høyde i piksler (standard: 384).")
    parser.add_argument(
        "--multiscene",
        action="store_true",
        help="Kjør også 4-sceners generaliseringstest og lag fig5_multiscene_combinations.png.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Kjør uten GUI og lagre kun PNG-diagrammer + terminaltabell.",
    )
    args = parser.parse_args()
    img_arg = args.image or args.file
    mn, mx = min(args.min_block, args.max_block), max(args.min_block, args.max_block)

    if args.no_gui:
        run_cli(
            img_arg,
            args.quality,
            min_block_size=mn,
            max_block_size=mx,
            max_size=args.max_size,
            run_multiscene=args.multiscene,
        )
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality, min_block_size=mn, max_block_size=mx)


if __name__ == "__main__":
    main()

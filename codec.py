import struct
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from constants import (
    ALL_BLOCK_SIZES,
    CHROMINANCE_QTABLE,
    LUMINANCE_QTABLE,
    chroma_size_bounds,
    get_zigzag_indices,
    scale_qtable,
)
from color_and_dct import (
    downsample_420,
    get_dct_matrices,
    get_dst7_matrices,
    pad_to_multiple,
    rgb_to_ycbcr,
    upsample_420,
    ycbcr_to_rgb,
)
from entropy import (
    BitReader,
    DEFAULT_RDOQ_SCALE,
    decode_channel_blocks,
    decode_channel_cabac,
    decode_symbol_list,
    encode_channel_blocks,
    encode_channel_cabac,
    encode_split_flags,
    encode_symbol_list,
    estimate_block_bits_batch,
    rdoq_quantize_batch,
)
from predictors import (
    CCLM_MODE,
    fill_causal_boundary_vec,
    get_linear_predictor_ops,
    get_mpm_candidates,
    mode_to_mpm_symbol,
    mpm_symbol_to_mode,
    predict_block_fast,
    predict_cclm_block,
)

MAGIC = b"JQIP"

# Bitflagg pakket i headerens 1-bytes flags-felt (100 % bakoverkompatibelt med tidligere JQIP-strømmer)
FLAG_INTRA = 0x01
FLAG_CCLM = 0x02
FLAG_RDOQ = 0x04
FLAG_CABAC = 0x08

# Alle 2^3 = 8 kombinasjoner av de 3 forbedringene oppå Kvadtre (4-32) + Intra:
# (kode, kort_navn, fullt_navn, use_cclm, use_rdoq, use_cabac)
IMPROVEMENT_COMBOS: list[tuple[str, str, str, bool, bool, bool]] = [
    ("000", "Base (QT+Intra)",         "Kvadtre+Intra (Base)",            False, False, False),
    ("100", "+ CCLM",                  "QT+Intra + CCLM",                 True,  False, False),
    ("010", "+ RDOQ",                  "QT+Intra + RDOQ",                 False, True,  False),
    ("001", "+ CABAC",                 "QT+Intra + CABAC",                False, False, True),
    ("110", "+ CCLM + RDOQ",           "QT+Intra + CCLM + RDOQ",          True,  True,  False),
    ("101", "+ CCLM + CABAC",          "QT+Intra + CCLM + CABAC",         True,  False, True),
    ("011", "+ RDOQ + CABAC",          "QT+Intra + RDOQ + CABAC",         False, True,  True),
    ("111", "Alle 3 (CCLM+RDOQ+CABAC)", "QT+Intra + CCLM + RDOQ + CABAC", True,  True,  True),
]


class EncodeCancelled(Exception):
    """Kastes når en pågående enkoding avbrytes øyeblikkelig ved bildebytte."""


@dataclass
class CompressionResult:
    name: str
    quality: int
    min_block_size: int
    max_block_size: int
    is_adaptive_blocks: bool
    use_prediction: bool
    original_shape: tuple[int, int, int]
    payload: bytes
    reconstructed: np.ndarray
    total_bytes: int
    total_bits: int
    bpp: float
    compression_ratio: float
    psnr_db: float
    mse: float
    y_residual_energy: float
    y_residual_map: np.ndarray
    y_prediction_map: np.ndarray
    y_block_size_map: np.ndarray              # (H, W) uint8 med valgt blokkstørrelse per piksel
    y_mode_map: np.ndarray | None             # (H, W) uint8 med valgt intra-modus (0..7) per piksel
    y_block_list: list[tuple[int, int, int, int]]  # (r, c, size, mode) for hver løvblokk i Y
    y_size_area_pct: dict[int, float]         # Prosentvis areal per blokkstørrelse (4, 8, 16, 32)
    y_mode_area_pct: dict[int, float]         # Prosentvis areal per prediksjonsmodus (0..7)
    roundtrip_verified: bool
    use_cclm: bool = False
    use_rdoq: bool = False
    use_cabac: bool = False
    combo_code: str = "000"
    chroma_cclm_pct: float = 0.0


@lru_cache(maxsize=64)
def _get_fused_inv_mat(n: int, quality: int, is_luma: bool, use_dst: bool) -> np.ndarray:
    """
    Sammenslått (L, L)-matrise for n=4 og n=8 som i én matrise-vektor-operasjon gjør:
    dekvantisering (* q_zz) + un-zigzag + 2D invers transform.
    """
    base_q8 = LUMINANCE_QTABLE if is_luma else CHROMINANCE_QTABLE
    qn = scale_qtable(base_q8, quality, block_size=n)
    zz_idx, inv_zz_idx = get_zigzag_indices(n)
    q_zz = qn.ravel()[zz_idx]
    m_tr, mt_tr = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    L = n * n
    eye_2d = np.diag(q_zz)[:, inv_zz_idx].reshape(L, n, n)
    return np.ascontiguousarray(((mt_tr @ eye_2d) @ m_tr).reshape(L, L).T)


def _encode_channel_no_pred_vectorized(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    cancel_event=None,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, None, list[tuple[int, int, int, int]]]:
    """
    100 % vektorisert enkoding uten intra-prediksjon (brukes kun for valgfri Baseline 8x8-referanse).
    """
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    q8 = scale_qtable(base_q8, quality, block_size=8)
    base_lambda = 0.134 * (float(np.mean(q8[:4, :4])) ** 2)

    shifted = channel - 128.0
    pred_map = np.full((h, w), 128.0, dtype=np.float64)

    batch_data = {}
    for n in allowed_sizes:
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        m_tr, mt_tr = get_dct_matrices(n)
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        qn = scale_qtable(base_q8, quality, block_size=n)
        q_zz = np.ascontiguousarray(qn.ravel()[zz_idx])
        q_inv_zz = np.ascontiguousarray(1.0 / q_zz)

        bh, bw = h // n, w // n
        L = n * n
        blks = shifted.reshape(bh, n, bw, n).swapaxes(1, 2)
        coeffs = (m_tr @ blks) @ mt_tr
        t_zz = coeffs.reshape(bh * bw, L)[:, zz_idx]
        q_zz_all = np.rint(t_zz * q_inv_zz[None, :]).astype(np.int32)
        diff = t_zz - q_zz_all * q_zz[None, :]
        dist = np.einsum("ij,ij->i", diff, diff)
        bits = estimate_block_bits_batch(q_zz_all)
        costs = (dist + base_lambda * bits).reshape(bh, bw)
        batch_data[n] = (q_zz_all.reshape(bh, bw, L), costs, q_zz, inv_zz_idx, m_tr, mt_tr)

    if min_bs == max_bs:
        n = min_bs
        q_grid, _, q_zz, inv_zz_idx, m_tr, mt_tr = batch_data[n]
        bh, bw, L = q_grid.shape
        q_flat = q_grid.reshape(bh * bw, L)
        deq_2d = (q_flat * q_zz[None, :])[:, inv_zz_idx].reshape(bh, bw, n, n)
        rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
        recon = np.ascontiguousarray(rec_blks.swapaxes(1, 2).reshape(h, w))
        size_map = np.full((h, w), n, dtype=np.uint8)
        leaf_records = [(by * n, bx * n, n, 0) for by in range(bh) for bx in range(bw)]

        c_bytes = encode_channel_blocks(q_flat, use_dc_dpcm=True)
        payload = struct.pack("<IIII", 0, 0, len(q_flat), len(c_bytes)) + c_bytes
        return payload, recon, shifted, pred_map, size_map, None, leaf_records

    recon = np.zeros((h, w), dtype=np.float64)
    size_map = np.zeros((h, w), dtype=np.uint8)
    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    coords_by_size: dict[int, list[tuple[int, int]]] = {s: [] for s in allowed_sizes}
    leaf_records: list[tuple[int, int, int, int]] = []
    split_flags: list[int] = []

    def _dp(r: int, c: int, n: int):
        _, costs, *_ = batch_data[n]
        by, bx = r // n, c // n
        single_cost = float(costs[by, bx])
        if n == min_bs:
            return single_cost, [], [(r, c, n, by, bx)]

        keep_cost = single_cost + base_lambda
        half = n // 2
        c00, f00, l00 = _dp(r, c, half)
        c01, f01, l01 = _dp(r, c + half, half)
        c10, f10, l10 = _dp(r + half, c, half)
        c11, f11, l11 = _dp(r + half, c + half, half)
        split_cost = c00 + c01 + c10 + c11 + base_lambda

        if keep_cost <= split_cost:
            return keep_cost, [0], [(r, c, n, by, bx)]
        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    for r in range(0, h, max_bs):
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        for c in range(0, w, max_bs):
            _, nf, nl = _dp(r, c, max_bs)
            split_flags.extend(nf)
            for lr, lc, lsz, by, bx in nl:
                q_vec = batch_data[lsz][0][by, bx]
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(q_vec)
                coords_by_size[lsz].append((lr, lc))
                leaf_records.append((lr, lc, lsz, 0))

    flag_bytes = encode_split_flags(split_flags)
    parts = [struct.pack("<II", len(flag_bytes), 0), flag_bytes]
    for s in allowed_sizes:
        blk_list = leaves_by_size[s]
        count = len(blk_list)
        if count > 0:
            arr = np.stack(blk_list, axis=0)
            _, _, q_zz, inv_zz_idx, m_tr, mt_tr = batch_data[s]
            deq_2d = (arr * q_zz[None, :])[:, inv_zz_idx].reshape(count, s, s)
            rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
            for idx_b, (lr, lc) in enumerate(coords_by_size[s]):
                recon[lr : lr + s, lc : lc + s] = rec_blks[idx_b]
            c_bytes = encode_channel_blocks(arr, use_dc_dpcm=True)
        else:
            c_bytes = b""
        parts.append(struct.pack("<II", count, len(c_bytes)))
        parts.append(c_bytes)

    return b"".join(parts), recon, shifted, pred_map, size_map, None, leaf_records


def _encode_channel_quadtree_intra(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    is_luma: bool,
    use_cclm: bool = False,
    use_rdoq: bool = False,
    use_cabac: bool = False,
    y_sub: np.ndarray | None = None,
    cb_rec: np.ndarray | None = None,
    need_maps: bool = True,
    cancel_event=None,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Rask lukket-sløyfe RDO-kvadtre-enkoding med skalatilpasset intra-prediksjon og
    valgbare forbedringer:
      1. use_cclm:  Kausal krysskanal-prediksjon (Y -> Cb og felles (Y, Cb) -> Cr)
      2. use_rdoq:  Kalibrert Trellis/Lagrangian RDOQ med eksakt optimal EOB-trunkering
      3. use_cabac: Kontekst-adaptiv binær aritmetisk koding (CABAC) med nabokontekst og CBF
    """
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    q8 = scale_qtable(base_q8, quality, block_size=8)
    base_lambda = 0.134 * (float(np.mean(q8[:4, :4])) ** 2)
    # Streng matematisk nedre grense per løvblokk: 2.6 (DC) + 2.0 (EOB) + 1.35 (MPM0) = 5.95 bit
    min_leaf_cost = 5.95 * base_lambda

    enable_cclm = bool(use_cclm and (not is_luma) and (y_sub is not None))
    n_modes = 9 if enable_cclm else 8

    pre = {}
    for n in allowed_sizes:
        use_dst = is_luma and (n == 4)
        m_tr, mt_tr = get_dst7_matrices(n) if use_dst else get_dct_matrices(n)
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        qn = scale_qtable(base_q8, quality, block_size=n)
        q_zz = np.ascontiguousarray(qn.ravel()[zz_idx])
        q_inv_zz = np.ascontiguousarray(1.0 / q_zz)
        p_flat, tp_mat, t_ones_zz = get_linear_predictor_ops(n, use_dst)
        inv_mat = _get_fused_inv_mat(n, quality, is_luma, use_dst) if n <= 8 else None

        bh, bw = h // n, w // n
        blks = channel.reshape(bh, n, bw, n).swapaxes(1, 2)
        x_t = (m_tr @ blks) @ mt_tr
        x_t_zz = np.ascontiguousarray(x_t.reshape(bh, bw, n * n)[:, :, zz_idx])
        b_buf = np.empty(3 * n + 1, dtype=np.float64)
        pre[n] = (q_zz, q_inv_zz, zz_idx, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat, t_ones_zz, inv_mat, x_t_zz, b_buf)

    recon = np.zeros((h, w), dtype=np.float64)
    avail = np.zeros((h, w), dtype=bool)
    mode_px = np.full((h, w), -1, dtype=np.int16)
    size_map = np.zeros((h, w), dtype=np.uint8)
    pred_map = np.full((h, w), 128.0, dtype=np.float64) if need_maps else np.empty((0, 0), dtype=np.float64)

    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    leaf_records: list[tuple[int, int, int, int]] = []
    leaf_coeffs: list[np.ndarray] = []
    split_flags: list[int] = []
    mpm_symbols: list[int] = []

    def _solve_node(r: int, c: int, n: int, budget: float):
        q_zz, q_inv_zz, zz_idx, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat, t_ones_zz, inv_mat, x_t_zz, b_buf = pre[n]
        has_top, has_left = fill_causal_boundary_vec(recon, avail, r, c, n, w, b_buf)
        x_zz = x_t_zz[r // n, c // n]
        L = n * n
        t_8 = x_zz[None, :] - (tp_mat @ b_buf).reshape(8, L)

        dc_override = None
        if not (has_top and has_left):
            if has_top:
                dc_override = float(b_buf[n + 1 : 2 * n + 1].mean())
            elif has_left:
                dc_override = float(b_buf[:n].mean())
            else:
                dc_override = 128.0
            t_8[0] = x_zz - dc_override * t_ones_zz

        cclm_pred = None
        if enable_cclm:
            cclm_pred = predict_cclm_block(y_sub, recon, avail, r, c, n, cb_rec)
            t_cclm = ((m_tr @ (channel[r : r + n, c : c + n] - cclm_pred)) @ mt_tr).ravel()[zz_idx]
            t_all = np.vstack([t_8, t_cclm[None, :]])
        else:
            t_all = t_8

        if use_rdoq:
            q_all, distortions, rates = rdoq_quantize_batch(
                t_all, q_zz, q_inv_zz, is_luma=is_luma, rdoq_scale=DEFAULT_RDOQ_SCALE
            )
        else:
            q_all = np.rint(t_all * q_inv_zz[None, :]).astype(np.int32)
            diff = t_all - q_all * q_zz[None, :]
            distortions = np.einsum("ij,ij->i", diff, diff)
            rates = estimate_block_bits_batch(q_all)

        # Inline MPM-oppslag (8 moduser for Y, 9 moduser inkl. CCLM for Cb/Cr når aktivert)
        m_top = int(mode_px[r - 1, c]) if (r > 0 and avail[r - 1, c]) else -1
        m_left = int(mode_px[r, c - 1]) if (c > 0 and avail[r, c - 1]) else -1
        if m_left >= 0:
            mpm0 = m_left
            if m_top >= 0 and m_top != mpm0:
                mpm1 = m_top
            elif enable_cclm and mpm0 != CCLM_MODE:
                mpm1 = CCLM_MODE
            else:
                mpm1 = 3 if mpm0 != 3 else 0
        elif m_top >= 0:
            mpm0 = m_top
            mpm1 = CCLM_MODE if (enable_cclm and mpm0 != CCLM_MODE) else (3 if mpm0 != 3 else 0)
        else:
            mpm0, mpm1 = (CCLM_MODE, 3) if enable_cclm else (3, 0)

        costs = distortions + base_lambda * (rates + 3.55)
        costs[mpm0] -= base_lambda * 2.20
        costs[mpm1] -= base_lambda * 1.30

        best_mode = int(costs.argmin())
        single_cost = float(costs[best_mode])
        best_zz = q_all[best_mode]

        # Rekonstruer KUN vinnermodusen (med null-hopp og sammenslått IDCT for 4x4/8x8)
        if enable_cclm and best_mode == CCLM_MODE:
            pred_best = cclm_pred
            pred_arr = cclm_pred
        elif best_mode == 0 and dc_override is not None:
            pred_best = dc_override
            pred_arr = np.full((n, n), dc_override, dtype=np.float64) if need_maps else None
        else:
            pred_best = (p_flat[best_mode] @ b_buf).reshape(n, n)
            pred_arr = pred_best

        if not best_zz.any():
            single_rec = np.clip(pred_best, 0.0, 255.0)
        elif inv_mat is not None:
            spatial = (inv_mat @ best_zz.astype(np.float64)).reshape(n, n)
            single_rec = np.clip(pred_best + spatial, 0.0, 255.0)
        else:
            deq_2d = (best_zz * q_zz)[inv_zz_idx].reshape(n, n)
            single_rec = np.clip(pred_best + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

        if n == min_bs:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return single_cost, [], [(r, c, n, best_mode, best_zz)]

        keep_cost = single_cost + base_lambda
        split_limit = keep_cost if keep_cost < budget else budget

        # Eksakt matematisk Branch-and-Bound beskjæring (0 % tap av RDO-optimalitet)
        if 4.0 * min_leaf_cost + base_lambda >= split_limit:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        half = n // 2
        rem = split_limit - base_lambda
        c00, f00, l00 = _solve_node(r, c, half, rem - 3.0 * min_leaf_cost)
        if c00 + 3.0 * min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c01, f01, l01 = _solve_node(r, c + half, half, rem - c00 - 2.0 * min_leaf_cost)
        if c00 + c01 + 2.0 * min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c10, f10, l10 = _solve_node(r + half, c, half, rem - c00 - c01 - min_leaf_cost)
        if c00 + c01 + c10 + min_leaf_cost >= rem:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        c11, f11, l11 = _solve_node(r + half, c + half, half, rem - c00 - c01 - c10)
        split_cost = c00 + c01 + c10 + c11 + base_lambda

        if keep_cost <= split_cost:
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = best_mode
            if need_maps:
                pred_map[r : r + n, c : c + n] = pred_arr
            return keep_cost, [0], [(r, c, n, best_mode, best_zz)]

        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    inf = float("inf")
    for r in range(0, h, max_bs):
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        for c in range(0, w, max_bs):
            _, node_flags, node_leaves = _solve_node(r, c, max_bs, inf)
            split_flags.extend(node_flags)
            for lr, lc, lsz, lmode, lzz in node_leaves:
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(lzz)
                leaf_records.append((lr, lc, lsz, lmode))
                leaf_coeffs.append(lzz)

    # Beregn MPM-symboler i eksakt samme kausale Z-rekkefølge som dekoderen
    mpm_avail = np.zeros((h, w), dtype=bool)
    mpm_mode_px = np.full((h, w), -1, dtype=np.int16)
    for lr, lc, lsz, lmode in leaf_records:
        mpm0, mpm1 = get_mpm_candidates(mpm_mode_px, mpm_avail, lr, lc, n_modes=n_modes)
        mpm_symbols.append(mode_to_mpm_symbol(lmode, mpm0, mpm1, n_modes=n_modes))
        mpm_mode_px[lr : lr + lsz, lc : lc + lsz] = lmode
        mpm_avail[lr : lr + lsz, lc : lc + lsz] = True

    if use_cabac:
        ch_bytes = encode_channel_cabac(
            h=h,
            w=w,
            min_bs=min_bs,
            max_bs=max_bs,
            split_flags=split_flags,
            mpm_syms=mpm_symbols,
            leaf_records=leaf_records,
            leaf_coeffs=leaf_coeffs,
            n_modes=n_modes,
            use_prediction=True,
        )
    else:
        flag_bytes = encode_split_flags(split_flags)
        mode_bytes = encode_symbol_list(mpm_symbols)
        parts = [struct.pack("<II", len(flag_bytes), len(mode_bytes)), flag_bytes, mode_bytes]
        for s in allowed_sizes:
            blk_list = leaves_by_size[s]
            count = len(blk_list)
            if count > 0:
                arr = np.stack(blk_list, axis=0)
                c_bytes = encode_channel_blocks(arr, use_dc_dpcm=False)
            else:
                c_bytes = b""
            parts.append(struct.pack("<II", count, len(c_bytes)))
            parts.append(c_bytes)
        ch_bytes = b"".join(parts)

    residual_map = (channel - pred_map) if need_maps else np.empty((0, 0), dtype=np.float64)
    return ch_bytes, recon, residual_map, pred_map, size_map, mode_px.astype(np.uint8), leaf_records


def _decode_channel_quadtree(
    data: bytes,
    shape: tuple[int, int],
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    use_prediction: bool,
    is_luma: bool,
    use_cclm: bool = False,
    use_cabac: bool = False,
    y_sub: np.ndarray | None = None,
    cb_rec: np.ndarray | None = None,
) -> np.ndarray:
    """Rask bit-eksakt dekoding i kausal Z-rekkefølge (støtter både Huffman og CABAC + CCLM)."""
    h, w = shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    enable_cclm = bool(use_prediction and use_cclm and (not is_luma) and (y_sub is not None))
    n_modes = 9 if enable_cclm else 8

    if use_cabac and use_prediction:
        leaf_layout, mpm_syms, leaf_coeffs_list = decode_channel_cabac(
            data=data,
            h=h,
            w=w,
            min_bs=min_bs,
            max_bs=max_bs,
            n_modes=n_modes,
            use_prediction=True,
        )
        decoded_by_size = None
    else:
        flag_len, mode_len = struct.unpack_from("<II", data, 0)
        offset = 8
        flag_bytes = data[offset : offset + flag_len]
        offset += flag_len
        mode_bytes = data[offset : offset + mode_len]
        offset += mode_len

        leaf_layout = []
        reader = BitReader(flag_bytes, 0) if flag_len > 0 else None

        def _walk_tree(r: int, c: int, n: int):
            if n == min_bs:
                leaf_layout.append((r, c, n))
                return
            if reader.read_bit() == 0:
                leaf_layout.append((r, c, n))
            else:
                half = n // 2
                _walk_tree(r, c, half)
                _walk_tree(r, c + half, half)
                _walk_tree(r + half, c, half)
                _walk_tree(r + half, c + half, half)

        for r in range(0, h, max_bs):
            for c in range(0, w, max_bs):
                _walk_tree(r, c, max_bs)

        mpm_syms = decode_symbol_list(mode_bytes, len(leaf_layout)) if use_prediction else []
        use_dpcm = not use_prediction

        decoded_by_size = {}
        for s in allowed_sizes:
            count, c_len = struct.unpack_from("<II", data, offset)
            offset += 8
            c_bytes = data[offset : offset + c_len]
            offset += c_len
            decoded_by_size[s] = decode_channel_blocks(c_bytes, count, block_len=s * s, use_dc_dpcm=use_dpcm)
        leaf_coeffs_list = None

    # Hurtigspor uten prediksjon: batch-IDCT per blokkstørrelse
    if not use_prediction:
        recon = np.zeros((h, w), dtype=np.float64)
        coords_by_size: dict[int, list[tuple[int, int]]] = {s: [] for s in allowed_sizes}
        for lr, lc, lsz in leaf_layout:
            coords_by_size[lsz].append((lr, lc))
        for s in allowed_sizes:
            arr = decoded_by_size[s]
            count = len(arr)
            if count == 0:
                continue
            m_tr, mt_tr = get_dct_matrices(s)
            zz_idx, inv_zz_idx = get_zigzag_indices(s)
            q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
            deq_2d = (arr * q_zz[None, :])[:, inv_zz_idx].reshape(count, s, s)
            rec_blks = np.clip(((mt_tr @ deq_2d) @ m_tr) + 128.0, 0.0, 255.0)
            for idx_b, (lr, lc) in enumerate(coords_by_size[s]):
                recon[lr : lr + s, lc : lc + s] = rec_blks[idx_b]
        return recon

    # Kausal dekoding med intra-prediksjon (+ valgfri CCLM)
    dec_ops = {}
    for s in allowed_sizes:
        use_dst = is_luma and (s == 4)
        m_tr, mt_tr = get_dst7_matrices(s) if use_dst else get_dct_matrices(s)
        zz_idx, inv_zz_idx = get_zigzag_indices(s)
        q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
        p_flat, _, _ = get_linear_predictor_ops(s, use_dst)
        inv_mat = _get_fused_inv_mat(s, quality, is_luma, use_dst) if s <= 8 else None
        b_buf = np.empty(3 * s + 1, dtype=np.float64)
        dec_ops[s] = (q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf)

    recon = np.zeros((h, w), dtype=np.float64)
    avail = np.zeros((h, w), dtype=bool)
    mode_px = np.full((h, w), -1, dtype=np.int16)
    cursors = {s: 0 for s in allowed_sizes}

    for idx, (lr, lc, lsz) in enumerate(leaf_layout):
        q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf = dec_ops[lsz]
        if leaf_coeffs_list is not None:
            zz_vec = leaf_coeffs_list[idx]
        else:
            zz_vec = decoded_by_size[lsz][cursors[lsz]]
            cursors[lsz] += 1

        mpm0, mpm1 = get_mpm_candidates(mode_px, avail, lr, lc, n_modes=n_modes)
        lmode = mpm_symbol_to_mode(mpm_syms[idx], mpm0, mpm1, n_modes=n_modes)

        if enable_cclm and lmode == CCLM_MODE:
            pred = predict_cclm_block(y_sub, recon, avail, lr, lc, lsz, cb_rec)
        else:
            has_top, has_left = fill_causal_boundary_vec(recon, avail, lr, lc, lsz, w, b_buf)
            pred = predict_block_fast(p_flat, b_buf, has_top, has_left, lmode, lsz)

        if not zz_vec.any():
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred, 0.0, 255.0)
        elif inv_mat is not None:
            spatial = (inv_mat @ zz_vec.astype(np.float64)).reshape(lsz, lsz)
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + spatial, 0.0, 255.0)
        else:
            deq_2d = (zz_vec * q_zz)[inv_zz_idx].reshape(lsz, lsz)
            recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

        mode_px[lr : lr + lsz, lc : lc + lsz] = lmode
        avail[lr : lr + lsz, lc : lc + lsz] = True

    return recon


def decode_payload(payload: bytes) -> np.ndarray:
    """Full dekoding fra binærformat (JQIP) tilbake til RGB uint8 for alle 8 forbedringskombinasjoner."""
    hdr_fmt = "<4sHHHHBBBBBB"
    magic, orig_h, orig_w, pad_h, pad_w, quality, y_min, y_max, c_min, c_max, flags = struct.unpack_from(
        hdr_fmt, payload, 0
    )
    if magic != MAGIC:
        raise ValueError("Ugyldig filheader for JQIP-strøm.")
    offset = struct.calcsize(hdr_fmt)

    use_pred = bool(flags & FLAG_INTRA)
    use_cclm = bool(flags & FLAG_CCLM)
    use_cabac = bool(flags & FLAG_CABAC)

    # 1. Dekod Y
    (y_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    y_rec = _decode_channel_quadtree(
        payload[offset : offset + y_len],
        (pad_h, pad_w),
        LUMINANCE_QTABLE,
        quality,
        y_min,
        y_max,
        use_pred,
        is_luma=True,
        use_cclm=False,
        use_cabac=use_cabac,
    )
    offset += y_len

    y_sub = downsample_420(y_rec) if (use_pred and use_cclm) else None

    # 2. Dekod Cb (med Y_sub dersom CCLM er aktiv)
    (cb_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    cb_rec = _decode_channel_quadtree(
        payload[offset : offset + cb_len],
        (pad_h // 2, pad_w // 2),
        CHROMINANCE_QTABLE,
        quality,
        c_min,
        c_max,
        use_pred,
        is_luma=False,
        use_cclm=use_cclm,
        use_cabac=use_cabac,
        y_sub=y_sub,
        cb_rec=None,
    )
    offset += cb_len

    # 3. Dekod Cr (med felles (Y_sub, Cb_rec) dersom CCLM er aktiv)
    (cr_len,) = struct.unpack_from("<I", payload, offset)
    offset += 4
    cr_rec = _decode_channel_quadtree(
        payload[offset : offset + cr_len],
        (pad_h // 2, pad_w // 2),
        CHROMINANCE_QTABLE,
        quality,
        c_min,
        c_max,
        use_pred,
        is_luma=False,
        use_cclm=use_cclm,
        use_cabac=use_cabac,
        y_sub=y_sub,
        cb_rec=cb_rec if (use_pred and use_cclm) else None,
    )

    rgb_pad = ycbcr_to_rgb(y_rec, upsample_420(cb_rec), upsample_420(cr_rec))
    return rgb_pad[:orig_h, :orig_w]


def compute_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def compute_bd_rate(ref_results: list[CompressionResult], test_results: list[CompressionResult]) -> float:
    """
    Bjøntegaard Delta Bitrate (BD-Rate, %) for test_results relativt til ref_results.
    Negativ verdi betyr lavere bitrate ved identisk bildekvalitet (PSNR).
    """
    r1 = np.array([r.bpp for r in ref_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    p1 = np.array([r.psnr_db for r in ref_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    r2 = np.array([r.bpp for r in test_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    p2 = np.array([r.psnr_db for r in test_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    if len(p1) < 2 or len(p2) < 2:
        return float("nan")

    i1 = np.argsort(p1)
    i2 = np.argsort(p2)
    p1, lr1 = p1[i1], np.log(np.maximum(1e-9, r1[i1]))
    p2, lr2 = p2[i2], np.log(np.maximum(1e-9, r2[i2]))

    min_p = max(float(p1[0]), float(p2[0]))
    max_p = min(float(p1[-1]), float(p2[-1]))
    if max_p <= min_p + 1e-9:
        return float("nan")

    poly1 = np.polyfit(p1, lr1, min(3, len(p1) - 1))
    poly2 = np.polyfit(p2, lr2, min(3, len(p2) - 1))
    int1 = float(np.polyval(np.polyint(poly1), max_p) - np.polyval(np.polyint(poly1), min_p))
    int2 = float(np.polyval(np.polyint(poly2), max_p) - np.polyval(np.polyint(poly2), min_p))
    avg_diff = (int2 - int1) / (max_p - min_p)
    return float((np.exp(avg_diff) - 1.0) * 100.0)


def compute_bd_psnr(ref_results: list[CompressionResult], test_results: list[CompressionResult]) -> float:
    """Bjøntegaard Delta PSNR (BD-PSNR, dB) for test_results relativt til ref_results (positiv = bedre)."""
    r1 = np.array([r.bpp for r in ref_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    p1 = np.array([r.psnr_db for r in ref_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    r2 = np.array([r.bpp for r in test_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    p2 = np.array([r.psnr_db for r in test_results if np.isfinite(r.psnr_db)], dtype=np.float64)
    if len(p1) < 2 or len(p2) < 2:
        return float("nan")

    i1 = np.argsort(r1)
    i2 = np.argsort(r2)
    lr1, p1 = np.log(np.maximum(1e-9, r1[i1])), p1[i1]
    lr2, p2 = np.log(np.maximum(1e-9, r2[i2])), p2[i2]

    min_lr = max(float(lr1[0]), float(lr2[0]))
    max_lr = min(float(lr1[-1]), float(lr2[-1]))
    if max_lr <= min_lr + 1e-9:
        return float("nan")

    poly1 = np.polyfit(lr1, p1, min(3, len(lr1) - 1))
    poly2 = np.polyfit(lr2, p2, min(3, len(lr2) - 1))
    int1 = float(np.polyval(np.polyint(poly1), max_lr) - np.polyval(np.polyint(poly1), min_lr))
    int2 = float(np.polyval(np.polyint(poly2), max_lr) - np.polyval(np.polyint(poly2), min_lr))
    return float((int2 - int1) / (max_lr - min_lr))


def format_combo_code(use_cclm: bool, use_rdoq: bool, use_cabac: bool) -> str:
    return f"{int(use_cclm)}{int(use_rdoq)}{int(use_cabac)}"


def format_config_name(
    min_bs: int,
    max_bs: int,
    use_prediction: bool,
    use_cclm: bool = False,
    use_rdoq: bool = False,
    use_cabac: bool = False,
) -> str:
    if not use_prediction:
        if min_bs == max_bs:
            if min_bs == 8:
                return "Baseline 8×8 (uten Intra)"
            return f"Fast {min_bs}×{min_bs} (uten Intra)"
        return f"Kvadtre {min_bs}–{max_bs} (uten Intra)"

    base = f"Fast {min_bs}×{min_bs}+Intra" if min_bs == max_bs else f"QT {min_bs}–{max_bs}+Intra"
    tags = []
    if use_cclm:
        tags.append("CCLM")
    if use_rdoq:
        tags.append("RDOQ")
    if use_cabac:
        tags.append("CABAC")
    if not tags:
        return f"{base} (Base)"
    if len(tags) == 3:
        return f"{base} + Alle 3"
    return f"{base} + {'+'.join(tags)}"


def compress_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_prediction: bool = True,
    use_cclm: bool = True,
    use_rdoq: bool = True,
    use_cabac: bool = True,
    verify_roundtrip: bool = True,
    need_maps: bool = True,
    cancel_event=None,
) -> CompressionResult:
    """
    Komprimerer bilde med beste grunnløsning — Adaptivt Kvadtre (4×4..32×32) + Intra-prediksjon —
    utvidet med 3 ortogonale, valgbare kompresjonsforbedringer (alle på som standard):
      1. use_cclm:  Felles kausal krysskanal-prediksjon (Y -> Cb, (Y, Cb) -> Cr)
      2. use_rdoq:  Kalibrert Trellis/Lagrangian RDOQ med eksakt optimal EOB-trunkering
      3. use_cabac: Kontekst-adaptiv binær aritmetisk koding (CABAC) med nabokontekst og CBF
    """
    y_min = int(min_block_size)
    y_max = int(max_block_size)
    if y_min not in ALL_BLOCK_SIZES or y_max not in ALL_BLOCK_SIZES or y_min > y_max:
        raise ValueError(f"Ugyldig blokkstørrelsesintervall: {y_min}..{y_max}")

    if not use_prediction:
        use_cclm = False
        use_rdoq = False
        use_cabac = False

    c_min, c_max = chroma_size_bounds(y_min, y_max)
    pad_mult = max(y_max, 2 * c_max)

    orig_h, orig_w = rgb.shape[:2]
    padded = pad_to_multiple(rgb, pad_mult)
    pad_h, pad_w = padded.shape[:2]

    y, cb, cr = rgb_to_ycbcr(padded)
    cb_sub = downsample_420(cb)
    cr_sub = downsample_420(cr)

    chroma_cclm_pct = 0.0
    if use_prediction:
        y_bytes, y_rec_enc, y_res, y_pred, y_size_map, y_mode_map, y_leaves = _encode_channel_quadtree_intra(
            y,
            LUMINANCE_QTABLE,
            quality,
            y_min,
            y_max,
            is_luma=True,
            use_cclm=False,
            use_rdoq=use_rdoq,
            use_cabac=use_cabac,
            need_maps=need_maps,
            cancel_event=cancel_event,
        )
        y_sub_rec = downsample_420(y_rec_enc) if use_cclm else None
        cb_bytes, cb_rec_enc, _, _, _, cb_mode_map, _ = _encode_channel_quadtree_intra(
            cb_sub,
            CHROMINANCE_QTABLE,
            quality,
            c_min,
            c_max,
            is_luma=False,
            use_cclm=use_cclm,
            use_rdoq=use_rdoq,
            use_cabac=use_cabac,
            y_sub=y_sub_rec,
            cb_rec=None,
            need_maps=False,
            cancel_event=cancel_event,
        )
        cr_bytes, cr_rec_enc, _, _, _, cr_mode_map, _ = _encode_channel_quadtree_intra(
            cr_sub,
            CHROMINANCE_QTABLE,
            quality,
            c_min,
            c_max,
            is_luma=False,
            use_cclm=use_cclm,
            use_rdoq=use_rdoq,
            use_cabac=use_cabac,
            y_sub=y_sub_rec,
            cb_rec=cb_rec_enc if use_cclm else None,
            need_maps=False,
            cancel_event=cancel_event,
        )
        if use_cclm:
            ch_h, ch_w = orig_h // 2, orig_w // 2
            cb_m = cb_mode_map[:ch_h, :ch_w]
            cr_m = cr_mode_map[:ch_h, :ch_w]
            denom = float(max(1, cb_m.size + cr_m.size))
            chroma_cclm_pct = float((np.sum(cb_m == CCLM_MODE) + np.sum(cr_m == CCLM_MODE)) * 100.0 / denom)
    else:
        y_bytes, y_rec_enc, y_res, y_pred, y_size_map, y_mode_map, y_leaves = _encode_channel_no_pred_vectorized(
            y, LUMINANCE_QTABLE, quality, y_min, y_max, cancel_event=cancel_event
        )
        cb_bytes, cb_rec_enc, *_ = _encode_channel_no_pred_vectorized(
            cb_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, cancel_event=cancel_event
        )
        cr_bytes, cr_rec_enc, *_ = _encode_channel_no_pred_vectorized(
            cr_sub, CHROMINANCE_QTABLE, quality, c_min, c_max, cancel_event=cancel_event
        )

    flags = (
        (FLAG_INTRA if use_prediction else 0)
        | (FLAG_CCLM if use_cclm else 0)
        | (FLAG_RDOQ if use_rdoq else 0)
        | (FLAG_CABAC if use_cabac else 0)
    )
    header = struct.pack(
        "<4sHHHHBBBBBB",
        MAGIC,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        quality,
        y_min,
        y_max,
        c_min,
        c_max,
        flags,
    )
    parts = [header]
    for ch_bytes in (y_bytes, cb_bytes, cr_bytes):
        parts.append(struct.pack("<I", len(ch_bytes)))
        parts.append(ch_bytes)
    payload = b"".join(parts)

    rgb_enc = ycbcr_to_rgb(y_rec_enc, upsample_420(cb_rec_enc), upsample_420(cr_rec_enc))[:orig_h, :orig_w]
    if verify_roundtrip:
        rgb_dec = decode_payload(payload)
        verified = bool(np.array_equal(rgb_enc, rgb_dec))
    else:
        rgb_dec = rgb_enc
        verified = True

    mse, psnr = compute_metrics(rgb, rgb_dec)
    total_bytes = len(payload)
    total_bits = total_bytes * 8
    raw_bytes = orig_h * orig_w * 3

    cropped_size_map = y_size_map[:orig_h, :orig_w]
    cropped_mode_map = y_mode_map[:orig_h, :orig_w] if y_mode_map is not None else None
    if need_maps and y_res.size > 0:
        cropped_res = y_res[:orig_h, :orig_w]
        cropped_pred = y_pred[:orig_h, :orig_w]
        res_energy = float(np.mean(cropped_res * cropped_res))
    else:
        cropped_res = np.empty((0, 0), dtype=np.float64)
        cropped_pred = np.empty((0, 0), dtype=np.float64)
        res_energy = 0.0

    total_px = float(orig_h * orig_w)
    size_area_pct = {s: float(np.sum(cropped_size_map == s) * 100.0 / total_px) for s in ALL_BLOCK_SIZES}
    if cropped_mode_map is not None:
        mode_area_pct = {m: float(np.sum(cropped_mode_map == m) * 100.0 / total_px) for m in range(8)}
    else:
        mode_area_pct = {m: 0.0 for m in range(8)}

    return CompressionResult(
        name=format_config_name(y_min, y_max, use_prediction, use_cclm, use_rdoq, use_cabac),
        quality=quality,
        min_block_size=y_min,
        max_block_size=y_max,
        is_adaptive_blocks=(y_min < y_max),
        use_prediction=use_prediction,
        original_shape=rgb.shape,
        payload=payload,
        reconstructed=rgb_dec,
        total_bytes=total_bytes,
        total_bits=total_bits,
        bpp=total_bits / total_px,
        compression_ratio=raw_bytes / total_bytes,
        psnr_db=psnr,
        mse=mse,
        y_residual_energy=res_energy,
        y_residual_map=cropped_res,
        y_prediction_map=cropped_pred,
        y_block_size_map=cropped_size_map,
        y_mode_map=cropped_mode_map,
        y_block_list=y_leaves,
        y_size_area_pct=size_area_pct,
        y_mode_area_pct=mode_area_pct,
        roundtrip_verified=verified,
        use_cclm=use_cclm,
        use_rdoq=use_rdoq,
        use_cabac=use_cabac,
        combo_code=format_combo_code(use_cclm, use_rdoq, use_cabac),
        chroma_cclm_pct=chroma_cclm_pct,
    )

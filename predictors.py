from functools import lru_cache
import numpy as np

from color_and_dct import get_dct_matrices, get_dst7_matrices
from constants import get_zigzag_indices

MODE_NAMES = [
    "0: DC",
    "1: Horisontal",
    "2: Vertikal",
    "3: Planar",
    "4: Diag Ned-Høyre (135°)",
    "5: Diag Ned-Venstre (45°)",
    "6: Vertikal-Høyre (117°)",
    "7: Horisontal-Ned (153°)",
]

MODE_SHORT = ["DC", "H", "V", "Planar", "DDR", "DDL", "VR", "HD"]

MODE_NAMES_CHROMA = MODE_NAMES + ["8: CCLM (Krysskanal)"]
MODE_SHORT_CHROMA = MODE_SHORT + ["CCLM"]
CCLM_MODE = 8


@lru_cache(maxsize=16)
def _get_pred_tables(n: int) -> dict[str, np.ndarray]:
    """Forhåndsberegner koordinater, indekser og interpolasjonsvekter for n x n blokker."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    ddr_idx = (x - y + n).astype(np.int32)
    ddl_idx = (x + y + 1).astype(np.int32)

    denom = float(2 * n)
    planar_w_l = ((n - 1.0) - x) / denom
    planar_w_r = (x + 1.0) / denom
    planar_w_t = ((n - 1.0) - y) / denom
    planar_w_b = (y + 1.0) / denom

    vr_xtop = x - 0.5 * (y + 1.0)
    vr_use_top = vr_xtop >= -1.0
    vr_tpos = np.clip(vr_xtop + 1.0, 0.0, float(n))
    vr_tidx = np.minimum(np.floor(vr_tpos).astype(np.int32), n - 1)
    vr_tfrac = vr_tpos - vr_tidx
    vr_lpos = np.clip(y - 2.0 * (x + 1.0) + 1.0, 0.0, float(n))
    vr_lidx = np.minimum(np.floor(vr_lpos).astype(np.int32), n - 1)
    vr_lfrac = vr_lpos - vr_lidx

    hd_yleft = y - 0.5 * (x + 1.0)
    hd_use_left = hd_yleft >= -1.0
    hd_lpos = np.clip(hd_yleft + 1.0, 0.0, float(n))
    hd_lidx = np.minimum(np.floor(hd_lpos).astype(np.int32), n - 1)
    hd_lfrac = hd_lpos - hd_lidx
    hd_tpos = np.clip(x - 2.0 * (y + 1.0) + 1.0, 0.0, float(n))
    hd_tidx = np.minimum(np.floor(hd_tpos).astype(np.int32), n - 1)
    hd_tfrac = hd_tpos - hd_tidx

    return {
        "ddr_idx": ddr_idx,
        "ddr_m1": ddr_idx - 1,
        "ddr_p1": ddr_idx + 1,
        "ddl_idx": ddl_idx,
        "ddl_m1": ddl_idx - 1,
        "ddl_p1": ddl_idx + 1,
        "planar_w_l": planar_w_l,
        "planar_w_r": planar_w_r,
        "planar_w_t": planar_w_t,
        "planar_w_b": planar_w_b,
        "vr_use_top": vr_use_top,
        "vr_tidx": vr_tidx,
        "vr_tfrac": vr_tfrac,
        "vr_lidx": vr_lidx,
        "vr_lfrac": vr_lfrac,
        "hd_use_left": hd_use_left,
        "hd_lidx": hd_lidx,
        "hd_lfrac": hd_lfrac,
        "hd_tidx": hd_tidx,
        "hd_tfrac": hd_tfrac,
        "const_128": np.full(n, 128.0, dtype=np.float64),
    }


@lru_cache(maxsize=16)
def get_linear_predictor_ops(n: int, use_dst: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Forhåndsberegner eksakte lineære operatorer for alle 8 prediksjonsmoduser inkludert
    [1, 2, 1]/4 referanseglatting (n >= 16) og 2D-transform (DCT-II eller 4x4 DST-VII):
      - P_flat:    (8, n*n, 3*n+1) kartlegger kantvektor b -> romlig prediksjon
      - TP_mat:    (8*n*n, 3*n+1)  kartlegger kantvektor b -> zigzag-ordnet 2D-transform
      - t_ones_zz: (n*n,)          zigzag-ordnet 2D-transform av 1-blokk (for rand-DC)
    """
    blen = 3 * n + 1
    p_mat = np.zeros((8, n, n, blen), dtype=np.float64)
    tbl = _get_pred_tables(n)

    smooth = np.eye(blen, dtype=np.float64)
    if n >= 16:
        for i in range(1, blen - 1):
            smooth[i, i] = 0.50
            smooth[i, i - 1] = 0.25
            smooth[i, i + 1] = 0.25

    # Modus 0: DC (når både topp og venstre finnes)
    p_mat[0, :, :, 0:n] = 1.0 / (2.0 * n)
    p_mat[0, :, :, n + 1 : 2 * n + 1] = 1.0 / (2.0 * n)

    p_raw = np.zeros((7, n, n, blen), dtype=np.float64)

    # Modus 1: Horisontal
    for y in range(n):
        p_raw[0, y, :, n - 1 - y] = 1.0

    # Modus 2: Vertikal
    for x in range(n):
        p_raw[1, :, x, n + 1 + x] = 1.0

    # Modus 3: Planar
    wl, wr, wt, wb = tbl["planar_w_l"], tbl["planar_w_r"], tbl["planar_w_t"], tbl["planar_w_b"]
    for y in range(n):
        for x in range(n):
            p_raw[2, y, x, n - 1 - y] += wl[y, x]
            p_raw[2, y, x, 2 * n + 1] += wr[y, x]
            p_raw[2, y, x, n + 1 + x] += wt[y, x]
            p_raw[2, y, x, 0] += wb[y, x]

    # Modus 4: DDR (135°)
    ddr_m1, ddr_i, ddr_p1 = tbl["ddr_m1"], tbl["ddr_idx"], tbl["ddr_p1"]
    for y in range(n):
        for x in range(n):
            p_raw[3, y, x, ddr_m1[y, x]] += 0.25
            p_raw[3, y, x, ddr_i[y, x]] += 0.50
            p_raw[3, y, x, ddr_p1[y, x]] += 0.25

    # Modus 5: DDL (45°)
    ddl_m1, ddl_i, ddl_p1 = tbl["ddl_m1"], tbl["ddl_idx"], tbl["ddl_p1"]
    for y in range(n):
        for x in range(n):
            for k, w_val in ((ddl_m1[y, x], 0.25), (ddl_i[y, x], 0.50), (ddl_p1[y, x], 0.25)):
                bidx = (n + 1 + k) if k < 2 * n else (3 * n)
                p_raw[4, y, x, bidx] += w_val

    # Modus 6: VR (117°)
    vr_ut, vr_ti, vr_tf = tbl["vr_use_top"], tbl["vr_tidx"], tbl["vr_tfrac"]
    vr_li, vr_lf = tbl["vr_lidx"], tbl["vr_lfrac"]
    for y in range(n):
        for x in range(n):
            if vr_ut[y, x]:
                k = int(vr_ti[y, x])
                f = vr_tf[y, x]
                p_raw[5, y, x, n + k] += 1.0 - f
                p_raw[5, y, x, n + k + 1] += f
            else:
                k = int(vr_li[y, x])
                f = vr_lf[y, x]
                p_raw[5, y, x, n - k] += 1.0 - f
                p_raw[5, y, x, n - (k + 1)] += f

    # Modus 7: HD (153°)
    hd_ul, hd_li, hd_lf = tbl["hd_use_left"], tbl["hd_lidx"], tbl["hd_lfrac"]
    hd_ti, hd_tf = tbl["hd_tidx"], tbl["hd_tfrac"]
    for y in range(n):
        for x in range(n):
            if hd_ul[y, x]:
                k = int(hd_li[y, x])
                f = hd_lf[y, x]
                p_raw[6, y, x, n - k] += 1.0 - f
                p_raw[6, y, x, n - (k + 1)] += f
            else:
                k = int(hd_ti[y, x])
                f = hd_tf[y, x]
                p_raw[6, y, x, n + k] += 1.0 - f
                p_raw[6, y, x, n + k + 1] += f

    p_mat[1:] = p_raw @ smooth

    m_tr, mt_tr = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    zz_idx, _ = get_zigzag_indices(n)

    p_perm = np.transpose(p_mat, (0, 3, 1, 2))
    tp_perm = (m_tr @ p_perm) @ mt_tr
    tp_zz = tp_perm.reshape(8, blen, n * n)[:, :, zz_idx]
    tp_mat = np.ascontiguousarray(np.transpose(tp_zz, (0, 2, 1)).reshape(8 * n * n, blen))
    p_flat = np.ascontiguousarray(p_mat.reshape(8, n * n, blen))

    ones_t = (m_tr @ np.ones((n, n), dtype=np.float64)) @ mt_tr
    t_ones_zz = np.ascontiguousarray(ones_t.ravel()[zz_idx])
    return p_flat, tp_mat, t_ones_zz


def warmup_predictor_cache() -> None:
    """Forhåndsbygger små prediksjons- og transformmatriser ved oppstart (engangs <15 ms)."""
    for n in (4, 8, 16, 32):
        get_linear_predictor_ops(n, False)
    get_linear_predictor_ops(4, True)


def fill_causal_boundary_vec(
    recon: np.ndarray,
    avail: np.ndarray,
    r: int,
    c: int,
    n: int,
    w: int,
    buf: np.ndarray,
) -> tuple[bool, bool]:
    """
    Fyller ferdigallokert kantvektor b[0..3n] in-place uten heap-allokeringer:
      b[0:n] = L[::-1], b[n] = TL, b[n+1:2n+1] = T, b[2n+1:3n+1] = TR.
    Returnerer (has_top, has_left).
    """
    has_top = (r > 0) and bool(avail[r - 1, c])
    has_left = (c > 0) and bool(avail[r, c - 1])

    if has_left:
        buf[:n] = recon[r + n - 1 : r - 1 if r > 0 else None : -1, c - 1]
    else:
        buf[:n] = 128.0

    if has_top:
        t = recon[r - 1, c : c + n]
        buf[n + 1 : 2 * n + 1] = t
        t_last = t[n - 1]
    else:
        buf[n + 1 : 2 * n + 1] = 128.0
        t_last = 128.0

    if has_top and has_left and bool(avail[r - 1, c - 1]):
        buf[n] = recon[r - 1, c - 1]
    elif has_top:
        buf[n] = buf[n + 1]
    elif has_left:
        buf[n] = buf[n - 1]
    else:
        buf[n] = 128.0

    tr_start = 2 * n + 1
    if has_top and (c + n < w):
        end_c = c + 2 * n
        if end_c <= w and avail[r - 1, c + n] and avail[r - 1, end_c - 1]:
            if avail[r - 1, c + n : end_c].all():
                buf[tr_start:] = recon[r - 1, c + n : end_c]
                return has_top, has_left
        end_c = min(w, end_c)
        tr_av = avail[r - 1, c + n : end_c]
        if tr_av.any():
            last_val = float(t_last)
            src = recon[r - 1, c + n : end_c]
            span = end_c - (c + n)
            for k in range(span):
                if tr_av[k]:
                    last_val = float(src[k])
                buf[tr_start + k] = last_val
            if span < n:
                buf[tr_start + span :] = last_val
        else:
            buf[tr_start:] = t_last
    else:
        buf[tr_start:] = t_last

    return has_top, has_left


def get_mpm_candidates(
    mode_px: np.ndarray,
    avail: np.ndarray,
    r: int,
    c: int,
    n_modes: int = 8,
) -> tuple[int, int]:
    """Beregner de to mest sannsynlige prediksjonsmodusene (MPM0, MPM1) fra naboblokker."""
    m_top = int(mode_px[r - 1, c]) if (r > 0 and avail[r - 1, c]) else -1
    m_left = int(mode_px[r, c - 1]) if (c > 0 and avail[r, c - 1]) else -1
    has_cclm = n_modes > 8

    if m_left >= 0:
        mpm0 = m_left
        if m_top >= 0 and m_top != mpm0:
            return mpm0, m_top
        if has_cclm and mpm0 != CCLM_MODE:
            return mpm0, CCLM_MODE
        return mpm0, (3 if mpm0 != 3 else 0)
    if m_top >= 0:
        if has_cclm and m_top != CCLM_MODE:
            return m_top, CCLM_MODE
        return m_top, (3 if m_top != 3 else 0)
    return (CCLM_MODE, 3) if has_cclm else (3, 0)


def mode_to_mpm_symbol(mode: int, mpm0: int, mpm1: int, n_modes: int = 8) -> int:
    """Kartlegger faktisk modus (0..n_modes-1) til MPM-symbol (0=MPM0, 1=MPM1, 2..n_modes-1=øvrige)."""
    if mode == mpm0:
        return 0
    if mode == mpm1:
        return 1
    rem = 2
    for m in range(n_modes):
        if m == mpm0 or m == mpm1:
            continue
        if m == mode:
            return rem
        rem += 1
    return n_modes - 1


def mpm_symbol_to_mode(sym: int, mpm0: int, mpm1: int, n_modes: int = 8) -> int:
    """Invers kartlegging fra MPM-symbol (0..n_modes-1) tilbake til prediksjonsmodus."""
    if sym == 0:
        return mpm0
    if sym == 1:
        return mpm1
    rem = 2
    for m in range(n_modes):
        if m == mpm0 or m == mpm1:
            continue
        if rem == sym:
            return m
        rem += 1
    return 0


def predict_cclm_block(
    y_sub: np.ndarray,
    recon_c: np.ndarray,
    avail_c: np.ndarray,
    r: int,
    c: int,
    n: int,
    cb_rec: np.ndarray | None = None,
) -> np.ndarray:
    """
    Forbedring 1 — Kausal krysskanal-prediksjon (Joint CCLM / Chroma-from-Luma):
      - For Cb: C_hat = a_y * Y_sub + b tilpasset med ridge-regularisert minste kvadraters metode
        på kausale (topp + venstre) kantpiksler (0 parametere å signalisere i bitstrømmen).
      - For Cr (når rekonstruert Cb er oppgitt): Cr_hat = a_y * Y_sub + a_cb * Cb_rec + b.
    100 % kausal og bit-eksakt mellom enkoder og dekoder.
    """
    has_top = (r > 0) and bool(avail_c[r - 1, c])
    has_left = (c > 0) and bool(avail_c[r, c - 1])
    if not (has_top or has_left):
        return np.full((n, n), 128.0, dtype=np.float64)

    ys = []
    cs = []
    cbs = [] if cb_rec is not None else None
    if has_top:
        ys.append(y_sub[r - 1, c : c + n])
        cs.append(recon_c[r - 1, c : c + n])
        if cb_rec is not None:
            cbs.append(cb_rec[r - 1, c : c + n])
    if has_left:
        ys.append(y_sub[r : r + n, c - 1])
        cs.append(recon_c[r : r + n, c - 1])
        if cb_rec is not None:
            cbs.append(cb_rec[r : r + n, c - 1])

    yb = np.concatenate(ys)
    ct = np.concatenate(cs)
    reg = 16.0 * float(len(yb))
    ym = float(yb.mean())
    cm = float(ct.mean())
    dy = yb - ym
    dc = ct - cm

    if cb_rec is None:
        s_yy = float(np.dot(dy, dy))
        if s_yy > 1e-3:
            alpha = float(np.clip(float(np.dot(dy, dc)) / (s_yy + reg), -2.0, 2.0))
        else:
            alpha = 0.0
        beta = cm - alpha * ym
        return np.clip(alpha * y_sub[r : r + n, c : c + n] + beta, 0.0, 255.0)

    xb = np.concatenate(cbs)
    xm = float(xb.mean())
    dx = xb - xm
    s_yy = float(np.dot(dy, dy)) + reg
    s_xx = float(np.dot(dx, dx)) + reg
    s_yx = float(np.dot(dy, dx))
    s_yc = float(np.dot(dy, dc))
    s_xc = float(np.dot(dx, dc))
    det = s_yy * s_xx - s_yx * s_yx
    if det > 1e-6:
        a_y = float(np.clip((s_xx * s_yc - s_yx * s_xc) / det, -2.0, 2.0))
        a_x = float(np.clip((s_yy * s_xc - s_yx * s_yc) / det, -2.0, 2.0))
    else:
        a_y = 0.0
        a_x = 0.0
    beta = cm - a_y * ym - a_x * xm
    pred = a_y * y_sub[r : r + n, c : c + n] + a_x * cb_rec[r : r + n, c : c + n] + beta
    return np.clip(pred, 0.0, 255.0)


def predict_block_fast(
    p_flat: np.ndarray,
    buf: np.ndarray,
    has_top: bool,
    has_left: bool,
    mode: int,
    n: int,
) -> np.ndarray:
    """Returnerer n x n romlig prediksjon fra ferdig fylt kantvektor."""
    if mode == 0 and not (has_top and has_left):
        if has_top:
            val = float(buf[n + 1 : 2 * n + 1].mean())
        elif has_left:
            val = float(buf[:n].mean())
        else:
            val = 128.0
        return np.full((n, n), val, dtype=np.float64)
    return (p_flat[mode] @ buf).reshape(n, n)

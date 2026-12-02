from functools import lru_cache
import numpy as np

ALL_BLOCK_SIZES = (4, 8, 16, 32)

# ITU-T T.81 (Annex K) standard luminans-kvantiseringstabell (Q=50, 8x8)
LUMINANCE_QTABLE = np.array([
    [16, 11, 10, 16,  24,  40,  51,  61],
    [12, 12, 14, 19,  26,  58,  60,  55],
    [14, 13, 16, 24,  40,  57,  69,  56],
    [14, 17, 22, 29,  51,  87,  80,  62],
    [18, 22, 37, 56,  68, 109, 103,  77],
    [24, 35, 55, 64,  81, 104, 113,  92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103,  99],
], dtype=np.float64)

# ITU-T T.81 (Annex K) standard krominans-kvantiseringstabell (Q=50, 8x8)
CHROMINANCE_QTABLE = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float64)


@lru_cache(maxsize=16)
def get_zigzag_indices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Generer flat 0..(n^2-1) zigzag-rekkefølge og invers for vilkårlig n x n blokk."""
    order = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            r_start = min(s, n - 1)
            c_start = s - r_start
            while r_start >= 0 and c_start < n:
                order.append(r_start * n + c_start)
                r_start -= 1
                c_start += 1
        else:
            c_start = min(s, n - 1)
            r_start = s - c_start
            while c_start >= 0 and r_start < n:
                order.append(r_start * n + c_start)
                r_start += 1
                c_start -= 1
    zz = np.array(order, dtype=np.int32)
    inv_zz = np.argsort(zz).astype(np.int32)
    return zz, inv_zz


def resample_qtable(base_q8: np.ndarray, n: int) -> np.ndarray:
    """Bilineær omskalering av ITU-T T.81 8x8 kvantiseringstabell til n x n frekvensgitter."""
    if n == 8:
        return base_q8.copy()
    coords = np.linspace(0.0, 7.0, n)
    idx0 = np.floor(coords).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, 7)
    frac = coords - idx0
    tmp = (1.0 - frac)[:, None] * base_q8[idx0, :] + frac[:, None] * base_q8[idx1, :]
    out = (1.0 - frac)[None, :] * tmp[:, idx0] + frac[None, :] * tmp[:, idx1]
    return np.clip(np.rint(out), 1.0, 255.0)


def scale_qtable(base_q: np.ndarray, quality: int, block_size: int = 8) -> np.ndarray:
    """Standard IJG-skalering av kvantiseringstabell for kvalitet 1..100 og n x n blokk."""
    q_grid = resample_qtable(base_q, block_size)
    q = int(np.clip(quality, 1, 100))
    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((q_grid * scale + 50.0) / 100.0)
    return np.clip(scaled, 1.0, 255.0)


def chroma_size_bounds(min_bs: int, max_bs: int) -> tuple[int, int]:
    """Tilpasser tillatte krominans-blokkstørrelser til 4:2:0 halv oppløsning."""
    c_min = max(4, min_bs // 2)
    c_max = max(c_min, max_bs // 2)
    return c_min, c_max

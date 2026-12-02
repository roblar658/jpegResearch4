from functools import lru_cache
import numpy as np


@lru_cache(maxsize=16)
def get_dct_matrices(n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Ortonormal n x n DCT-II transformmatrise og transponert invers."""
    m = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        alpha = np.sqrt(1.0 / n) if u == 0 else np.sqrt(2.0 / n)
        for x in range(n):
            m[u, x] = alpha * np.cos(((2 * x + 1) * u * np.pi) / (2 * n))
    return m, m.T.copy()


@lru_cache(maxsize=8)
def get_dst7_matrices(n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Ortonormal n x n DST-VII (HEVC-stil for 4x4 intra-predikerte luminansresidualer)."""
    m = np.zeros((n, n), dtype=np.float64)
    scale = np.sqrt(4.0 / (2 * n + 1))
    for u in range(n):
        for x in range(n):
            m[u, x] = scale * np.sin((np.pi * (2 * u + 1) * (x + 1)) / (2 * n + 1))
    return m, m.T.copy()


def forward_transform(block: np.ndarray, use_dst: bool = False) -> np.ndarray:
    n = block.shape[0]
    m, mt = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    return m @ block @ mt


def inverse_transform(coeffs: np.ndarray, use_dst: bool = False) -> np.ndarray:
    n = coeffs.shape[0]
    m, mt = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    return mt @ coeffs @ m


def forward_transform_batch(blocks: np.ndarray, use_dst: bool = False) -> np.ndarray:
    """Rask matrisemultiplikasjon for (K, n, n) 2D DCT-II eller 4x4 DST-VII."""
    n = blocks.shape[-1]
    m, mt = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    return (m @ blocks) @ mt


def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-range JPEG BT.601 RGB -> (Y, Cb, Cr) i [0, 255]."""
    img = rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.clip(y, 0.0, 255.0), np.clip(cb, 0.0, 255.0), np.clip(cr, 0.0, 255.0)


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Full-range JPEG BT.601 (Y, Cb, Cr) -> RGB uint8."""
    cb_s = cb - 128.0
    cr_s = cr - 128.0
    r = y + 1.402 * cr_s
    g = y - 0.344136 * cb_s - 0.714136 * cr_s
    b = y + 1.772 * cb_s
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def pad_to_multiple(rgb: np.ndarray, multiple: int = 32) -> np.ndarray:
    """Kant-replikerende padding til nærmeste multiplum av superblokkstørrelsen."""
    h, w = rgb.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return rgb
    return np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def downsample_420(ch: np.ndarray) -> np.ndarray:
    """2x2 gjennomsnitts-nedsampling for Cb og Cr."""
    h, w = ch.shape
    return ch.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def upsample_420(ch: np.ndarray) -> np.ndarray:
    """2x2 oppsampling tilbake til full oppløsning."""
    return np.repeat(np.repeat(ch, 2, axis=0), 2, axis=1)

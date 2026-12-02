import os
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif",
}

_IMAGE_CACHE: OrderedDict[tuple[str, float, int], np.ndarray] = OrderedDict()
_MAX_CACHE_ENTRIES = 24


def generate_synthetic_test_image(size: int = 256) -> np.ndarray:
    """
    Lager et strukturert RGB-testbilde (256x256) som utfordrer både kvadtre og intra-prediksjon.
    """
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), dtype=np.float64)

    q = size // 2
    img[:q, :q, 0] = 40 + 170 * (x[:q, :q] / q)
    img[:q, :q, 1] = 65 + 150 * (y[:q, :q] / q)
    img[:q, :q, 2] = 210 - 110 * ((x[:q, :q] + y[:q, :q]) / (2 * q))

    s_v = 128 + 75 * np.sin(2 * np.pi * x[:q, q:] / 32.0)
    img[:q, q:, 0] = s_v * 0.9
    img[:q, q:, 1] = s_v * 0.75 + 35
    img[:q, q:, 2] = 225 - s_v * 0.45

    img[q:, :q] = [246, 248, 250]
    img[q + q // 2 - 1 : q + q // 2 + 1, :q] = [45, 55, 70]
    img[q:, q // 2 - 1 : q // 2 + 1] = [45, 55, 70]
    cx = np.arange(q)
    cy = np.rint(q + q // 2 - 38 * np.sin(2 * np.pi * cx / 48.0)).astype(np.int32)
    for dx in (-1, 0, 1):
        ys = np.clip(cy + dx, q, h - 1)
        img[ys, cx] = [28, 95, 195]

    sub_x = x[q:, q:] - q
    sub_y = y[q:, q:] - q
    fine = 128 + 85 * np.sin(2 * np.pi * (sub_x + sub_y) / 14.0)
    img[q:, q:, 0] = fine
    img[q:, q:, 1] = 220 - fine * 0.55
    img[q:, q:, 2] = fine * 0.75 + 30

    dist = np.sqrt((x - q) ** 2 + (y - q) ** 2)
    ring = (dist < 30) & (dist > 21)
    inner = dist <= 21
    img[ring] = [245, 215, 65]
    img[inner, 0] = 40 + 135 * (1.0 - dist[inner] / 21.0)
    img[inner, 1] = 55 + 85 * (1.0 - dist[inner] / 21.0)
    img[inner, 2] = 165 + 65 * (1.0 - dist[inner] / 21.0)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_natural_benchmark_image(size: int = 256) -> np.ndarray:
    """Naturlig lysfelt (Lambertisk belysning) + skrå kanter + korrelert tekstur og sensorstøy."""
    rng = np.random.default_rng(42)
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    sx = x * (256.0 / w)
    sy = y * (256.0 / h)
    bg_r = 120 + 70 * np.exp(-((sx - 90) ** 2 + (sy - 80) ** 2) / (2 * 65 ** 2)) - 0.15 * sy
    bg_g = 110 + 60 * np.exp(-((sx - 90) ** 2 + (sy - 80) ** 2) / (2 * 65 ** 2)) + 0.10 * sx
    bg_b = 135 + 45 * np.exp(-((sx - 160) ** 2 + (sy - 170) ** 2) / (2 * 80 ** 2))
    img = np.stack([bg_r, bg_g, bg_b], axis=-1)
    mask = (sx * 0.6 + sy * 0.8 > 190) & (sx * 0.6 + sy * 0.8 < 260) & (sx > 60) & (sx < 210)
    img[mask] = img[mask] * 0.45 + np.array([30, 55, 85])
    mask2 = ((sx - 180) * 0.8 - (sy - 60) * 0.6 > -15) & ((sx - 180) * 0.8 - (sy - 60) * 0.6 < 15) & (sy < 140)
    img[mask2] += np.array([45, 35, 20])
    n_raw = rng.normal(0, 22, (h, w))
    tex = np.array(
        Image.fromarray(np.clip(n_raw + 128, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)),
        dtype=np.float64,
    ) - 128.0
    img[:, :, 0] += 0.50 * tex + rng.normal(0, 2.2, (h, w))
    img[:, :, 1] += 0.45 * tex + rng.normal(0, 2.2, (h, w))
    img[:, :, 2] += 0.35 * tex + rng.normal(0, 2.2, (h, w))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_chroma_rich_image(size: int = 256) -> np.ndarray:
    """Fargerik testscene med korrelert krominans, myk gradient og diagonale striper."""
    rng = np.random.default_rng(7)
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    sx = x * (256.0 / w)
    sy = y * (256.0 / h)
    r = 180 - 0.35 * sy + 0.15 * sx
    g = 155 - 0.25 * sy + 0.08 * sx
    b = 140 - 0.10 * sy - 0.12 * sx
    d1 = np.sqrt((sx - 128) ** 2 + (sy - 140) ** 2)
    fg = d1 < 75
    freq = 12.0 * np.sin(sx * 0.31 + sy * 0.17) + 8.0 * np.cos(sx * 0.19 - sy * 0.41)
    r = np.where(fg, 195 + 0.6 * freq - 0.4 * (d1 / 75.0) * 60, r)
    g = np.where(fg, 130 + 0.5 * freq - 0.35 * (d1 / 75.0) * 50, g)
    b = np.where(fg, 95 + 0.3 * freq - 0.25 * (d1 / 75.0) * 35, b)
    band = sy > 205
    stripe = 25.0 * np.sin(2 * np.pi * (sx * 0.7 + sy * 0.3) / 10.0)
    r = np.where(band, 85 + stripe, r)
    g = np.where(band, 110 + 0.8 * stripe, g)
    b = np.where(band, 75 + 0.5 * stripe, b)
    img = np.stack([r, g, b], axis=-1) + rng.normal(0, 1.5, (h, w, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def generate_plot_graphics_image(size: int = 256) -> np.ndarray:
    """Grafikk-/funksjonsplott-scene med høy kontrast, rutenett og fargede kurver."""
    h = w = size
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    step = max(16, size // 8)
    for g in range(step, size, step):
        img[g, :] = [225, 228, 232]
        img[:, g] = [225, 228, 232]
    ax_y = h - step
    ax_x = max(16, step - 8)
    img[ax_y : ax_y + 2, ax_x : w - 16] = [40, 45, 55]
    img[16 : ax_y + 2, ax_x : ax_x + 2] = [40, 45, 55]
    xs = np.arange(ax_x + 2, w - 16)
    t = (xs - (ax_x + 2)) / float(max(1, len(xs) - 1))
    span_y = float(ax_y - 24)
    for fn, col in [
        (lambda u: ax_y - 4 - 0.80 * span_y * (1.0 - np.exp(-3.2 * u)), (30, 110, 200)),
        (lambda u: ax_y - 4 - 0.68 * span_y * (u ** 0.7) * (0.85 + 0.15 * np.sin(8 * u)), (210, 60, 50)),
        (lambda u: ax_y - 4 - 0.46 * span_y * (np.sin(np.pi * u) ** 1.3) - 0.15 * span_y * u, (35, 155, 75)),
    ]:
        ys = np.clip(np.rint(fn(t)).astype(np.int32), 16, ax_y - 1)
        for dy in (-1, 0, 1):
            img[np.clip(ys + dy, 0, h - 1), xs] = col
    return img


def get_benchmark_suite(size: int = 256) -> dict[str, np.ndarray]:
    """Returnerer 4 ulike testscener for generaliserings- og kombinasjonsevaluering."""
    return {
        "Syntetisk": generate_synthetic_test_image(size),
        "Naturlig lys/tekstur": generate_natural_benchmark_image(size),
        "Fargerik/krominans": generate_chroma_rich_image(size),
        "Grafikk/funksjonsplott": generate_plot_graphics_image(size),
    }


def _normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Konverterer alle bildeformater (EXIF, 16-bit, gråtone, alfa, animert GIF) trygt til RGB."""
    if getattr(img, "is_animated", False):
        img.seek(0)

    img = ImageOps.exif_transpose(img)

    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.array(img, dtype=np.float64)
        a_min, a_max = float(arr.min()), float(arr.max())
        if a_max > 255.0:
            arr = (arr - a_min) * (255.0 / max(1e-9, a_max - a_min))
        arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")

    return img.convert("RGB")


def clean_file_path(raw_path: str) -> str:
    """Rens limt filsti (fjerner anførselstegn og mellomrom) og utvid ~."""
    cleaned = raw_path.strip().strip('"').strip("'")
    return os.path.expanduser(cleaned)


def list_sibling_images(path: str) -> list[str]:
    """Returnerer sortert liste av alle bildefiler i samme mappe for raskt neste/forrige-bytte."""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        return []
    found = []
    try:
        for name in os.listdir(folder):
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                full = os.path.join(folder, name)
                if os.path.isfile(full):
                    found.append(full)
    except OSError:
        return []
    found.sort(key=lambda p: os.path.basename(p).lower())
    return found


def load_image(path: str | None, max_size: int = 384) -> np.ndarray:
    """Last eget bilde med LRU-cache og hurtig JPEG draft-dekoding, eller generer syntetisk testbilde."""
    if path is None or not str(path).strip():
        key = ("__synthetic__", 0.0, int(max_size))
        cached = _IMAGE_CACHE.get(key)
        if cached is not None:
            _IMAGE_CACHE.move_to_end(key)
            return cached
        arr = generate_synthetic_test_image(256)
        _IMAGE_CACHE[key] = arr
        return arr

    resolved = os.path.abspath(clean_file_path(path))
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Fant ikke bildefilen: {resolved}")

    mtime = os.path.getmtime(resolved)
    key = (resolved, mtime, int(max_size))
    cached = _IMAGE_CACHE.get(key)
    if cached is not None:
        _IMAGE_CACHE.move_to_end(key)
        return cached

    resampler = getattr(Image, "Resampling", Image).LANCZOS
    with Image.open(resolved) as src:
        # Hurtig JPEG DCT-nedskalering i libjpeg for store mobil-/kamerabilder
        if max_size and src.format == "JPEG" and max(src.size) > max_size * 2:
            try:
                src.draft("RGB", (max_size * 2, max_size * 2))
            except Exception:
                pass
        img = _normalize_to_rgb(src)
        if max_size and max(img.size) > max_size:
            img.thumbnail((max_size, max_size), resampler)
        arr = np.array(img, dtype=np.uint8)

    _IMAGE_CACHE[key] = arr
    if len(_IMAGE_CACHE) > _MAX_CACHE_ENTRIES:
        _IMAGE_CACHE.popitem(last=False)
    return arr

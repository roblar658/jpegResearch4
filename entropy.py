import heapq
import struct
from collections import Counter
import numpy as np

# Forhåndsberegnede oppslagstabeller for vektorisert RDO bit-estimering
_DC_COST_LUT = np.zeros(32769, dtype=np.float64)
_AC_COST_LUT = np.zeros(32769, dtype=np.float64)
_DC_COST_LUT[0] = 4.6  # 2.6 (DC) + 2.0 (EOB)
for _v in range(1, 32769):
    _bl = _v.bit_length()
    _DC_COST_LUT[_v] = 4.6 + _bl
    _AC_COST_LUT[_v] = 2.05 + 1.65 * _bl  # (2.5 - 0.45) + 1.65*cat

_POS_WEIGHTS = {
    L: np.arange(1, L, dtype=np.float64) * 0.45 for L in (16, 64, 256, 1024)
}


def estimate_block_bits_batch(q_zz_all: np.ndarray) -> np.ndarray:
    """
    Vektorisert bit-estimator for (K, L) kvantiserte zigzag-blokker.
    Utnytter den eksakte run-length-identiteten: sum(runs) = last_nz + 1 - nnz.
    """
    L = q_zz_all.shape[1]
    pos_w = _POS_WEIGHTS[L]
    abs_q = np.abs(q_zz_all)
    ac = abs_q[:, 1:]
    return (
        _DC_COST_LUT[np.minimum(abs_q[:, 0], 32768)]
        + _AC_COST_LUT[np.minimum(ac, 32768)].sum(axis=1)
        + np.where(ac, pos_w, 0.0).max(axis=1)
    )


# ---------------------------------------------------------------------------
# Forbedring 2: Kalibrert Trellis / Lagrangian RDOQ med eksakt optimal EOB
# ---------------------------------------------------------------------------
DEFAULT_RDOQ_SCALE = 0.085


def rdoq_quantize_batch(
    t_all: np.ndarray,
    q_zz: np.ndarray,
    q_inv_zz: np.ndarray,
    is_luma: bool,
    rdoq_scale: float = DEFAULT_RDOQ_SCALE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rask, eksakt O(max_nz) Lagrangian Rate-Distortion Optimized Quantization (RDOQ):
      1. Lokal per-koeffisient lambda_i = (rdoq_scale * ch_factor) * q_i^2,
         kalibrert for BT.601 4:2:0 krominansvekting (ch_factor = 0.28 på Cb/Cr).
      2. Optimal nivåjustering (round vs. round-1 / myk terskling) for både DC og AC.
      3. Globalt optimal EOB-trunkering (last_nz) via prefiks-/suffikssum i én vektorisert pass.
    Opererer kun på prefikset [0..max_nz] (100 % matematisk identisk med full L, men 10–20x raskere på 32x32).
    """
    K, L = t_all.shape
    abs_t = np.abs(t_all)
    k_rd = np.rint(abs_t * q_inv_zz[None, :]).astype(np.int32)

    nz_cols = np.flatnonzero(k_rd.any(axis=0))
    if nz_cols.size == 0:
        q_zero = np.zeros((K, L), dtype=np.int32)
        dist = np.einsum("ij,ij->i", t_all, t_all)
        rates = np.full(K, _DC_COST_LUT[0], dtype=np.float64)
        return q_zero, dist, rates

    max_nz = int(nz_cols[-1])
    eff_scale = rdoq_scale * (1.0 if is_luma else 0.28)

    signs = np.where(t_all[:, : max_nz + 1] >= 0.0, 1, -1).astype(np.int32)
    q_opt = np.zeros((K, L), dtype=np.int32)

    # --- DC-koeffisient (indeks 0) ---
    t0 = abs_t[:, 0]
    q0 = q_zz[0]
    lam0 = eff_scale * (q0 * q0)
    kr0 = k_rd[:, 0]
    kd0 = np.maximum(0, kr0 - 1)
    jr0 = (t0 - kr0 * q0) ** 2 + lam0 * _DC_COST_LUT[np.minimum(kr0, 32768)]
    jd0 = (t0 - kd0 * q0) ** 2 + lam0 * _DC_COST_LUT[np.minimum(kd0, 32768)]
    q_opt[:, 0] = signs[:, 0] * np.where(jd0 < jr0, kd0, kr0)

    # --- AC-koeffisienter (indekser 1..max_nz) + eksakt optimal EOB-posisjon ---
    if max_nz >= 1:
        t_ac = abs_t[:, 1 : max_nz + 1]
        q_ac = q_zz[1 : max_nz + 1][None, :]
        lam_ac = eff_scale * (q_ac * q_ac)
        lam_eob = eff_scale * float(np.mean(q_zz[: min(16, L)] ** 2))
        pos_w = _POS_WEIGHTS[L][:max_nz]

        kr_ac = k_rd[:, 1 : max_nz + 1]
        kd_ac = np.maximum(0, kr_ac - 1)

        jr = (t_ac - kr_ac * q_ac) ** 2 + lam_ac * _AC_COST_LUT[np.minimum(kr_ac, 32768)]
        jd = (t_ac - kd_ac * q_ac) ** 2 + lam_ac * _AC_COST_LUT[np.minimum(kd_ac, 32768)]
        use_dn = jd < jr
        best_k = np.where(use_dn, kd_ac, kr_ac)
        best_j = np.where(use_dn, jd, jr)

        # Beste ikke-null-nivå dersom posisjon m er siste ikke-null (EOB)
        kr_nz = np.maximum(1, kr_ac)
        kd_nz = np.maximum(1, kd_ac)
        jr_nz = (t_ac - kr_nz * q_ac) ** 2 + lam_ac * _AC_COST_LUT[np.minimum(kr_nz, 32768)]
        jd_nz = (t_ac - kd_nz * q_ac) ** 2 + lam_ac * _AC_COST_LUT[np.minimum(kd_nz, 32768)]
        nz_dn = jd_nz < jr_nz
        nz_k = np.where(nz_dn, kd_nz, kr_nz)
        nz_j = np.where(nz_dn, jd_nz, jr_nz)

        d0_ac = t_ac * t_ac
        pref_j = np.empty_like(best_j)
        pref_j[:, 0] = 0.0
        if max_nz > 1:
            pref_j[:, 1:] = np.cumsum(best_j[:, :-1], axis=1)
        tot_d0 = d0_ac.sum(axis=1, keepdims=True)
        suff_d0 = tot_d0 - np.cumsum(d0_ac, axis=1)

        j_end = pref_j + nz_j + suff_d0 + lam_eob * pos_w[None, :]
        best_m = np.argmin(j_end, axis=1)
        best_m_j = j_end[np.arange(K), best_m]

        has_ac = best_m_j < tot_d0[:, 0]
        idx_grid = np.arange(max_nz)[None, :]
        bm_col = best_m[:, None]
        ac_mag = np.where(
            has_ac[:, None],
            np.where(idx_grid < bm_col, best_k, np.where(idx_grid == bm_col, nz_k, 0)),
            0,
        )
        q_opt[:, 1 : max_nz + 1] = signs[:, 1:] * ac_mag

    diff = t_all - q_opt * q_zz[None, :]
    distortions = np.einsum("ij,ij->i", diff, diff)
    rates = estimate_block_bits_batch(q_opt)
    return q_opt, distortions, rates


class BitWriter:
    """Pakker vilkårlige bitsekvenser til bytes."""

    def __init__(self):
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write_bits(self, value: int, length: int) -> None:
        if length == 0:
            return
        self._acc = (self._acc << length) | (value & ((1 << length) - 1))
        self._nbits += length
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1

    def get_bytes(self) -> bytes:
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._nbits = 0
            self._acc = 0
        return bytes(self._buf)


class BitReader:
    """Leser enkeltbiter og heltall fra en bytestrøm."""

    def __init__(self, data: bytes, offset: int = 0):
        self._data = data
        self._pos = offset
        self._acc = 0
        self._nbits = 0

    def read_bit(self) -> int:
        if self._nbits == 0:
            self._acc = self._data[self._pos]
            self._pos += 1
            self._nbits = 8
        self._nbits -= 1
        return (self._acc >> self._nbits) & 1

    def read_bits(self, length: int) -> int:
        if length == 0:
            return 0
        while self._nbits < length:
            self._acc = (self._acc << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= length
        val = (self._acc >> self._nbits) & ((1 << length) - 1)
        self._acc &= (1 << self._nbits) - 1
        return val


def build_canonical_huffman(freqs: Counter) -> dict[int, tuple[int, int]]:
    """Bygg kanonisk Huffman-kodebok: symbol -> (kode, bitlengde)."""
    if not freqs:
        return {}
    if len(freqs) == 1:
        sym = next(iter(freqs))
        return {sym: (0, 1)}

    heap = []
    uid = 0
    for sym, freq in freqs.items():
        heapq.heappush(heap, (freq, uid, sym))
        uid += 1

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    lengths: dict[int, int] = {}

    def _walk(node, depth: int):
        if isinstance(node, int):
            lengths[node] = depth
        else:
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)

    _walk(heap[0][2], 0)

    sorted_syms = sorted(lengths.items(), key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in sorted_syms:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    return codebook


def _build_decode_tables(codebook: dict[int, tuple[int, int]]) -> tuple[list, dict]:
    """Bygger 8-bits hurtigoppslagstabell (kode <= 8 bit) + tre-fallback for lengre koder."""
    lut = [None] * 256
    root: dict = {}
    for sym, (code, length) in codebook.items():
        if length <= 8:
            pad = 8 - length
            base = code << pad
            entry = (sym, length)
            for suffix in range(1 << pad):
                lut[base | suffix] = entry
        node = root
        for shift in range(length - 1, -1, -1):
            bit = (code >> shift) & 1
            if shift == 0:
                node[bit] = sym
            else:
                node = node.setdefault(bit, {})
    return lut, root


def _serialize_codebook(codebook: dict[int, tuple[int, int]]) -> bytes:
    """Lagre kanonisk kodebok kompakt (symbol, bitlengde)."""
    out = bytearray(struct.pack("<H", len(codebook)))
    for sym, (_, length) in codebook.items():
        out.extend(struct.pack("<BB", sym, length))
    return bytes(out)


def _deserialize_codebook(data: bytes, offset: int) -> tuple[list, dict, int]:
    (count,) = struct.unpack_from("<H", data, offset)
    offset += 2
    entries = []
    for _ in range(count):
        sym, length = struct.unpack_from("<BB", data, offset)
        offset += 2
        entries.append((sym, length))

    entries.sort(key=lambda x: (x[1], x[0]))
    codebook: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, length in entries:
        code <<= (length - prev_len)
        codebook[sym] = (code, length)
        code += 1
        prev_len = length
    lut, tree = _build_decode_tables(codebook)
    return lut, tree, offset


def encode_channel_blocks(zigzag_blocks: np.ndarray, use_dc_dpcm: bool = True) -> bytes:
    """
    Rask koding av (N, L) kvantiserte zigzag-blokker til komplett bytestrøm
    med kanonisk Huffman (DC + AC), ZRL (0xF0) og EOB (0x00).
    """
    n_blocks = len(zigzag_blocks)
    if n_blocks == 0:
        return b""
    block_len = int(zigzag_blocks.shape[1])
    last_ac_idx = block_len - 2

    # Konverter én gang til Python-lister for minimal per-element-kostnad
    rows = zigzag_blocks.tolist()
    dc_tokens: list[tuple[int, int]] = []
    ac_tokens: list[tuple[int, int, int]] = []
    dc_freqs = Counter()
    ac_freqs = Counter()

    prev_dc = 0
    dc_append = dc_tokens.append
    ac_append = ac_tokens.append

    for row in rows:
        raw_dc = row[0]
        if use_dc_dpcm:
            dc_val = raw_dc - prev_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767
            prev_dc += dc_val
        else:
            dc_val = raw_dc
            if dc_val > 32767:
                dc_val = 32767
            elif dc_val < -32767:
                dc_val = -32767

        if dc_val == 0:
            cat, extra = 0, 0
        else:
            cat = (dc_val if dc_val > 0 else -dc_val).bit_length()
            extra = dc_val if dc_val > 0 else dc_val + (1 << cat) - 1
        dc_append((cat, extra))
        dc_freqs[cat] += 1

        run = 0
        last_nz = -1
        for p in range(1, block_len):
            val = row[p]
            if val == 0:
                run += 1
                continue
            if val > 16383:
                val = 16383
            elif val < -16383:
                val = -16383
            while run >= 16:
                ac_append((0xF0, 0, 0))
                ac_freqs[0xF0] += 1
                run -= 16
            c_ac = (val if val > 0 else -val).bit_length()
            e_ac = val if val > 0 else val + (1 << c_ac) - 1
            sym = (run << 4) | c_ac
            ac_append((sym, c_ac, e_ac))
            ac_freqs[sym] += 1
            run = 0
            last_nz = p - 1

        if last_nz < last_ac_idx:
            ac_append((0x00, 0, 0))
            ac_freqs[0x00] += 1

    dc_book = build_canonical_huffman(dc_freqs)
    ac_book = build_canonical_huffman(ac_freqs)

    # Inline bit-pakking uten metodekall per symbol
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    ac_idx = 0

    for b in range(n_blocks):
        dc_cat, dc_extra = dc_tokens[b]
        code, clen = dc_book[dc_cat]
        acc = (acc << clen) | code
        nbits += clen
        if dc_cat:
            acc = (acc << dc_cat) | dc_extra
            nbits += dc_cat
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1

        coeff_pos = 1
        while coeff_pos < block_len:
            sym, c_ac, e_ac = ac_tokens[ac_idx]
            ac_idx += 1
            code, clen = ac_book[sym]
            acc = (acc << clen) | code
            nbits += clen
            if sym == 0x00:
                while nbits >= 8:
                    nbits -= 8
                    buf_append((acc >> nbits) & 0xFF)
                    acc &= (1 << nbits) - 1
                break
            if sym == 0xF0:
                coeff_pos += 16
            else:
                acc = (acc << c_ac) | e_ac
                nbits += c_ac
                coeff_pos += (sym >> 4) + 1
            while nbits >= 8:
                nbits -= 8
                buf_append((acc >> nbits) & 0xFF)
                acc &= (1 << nbits) - 1

    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)

    header = _serialize_codebook(dc_book) + _serialize_codebook(ac_book)
    return header + bytes(buf)


def decode_channel_blocks(
    data: bytes,
    num_blocks: int,
    block_len: int = 64,
    use_dc_dpcm: bool = True,
) -> np.ndarray:
    """Rask 8-bits LUT-dekoding av bytestrømmen tilbake til eksakte (N, L) zigzag-blokker."""
    if num_blocks == 0:
        return np.zeros((0, block_len), dtype=np.int32)

    dc_lut, dc_tree, offset = _deserialize_codebook(data, 0)
    ac_lut, ac_tree, offset = _deserialize_codebook(data, offset)

    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0

    blocks = np.zeros((num_blocks, block_len), dtype=np.int32)
    prev_dc = 0

    for b in range(num_blocks):
        # Les DC-kategori via 8-bits LUT
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = dc_lut[peek]
        if hit is not None:
            dc_cat, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
        else:
            node = dc_tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            dc_cat = node

        if dc_cat:
            while nbits < dc_cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= dc_cat
            bits = (acc >> nbits) & ((1 << dc_cat) - 1)
            acc &= (1 << nbits) - 1
            dc_val = bits if bits >= (1 << (dc_cat - 1)) else bits - ((1 << dc_cat) - 1)
        else:
            dc_val = 0

        if use_dc_dpcm:
            prev_dc += dc_val
            blocks[b, 0] = prev_dc
        else:
            blocks[b, 0] = dc_val

        # Les AC-koeffisienter
        pos = 1
        row = blocks[b]
        while pos < block_len:
            while nbits < 8 and pos_byte < data_len:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
            hit = ac_lut[peek]
            if hit is not None:
                sym, clen = hit
                nbits -= clen
                acc &= (1 << nbits) - 1
            else:
                node = ac_tree
                while isinstance(node, dict):
                    if nbits == 0:
                        acc = data[pos_byte]
                        pos_byte += 1
                        nbits = 8
                    nbits -= 1
                    node = node[(acc >> nbits) & 1]
                    acc &= (1 << nbits) - 1
                sym = node

            if sym == 0x00:
                break
            if sym == 0xF0:
                pos += 16
                continue
            run = sym >> 4
            cat = sym & 0x0F
            while nbits < cat:
                acc = (acc << 8) | data[pos_byte]
                pos_byte += 1
                nbits += 8
            nbits -= cat
            bits = (acc >> nbits) & ((1 << cat) - 1)
            acc &= (1 << nbits) - 1
            pos += run
            row[pos] = bits if bits >= (1 << (cat - 1)) else bits - ((1 << cat) - 1)
            pos += 1

    return blocks


def encode_split_flags(flags: list[int]) -> bytes:
    """Pakker kvadtre-splittflagg (0=behold blokk, 1=splitt i 4) kompakt som 1 bit per node."""
    if not flags:
        return b""
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for f in flags:
        acc = (acc << 1) | (1 if f else 0)
        nbits += 1
        if nbits == 8:
            buf_append(acc)
            acc = 0
            nbits = 0
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return bytes(buf)


def encode_symbol_list(symbols: list[int]) -> bytes:
    """Kanonisk Huffman-koding av MPM-modussymboler (0..7) for alle løvblokker i kvadtreet."""
    if not symbols:
        return b""
    freqs = Counter(symbols)
    book = build_canonical_huffman(freqs)
    buf = bytearray()
    buf_append = buf.append
    acc = 0
    nbits = 0
    for s in symbols:
        code, clen = book[s]
        acc = (acc << clen) | code
        nbits += clen
        while nbits >= 8:
            nbits -= 8
            buf_append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        buf_append((acc << (8 - nbits)) & 0xFF)
    return _serialize_codebook(book) + bytes(buf)


def decode_symbol_list(data: bytes, count: int) -> list[int]:
    """Rask 8-bits LUT-dekoding av Huffman-kodede MPM-modussymboler."""
    if count == 0 or not data:
        return []
    lut, tree, offset = _deserialize_codebook(data, 0)
    data_len = len(data)
    pos_byte = offset
    acc = 0
    nbits = 0
    out = [0] * count

    for i in range(count):
        while nbits < 8 and pos_byte < data_len:
            acc = (acc << 8) | data[pos_byte]
            pos_byte += 1
            nbits += 8
        peek = (acc >> (nbits - 8)) & 0xFF if nbits >= 8 else (acc << (8 - nbits)) & 0xFF
        hit = lut[peek]
        if hit is not None:
            sym, clen = hit
            nbits -= clen
            acc &= (1 << nbits) - 1
            out[i] = sym
        else:
            node = tree
            while isinstance(node, dict):
                if nbits == 0:
                    acc = data[pos_byte]
                    pos_byte += 1
                    nbits = 8
                nbits -= 1
                node = node[(acc >> nbits) & 1]
                acc &= (1 << nbits) - 1
            out[i] = node
    return out


# ---------------------------------------------------------------------------
# Forbedring 3: Kontekst-adaptiv binær aritmetisk koding (CABAC) med CBF
# ---------------------------------------------------------------------------
_CABAC_SIZE_TO_IDX = {4: 0, 8: 1, 16: 2, 32: 3}


def _init_freq_band_luts() -> tuple[list[int], list[int]]:
    b16 = [0] * 1024
    b8 = [0] * 1024
    for p in range(1, 1024):
        bl = p.bit_length()
        b16[p] = min(15, bl + (1 if p >= (3 << max(0, bl - 2)) else 0))
        b8[p] = min(7, bl)
    return b16, b8


_CABAC_BAND16_LUT, _CABAC_BAND8_LUT = _init_freq_band_luts()


class CABACEncoder:
    """32-bits kontekst-adaptiv binær aritmetisk enkoder (Witten-Neal-Cleary med 12-bits sannsynligheter)."""

    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.pending = 0
        self.buf = bytearray()
        self.acc = 0
        self.nbits = 0

    def _emit_bit(self, bit: int) -> None:
        self.acc = (self.acc << 1) | bit
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.acc)
            self.acc = 0
            self.nbits = 0
        if self.pending:
            inv = 1 - bit
            p = self.pending
            self.pending = 0
            while p > 0:
                self.acc = (self.acc << 1) | inv
                self.nbits += 1
                if self.nbits == 8:
                    self.buf.append(self.acc)
                    self.acc = 0
                    self.nbits = 0
                p -= 1

    def encode_bit(self, bit: int, ctx: list[int], idx: int) -> None:
        p1 = ctx[idx]
        rng = self.high - self.low + 1
        split = self.low + ((rng * (4096 - p1)) >> 12) - 1
        if bit:
            self.low = split + 1
            p1 += (4096 - p1) >> 5
            if p1 > 4095:
                p1 = 4095
        else:
            self.high = split
            p1 -= p1 >> 5
            if p1 < 1:
                p1 = 1
        ctx[idx] = p1

        while True:
            if self.high < 0x80000000:
                self._emit_bit(0)
            elif self.low >= 0x80000000:
                self._emit_bit(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.pending += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF

    def encode_bypass(self, bit: int) -> None:
        rng = self.high - self.low + 1
        split = self.low + (rng >> 1) - 1
        if bit:
            self.low = split + 1
        else:
            self.high = split
        while True:
            if self.high < 0x80000000:
                self._emit_bit(0)
            elif self.low >= 0x80000000:
                self._emit_bit(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.pending += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF

    def finish(self) -> bytes:
        self.pending += 1
        if self.low < 0x40000000:
            self._emit_bit(0)
        else:
            self._emit_bit(1)
        if self.nbits > 0:
            self.buf.append((self.acc << (8 - self.nbits)) & 0xFF)
            self.acc = 0
            self.nbits = 0
        return bytes(self.buf)


class CABACDecoder:
    """Bit-eksakt 32-bits kontekst-adaptiv binær aritmetisk dekoder."""

    def __init__(self, data: bytes):
        self.data = data
        self.dlen = len(data)
        self.pos = 0
        self.acc = 0
        self.nbits = 0
        self.low = 0
        self.high = 0xFFFFFFFF
        self.val = 0
        for _ in range(32):
            self.val = (self.val << 1) | self._read_bit()

    def _read_bit(self) -> int:
        if self.nbits == 0:
            if self.pos < self.dlen:
                self.acc = self.data[self.pos]
                self.pos += 1
            else:
                self.acc = 0
            self.nbits = 8
        self.nbits -= 1
        return (self.acc >> self.nbits) & 1

    def decode_bit(self, ctx: list[int], idx: int) -> int:
        p1 = ctx[idx]
        rng = self.high - self.low + 1
        split = self.low + ((rng * (4096 - p1)) >> 12) - 1
        if self.val > split:
            bit = 1
            self.low = split + 1
            p1 += (4096 - p1) >> 5
            if p1 > 4095:
                p1 = 4095
        else:
            bit = 0
            self.high = split
            p1 -= p1 >> 5
            if p1 < 1:
                p1 = 1
        ctx[idx] = p1

        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.val -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.val -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.val = ((self.val << 1) | self._read_bit()) & 0xFFFFFFFF
        return bit

    def decode_bypass(self) -> int:
        rng = self.high - self.low + 1
        split = self.low + (rng >> 1) - 1
        if self.val > split:
            bit = 1
            self.low = split + 1
        else:
            bit = 0
            self.high = split
        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.val -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.val -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.val = ((self.val << 1) | self._read_bit()) & 0xFFFFFFFF
        return bit


def encode_channel_cabac(
    h: int,
    w: int,
    min_bs: int,
    max_bs: int,
    split_flags: list[int],
    mpm_syms: list[int],
    leaf_records: list[tuple[int, int, int, int]],
    leaf_coeffs: list[np.ndarray],
    n_modes: int = 8,
    use_prediction: bool = True,
) -> bytes:
    """
    Komplett kontekst-adaptiv aritmetisk koding av en kanal (0 byte kodebok-overhead):
      1. Nabobetingede kvadtre-splittflagg (blokkstørrelse x antall splittede naboer)
      2. Skalabetingede MPM-modussymboler (0..7 eller 0..8 inkl. CCLM)
      3. Nabobetinget Coded Block Flag (CBF) for nullblokk-hopp
      4. HEVC-stil last_nz + baklengs signifikanskart (størrelse x frekvensbånd x prev_sig)
         + gt1 / gt2 / Exp-Golomb-0 bypass + fortegn.
    """
    enc = CABACEncoder()

    # 1. Kvadtre-splittflagg
    if min_bs < max_bs:
        ctx_split = [2048] * 12
        size_ctx_map = np.zeros((h, w), dtype=np.uint8)
        f_iter = iter(split_flags)

        def _enc_tree(r: int, c: int, n: int):
            if n == min_bs:
                size_ctx_map[r : r + n, c : c + n] = n
                return
            flag = next(f_iter)
            nb = 0
            if r > 0 and size_ctx_map[r - 1, c] < n:
                nb += 1
            if c > 0 and size_ctx_map[r, c - 1] < n:
                nb += 1
            enc.encode_bit(1 if flag else 0, ctx_split, _CABAC_SIZE_TO_IDX[n] * 3 + nb)
            if flag:
                half = n // 2
                _enc_tree(r, c, half)
                _enc_tree(r, c + half, half)
                _enc_tree(r + half, c, half)
                _enc_tree(r + half, c + half, half)
            else:
                size_ctx_map[r : r + n, c : c + n] = n

        for r in range(0, h, max_bs):
            for c in range(0, w, max_bs):
                _enc_tree(r, c, max_bs)

    # 2. Skalabetingede MPM-modussymboler
    if use_prediction:
        ctx_mpm0 = [2800] * 4
        ctx_mpm1 = [1600] * 4
        ctx_mrem = [2048] * 16
        rem_count = n_modes - 2  # 6 (8 moduser) eller 7 (9 moduser inkl. CCLM)

        for sym, (_, _, sz, _) in zip(mpm_syms, leaf_records):
            si = _CABAC_SIZE_TO_IDX[sz]
            if sym == 0:
                enc.encode_bit(1, ctx_mpm0, si)
            else:
                enc.encode_bit(0, ctx_mpm0, si)
                if sym == 1:
                    enc.encode_bit(1, ctx_mpm1, si)
                else:
                    enc.encode_bit(0, ctx_mpm1, si)
                    rem = sym - 2
                    base = si * 4
                    if rem_count == 6:
                        if rem < 2:
                            enc.encode_bit(0, ctx_mrem, base + 0)
                            enc.encode_bit(rem, ctx_mrem, base + 1)
                        else:
                            enc.encode_bit(1, ctx_mrem, base + 0)
                            r2 = rem - 2
                            enc.encode_bit((r2 >> 1) & 1, ctx_mrem, base + 2)
                            enc.encode_bit(r2 & 1, ctx_mrem, base + 3)
                    else:
                        # Eksakt prefiksfri tre-binarisering for rem in 0..6 (7 gjenværende moduser)
                        if rem < 3:
                            enc.encode_bit(0, ctx_mrem, base + 0)
                            if rem == 0:
                                enc.encode_bit(0, ctx_mrem, base + 1)
                            else:
                                enc.encode_bit(1, ctx_mrem, base + 1)
                                enc.encode_bit(rem - 1, ctx_mrem, base + 2)
                        else:
                            enc.encode_bit(1, ctx_mrem, base + 0)
                            r2 = rem - 3
                            enc.encode_bit((r2 >> 1) & 1, ctx_mrem, base + 2)
                            enc.encode_bit(r2 & 1, ctx_mrem, base + 3)

    # 3. Koeffisienter med nabobetinget CBF + last_nz + baklengs sig/gt1/gt2/EG0 + fortegn
    ctx_cbf = [2400] * 12
    ctx_last_prefix = [2048] * (4 * 12)
    ctx_sig = [1200] * (4 * 32)
    ctx_gt1 = [1000] * (4 * 8)
    ctx_gt2 = [1000] * (4 * 8)
    cbf_map = np.zeros((h, w), dtype=np.uint8)

    for (lr, lc, sz, _), vec in zip(leaf_records, leaf_coeffs):
        si = _CABAC_SIZE_TO_IDX[sz]
        nb_cbf = 0
        if lr > 0 and cbf_map[lr - 1, lc]:
            nb_cbf += 1
        if lc > 0 and cbf_map[lr, lc - 1]:
            nb_cbf += 1

        nz_idx = np.flatnonzero(vec)
        if nz_idx.size == 0:
            enc.encode_bit(0, ctx_cbf, si * 3 + nb_cbf)
            continue
        enc.encode_bit(1, ctx_cbf, si * 3 + nb_cbf)
        cbf_map[lr : lr + sz, lc : lc + sz] = 1

        last_nz = int(nz_idx[-1])
        L = sz * sz
        grp = last_nz.bit_length()
        max_grp = (L - 1).bit_length()
        base_lp = si * 12
        for g in range(grp):
            enc.encode_bit(1, ctx_last_prefix, base_lp + g)
        if grp < max_grp:
            enc.encode_bit(0, ctx_last_prefix, base_lp + grp)
        if grp >= 2:
            rem = last_nz - (1 << (grp - 1))
            for b in range(grp - 2, -1, -1):
                enc.encode_bypass((rem >> b) & 1)

        row = vec.tolist()
        base_sig = si * 32
        base_gt = si * 8
        prev_sig = 1
        for p in range(last_nz, -1, -1):
            v = row[p]
            b16 = _CABAC_BAND16_LUT[p]
            b8 = _CABAC_BAND8_LUT[p]
            if p < last_nz:
                s_ctx = base_sig + (b16 << 1) + prev_sig
                if v == 0:
                    enc.encode_bit(0, ctx_sig, s_ctx)
                    prev_sig = 0
                    continue
                enc.encode_bit(1, ctx_sig, s_ctx)
                prev_sig = 1
            av = v if v > 0 else -v
            if av == 1:
                enc.encode_bit(0, ctx_gt1, base_gt + b8)
            else:
                enc.encode_bit(1, ctx_gt1, base_gt + b8)
                if av == 2:
                    enc.encode_bit(0, ctx_gt2, base_gt + b8)
                else:
                    enc.encode_bit(1, ctx_gt2, base_gt + b8)
                    u = av - 2
                    k = u.bit_length() - 1
                    for _ in range(k):
                        enc.encode_bypass(1)
                    enc.encode_bypass(0)
                    for b in range(k - 1, -1, -1):
                        enc.encode_bypass((u >> b) & 1)
            enc.encode_bypass(1 if v < 0 else 0)

    return enc.finish()


def decode_channel_cabac(
    data: bytes,
    h: int,
    w: int,
    min_bs: int,
    max_bs: int,
    n_modes: int = 8,
    use_prediction: bool = True,
) -> tuple[list[tuple[int, int, int]], list[int], list[np.ndarray]]:
    """Bit-eksakt CABAC-dekoding tilbake til (leaf_layout, mpm_syms, leaf_coeffs)."""
    dec = CABACDecoder(data)

    # 1. Dekod kvadtre-oppsett med identiske nabokontekster
    leaf_layout: list[tuple[int, int, int]] = []
    if min_bs < max_bs:
        ctx_split = [2048] * 12
        size_ctx_map = np.zeros((h, w), dtype=np.uint8)

        def _dec_tree(r: int, c: int, n: int):
            if n == min_bs:
                size_ctx_map[r : r + n, c : c + n] = n
                leaf_layout.append((r, c, n))
                return
            nb = 0
            if r > 0 and size_ctx_map[r - 1, c] < n:
                nb += 1
            if c > 0 and size_ctx_map[r, c - 1] < n:
                nb += 1
            flag = dec.decode_bit(ctx_split, _CABAC_SIZE_TO_IDX[n] * 3 + nb)
            if flag:
                half = n // 2
                _dec_tree(r, c, half)
                _dec_tree(r, c + half, half)
                _dec_tree(r + half, c, half)
                _dec_tree(r + half, c + half, half)
            else:
                size_ctx_map[r : r + n, c : c + n] = n
                leaf_layout.append((r, c, n))

        for r in range(0, h, max_bs):
            for c in range(0, w, max_bs):
                _dec_tree(r, c, max_bs)
    else:
        for r in range(0, h, max_bs):
            for c in range(0, w, max_bs):
                leaf_layout.append((r, c, max_bs))

    # 2. Dekod MPM-modussymboler
    mpm_syms: list[int] = []
    if use_prediction:
        ctx_mpm0 = [2800] * 4
        ctx_mpm1 = [1600] * 4
        ctx_mrem = [2048] * 16
        rem_count = n_modes - 2

        for _, _, sz in leaf_layout:
            si = _CABAC_SIZE_TO_IDX[sz]
            if dec.decode_bit(ctx_mpm0, si):
                mpm_syms.append(0)
            elif dec.decode_bit(ctx_mpm1, si):
                mpm_syms.append(1)
            else:
                base = si * 4
                if rem_count == 6:
                    if dec.decode_bit(ctx_mrem, base + 0) == 0:
                        rem = dec.decode_bit(ctx_mrem, base + 1)
                    else:
                        b1 = dec.decode_bit(ctx_mrem, base + 2)
                        b0 = dec.decode_bit(ctx_mrem, base + 3)
                        rem = 2 + ((b1 << 1) | b0)
                else:
                    if dec.decode_bit(ctx_mrem, base + 0) == 0:
                        if dec.decode_bit(ctx_mrem, base + 1) == 0:
                            rem = 0
                        else:
                            rem = 1 + dec.decode_bit(ctx_mrem, base + 2)
                    else:
                        b1 = dec.decode_bit(ctx_mrem, base + 2)
                        b0 = dec.decode_bit(ctx_mrem, base + 3)
                        rem = 3 + ((b1 << 1) | b0)
                mpm_syms.append(2 + rem)

    # 3. Dekod koeffisienter
    ctx_cbf = [2400] * 12
    ctx_last_prefix = [2048] * (4 * 12)
    ctx_sig = [1200] * (4 * 32)
    ctx_gt1 = [1000] * (4 * 8)
    ctx_gt2 = [1000] * (4 * 8)
    cbf_map = np.zeros((h, w), dtype=np.uint8)
    leaf_coeffs: list[np.ndarray] = []

    for lr, lc, sz in leaf_layout:
        si = _CABAC_SIZE_TO_IDX[sz]
        L = sz * sz
        vec = np.zeros(L, dtype=np.int32)
        nb_cbf = 0
        if lr > 0 and cbf_map[lr - 1, lc]:
            nb_cbf += 1
        if lc > 0 and cbf_map[lr, lc - 1]:
            nb_cbf += 1
        if dec.decode_bit(ctx_cbf, si * 3 + nb_cbf) == 0:
            leaf_coeffs.append(vec)
            continue
        cbf_map[lr : lr + sz, lc : lc + sz] = 1

        max_grp = (L - 1).bit_length()
        base_lp = si * 12
        grp = 0
        while grp < max_grp and dec.decode_bit(ctx_last_prefix, base_lp + grp):
            grp += 1
        if grp == 0:
            last_nz = 0
        elif grp == 1:
            last_nz = 1
        else:
            rem = 0
            for _ in range(grp - 1):
                rem = (rem << 1) | dec.decode_bypass()
            last_nz = (1 << (grp - 1)) + rem

        base_sig = si * 32
        base_gt = si * 8
        prev_sig = 1
        for p in range(last_nz, -1, -1):
            b16 = _CABAC_BAND16_LUT[p]
            b8 = _CABAC_BAND8_LUT[p]
            if p < last_nz:
                s_ctx = base_sig + (b16 << 1) + prev_sig
                if dec.decode_bit(ctx_sig, s_ctx) == 0:
                    prev_sig = 0
                    continue
                prev_sig = 1
            if dec.decode_bit(ctx_gt1, base_gt + b8) == 0:
                av = 1
            elif dec.decode_bit(ctx_gt2, base_gt + b8) == 0:
                av = 2
            else:
                k = 0
                while dec.decode_bypass():
                    k += 1
                u = 1
                for _ in range(k):
                    u = (u << 1) | dec.decode_bypass()
                av = u + 2
            sign = dec.decode_bypass()
            vec[p] = -av if sign else av
        leaf_coeffs.append(vec)

    return leaf_layout, mpm_syms, leaf_coeffs

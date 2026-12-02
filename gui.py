import os

# Hindre OpenBLAS/MKL tråd-synkronisering på små matriser (gir 3–5x høyere fart)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import threading
import time
from collections import OrderedDict
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from codec import (
    EncodeCancelled,
    IMPROVEMENT_COMBOS,
    compress_image,
    compute_bd_psnr,
    compute_bd_rate,
)
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import clean_file_path, list_sibling_images, load_image
from visualize import (
    build_combinations_comparison_fig,
    build_combinations_rd_fig,
    build_synergy_matrix_fig,
    build_visual_improvement_fig,
    save_all_figures,
)

_BS_DISPLAY_TO_INT = {f"{n}×{n}": n for n in ALL_BLOCK_SIZES}
_RD_QUALITIES = [15, 30, 50, 75, 90]


class QuadtreeIntraGUI(tk.Tk):
    """
    Raskt, progressivt GUI for Kvadtre (4x4–32x32) + Intra med alle 2^3 = 8 kombinasjoner
    av de 3 kompresjonsforbedringene (CCLM, RDOQ, CABAC):
      - Steg 1: Viser Base (QT+Intra) vs. Beste (Alle 3) umiddelbart.
      - Steg 2 (bakgrunn): Beregner alle 8 kombinasjoner ved valgt Q (100 % verifisert).
      - Steg 3 (on-demand eller Auto-RD): Full 5-punkts RD-kurve + BD-Rate + 2x2x2 synergi-matrise.
    """

    def __init__(
        self,
        initial_image: str | None = None,
        initial_quality: int = 50,
        initial_min_bs: int = 4,
        initial_max_bs: int = 32,
    ):
        super().__init__()
        self.title("Kvadtre + Intra JPEG — 3 Kompresjonsforbedringer (Alle 8 Kombinasjoner: CCLM × RDOQ × CABAC)")
        self.geometry("1260x770")
        self.minsize(1000, 650)

        self.image_path: str | None = clean_file_path(initial_image) if initial_image else None
        self.folder_images: list[str] = list_sibling_images(self.image_path) if self.image_path else []
        self.current_figs: dict = {}
        self.canvas_widgets: dict[str, tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]] = {}
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._run_id = 0

        self._result_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._max_result_cache = 12
        self._active_cache_key: tuple | None = None
        self._active_state: dict | None = None
        self._rd_computing = False
        self._debounce_job: str | None = None

        self.quality_var = tk.IntVar(value=int(initial_quality))
        self.max_size_var = tk.IntVar(value=384)
        self.min_bs_str = tk.StringVar(value=f"{initial_min_bs}×{initial_min_bs}")
        self.max_bs_str = tk.StringVar(value=f"{initial_max_bs}×{initial_max_bs}")
        self.auto_rd_var = tk.BooleanVar(value=True)
        self.path_entry_var = tk.StringVar(value=self.image_path or "")
        self.status_var = tk.StringVar(value="Forbereder transformtabeller...")

        self._build_layout()
        self._update_nav_buttons()

        self.bind("<Left>", self._on_key_prev)
        self.bind("<Right>", self._on_key_next)

        self.after(40, self._startup_and_run)

    def _startup_and_run(self):
        warmup_predictor_cache()
        self.start_analysis()

    def _build_layout(self):
        # --- Rad 1: Filopplasting og hurtignavigasjon ---
        file_bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        file_bar.pack(side=tk.TOP, fill=tk.X)

        self.btn_upload = ttk.Button(file_bar, text="Last opp bilde...", command=self._choose_image)
        self.btn_upload.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_prev = ttk.Button(file_bar, text="◀ Forrige", width=9, command=self._prev_image, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 3))

        self.btn_next = ttk.Button(file_bar, text="Neste ▶", width=9, command=self._next_image, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_synth = ttk.Button(file_bar, text="Syntetisk", command=self._use_synthetic)
        self.btn_synth.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(file_bar, text="Bildefil:").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_path = ttk.Entry(file_bar, textvariable=self.path_entry_var)
        self.entry_path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.entry_path.bind("<Return>", lambda _e: self._load_from_entry())

        self.btn_load_path = ttk.Button(file_bar, text="Åpne", width=6, command=self._load_from_entry)
        self.btn_load_path.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(file_bar, text="Maks px:").pack(side=tk.LEFT, padx=(2, 4))
        self.size_combo = ttk.Combobox(
            file_bar,
            values=[256, 384, 512, 768],
            width=5,
            state="readonly",
            textvariable=self.max_size_var,
        )
        self.size_combo.pack(side=tk.LEFT)
        self.size_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        # --- Rad 2: Kvadtre-skala, kvalitet og kjøreknapper ---
        ctrl = ttk.Frame(self, padding=(10, 2, 10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Min blokk:").pack(side=tk.LEFT)
        self.min_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.min_bs_str,
        )
        self.min_bs_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.min_bs_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ttk.Label(ctrl, text="Maks blokk:").pack(side=tk.LEFT)
        self.max_bs_combo = ttk.Combobox(
            ctrl,
            values=list(_BS_DISPLAY_TO_INT.keys()),
            width=6,
            state="readonly",
            textvariable=self.max_bs_str,
        )
        self.max_bs_combo.pack(side=tk.LEFT, padx=(4, 12))
        self.max_bs_combo.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ttk.Label(ctrl, text="Kvalitet (Q):").pack(side=tk.LEFT)
        self.q_val_lbl = ttk.Label(ctrl, text=str(self.quality_var.get()), width=3, font=("Segoe UI", 9, "bold"))
        self.q_scale = ttk.Scale(
            ctrl,
            from_=10,
            to=95,
            orient=tk.HORIZONTAL,
            length=135,
            command=self._on_quality_slide,
        )
        self.q_scale.set(self.quality_var.get())
        self.q_scale.pack(side=tk.LEFT, padx=(5, 4))
        self.q_val_lbl.pack(side=tk.LEFT, padx=(0, 12))

        self.chk_rd = ttk.Checkbutton(
            ctrl,
            text="Auto BD-Rate & Synergi (5×Q)",
            variable=self.auto_rd_var,
            command=self._on_toggle_auto_rd,
        )
        self.chk_rd.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_run = ttk.Button(ctrl, text="Kjør nå", command=lambda: self.start_analysis(force=True))
        self.btn_run.pack(side=tk.LEFT, padx=(0, 5))

        self.btn_cancel = ttk.Button(ctrl, text="Avbryt", command=self._cancel_analysis, state=tk.DISABLED)
        self.btn_cancel.pack(side=tk.LEFT, padx=(0, 5))

        self.btn_save = ttk.Button(ctrl, text="Lagre PNG", command=self._save_figures, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT)

        # --- KPI-kort ---
        kpi_bar = ttk.Frame(self, padding=(10, 3))
        kpi_bar.pack(side=tk.TOP, fill=tk.X)

        self.kpi_vars = {
            "vs_base": tk.StringVar(value="—"),
            "bd_rate": tk.StringVar(value="—"),
            "bpp": tk.StringVar(value="—"),
            "psnr": tk.StringVar(value="—"),
            "verified": tk.StringVar(value="—"),
        }
        kpi_defs = [
            ("Alle 3 vs. Base (QT+Intra)", "vs_base"),
            ("BD-Rate (Alle 3 vs. Base)", "bd_rate"),
            ("Bitrate (Base → Alle 3)", "bpp"),
            ("PSNR (Base → Alle 3)", "psnr"),
            ("Bit-eksakt dekoding", "verified"),
        ]
        for title, key in kpi_defs:
            box = ttk.LabelFrame(kpi_bar, text=title, padding=(8, 3))
            box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
            ttk.Label(box, textvariable=self.kpi_vars[key], font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)

        # --- Faner ---
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(4, 4))
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.tab_comp = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_comp, text="Alle 8 Kombinasjoner")

        self.tab_rd = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_rd, text="Rate-Distortion (Alle 8)")

        self.tab_synergy = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_synergy, text="2×2×2 Matrise & Synergi")

        self.tab_visual = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_visual, text="Visuell: Base vs. Alle 3")

        self.tab_table = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_table, text="Resultattabell (8 komb.)")
        self._build_table_tab()

        # --- Statuslinje nederst ---
        bottom = ttk.Frame(self, padding=(10, 5))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        self.progress = ttk.Progressbar(bottom, mode="determinate", maximum=100, length=220)
        self.progress.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(bottom, textvariable=self.status_var).pack(side=tk.LEFT)

    def _build_table_tab(self):
        cols = ("kode", "kombo", "bytes", "bpp", "endring", "psnr", "bdr", "bdp", "cclm", "verifisert")
        headings = {
            "kode": "Kode",
            "kombo": "Kombinasjon (Kvadtre + Intra)",
            "bytes": "Bytes",
            "bpp": "BPP",
            "endring": "vs Base (000)",
            "psnr": "PSNR (dB)",
            "bdr": "BD-Rate",
            "bdp": "BD-PSNR",
            "cclm": "CCLM-areal",
            "verifisert": "Dekoding",
        }
        widths = {
            "kode": 55, "kombo": 235, "bytes": 80, "bpp": 72, "endring": 98,
            "psnr": 84, "bdr": 86, "bdp": 86, "cclm": 88, "verifisert": 76,
        }

        frame = ttk.Frame(self.tab_table, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(frame, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=headings[c])
            anchor = tk.W if c == "kombo" else (tk.CENTER if c in ("kode", "verifisert") else tk.E)
            self.tree.column(c, width=widths[c], anchor=anchor)

        self.tree.tag_configure("base", background="#e8eff8")
        self.tree.tag_configure("j8", background="#f5f5f5")
        self.tree.tag_configure("best", background="#d8f0de", font=("Segoe UI", 9, "bold"))

        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def _on_quality_slide(self, value: str):
        q = int(round(float(value)))
        prev = self.quality_var.get()
        self.quality_var.set(q)
        self.q_val_lbl.config(text=str(q))
        if q != prev:
            if self._debounce_job is not None:
                self.after_cancel(self._debounce_job)
            self._debounce_job = self.after(180, self.start_analysis)

    def _on_toggle_auto_rd(self):
        if self.auto_rd_var.get() and self._active_state is not None and self._active_state.get("rd_by_combo") is None:
            self._trigger_lazy_rd()

    def _on_tab_changed(self, _event=None):
        current_tab = self.notebook.select()
        if current_tab in (str(self.tab_rd), str(self.tab_synergy)):
            if self._active_state is not None and self._active_state.get("rd_by_combo") is None and not self._rd_computing:
                self._trigger_lazy_rd()

    def _update_nav_buttons(self):
        state = tk.NORMAL if len(self.folder_images) > 1 else tk.DISABLED
        self.btn_prev.config(state=state)
        self.btn_next.config(state=state)

    def _on_key_prev(self, _event):
        if self.focus_get() is not self.entry_path and len(self.folder_images) > 1:
            self._prev_image()

    def _on_key_next(self, _event):
        if self.focus_get() is not self.entry_path and len(self.folder_images) > 1:
            self._next_image()

    def _step_folder_image(self, delta: int):
        if not self.folder_images or not self.image_path:
            return
        cur = os.path.abspath(self.image_path)
        try:
            idx = self.folder_images.index(cur)
        except ValueError:
            idx = 0
        nxt = self.folder_images[(idx + delta) % len(self.folder_images)]
        self.image_path = nxt
        self.path_entry_var.set(nxt)
        self.start_analysis()

    def _prev_image(self):
        self._step_folder_image(-1)

    def _next_image(self):
        self._step_folder_image(+1)

    def _choose_image(self):
        initial_dir = (
            os.path.dirname(self.image_path)
            if self.image_path and os.path.exists(os.path.dirname(self.image_path))
            else os.path.expanduser("~")
        )
        path = filedialog.askopenfilename(
            parent=self,
            title="Velg bildefil",
            initialdir=initial_dir,
            filetypes=[
                ("Bildefiler", "*.png *.PNG *.jpg *.JPG *.jpeg *.JPEG *.bmp *.BMP *.tif *.TIF *.tiff *.TIFF *.webp *.WEBP *.gif *.GIF"),
                ("Alle filer", "*.*"),
            ],
        )
        if path:
            self._select_and_run_path(path)

    def _load_from_entry(self):
        raw = self.path_entry_var.get().strip()
        if not raw:
            self._use_synthetic()
            return
        self._select_and_run_path(raw)

    def _select_and_run_path(self, raw_path: str):
        cleaned = os.path.abspath(clean_file_path(raw_path))
        if not os.path.isfile(cleaned):
            messagebox.showerror("Fil ikke funnet", f"Kunne ikke finne filen:\n{cleaned}")
            return
        self.image_path = cleaned
        self.path_entry_var.set(cleaned)
        self.folder_images = list_sibling_images(cleaned)
        self._update_nav_buttons()
        self.start_analysis()

    def _use_synthetic(self):
        self.image_path = None
        self.path_entry_var.set("")
        self.folder_images = []
        self._update_nav_buttons()
        self.start_analysis()

    def _cancel_analysis(self):
        self._cancel_event.set()
        self._rd_computing = False
        self.status_var.set("Avbrutt.")
        self.btn_cancel.config(state=tk.DISABLED)

    def _update_progress(self, run_id: int, pct: float, msg: str):
        def _apply():
            if run_id == self._run_id:
                self.progress.configure(value=pct)
                self.status_var.set(msg)
        self.after(0, _apply)

    def _make_cache_key(self, img_path: str | None, max_size: int, quality: int, min_bs: int, max_bs: int) -> tuple:
        if img_path and os.path.isfile(img_path):
            mtime = os.path.getmtime(img_path)
            return (os.path.abspath(img_path), mtime, max_size, quality, min_bs, max_bs)
        return ("__synthetic__", 0.0, max_size, quality, min_bs, max_bs)

    def start_analysis(self, force: bool = False):
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
            self._debounce_job = None

        min_bs = _BS_DISPLAY_TO_INT.get(self.min_bs_str.get(), 4)
        max_bs = _BS_DISPLAY_TO_INT.get(self.max_bs_str.get(), 32)
        if min_bs > max_bs:
            min_bs, max_bs = max_bs, min_bs
            self.min_bs_str.set(f"{min_bs}×{min_bs}")
            self.max_bs_str.set(f"{max_bs}×{max_bs}")

        self._cancel_event.set()
        self._rd_computing = False
        self._run_id += 1
        run_id = self._run_id

        quality = int(self.quality_var.get())
        max_size = int(self.max_size_var.get())
        img_path = self.image_path
        cache_key = self._make_cache_key(img_path, max_size, quality, min_bs, max_bs)
        self._active_cache_key = cache_key

        if not force and cache_key in self._result_cache:
            self._result_cache.move_to_end(cache_key)
            cached = self._result_cache[cache_key]
            self._active_state = cached
            self._render_stage1(run_id, cached, elapsed=0.0, from_cache=True)
            if cached.get("combo_results") is not None:
                self._render_stage2(run_id, cached, elapsed=0.0, from_cache=True)
            if cached.get("rd_by_combo") is not None:
                self._render_stage3_rd(run_id, cached, elapsed=0.0, from_cache=True)
            elif self.auto_rd_var.get() or self.notebook.select() in (str(self.tab_rd), str(self.tab_synergy)):
                self._trigger_lazy_rd()
            return

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        self.btn_cancel.config(state=tk.NORMAL)
        self.progress.configure(value=5)
        src_name = os.path.basename(img_path) if img_path else "Syntetisk testbilde"
        self.status_var.set(f"Laster {src_name} ...")

        want_rd_now = bool(
            self.auto_rd_var.get() or self.notebook.select() in (str(self.tab_rd), str(self.tab_synergy))
        )
        thread = threading.Thread(
            target=self._run_progressive_worker,
            args=(run_id, cancel_ev, cache_key, img_path, quality, max_size, min_bs, max_bs, want_rd_now),
            daemon=True,
        )
        self._worker_thread = thread
        thread.start()

    def _run_progressive_worker(
        self,
        run_id: int,
        cancel_ev: threading.Event,
        cache_key: tuple,
        img_path: str | None,
        quality: int,
        max_size: int,
        min_bs: int,
        max_bs: int,
        want_rd_now: bool,
    ):
        try:
            t0 = time.perf_counter()
            img = load_image(img_path, max_size=max_size)
            if cancel_ev.is_set():
                return

            src_name = os.path.basename(img_path) if img_path else "Syntetisk testbilde"

            # --- STEG 1: Base (000) og Beste (111) + Baseline 8x8 ref ---
            self._update_progress(run_id, 12, f"Steg 1/2: Koder {src_name} (Base QT+Intra & Alle 3)...")
            baseline_8 = compress_image(img, quality, 8, 8, use_prediction=False, need_maps=False, cancel_event=cancel_ev)
            res_000 = compress_image(
                img, quality, min_bs, max_bs, use_prediction=True,
                use_cclm=False, use_rdoq=False, use_cabac=False, need_maps=True, cancel_event=cancel_ev,
            )
            res_111 = compress_image(
                img, quality, min_bs, max_bs, use_prediction=True,
                use_cclm=True, use_rdoq=True, use_cabac=True, need_maps=True, cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return

            t_s1 = time.perf_counter() - t0
            state = {
                "src_name": src_name,
                "img": img,
                "quality": quality,
                "min_bs": min_bs,
                "max_bs": max_bs,
                "baseline_8": baseline_8,
                "res_000": res_000,
                "res_111": res_111,
                "combo_results": None,
                "rd_by_combo": None,
                "bd_rates": None,
                "bd_psnrs": None,
            }
            self.after(0, lambda st=state, dt=t_s1: self._render_stage1(run_id, st, dt))

            # --- STEG 2: Resterende 6 kombinasjoner ved valgt Q ---
            combo_results = {"000": res_000, "111": res_111}
            remaining = [row for row in IMPROVEMENT_COMBOS if row[0] not in combo_results]
            for idx_m, (code, short, _full, cclm, rdoq, cabac) in enumerate(remaining):
                if cancel_ev.is_set():
                    return
                pct = 35.0 + 55.0 * (idx_m / max(1, len(remaining)))
                self._update_progress(run_id, pct, f"Steg 2/2: Kombinasjon [{code}] {short}...")
                combo_results[code] = compress_image(
                    img, quality, min_bs, max_bs, use_prediction=True,
                    use_cclm=cclm, use_rdoq=rdoq, use_cabac=cabac,
                    verify_roundtrip=True, need_maps=False, cancel_event=cancel_ev,
                )

            if cancel_ev.is_set():
                return

            state["combo_results"] = combo_results
            t_s2 = time.perf_counter() - t0
            self.after(0, lambda st=state, ck=cache_key, dt=t_s2: self._finish_stage2(run_id, ck, st, dt, want_rd_now))

        except EncodeCancelled:
            return
        except Exception as exc:
            self.after(0, lambda err=exc: self._handle_error(run_id, err))

    def _trigger_lazy_rd(self):
        if self._active_state is None or self._rd_computing or self._active_state.get("combo_results") is None:
            return
        st = self._active_state
        run_id = self._run_id
        cancel_ev = self._cancel_event
        if cancel_ev.is_set():
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev

        self._rd_computing = True
        self.btn_cancel.config(state=tk.NORMAL)
        self.progress.configure(value=10)
        self.status_var.set("Beregner 5-punkts RD-kurve og BD-Rate for alle 8 kombinasjoner...")

        thread = threading.Thread(
            target=self._run_rd_worker,
            args=(run_id, cancel_ev, st),
            daemon=True,
        )
        thread.start()

    def _run_rd_worker(self, run_id: int, cancel_ev: threading.Event, st: dict):
        try:
            t0 = time.perf_counter()
            img = st["img"]
            min_bs = st["min_bs"]
            max_bs = st["max_bs"]
            q_cur = st["quality"]
            combo_q = st["combo_results"]

            rd_by_combo = {c: [] for c, *_ in IMPROVEMENT_COMBOS}
            total = len(_RD_QUALITIES) * len(IMPROVEMENT_COMBOS)
            done = 0

            for q in _RD_QUALITIES:
                for code, short, _full, cclm, rdoq, cabac in IMPROVEMENT_COMBOS:
                    if cancel_ev.is_set():
                        return
                    if q == q_cur and code in combo_q:
                        res = combo_q[code]
                    else:
                        self._update_progress(
                            run_id,
                            10.0 + 85.0 * (done / total),
                            f"RD & BD-Rate: [{code}] {short} ved Q={q}...",
                        )
                        res = compress_image(
                            img, q, min_bs, max_bs, use_prediction=True,
                            use_cclm=cclm, use_rdoq=rdoq, use_cabac=cabac,
                            verify_roundtrip=False, need_maps=False, cancel_event=cancel_ev,
                        )
                    rd_by_combo[code].append(res)
                    done += 1

            if cancel_ev.is_set():
                return

            base_rd = rd_by_combo["000"]
            bd_rates = {
                code: (0.0 if code == "000" else compute_bd_rate(base_rd, rd_by_combo[code]))
                for code, *_ in IMPROVEMENT_COMBOS
            }
            bd_psnrs = {
                code: (0.0 if code == "000" else compute_bd_psnr(base_rd, rd_by_combo[code]))
                for code, *_ in IMPROVEMENT_COMBOS
            }

            st["rd_by_combo"] = rd_by_combo
            st["bd_rates"] = bd_rates
            st["bd_psnrs"] = bd_psnrs
            dt = time.perf_counter() - t0
            self.after(0, lambda: self._render_stage3_rd(run_id, st, dt))
        except EncodeCancelled:
            return
        except Exception as exc:
            self.after(0, lambda err=exc: self._handle_error(run_id, err))

    def _embed_figure(self, tab: ttk.Frame, key: str, fig):
        for child in tab.winfo_children():
            child.destroy()

        if fig is None:
            ttk.Label(
                tab,
                text="Klikk på denne fanen (eller huk av 'Auto BD-Rate & Synergi') for å beregne alle 8 RD-kurvene.",
                padding=20,
            ).pack()
            return

        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_widgets[key] = (canvas, toolbar)

    def _render_stage1(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        self._active_state = st
        r0 = st["res_000"]
        r7 = st["res_111"]
        img = st["img"]

        sav = (r7.total_bytes / max(1, r0.total_bytes) - 1.0) * 100.0
        self.kpi_vars["vs_base"].set(f"{sav:+.1f}% ({r0.total_bytes:,} → {r7.total_bytes:,} B)")
        self.kpi_vars["bpp"].set(f"{r0.bpp:.3f} → {r7.bpp:.3f} bpp")
        self.kpi_vars["psnr"].set(f"{r0.psnr_db:.2f} → {r7.psnr_db:.2f} dB")
        self.kpi_vars["bd_rate"].set("beregner..." if st.get("bd_rates") is None else f"{st['bd_rates']['111']:+.1f}% ({st['bd_psnrs']['111']:+.2f} dB)")
        s1_ok = r0.roundtrip_verified and r7.roundtrip_verified
        self.kpi_vars["verified"].set("2/2 OK (laster resten...)" if (s1_ok and not from_cache) else ("OK" if s1_ok else "FEIL"))

        bdr_best = st["bd_rates"]["111"] if st.get("bd_rates") else None
        fig_vis = build_visual_improvement_fig(img, r0, r7, bd_rate_best=bdr_best)
        self.current_figs["fig4_visual_best_vs_base.png"] = fig_vis
        self._embed_figure(self.tab_visual, "visual", fig_vis)
        if st.get("rd_by_combo") is None:
            self._embed_figure(self.tab_rd, "rd", None)
            self._embed_figure(self.tab_synergy, "synergy", None)

        self.btn_save.config(state=tk.NORMAL)
        if not from_cache:
            self.progress.configure(value=35)
            self.status_var.set(f"Base & Alle 3 klar på {elapsed:.2f} s — beregner øvrige 6 kombinasjoner...")

    def _finish_stage2(self, run_id: int, cache_key: tuple, st: dict, elapsed: float, want_rd_now: bool):
        if run_id != self._run_id:
            return
        self._result_cache[cache_key] = st
        self._result_cache.move_to_end(cache_key)
        if len(self._result_cache) > self._max_result_cache:
            self._result_cache.popitem(last=False)

        self._render_stage2(run_id, st, elapsed, from_cache=False)
        if want_rd_now:
            self._trigger_lazy_rd()

    def _populate_table(self, st: dict):
        combo_results = st["combo_results"]
        base = combo_results["000"]
        b8 = st.get("baseline_8")
        bd_rates = st.get("bd_rates") or {}
        bd_psnrs = st.get("bd_psnrs") or {}

        for item in self.tree.get_children():
            self.tree.delete(item)

        if b8 is not None:
            chg_j8 = (b8.total_bytes / max(1, base.total_bytes) - 1.0) * 100.0
            self.tree.insert(
                "",
                tk.END,
                values=(
                    "J8",
                    "Ref: Baseline JPEG 8×8 (uten Intra)",
                    f"{b8.total_bytes:,}",
                    f"{b8.bpp:.3f}",
                    f"{chg_j8:+.2f}%",
                    f"{b8.psnr_db:.2f}",
                    "—",
                    "—",
                    "—",
                    "OK" if b8.roundtrip_verified else "FEIL",
                ),
                tags=("j8",),
            )

        for code, short, *_ in IMPROVEMENT_COMBOS:
            r = combo_results[code]
            chg = (r.total_bytes / max(1, base.total_bytes) - 1.0) * 100.0
            chg_str = "referanse" if code == "000" else f"{chg:+.2f}%"
            bdr_str = "referanse" if code == "000" else (f"{bd_rates[code]:+.2f}%" if code in bd_rates else "—")
            bdp_str = "referanse" if code == "000" else (f"{bd_psnrs[code]:+.2f} dB" if code in bd_psnrs else "—")
            tag = ("base",) if code == "000" else (("best",) if code == "111" else ())
            self.tree.insert(
                "",
                tk.END,
                values=(
                    code,
                    short,
                    f"{r.total_bytes:,}",
                    f"{r.bpp:.3f}",
                    chg_str,
                    f"{r.psnr_db:.2f}",
                    bdr_str,
                    bdp_str,
                    f"{r.chroma_cclm_pct:.1f}%",
                    "OK" if r.roundtrip_verified else "FEIL",
                ),
                tags=tag,
            )

    def _render_stage2(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        combo_results = st["combo_results"]
        all_ok = all(r.roundtrip_verified for r in combo_results.values())
        self.kpi_vars["verified"].set(f"{len(combo_results)}/{len(combo_results)} OK" if all_ok else "FEIL")

        fig_comp = build_combinations_comparison_fig(
            combo_results, st.get("bd_rates"), st.get("bd_psnrs"), baseline_8=st.get("baseline_8")
        )
        self.current_figs["fig1_combinations_comparison.png"] = fig_comp
        self._embed_figure(self.tab_comp, "comp", fig_comp)
        self._populate_table(st)

        self.progress.configure(value=100)
        self.btn_cancel.config(state=tk.DISABLED)
        if from_cache:
            self.status_var.set(f"Instant fra cache — {st['src_name']} (Q={st['quality']}).")
        else:
            self.status_var.set(f"Alle 8 kombinasjoner klare på {elapsed:.2f} s — {st['src_name']} (Q={st['quality']}).")

    def _render_stage3_rd(self, run_id: int, st: dict, elapsed: float, from_cache: bool = False):
        if run_id != self._run_id:
            return
        self._rd_computing = False
        bd_rates = st["bd_rates"]
        bd_psnrs = st["bd_psnrs"]

        self.kpi_vars["bd_rate"].set(f"{bd_rates['111']:+.1f}% ({bd_psnrs['111']:+.2f} dB)")

        # Oppdater sammenligningsfigur med BD-Rate-panel + lag RD og 2x2x2 synergi-matrise
        fig_comp = build_combinations_comparison_fig(
            st["combo_results"], bd_rates, bd_psnrs, baseline_8=st.get("baseline_8")
        )
        fig_rd = build_combinations_rd_fig(st["rd_by_combo"], bd_rates)
        fig_syn = build_synergy_matrix_fig(st["combo_results"], bd_rates, bd_psnrs)
        fig_vis = build_visual_improvement_fig(st["img"], st["res_000"], st["res_111"], bd_rate_best=bd_rates["111"])

        self.current_figs["fig1_combinations_comparison.png"] = fig_comp
        self.current_figs["fig2_combinations_rd_curve.png"] = fig_rd
        self.current_figs["fig3_improvement_synergy.png"] = fig_syn
        self.current_figs["fig4_visual_best_vs_base.png"] = fig_vis

        self._embed_figure(self.tab_comp, "comp", fig_comp)
        self._embed_figure(self.tab_rd, "rd", fig_rd)
        self._embed_figure(self.tab_synergy, "synergy", fig_syn)
        self._embed_figure(self.tab_visual, "visual", fig_vis)
        self._populate_table(st)

        self.progress.configure(value=100)
        self.btn_cancel.config(state=tk.DISABLED)
        if not from_cache:
            self.status_var.set(f"Alle 8 kombinasjoner + RD-kurve & synergi klare (+{elapsed:.2f} s) — {st['src_name']}.")

    def _handle_error(self, run_id: int, exc: Exception):
        if run_id != self._run_id:
            return
        self._rd_computing = False
        self.progress.configure(value=0)
        self.status_var.set(f"Feil: {exc}")
        self.btn_cancel.config(state=tk.DISABLED)
        messagebox.showerror("Feil under kjøring", str(exc))

    def _save_figures(self):
        if not self.current_figs:
            return
        out_dir = filedialog.askdirectory(
            parent=self,
            title="Velg mappe for å lagre PNG-diagrammer",
            initialdir=os.path.dirname(os.path.abspath(__file__)),
        )
        if not out_dir:
            return
        saved = save_all_figures(self.current_figs, out_dir)
        names = "\n".join(os.path.basename(p) for p in saved)
        messagebox.showinfo("Diagrammer lagret", f"Lagret {len(saved)} PNG-filer i:\n{out_dir}\n\n{names}")


def launch_gui(
    image_path: str | None = None,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
):
    app = QuadtreeIntraGUI(
        initial_image=image_path,
        initial_quality=quality,
        initial_min_bs=min_block_size,
        initial_max_bs=max_block_size,
    )
    app.mainloop()

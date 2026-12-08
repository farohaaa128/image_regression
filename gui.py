"""Tkinter GUI for "Image Regression Using Linear Regression".

The GUI contains NO regression logic. It builds a `config` dict, calls

    from pipeline import run_pipeline
    results = run_pipeline(img, config)

in a worker thread, and displays `results` (keys: see pipeline.py).
Missing keys are tolerated, so it also works with partial / stub pipelines.

Tabs: Images | Error Map | Histograms | Metrics | Compare
Buttons: Run, Save Results, Reset
Change the look by editing the PALETTE constants below.

Run:  python main.py      (or python gui.py)
"""
import csv
import json
import os
import queue
import threading
import time
import traceback
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import cv2
import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pipeline import run_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")

# ------------------------------------------------------------------ look & feel
BG = "#F1F4F9"          # window background
CARD = "#FFFFFF"        # cards / panels
HEADER = "#0F172A"      # top bar
HEADER_SUB = "#94A3B8"
ACCENT = "#2563EB"      # primary buttons, selection
ACCENT_DARK = "#1D4ED8"
ACCENT_SOFT = "#DBEAFE"
TEXT = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
IMG_BG = "#E8ECF3"      # behind images
GOOD = "#059669"
SERIES = ["#94A3B8", "#60A5FA", "#2563EB", "#10B981"]  # chart colors

# label shown to the user -> value written into config
NOISE = {"None": "none", "Gaussian": "gaussian",
         "Salt & Pepper": "salt_pepper", "Speckle": "speckle"}
DENOISE = {"Gaussian": "gaussian", "Median": "median", "Bilateral": "bilateral"}
EQUALIZE = {"Global": "global", "CLAHE": "clahe"}

DEFAULTS = {"noise_type": "None", "noise_level": 20, "denoise_on": False,
            "denoise_method": "Median", "eq_on": False, "eq_method": "Global",
            "mode": "coords", "degree": 3, "patch": "3"}

# (title, results key)
IMAGE_PANELS = [("Original", "original"), ("Noisy", "noisy"),
                ("Preprocessed (regression target)", "target"),
                ("Predicted", "pred")]

# comparison grid: (label for table, label for chart, use noise, use denoise, use equalize)
CMP_CASES = [("Original", "Original", False, False, False),
             ("+ Noise", "+ Noise", True, False, False),
             ("+ Noise + Denoise", "+ Noise\n+ Denoise", True, True, False),
             ("+ Noise + Denoise + HistEq", "+ Noise + Denoise\n+ HistEq", True, True, True)]


# ------------------------------------------------------------------ helpers
def imread(path):
    """Read an image (works with non-ASCII paths). Gray images come back 2-D."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot read this file as an image.")
    b, g, r = cv2.split(img)
    if np.array_equal(b, g) and np.array_equal(g, r):
        img = b  # it is really a grayscale image
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    buf.tofile(path)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def to_photo(img, box):
    """numpy image (BGR or gray) -> PhotoImage that fits in a box x box square."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    scale = box / max(h, w)
    interp = cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                     interpolation=interp)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV is BGR, PIL is RGB
    return ImageTk.PhotoImage(Image.fromarray(img))


def fmt(v, digits=4):
    if isinstance(v, (float, np.floating)):
        return "inf" if np.isinf(v) else f"{v:.{digits}f}"
    return str(v)


def get_target(res):
    """The image the regression was trained on (tolerates missing keys)."""
    for k in ("target", "equalized", "denoised", "noisy", "original"):
        if res.get(k) is not None:
            return res[k]
    return None


class LabeledScale(ttk.Frame):
    """ttk.Scale that snaps to integers and shows its value."""

    def __init__(self, parent, variable, lo, hi):
        super().__init__(parent, style="Card.TFrame")
        self.var, self._lock = variable, False
        self.scale = ttk.Scale(self, from_=lo, to=hi, orient="horizontal",
                               command=self._on_move)
        self.value = ttk.Label(self, width=3, anchor="e", style="Value.TLabel")
        self.scale.pack(side="left", fill="x", expand=True)
        self.value.pack(side="left", padx=(8, 0))
        variable.trace_add("write", self._sync)
        self._sync()

    def _on_move(self, v):
        if self._lock:
            return
        v = int(round(float(v)))
        if v != self.var.get():
            self.var.set(v)

    def _sync(self, *_):
        self._lock = True
        v = int(self.var.get())
        self.scale.set(v)
        self.value.configure(text=str(v))
        self._lock = False

    def set_enabled(self, enabled):
        self.scale.state(["!disabled"] if enabled else ["disabled"])
        self.value.configure(foreground=TEXT if enabled else MUTED)


# ------------------------------------------------------------------ app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Regression Using Linear Regression")
        self.minsize(1100, 740)
        self.geometry("1240x800")
        self.configure(bg=BG)

        self.img = None            # loaded image (BGR or gray, uint8)
        self.img_name = ""
        self.results = None
        self.last_config = None
        self.cmp = None            # comparison results
        self.running = False
        self.q = queue.Queue()
        self._photos = {}          # keep references or Tk drops the images
        self._tile_imgs = {}       # raw numpy image per tile (for re-scaling)
        self._tile_box = {}
        self._resize_job = None

        self._apply_style()
        self._make_vars()
        self._build_header()
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_controls()
        self._build_tabs()
        self._build_status()
        self._update_states()

    # ---------------------------------------------------------- style
    def _apply_style(self):
        fams = set(tkfont.families(self))
        fam = next((f for f in ("Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter",
                                "DejaVu Sans", "Arial") if f in fams), "TkDefaultFont")
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=fam, size=10)
        self.F = lambda size=10, weight="normal": (fam, size, weight)

        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=self.F(), bordercolor=BORDER,
                    focuscolor=BG)
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("TLabel", background=BG)
        s.configure("Card.TLabel", background=CARD)
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=self.F(9))
        s.configure("Section.TLabel", background=CARD, foreground=MUTED, font=self.F(9, "bold"))
        s.configure("Value.TLabel", background=CARD, foreground=TEXT, font=self.F(9, "bold"))
        s.configure("Status.TLabel", background=CARD, foreground=MUTED)
        s.configure("Kpi.TLabel", background=CARD, foreground=ACCENT, font=self.F(22, "bold"))
        s.configure("KpiCap.TLabel", background=CARD, foreground=MUTED, font=self.F(9))

        s.configure("Card.TCheckbutton", background=CARD, focuscolor=CARD, font=self.F(10))
        s.configure("Card.TRadiobutton", background=CARD, focuscolor=CARD, font=self.F(10))
        for w in ("Card.TCheckbutton", "Card.TRadiobutton"):
            s.map(w, background=[("active", CARD)], foreground=[("disabled", MUTED)],
                  indicatorcolor=[("selected", ACCENT), ("!selected", "#FFFFFF")])

        s.configure("TButton", background="#E2E8F0", foreground=TEXT, padding=(12, 7),
                    borderwidth=0, relief="flat", font=self.F(10))
        s.map("TButton", background=[("active", "#CBD5E1"), ("disabled", "#F1F5F9")],
              foreground=[("disabled", "#94A3B8")])
        s.configure("Accent.TButton", background=ACCENT, foreground="#FFFFFF",
                    padding=(12, 9), font=self.F(11, "bold"))
        s.map("Accent.TButton", background=[("active", ACCENT_DARK), ("disabled", "#93C5FD")],
              foreground=[("disabled", "#FFFFFF")])

        s.configure("TCombobox", fieldbackground="#FFFFFF", background="#E2E8F0",
                    arrowcolor=MUTED, padding=4, bordercolor=BORDER)
        s.map("TCombobox", fieldbackground=[("disabled", "#F1F5F9"), ("readonly", "#FFFFFF")],
              foreground=[("disabled", "#94A3B8")], bordercolor=[("focus", ACCENT)])
        self.option_add("*TCombobox*Listbox.font", self.F())
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

        s.configure("Horizontal.TScale", background=CARD, troughcolor=BORDER,
                    bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)
        s.map("Horizontal.TScale", background=[("disabled", CARD)])
        s.configure("Horizontal.TProgressbar", troughcolor=BORDER, background=ACCENT,
                    bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)

        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background="#E2E8F0", foreground=MUTED,
                    padding=(18, 9), borderwidth=0, font=self.F(10, "bold"))
        s.map("TNotebook.Tab", background=[("selected", CARD)],
              foreground=[("selected", ACCENT)])

        s.configure("Treeview", background=CARD, fieldbackground=CARD, rowheight=27,
                    borderwidth=0, font=self.F(10))
        s.configure("Treeview.Heading", background="#F1F5F9", foreground=MUTED,
                    font=self.F(9, "bold"), relief="flat", padding=6)
        s.map("Treeview", background=[("selected", ACCENT_SOFT)],
              foreground=[("selected", TEXT)])

    def _card(self, parent, title=None):
        """White rounded-looking panel with a small caps title. Returns the body frame."""
        outer = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        body = ttk.Frame(outer, style="Card.TFrame", padding=(12, 6, 12, 8))
        if title:
            ttk.Label(body, text=title.upper(), style="Section.TLabel").grid(
                row=0, column=0, columnspan=2, sticky="w", pady=(0, 3))
        body.pack(fill="both", expand=True)
        body.outer = outer
        return body

    # ---------------------------------------------------------- variables
    def _make_vars(self):
        d = DEFAULTS
        self.noise_type = tk.StringVar(value=d["noise_type"])
        self.noise_level = tk.IntVar(value=d["noise_level"])
        self.denoise_on = tk.BooleanVar(value=d["denoise_on"])
        self.denoise_method = tk.StringVar(value=d["denoise_method"])
        self.eq_on = tk.BooleanVar(value=d["eq_on"])
        self.eq_method = tk.StringVar(value=d["eq_method"])
        self.mode = tk.StringVar(value=d["mode"])
        self.degree = tk.IntVar(value=d["degree"])
        self.patch = tk.StringVar(value=d["patch"])
        self.sample = tk.StringVar()
        self.cmp_metric = tk.StringVar(value="RMSE")
        self.status = tk.StringVar(value="Ready. Load an image to start.")
        self.file_info = tk.StringVar(value="No image loaded")

    # ---------------------------------------------------------- header
    def _build_header(self):
        bar = tk.Frame(self, bg=HEADER, height=58)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.grid_propagate(False)
        bar.columnconfigure(1, weight=1)
        tk.Label(bar, text="▦", bg=ACCENT, fg="white", font=self.F(16, "bold"),
                 width=3).grid(row=0, column=0, rowspan=2, sticky="ns")
        tk.Label(bar, text="Image Regression", bg=HEADER, fg="white",
                 font=self.F(15, "bold")).grid(row=0, column=1, sticky="sw", padx=14)
        tk.Label(bar, text="Predict & reconstruct pixels with Linear Regression  •  "
                           "MSE / RMSE error analysis", bg=HEADER, fg=HEADER_SUB,
                 font=self.F(9)).grid(row=1, column=1, sticky="nw", padx=14)

    # ---------------------------------------------------------- left panel
    def _build_controls(self):
        left = ttk.Frame(self, padding=(12, 10, 6, 6))
        left.grid(row=1, column=0, sticky="ns")
        # action buttons are packed first (at the bottom) so they never get clipped
        actions = ttk.Frame(left)
        actions.pack(side="bottom", fill="x")

        # image
        c = self._card(left, "Image")
        c.outer.pack(fill="x", pady=(0, 5))
        self.load_btn = ttk.Button(c, text="Load Image...", command=self.on_load)
        self.load_btn.grid(row=1, column=0, columnspan=2, sticky="ew")
        samples = []
        if os.path.isdir(DATA_DIR):
            samples = sorted(x for x in os.listdir(DATA_DIR)
                             if x.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        self.sample_box = ttk.Combobox(c, textvariable=self.sample, values=samples,
                                       state="readonly", width=24)
        self.sample_box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        self.sample_box.bind("<<ComboboxSelected>>", self.on_sample)
        ttk.Label(c, textvariable=self.file_info, style="Muted.TLabel",
                  wraplength=230).grid(row=3, column=0, columnspan=2, sticky="w")
        c.columnconfigure(0, weight=1)

        # noise
        c = self._card(left, "Noise")
        c.outer.pack(fill="x", pady=(0, 5))
        ttk.Label(c, text="Type", style="Card.TLabel").grid(row=1, column=0, sticky="w")
        cb = ttk.Combobox(c, textvariable=self.noise_type, values=list(NOISE),
                          state="readonly", width=16)
        cb.grid(row=1, column=1, sticky="ew", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._update_states())
        ttk.Label(c, text="Level", style="Card.TLabel").grid(row=2, column=0, sticky="w")
        self.noise_scale = LabeledScale(c, self.noise_level, 0, 100)
        self.noise_scale.grid(row=2, column=1, sticky="ew", pady=2)
        c.columnconfigure(1, weight=1)

        # preprocessing
        c = self._card(left, "Preprocessing")
        c.outer.pack(fill="x", pady=(0, 5))
        ttk.Checkbutton(c, text="Noise Reduction", variable=self.denoise_on,
                        style="Card.TCheckbutton", command=self._update_states
                        ).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(c, text="Method", style="Card.TLabel").grid(row=2, column=0, sticky="w")
        self.denoise_box = ttk.Combobox(c, textvariable=self.denoise_method,
                                        values=list(DENOISE), state="readonly", width=16)
        self.denoise_box.grid(row=2, column=1, sticky="ew", pady=2)
        ttk.Checkbutton(c, text="Histogram Equalization", variable=self.eq_on,
                        style="Card.TCheckbutton", command=self._update_states
                        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(c, text="Method", style="Card.TLabel").grid(row=4, column=0, sticky="w")
        self.eq_box = ttk.Combobox(c, textvariable=self.eq_method, values=list(EQUALIZE),
                                   state="readonly", width=16)
        self.eq_box.grid(row=4, column=1, sticky="ew", pady=2)
        c.columnconfigure(1, weight=1)

        # regression
        c = self._card(left, "Regression")
        c.outer.pack(fill="x", pady=(0, 5))
        ttk.Radiobutton(c, text="Coordinates (polynomial)", value="coords",
                        variable=self.mode, style="Card.TRadiobutton",
                        command=self._update_states).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(c, text="Patch (neighbours)", value="patch",
                        variable=self.mode, style="Card.TRadiobutton",
                        command=self._update_states).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(c, text="Degree", style="Card.TLabel").grid(row=3, column=0, sticky="w",
                                                              pady=(6, 0))
        self.degree_scale = LabeledScale(c, self.degree, 1, 10)
        self.degree_scale.grid(row=3, column=1, sticky="ew", pady=(6, 0))
        ttk.Label(c, text="Patch size", style="Card.TLabel").grid(row=4, column=0, sticky="w")
        self.patch_box = ttk.Combobox(c, textvariable=self.patch, values=["3", "5", "7"],
                                      state="readonly", width=6)
        self.patch_box.grid(row=4, column=1, sticky="w", pady=2)
        c.columnconfigure(1, weight=1)

        # actions
        self.run_btn = ttk.Button(actions, text="▶  Run", style="Accent.TButton",
                                  command=self.on_run)
        self.run_btn.pack(fill="x", pady=(4, 6))
        row = ttk.Frame(actions)
        row.pack(fill="x")
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)
        self.save_btn = ttk.Button(row, text="Save Results", command=self.on_save,
                                   state="disabled")
        self.save_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.reset_btn = ttk.Button(row, text="Reset", command=self.on_reset)
        self.reset_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

    # ---------------------------------------------------------- right panel
    def _build_tabs(self):
        self.nb = ttk.Notebook(self)
        self.nb.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(12, 6))

        # Images: 2x2 tiles that rescale with the window
        tab = ttk.Frame(self.nb, padding=10, style="Card.TFrame")
        self.nb.add(tab, text="Images")
        self.img_labels = {}
        for i, (title, key) in enumerate(IMAGE_PANELS):
            tile = tk.Frame(tab, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            tile.grid(row=i // 2, column=i % 2, sticky="nsew", padx=6, pady=6)
            ttk.Label(tile, text=title, style="Section.TLabel").pack(anchor="w", padx=10,
                                                                    pady=(8, 4))
            holder = tk.Frame(tile, bg=IMG_BG, width=150, height=150)
            holder.pack(fill="both", expand=True, padx=10, pady=(0, 10))
            holder.pack_propagate(False)   # size comes from the grid, not from the image
            lab = tk.Label(holder, text="No result yet", bg=IMG_BG, fg=MUTED, font=self.F())
            lab.pack(fill="both", expand=True)
            holder.bind("<Configure>", lambda e: self._schedule_rescale())
            self.img_labels[key] = lab
        for k in range(2):
            tab.columnconfigure(k, weight=1, uniform="tiles")
            tab.rowconfigure(k, weight=1, uniform="tiles")

        # Error map + Histograms (matplotlib)
        self.err_fig, self.err_canvas = self._mpl_tab("Error Map")
        self.hist_fig, self.hist_canvas = self._mpl_tab("Histograms")

        self._build_metrics_tab()
        self._build_compare_tab()

    def _mpl_tab(self, title):
        tab = ttk.Frame(self.nb, style="Card.TFrame", padding=6)
        self.nb.add(tab, text=title)
        fig = Figure(figsize=(6, 4), dpi=100, facecolor=CARD)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.get_tk_widget().configure(bg=CARD)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    def _build_metrics_tab(self):
        tab = ttk.Frame(self.nb, style="Card.TFrame", padding=12)
        self.nb.add(tab, text="Metrics")
        row = ttk.Frame(tab, style="Card.TFrame")
        row.pack(fill="x", pady=(0, 10))
        self.kpi = {}
        for i, (key, cap) in enumerate([("rmse", "RMSE"), ("mse", "MSE"), ("psnr", "PSNR (dB)")]):
            box = tk.Frame(row, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            box.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0))
            row.columnconfigure(i, weight=1, uniform="kpi")
            v = ttk.Label(box, text="—", style="Kpi.TLabel")
            v.pack(anchor="w", padx=14, pady=(10, 0))
            ttk.Label(box, text=cap + "  vs original image", style="KpiCap.TLabel").pack(
                anchor="w", padx=14, pady=(0, 10))
            self.kpi[key] = v
        self.metrics_tree = ttk.Treeview(tab, columns=("value",), selectmode="none")
        self.metrics_tree.heading("#0", text="Metric", anchor="w")
        self.metrics_tree.heading("value", text="Value", anchor="e")
        self.metrics_tree.column("#0", width=300)
        self.metrics_tree.column("value", width=160, anchor="e")
        self.metrics_tree.tag_configure("hdr", font=self.F(10, "bold"), background="#F1F5F9")
        self.metrics_tree.pack(fill="both", expand=True)

    def _build_compare_tab(self):
        tab = ttk.Frame(self.nb, style="Card.TFrame", padding=12)
        self.nb.add(tab, text="Compare")
        bar = ttk.Frame(tab, style="Card.TFrame")
        bar.pack(fill="x")
        self.cmp_btn = ttk.Button(bar, text="Run Comparison", style="Accent.TButton",
                                  command=self.on_compare)
        self.cmp_btn.pack(side="left")
        self.cmp_export_btn = ttk.Button(bar, text="Export CSV", command=self.on_export_compare,
                                         state="disabled")
        self.cmp_export_btn.pack(side="left", padx=8)
        ttk.Label(bar, text="Show", style="Card.TLabel").pack(side="left", padx=(16, 4))
        mb = ttk.Combobox(bar, textvariable=self.cmp_metric, values=["RMSE", "MSE", "PSNR"],
                          state="readonly", width=7)
        mb.pack(side="left")
        mb.bind("<<ComboboxSelected>>", lambda e: self._show_compare())
        self.cmp_info = tk.StringVar(
            value="Runs 4 preprocessing cases x 4 regression methods on the loaded image "
                  "(grayscale) using your noise / denoise / equalize choices.")
        ttk.Label(tab, textvariable=self.cmp_info, style="Muted.TLabel",
                  wraplength=760).pack(anchor="w", pady=(8, 8))

        self.cmp_tree = ttk.Treeview(tab, selectmode="none", height=5)
        self.cmp_tree.heading("#0", text="Case", anchor="w")
        self.cmp_tree.column("#0", width=210)
        self.cmp_tree.pack(fill="x")
        self.cmp_fig = Figure(figsize=(6, 3), dpi=100, facecolor=CARD)
        self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=tab)
        self.cmp_canvas.get_tk_widget().configure(bg=CARD)
        self.cmp_canvas.get_tk_widget().pack(fill="both", expand=True, pady=(8, 0))

    def _build_status(self):
        bar = tk.Frame(self, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Label(bar, textvariable=self.status, style="Status.TLabel").pack(
            side="left", padx=12, pady=5)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=180)
        self.progress.pack(side="right", padx=12)

    # ---------------------------------------------------------- enable/disable
    def _update_states(self):
        ro = lambda b: "readonly" if b else "disabled"
        self.noise_scale.set_enabled(NOISE[self.noise_type.get()] != "none")
        self.denoise_box.configure(state=ro(self.denoise_on.get()))
        self.eq_box.configure(state=ro(self.eq_on.get()))
        coords = self.mode.get() == "coords"
        self.degree_scale.set_enabled(coords)
        self.patch_box.configure(state=ro(not coords))

    def _set_busy(self, busy):
        self.running = busy
        free = "disabled" if busy else "normal"
        for b in (self.run_btn, self.load_btn, self.reset_btn, self.cmp_btn):
            b.configure(state=free)
        self.sample_box.configure(state="disabled" if busy else "readonly")
        self.save_btn.configure(state="disabled" if busy or self.results is None else "normal")
        self.cmp_export_btn.configure(
            state="disabled" if busy or self.cmp is None else "normal")
        if busy:
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)  # empty bar when idle

    # ---------------------------------------------------------- image tiles
    def _set_tile(self, key, img, empty_text="Not applied"):
        lab = self.img_labels[key]
        if img is None:
            self._tile_imgs.pop(key, None)
            self._photos.pop(key, None)
            lab.configure(image="", text=empty_text)
        else:
            self._tile_imgs[key] = img
            self._render_tile(key)

    def _tile_box_size(self, key):
        lab = self.img_labels[key]
        return max(100, min(lab.winfo_width(), lab.winfo_height()) - 8)

    def _render_tile(self, key):
        img = self._tile_imgs.get(key)
        if img is None:
            return
        box = self._tile_box_size(key)
        self._tile_box[key] = box
        self._photos[key] = photo = to_photo(img, box)
        self.img_labels[key].configure(image=photo, text="")

    def _schedule_rescale(self):
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(120, self._rescale_tiles)

    def _rescale_tiles(self):
        self._resize_job = None
        for key in list(self._tile_imgs):
            if abs(self._tile_box_size(key) - self._tile_box.get(key, 0)) > 6:
                self._render_tile(key)

    # ---------------------------------------------------------- loading
    def _set_image(self, img, name):
        self.img, self.img_name = img, name
        kind = "color" if img.ndim == 3 else "grayscale"
        self.file_info.set(f"{name}  •  {img.shape[1]}x{img.shape[0]}  •  {kind}")
        self.status.set("Image loaded. Choose settings and press Run.")
        self._set_tile("original", img)

    def on_load(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All", "*.*")])
        if path:
            self.sample.set("")  # the combobox lists only data/ samples
            self._load_path(path)

    def on_sample(self, _event=None):
        self._load_path(os.path.join(DATA_DIR, self.sample.get()))

    def _load_path(self, path):
        try:
            self._set_image(imread(path), os.path.basename(path))
        except Exception as e:
            messagebox.showerror("Cannot load image", str(e))

    # ---------------------------------------------------------- config / run
    def get_config(self):
        return {
            "noise": NOISE[self.noise_type.get()],
            "noise_level": int(self.noise_level.get()),
            "denoise": DENOISE[self.denoise_method.get()] if self.denoise_on.get() else "none",
            "ksize": 3,
            "equalize": bool(self.eq_on.get()),
            "equalize_method": EQUALIZE[self.eq_method.get()],
            "mode": self.mode.get(),
            "degree": int(self.degree.get()),
            "patch": int(self.patch.get()),
        }

    def on_run(self):
        if self.running:
            return
        if self.img is None:
            messagebox.showwarning("No image", "Please load an image first.")
            return
        cfg = self.get_config()
        self.last_config = cfg
        self.status.set("Running...")
        self._set_busy(True)
        threading.Thread(target=self._worker, args=(self.img.copy(), cfg),
                         daemon=True).start()
        self.after(100, self._poll)

    def _worker(self, img, cfg):  # runs in a background thread: NO Tk calls here
        t0 = time.perf_counter()
        try:
            self.q.put(("run_ok", run_pipeline(img, cfg), time.perf_counter() - t0))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}", traceback.format_exc()))

    def _poll(self):
        finished = False
        try:
            while True:
                kind, a, b = self.q.get_nowait()
                if kind == "cmp_progress":
                    self.status.set(f"Comparison: {a} / {b} runs done...")
                elif kind == "run_ok":
                    self.results = a
                    self._set_busy(False)
                    self._show_results(a, b)
                    finished = True
                elif kind == "cmp_done":
                    self.cmp = a
                    self._set_busy(False)
                    self._show_compare()
                    self.status.set(f"Comparison finished in {b:.1f}s")
                    finished = True
                else:  # error
                    self._set_busy(False)
                    self.status.set("Error: " + a)
                    print(b)  # full traceback in the console for debugging
                    messagebox.showerror("Pipeline error", a)
                    finished = True
        except queue.Empty:
            pass
        if not finished:
            self.after(100, self._poll)

    # ---------------------------------------------------------- display
    def _show_results(self, res, elapsed):
        self._show_images(res)
        self._show_error_map(res)
        self._show_histograms(res)
        self._show_metrics(res)
        rmse = (res.get("metrics") or {}).get("rmse")
        note = " ".join(res.get("notes") or [])
        msg = f"Done in {elapsed:.2f}s"
        if rmse is not None:
            msg += f"  |  RMSE vs original: {rmse:.2f}"
        self.status.set((msg + "  |  " + note).strip(" |"))

    def _show_images(self, res):
        res = dict(res, target=get_target(res))
        for _title, key in IMAGE_PANELS:
            self._set_tile(key, res.get(key))

    def _style_axes(self, ax, size=9):
        ax.set_facecolor(CARD)
        ax.tick_params(colors=MUTED, labelsize=size)
        for sp in ax.spines.values():
            sp.set_color(BORDER)

    def _show_error_map(self, res):
        err = res.get("error_map")
        if err is None and res.get("pred") is not None:
            err = np.abs(get_target(res).astype(float) - res["pred"].astype(float))
        self.err_fig.clear()
        if err is not None:
            if err.ndim == 3:
                err = err.mean(axis=2)
            ax = self.err_fig.add_subplot(111)
            im = ax.imshow(err, cmap="hot", vmin=0, vmax=max(float(err.max()), 1.0))
            ax.set_title("Error map  |target - predicted|", color=TEXT, fontsize=11)
            ax.axis("off")
            cb = self.err_fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(colors=MUTED, labelsize=8)
        self.err_canvas.draw()

    def _show_histograms(self, res):
        panels = [("Original", res.get("original"), "#64748B"),
                  ("Preprocessed (target)", get_target(res), ACCENT),
                  ("Predicted", res.get("pred"), GOOD)]
        self.hist_fig.clear()
        axes = self.hist_fig.subplots(1, 3)
        for ax, (title, img, color) in zip(axes, panels):
            self._style_axes(ax, 8)
            if img is not None:
                ax.hist(to_gray(img).ravel(), bins=64, range=(0, 255), color=color)
            ax.set_title(title, fontsize=10, color=TEXT)
            ax.set_xlim(0, 255)
            ax.set_xlabel("Pixel value", fontsize=8, color=MUTED)
        self.hist_fig.tight_layout()
        self.hist_canvas.draw()

    def _show_metrics(self, res):
        m = res.get("metrics") or {}
        for key, lab in self.kpi.items():
            v = m.get(key)
            lab.configure(text="—" if v is None else fmt(v, 2))
        t = self.metrics_tree
        t.delete(*t.get_children())

        def section(title, d):
            if not d:
                return
            t.insert("", "end", text=title, tags=("hdr",))
            for k, v in d.items():
                t.insert("", "end", text="    " + str(k).upper(), values=(fmt(v),))

        section("Error vs ORIGINAL clean image", res.get("metrics"))
        section("Error vs preprocessed TARGET", res.get("metrics_target"))
        section("Training info", res.get("info"))
        if self.last_config:
            section("Settings used", self.last_config)

    # ---------------------------------------------------------- compare
    def _compare_plan(self):
        """Build the (case, method) grid from the current sidebar settings."""
        base = self.get_config()
        noise = base["noise"] if base["noise"] != "none" else "gaussian"
        den = base["denoise"] if base["denoise"] != "none" else "median"
        degree = base["degree"] if base["degree"] > 1 else 3
        methods = [("Linear (deg 1)", {"mode": "coords", "degree": 1}),
                   (f"Poly (deg {degree})", {"mode": "coords", "degree": degree}),
                   ("Patch 3x3", {"mode": "patch", "patch": 3}),
                   ("Patch 5x5", {"mode": "patch", "patch": 5})]
        jobs = []
        for ci, (_t, _c, use_noise, use_den, use_eq) in enumerate(CMP_CASES):
            for mi, (_name, mcfg) in enumerate(methods):
                cfg = dict(base, **mcfg)
                cfg["noise"] = noise if use_noise else "none"
                cfg["denoise"] = den if use_den else "none"
                cfg["equalize"] = use_eq
                jobs.append((ci, mi, cfg))
        used = f"noise: {noise} (level {base['noise_level']}), denoise: {den}, " \
               f"equalize: {base['equalize_method']}"
        return [m[0] for m in methods], jobs, used

    def on_compare(self):
        if self.running:
            return
        if self.img is None:
            messagebox.showwarning("No image", "Please load an image first.")
            return
        methods, jobs, used = self._compare_plan()
        self._cmp_meta = {"methods": methods, "used": used}
        self.status.set(f"Comparison: 0 / {len(jobs)} runs done...")
        self._set_busy(True)
        threading.Thread(target=self._cmp_worker, args=(to_gray(self.img).copy(), jobs),
                         daemon=True).start()
        self.after(100, self._poll)

    def _cmp_worker(self, img, jobs):  # background thread: NO Tk calls here
        t0 = time.perf_counter()
        values = {}
        try:
            for n, (ci, mi, cfg) in enumerate(jobs, 1):
                res = run_pipeline(img, cfg)
                values[(ci, mi)] = {k: float(v) for k, v in (res.get("metrics") or {}).items()
                                    if isinstance(v, (int, float, np.number))}
                self.q.put(("cmp_progress", n, len(jobs)))
            out = {"values": values, **self._cmp_meta}
            self.q.put(("cmp_done", out, time.perf_counter() - t0))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}", traceback.format_exc()))

    def _show_compare(self):
        c = self.cmp
        t, fig = self.cmp_tree, self.cmp_fig
        t.delete(*t.get_children())
        fig.clear()
        if not c:
            t.configure(columns=())
            self.cmp_canvas.draw()
            return
        metric = self.cmp_metric.get().lower()
        methods, values = c["methods"], c["values"]
        better = max if metric == "psnr" else min
        self.cmp_info.set("Error of the predicted image vs the ORIGINAL clean image "
                          f"(grayscale, {c['used']}). "
                          + ("Higher PSNR is better." if metric == "psnr"
                             else "Lower is better."))

        cols = [f"m{i}" for i in range(len(methods))] + ["best"]
        t.configure(columns=cols)
        # minwidth + stretch=False: Tk squeezes columns to 20px while the tab is hidden
        t.column("#0", width=230, minwidth=190, stretch=True)
        for i, name in enumerate(methods):
            t.heading(f"m{i}", text=name, anchor="e")
            t.column(f"m{i}", width=115, minwidth=105, anchor="e", stretch=False)
        t.heading("best", text="Best", anchor="w")
        t.column("best", width=150, minwidth=140, anchor="w", stretch=False)
        grid = []
        for ci, (title, _c, *_r) in enumerate(CMP_CASES):
            row = [values.get((ci, mi), {}).get(metric) for mi in range(len(methods))]
            grid.append(row)
            ok = [v for v in row if v is not None]
            best = methods[row.index(better(ok))] if ok else "—"
            t.insert("", "end", text=title, values=[
                "—" if v is None else fmt(v, 2) for v in row] + ["★ " + best])

        ax = fig.add_subplot(111)
        self._style_axes(ax)
        n = len(methods)
        w = 0.8 / n
        for mi, name in enumerate(methods):
            ys = [(grid[ci][mi] if grid[ci][mi] is not None else 0) for ci in range(len(CMP_CASES))]
            ax.bar(np.arange(len(CMP_CASES)) + (mi - (n - 1) / 2) * w, ys, w * 0.92,
                   label=name, color=SERIES[mi % len(SERIES)])
        ax.set_xticks(range(len(CMP_CASES)))
        ax.set_xticklabels([cc[1] for cc in CMP_CASES], fontsize=8, color=TEXT)
        ax.set_ylabel(self.cmp_metric.get() + (" (dB)" if metric == "psnr" else ""),
                      color=MUTED, fontsize=9)
        ax.grid(axis="y", color=BORDER, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, frameon=False, ncol=n, loc="upper center",
                  bbox_to_anchor=(0.5, 1.12))
        fig.tight_layout()
        self.cmp_canvas.draw()

    def _compare_rows(self):
        c = self.cmp
        header = ["case", "method", "mse", "rmse", "psnr"]
        rows = []
        for ci, (title, *_rest) in enumerate(CMP_CASES):
            for mi, name in enumerate(c["methods"]):
                m = c["values"].get((ci, mi), {})
                rows.append([title, name, m.get("mse"), m.get("rmse"), m.get("psnr")])
        return header, rows

    def on_export_compare(self):
        if not self.cmp:
            messagebox.showinfo("Nothing to export", "Run the comparison first.")
            return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Export comparison", defaultextension=".csv", initialdir=RESULTS_DIR,
            initialfile=datetime.now().strftime("compare_%Y%m%d_%H%M%S.csv"),
            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            header, rows = self._compare_rows()
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        self.status.set(f"Comparison exported to {path}")

    # ---------------------------------------------------------- reset
    def on_reset(self):
        if self.running:
            return
        d = DEFAULTS
        self.noise_type.set(d["noise_type"])
        self.noise_level.set(d["noise_level"])
        self.denoise_on.set(d["denoise_on"])
        self.denoise_method.set(d["denoise_method"])
        self.eq_on.set(d["eq_on"])
        self.eq_method.set(d["eq_method"])
        self.mode.set(d["mode"])
        self.degree.set(d["degree"])
        self.patch.set(d["patch"])
        self.cmp_metric.set("RMSE")
        self._update_states()

        self.results = self.last_config = self.cmp = None
        for _title, key in IMAGE_PANELS:  # keep the loaded image visible
            self._set_tile(key, self.img if key == "original" else None,
                           empty_text="No result yet")
        self.err_fig.clear()
        self.err_canvas.draw()
        self.hist_fig.clear()
        self.hist_canvas.draw()
        for lab in self.kpi.values():
            lab.configure(text="—")
        self.metrics_tree.delete(*self.metrics_tree.get_children())
        self._show_compare()
        self.save_btn.configure(state="disabled")
        self.cmp_export_btn.configure(state="disabled")
        self.status.set("Settings and results reset." if self.img is not None
                        else "Ready. Load an image to start.")

    # ---------------------------------------------------------- save
    def on_save(self):
        res = self.results
        if not res:
            messagebox.showinfo("Nothing to save", "Run the pipeline first.")
            return
        try:
            folder = os.path.join(RESULTS_DIR, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
            os.makedirs(folder, exist_ok=True)
            res = dict(res, target=get_target(res))
            for key, name in [("original", "original"), ("noisy", "noisy"),
                              ("denoised", "denoised"), ("equalized", "equalized"),
                              ("target", "preprocessed"), ("pred", "predicted")]:
                if res.get(key) is not None:
                    imwrite(os.path.join(folder, f"{name}.png"), res[key])
            if res.get("error_map") is not None:
                imwrite(os.path.join(folder, "error_map.png"),
                        cv2.applyColorMap(res["error_map"], cv2.COLORMAP_HOT))
            with open(os.path.join(folder, "metrics.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["section", "metric", "value"])
                for sec in ("metrics", "metrics_target", "info"):
                    for k, v in (res.get(sec) or {}).items():
                        w.writerow([sec, k, v])
            with open(os.path.join(folder, "config.json"), "w") as f:
                json.dump({"image": self.img_name, **(self.last_config or {})}, f, indent=2)
            if self.cmp:
                header, rows = self._compare_rows()
                with open(os.path.join(folder, "compare.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(header)
                    w.writerows(rows)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return
        self.status.set(f"Saved to {folder}")
        messagebox.showinfo("Saved", f"Results saved in:\n{folder}")


if __name__ == "__main__":
    App().mainloop()

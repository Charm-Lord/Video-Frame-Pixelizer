"""
Pixel Character Generator — Desktop UI  v2
===========================================
单文件桌面程序，支持：
  • 导入图片 / 视频切帧 → 待处理队列
  • 在「待处理队列」页面管理图片（添加 / 删除 / 预览）
  • 点击「开始批量处理」批量生成像素精灵，显示进度 + 预计耗时
  • 在「处理结果」页面查看结果、循环播放动画、橡皮擦微调
  • 批量导出 PNG / Sprite Sheet

依赖: pip install Pillow opencv-python numpy
运行: python app_video.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import math
import time
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
from PIL import Image, ImageTk

# ─── 颜色主题 ─────────────────────────────────────────────────────────────────
C = {
    "bg":        "#0f0f14",
    "panel":     "#1a1a24",
    "card":      "#22222f",
    "border":    "#2e2e40",
    "accent":    "#7c6af7",
    "accent2":   "#4ecdc4",
    "warn":      "#f7a84a",
    "success":   "#5ac872",
    "text":      "#e8e8f0",
    "text_dim":  "#7a7a9a",
    "canvas_bg": "#141420",
    "grid":      "#1e1e2e",
    "eraser":    "#ff5b7a",
    "btn":       "#2a2a3d",
    "btn_hover": "#363654",
    "sel":       "#2a2a52",
}

# ═════════════════════════════════════════════════════════════════════════════
# Processing Backend
# ═════════════════════════════════════════════════════════════════════════════

def _keep_largest_contour(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected foreground region in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    result = np.zeros_like(mask)
    cv2.drawContours(result, [largest], -1, 255, -1)
    return result


def remove_bg_grabcut(
    img_bgr: np.ndarray,
    iterations: int   = 5,
    border_pct: int   = 5,   # % of min(w,h) used as background border
    morph_close: int  = 3,   # close iterations to fill holes
    morph_open: int   = 1,   # open iterations to remove noise
    edge_blur: int    = 5,   # Gaussian blur radius on mask (must be odd ≥ 1)
    keep_largest: bool = False,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    border = max(2, int(min(w, h) * border_pct / 100))
    rect = (border, border, w - 2 * border, h - 2 * border)
    mask = np.zeros((h, w), np.uint8)
    bgd  = np.zeros((1, 65), np.float64)
    fgd  = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if morph_close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=morph_close)
    if morph_open > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=morph_open)
    if keep_largest:
        fg = _keep_largest_contour(fg)
    ksize = max(1, edge_blur) | 1   # ensure odd
    fg = cv2.GaussianBlur(fg, (ksize, ksize), 0)
    _, fg = cv2.threshold(fg, 128, 255, cv2.THRESH_BINARY)
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = fg
    return bgra


def remove_bg_color(
    img_bgr: np.ndarray,
    tolerance: int    = 30,
    morph_close: int  = 2,
    edge_blur: int    = 3,
    keep_largest: bool = False,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    corners = [img_bgr[0, 0], img_bgr[0, w-1], img_bgr[h-1, 0], img_bgr[h-1, w-1]]
    bg   = np.median(corners, axis=0).astype(np.uint8)
    diff = np.abs(img_bgr.astype(np.int16) - bg.astype(np.int16))
    mask = (diff.max(axis=2) > tolerance).astype(np.uint8) * 255
    if morph_close > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=morph_close)
    if keep_largest:
        mask = _keep_largest_contour(mask)
    if edge_blur > 0:
        ksize = max(1, edge_blur) | 1
        mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
        _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask
    return bgra


def pixelate(bgra: np.ndarray, target_h: int) -> np.ndarray:
    h, w = bgra.shape[:2]
    tw = max(1, round(w * target_h / h))
    blurred = cv2.GaussianBlur(bgra, (3, 3), 0.5)
    small = cv2.resize(blurred, (tw, target_h), interpolation=cv2.INTER_AREA)
    a = cv2.resize(bgra[:, :, 3], (tw, target_h), interpolation=cv2.INTER_NEAREST)
    _, a = cv2.threshold(a, 128, 255, cv2.THRESH_BINARY)
    small[:, :, 3] = a
    return small


def quantise(bgra: np.ndarray, n: int) -> np.ndarray:
    alpha = bgra[:, :, 3]
    fg = bgra[alpha > 128][:, :3].astype(np.float32)
    if len(fg) == 0:
        return bgra
    n = min(n, len(fg))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(fg, n, None, crit, 10, cv2.KMEANS_PP_CENTERS)
    centers = np.round(centers).astype(np.uint8)
    res = bgra.copy()
    idx = np.where(alpha > 128)
    res[idx[0], idx[1], :3] = centers[labels.flatten()]
    return res


def align_foot(bgra: np.ndarray, canvas_h: int, canvas_w: Optional[int] = None) -> np.ndarray:
    alpha = bgra[:, :, 3]
    rows = np.any(alpha > 128, axis=1)
    cols = np.any(alpha > 128, axis=0)
    if not rows.any():
        cw = canvas_w or bgra.shape[1]
        return np.zeros((canvas_h, cw, 4), dtype=np.uint8)
    top    = int(np.argmax(rows))
    bottom = int(len(rows) - np.argmax(rows[::-1]) - 1)
    left   = int(np.argmax(cols))
    right  = int(len(cols) - np.argmax(cols[::-1]) - 1)
    cropped = bgra[top:bottom+1, left:right+1]
    ch, cw_c = cropped.shape[:2]
    cw = canvas_w or cw_c
    canvas = np.zeros((canvas_h, cw, 4), dtype=np.uint8)
    yo = max(0, canvas_h - ch)
    xo = max(0, (cw - cw_c) // 2)
    src_y = max(0, ch - canvas_h)
    ph = min(ch - src_y, canvas_h - yo)
    pw = min(cw_c, cw - xo)
    canvas[yo:yo+ph, xo:xo+pw] = cropped[src_y:src_y+ph, :pw]
    return canvas


def scale_up(bgra: np.ndarray, scale: int) -> np.ndarray:
    h, w = bgra.shape[:2]
    return cv2.resize(bgra, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


def bgra_to_pil(bgra: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA))


def full_pipeline(
    img_bgr: np.ndarray,
    bg_method: str,
    px_h: int,
    n_colors: int,
    bg_params: Optional[dict] = None,
) -> np.ndarray:
    p = bg_params or {}
    if bg_method == "GrabCut（照片）":
        bgra = remove_bg_grabcut(img_bgr, **p)
    elif bg_method == "纯色背景":
        bgra = remove_bg_color(img_bgr, **p)
    else:
        bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = 255
    pixel = pixelate(bgra, px_h)
    quant = quantise(pixel, n_colors)
    return align_foot(quant, px_h)


def build_sheet(sprites: List[np.ndarray], cols: int = 6) -> np.ndarray:
    if not sprites:
        return np.zeros((64, 64, 4), dtype=np.uint8)
    sh = sprites[0].shape[0]
    max_w = max(s.shape[1] for s in sprites)
    normed = []
    for s in sprites:
        if s.shape[1] < max_w:
            pad = np.zeros((sh, max_w, 4), dtype=np.uint8)
            xo = (max_w - s.shape[1]) // 2
            pad[:, xo:xo + s.shape[1]] = s
            normed.append(pad)
        else:
            normed.append(s)
    sw = max_w
    n = len(normed)
    rows = math.ceil(n / cols)
    sheet = np.zeros((sh * rows, sw * cols, 4), dtype=np.uint8)
    for i, spr in enumerate(normed):
        r, c = i // cols, i % cols
        y0, x0 = r * sh, c * sw
        sheet[y0:y0+sh, x0:x0+sw] = spr
        sheet[y0, x0:x0+sw, :] = [80, 80, 80, 100]
        sheet[y0:y0+sh, x0, :] = [80, 80, 80, 100]
    return sheet


def make_thumb(arr: np.ndarray, tw: int = 90, th: int = 68) -> Image.Image:
    """Create a fixed-size PIL thumbnail with checkerboard background."""
    if arr.ndim == 3 and arr.shape[2] == 4:
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA), "RGBA")
    else:
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), "RGB").convert("RGBA")
    img.thumbnail((tw, th), Image.LANCZOS)
    # Vectorised checkerboard background
    ry, rx = np.mgrid[0:th, 0:tw]
    checker = ((ry // 8 + rx // 8) % 2 == 0)
    bg_arr = np.where(checker[:, :, None], [22, 22, 35, 255], [15, 15, 24, 255]).astype(np.uint8)
    bg = Image.fromarray(bg_arr, "RGBA")
    xo = (tw - img.width) // 2
    yo = (th - img.height) // 2
    bg.paste(img, (xo, yo), img)
    return bg


# ═════════════════════════════════════════════════════════════════════════════
# UI Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _apply_theme():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Pixel.Horizontal.TScale",
                    background=C["card"], troughcolor=C["border"],
                    sliderlength=14, sliderrelief="flat")
    style.configure("Dark.TNotebook",
                    background=C["bg"], borderwidth=0, tabmargins=[0, 0, 0, 0])
    style.configure("Dark.TNotebook.Tab",
                    background=C["btn"], foreground=C["text"],
                    font=("Consolas", 9, "bold"), padding=[14, 6])
    style.map("Dark.TNotebook.Tab",
              background=[("selected", C["accent"])],
              foreground=[("selected", "#ffffff")])
    style.configure("Prog.Horizontal.TProgressbar",
                    background=C["accent"], troughcolor=C["border"],
                    borderwidth=0, thickness=8)


def make_scrollable(parent, bg: str) -> tuple:
    """Return (outer_frame, inner_frame, canvas) for a vertically scrollable area."""
    outer = tk.Frame(parent, bg=bg)
    canvas = tk.Canvas(outer, bg=bg, highlightthickness=0)
    vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=bg)
    inner.bind("<Configure>",
               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.configure(yscrollcommand=vsb.set)
    canvas.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

    def _scroll(e):
        canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    canvas.bind("<MouseWheel>", _scroll)
    inner.bind("<MouseWheel>", _scroll)
    return outer, inner, canvas


class PixelButton(tk.Canvas):
    def __init__(self, parent, text, command=None, accent=False,
                 width=120, height=34, danger=False, **kw):
        bg = kw.pop("bg", C["panel"])
        super().__init__(parent, width=width, height=height,
                         bg=bg, highlightthickness=0, **kw)
        self.text = text
        self.command = command
        self.accent = accent
        self.danger = danger
        self._bg = bg
        self._hover = False
        self._draw()
        self.bind("<Enter>",    self._on_enter)
        self.bind("<Leave>",    self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _fill(self):
        if self.danger:
            return "#7a2030" if not self._hover else "#9a2a40"
        if self.accent:
            return C["accent"] if not self._hover else "#9580ff"
        return C["btn_hover"] if self._hover else C["btn"]

    def _draw(self):
        self.delete("all")
        w, h = int(self["width"]), int(self["height"])
        bg = self._fill()
        self.create_rectangle(2, 2, w-2, h-2, fill=bg, outline=C["border"], width=1)
        self.create_line(2, 2, w-2, 2, fill="#3a3a55")
        self.create_line(2, h-2, w-2, h-2, fill="#0a0a12")
        self.create_text(w // 2, h // 2, text=self.text,
                         fill=C["text"], font=("Consolas", 9, "bold"))

    def _on_enter(self, _): self._hover = True;  self._draw()
    def _on_leave(self, _): self._hover = False; self._draw()
    def _on_click(self, _):
        if self.command:
            self.command()

    def config_text(self, t):
        self.text = t
        self._draw()


class SliderRow(tk.Frame):
    def __init__(self, parent, label, from_, to, default, on_change=None, bg=None, **kw):
        bg = bg or C["card"]
        super().__init__(parent, bg=bg, **kw)
        self.on_change = on_change
        self.var = tk.DoubleVar(value=default)

        tk.Label(self, text=label, bg=bg, fg=C["text_dim"],
                 font=("Consolas", 8), width=10, anchor="w").pack(side="left", padx=(8, 2))
        self.val_lbl = tk.Label(self, text=str(int(default)), bg=bg,
                                fg=C["accent"], font=("Consolas", 9, "bold"), width=4)
        self.val_lbl.pack(side="right", padx=6)
        ttk.Scale(self, from_=from_, to=to, variable=self.var, orient="horizontal",
                  style="Pixel.Horizontal.TScale",
                  command=self._on_slide).pack(side="left", fill="x", expand=True, padx=4, pady=5)

    def _on_slide(self, val):
        v = int(float(val))
        self.val_lbl.config(text=str(v))
        if self.on_change:
            self.on_change(v)

    def get(self) -> int:
        return int(self.var.get())


class CheckerCanvas(tk.Canvas):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=C["canvas_bg"],
                         highlightthickness=1, highlightbackground=C["border"], **kw)
        self.bind("<Configure>", self._draw_checker)

    def _draw_checker(self, _=None):
        self.delete("checker")
        w, h = self.winfo_width(), self.winfo_height()
        sz = 10
        for row in range(0, h, sz):
            for col in range(0, w, sz):
                color = "#1a1a2e" if (row // sz + col // sz) % 2 == 0 else "#14141e"
                self.create_rectangle(col, row, col+sz, row+sz,
                                      fill=color, outline="", tags="checker")
        self.tag_lower("checker")


def section_label(parent, title: str):
    tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", padx=8, pady=(12, 2))
    tk.Label(parent, text=title, bg=parent["bg"], fg=C["accent2"],
             font=("Consolas", 8, "bold")).pack(anchor="w", padx=10, pady=(0, 4))


# ═════════════════════════════════════════════════════════════════════════════
# Data classes
# ═════════════════════════════════════════════════════════════════════════════

class QueueItem:
    __slots__ = ("bgr", "name", "source", "thumb_pil")

    def __init__(self, bgr: np.ndarray, name: str, source: str = ""):
        self.bgr = bgr
        self.name = name
        self.source = source
        self.thumb_pil: Image.Image = make_thumb(bgr)


class ResultItem:
    __slots__ = ("bgra", "name", "thumb_pil")

    def __init__(self, bgra: np.ndarray, name: str):
        self.bgra = bgra
        self.name = name
        self.thumb_pil: Image.Image = make_thumb(bgra)

    def refresh_thumb(self):
        self.thumb_pil = make_thumb(self.bgra)


# ═════════════════════════════════════════════════════════════════════════════
# Background Removal Parameter Tuner
# ═════════════════════════════════════════════════════════════════════════════

class BgRemovalTuner(tk.Toplevel):
    """Real-time side-by-side tuner for background removal parameters.

    Opens modally.  On confirm, self.result_method and self.result_params are set.
    """

    PREV_SIZE = 310   # preview canvas square size

    def __init__(self, parent, initial_bgr: Optional[np.ndarray],
                 initial_method: str, initial_params: dict,
                 queue_items: list):
        super().__init__(parent)
        self.title("⚙ 抠图参数精调  —  实时预览")
        self.configure(bg=C["bg"])
        self.geometry("880x680")
        self.minsize(760, 580)
        self.resizable(True, True)
        self.transient(parent)
        self.grab_set()
        self.lift()
        self.focus_set()

        self.source_bgr: Optional[np.ndarray] = initial_bgr
        self.queue_items = queue_items
        self.result_method: Optional[str] = None
        self.result_params: Optional[dict] = None

        # Working copies of current settings
        self._method = initial_method
        self._params = dict(initial_params)

        self._pending = None        # debounce after-id
        self._working = False       # preview thread running
        self._tk_orig  = None
        self._tk_result = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if self.source_bgr is not None:
            self.after(100, self._schedule_preview)

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top bar: source selection ──────────────────────────────────────
        top = tk.Frame(self, bg=C["panel"], height=46)
        top.pack(fill="x", padx=6, pady=(6, 3))
        top.pack_propagate(False)

        PixelButton(top, "从队列选图", command=self._pick_from_queue,
                    width=100, height=30).pack(side="left", padx=(8, 4), pady=8)
        PixelButton(top, "从文件选图", command=self._pick_from_file,
                    width=100, height=30).pack(side="left", padx=4, pady=8)

        self.src_lbl = tk.Label(top, text="未选择图片", bg=C["panel"],
                                fg=C["text_dim"], font=("Consolas", 8))
        self.src_lbl.pack(side="left", padx=12)

        PixelButton(top, "✓  确认并应用参数", command=self._confirm,
                    accent=True, width=150, height=34).pack(side="right", padx=10)

        # ── Side-by-side previews ──────────────────────────────────────────
        prev_frame = tk.Frame(self, bg=C["bg"])
        prev_frame.pack(fill="x", padx=8, pady=(4, 2))

        sz = self.PREV_SIZE
        for side, attr, title in [
            ("left",  "_orig_cv",   "原始图"),
            ("right", "_result_cv", "抠图结果 (实时预览)"),
        ]:
            col = tk.Frame(prev_frame, bg=C["bg"])
            col.pack(side=side, fill="both", expand=True, padx=4)
            tk.Label(col, text=title, bg=C["bg"], fg=C["accent2"],
                     font=("Consolas", 8, "bold")).pack(anchor="w", pady=(0, 2))
            cv = CheckerCanvas(col, width=sz, height=sz)
            cv.pack()
            setattr(self, attr, cv)

        # ── Method selection ───────────────────────────────────────────────
        mf = tk.Frame(self, bg=C["panel"])
        mf.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(mf, text="抠图方式:", bg=C["panel"], fg=C["text"],
                 font=("Consolas", 8, "bold")).pack(side="left", padx=10, pady=6)
        self._method_var = tk.StringVar(value=self._method)
        for opt in ["GrabCut（照片）", "纯色背景", "不抠图"]:
            tk.Radiobutton(mf, text=opt, variable=self._method_var, value=opt,
                           bg=C["panel"], fg=C["text"], selectcolor=C["card"],
                           activebackground=C["panel"], activeforeground=C["accent"],
                           font=("Consolas", 8), indicatoron=True,
                           command=self._on_method_change).pack(side="left", padx=12, pady=6)

        # ── Parameters area ────────────────────────────────────────────────
        self._param_frame = tk.Frame(self, bg=C["card"])
        self._param_frame.pack(fill="x", padx=8, pady=2)
        self._build_param_widgets()

        # ── Status + footer ────────────────────────────────────────────────
        foot = tk.Frame(self, bg=C["bg"])
        foot.pack(fill="x", padx=8, pady=4)
        self.status_lbl = tk.Label(foot, text="请选择一张模板图片", bg=C["bg"],
                                   fg=C["text_dim"], font=("Consolas", 8))
        self.status_lbl.pack(side="left", padx=4)
        PixelButton(foot, "取消", command=self._on_close,
                    width=70, height=30).pack(side="right", padx=4)

    def _build_param_widgets(self):
        for w in self._param_frame.winfo_children():
            w.destroy()

        method = self._method_var.get()

        if method == "GrabCut（照片）":
            rows = [
                ("迭代次数",   "iterations",   1, 15, self._params.get("iterations",   5),
                 "越高精度越好，但速度越慢"),
                ("背景边框厚度%", "border_pct",  1, 20, self._params.get("border_pct",  5),
                 "图片边缘作为背景的厚度 (%)"),
                ("填孔平滑",   "morph_close",  0,  8, self._params.get("morph_close",  3),
                 "填补前景中的小孔洞"),
                ("去噪平滑",   "morph_open",   0,  4, self._params.get("morph_open",   1),
                 "去除前景边缘噪点"),
                ("边缘模糊",   "edge_blur",    1, 15, self._params.get("edge_blur",    5),
                 "平滑锯齿边缘（奇数）"),
            ]
            self._add_sliders(rows)
            self._add_keep_largest()

        elif method == "纯色背景":
            rows = [
                ("颜色容差",   "tolerance",    5, 120, self._params.get("tolerance",   30),
                 "与背景色差大于此值视为前景"),
                ("边缘填补",   "morph_close",  0,  8, self._params.get("morph_close",   2),
                 "填补前景边缘空缺"),
                ("边缘模糊",   "edge_blur",    0, 15, self._params.get("edge_blur",    3),
                 "平滑锯齿边缘"),
            ]
            self._add_sliders(rows)
            self._add_keep_largest()

        else:
            tk.Label(self._param_frame, text="「不抠图」模式无参数可调",
                     bg=C["card"], fg=C["text_dim"],
                     font=("Consolas", 8)).pack(padx=16, pady=10)

    def _add_sliders(self, rows):
        for (label, key, lo, hi, default, hint) in rows:
            row = tk.Frame(self._param_frame, bg=C["card"])
            row.pack(fill="x", padx=8, pady=2)

            tk.Label(row, text=f"{label}:", bg=C["card"], fg=C["text"],
                     font=("Consolas", 8), width=12, anchor="w").pack(side="left", padx=(8, 2))

            val_var = tk.IntVar(value=int(default))
            val_lbl = tk.Label(row, textvariable=val_var, bg=C["card"],
                               fg=C["accent"], font=("Consolas", 9, "bold"), width=4)
            val_lbl.pack(side="right", padx=(0, 8))

            tk.Label(row, text=hint, bg=C["card"], fg=C["text_dim"],
                     font=("Consolas", 7), width=24, anchor="w").pack(side="right", padx=4)

            def _on_slide(v, k=key, vv=val_var):
                iv = int(float(v))
                vv.set(iv)
                self._params[k] = iv
                self._schedule_preview()

            ttk.Scale(row, from_=lo, to=hi, variable=val_var, orient="horizontal",
                      style="Pixel.Horizontal.TScale",
                      command=_on_slide).pack(side="left", fill="x", expand=True, padx=4, pady=4)

    def _add_keep_largest(self):
        row = tk.Frame(self._param_frame, bg=C["card"])
        row.pack(fill="x", padx=8, pady=(2, 6))
        var = tk.BooleanVar(value=bool(self._params.get("keep_largest", False)))

        def _on_toggle():
            self._params["keep_largest"] = var.get()
            self._schedule_preview()

        tk.Checkbutton(row, text="仅保留最大轮廓（去除孤立背景块）",
                       variable=var, command=_on_toggle,
                       bg=C["card"], fg=C["text"], selectcolor=C["card"],
                       activebackground=C["card"], activeforeground=C["accent"],
                       font=("Consolas", 8)).pack(side="left", padx=8, pady=4)

    # ── Source selection ──────────────────────────────────────────────────────

    def _pick_from_queue(self):
        if not self.queue_items:
            messagebox.showinfo("提示", "待处理队列为空，请先从文件选图", parent=self)
            return
        # Simple list dialog
        win = tk.Toplevel(self)
        win.title("从队列选择模板图")
        win.configure(bg=C["bg"])
        win.geometry("320x400")
        win.transient(self)
        win.grab_set()

        tk.Label(win, text="选择一张图作为调参模板：",
                 bg=C["bg"], fg=C["text"], font=("Consolas", 9)).pack(padx=12, pady=8)

        lb = tk.Listbox(win, bg=C["card"], fg=C["text"],
                        selectbackground=C["accent"],
                        font=("Consolas", 8), relief="flat",
                        highlightthickness=0)
        lb.pack(fill="both", expand=True, padx=12, pady=4)
        for item in self.queue_items:
            lb.insert("end", item.name)

        def _pick():
            sel = lb.curselection()
            if not sel:
                return
            idx = sel[0]
            self.source_bgr = self.queue_items[idx].bgr
            h, w = self.source_bgr.shape[:2]
            self.src_lbl.config(text=f"{self.queue_items[idx].name}  ({w}×{h})")
            win.destroy()
            self._draw_original()
            self._schedule_preview()

        PixelButton(win, "✓ 选择此图", command=_pick,
                    accent=True, width=160, height=34).pack(pady=8)
        lb.bind("<Double-Button-1>", lambda e: _pick())

    def _pick_from_file(self):
        path = filedialog.askopenfilename(
            title="选择模板图片",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                       ("所有文件", "*.*")],
            parent=self)
        if not path:
            return
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            messagebox.showerror("错误", "无法读取图片", parent=self)
            return
        self.source_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) \
            if img.ndim == 3 and img.shape[2] == 4 else img
        h, w = self.source_bgr.shape[:2]
        self.src_lbl.config(text=f"{Path(path).name}  ({w}×{h})")
        self._draw_original()
        self._schedule_preview()

    # ── Preview rendering ─────────────────────────────────────────────────────

    def _draw_original(self):
        if self.source_bgr is None:
            return
        pil = _fit_pil(
            Image.fromarray(cv2.cvtColor(self.source_bgr, cv2.COLOR_BGR2RGB)),
            self.PREV_SIZE, self.PREV_SIZE)
        self._tk_orig = ImageTk.PhotoImage(pil)
        self._orig_cv.delete("all")
        self._orig_cv._draw_checker()
        cw, ch = self._orig_cv.winfo_width(), self._orig_cv.winfo_height()
        if cw < 4:
            cw = ch = self.PREV_SIZE
        self._orig_cv.create_image(max(0, (cw - pil.width) // 2),
                                    max(0, (ch - pil.height) // 2),
                                    anchor="nw", image=self._tk_orig)

    def _schedule_preview(self):
        if self._pending:
            self.after_cancel(self._pending)
        self._pending = self.after(320, self._run_preview)

    def _run_preview(self):
        self._pending = None
        if self.source_bgr is None or self._working:
            return
        self._working = True
        self.status_lbl.config(text="处理中…", fg=C["warn"])

        method = self._method_var.get()
        params = dict(self._params)
        src    = self.source_bgr.copy()

        def worker():
            try:
                if method == "GrabCut（照片）":
                    bgra = remove_bg_grabcut(src, **params)
                elif method == "纯色背景":
                    bgra = remove_bg_color(src, **params)
                else:
                    bgra = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA)
                    bgra[:, :, 3] = 255
                self.after(0, lambda r=bgra: self._show_result(r))
            except Exception as e:
                self.after(0, lambda: self.status_lbl.config(
                    text=f"处理出错: {e}", fg=C["eraser"]))
                self.after(0, lambda: setattr(self, "_working", False))

        threading.Thread(target=worker, daemon=True).start()

    def _show_result(self, bgra: np.ndarray):
        self._working = False
        pil = _fit_pil(bgra_to_pil(bgra), self.PREV_SIZE, self.PREV_SIZE)
        self._tk_result = ImageTk.PhotoImage(pil)
        self._result_cv.delete("all")
        self._result_cv._draw_checker()
        cw, ch = self._result_cv.winfo_width(), self._result_cv.winfo_height()
        if cw < 4:
            cw = ch = self.PREV_SIZE
        self._result_cv.create_image(max(0, (cw - pil.width) // 2),
                                      max(0, (ch - pil.height) // 2),
                                      anchor="nw", image=self._tk_result)
        self.status_lbl.config(text="预览已更新 ✓  调整滑块实时查看效果",
                                fg=C["success"])
        # Redraw original too (canvas might have been resized)
        self._draw_original()

    # ── Method change ─────────────────────────────────────────────────────────

    def _on_method_change(self):
        self._method = self._method_var.get()
        self._params.clear()        # reset to defaults for new method
        self._build_param_widgets()
        self._schedule_preview()

    # ── Confirm / Cancel ──────────────────────────────────────────────────────

    def _confirm(self):
        self.result_method = self._method_var.get()
        self.result_params = dict(self._params)
        self._on_close()

    def _on_close(self):
        self.grab_release()
        self.destroy()


def _fit_pil(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Resize PIL image to fit within (max_w, max_h), maintaining aspect ratio."""
    img = img.copy()
    img.thumbnail((max_w, max_h), Image.LANCZOS)
    return img


# ═════════════════════════════════════════════════════════════════════════════
# Video Frame Selector Dialog
# ═════════════════════════════════════════════════════════════════════════════

class VideoFrameSelector(tk.Toplevel):
    """Modal dialog: browse video frames, select which ones to add to queue."""

    THUMB_W, THUMB_H = 140, 90
    COLS = 6

    def __init__(self, parent, video_path: str):
        super().__init__(parent)
        self.title(f"✦ 视频帧选择  —  {Path(video_path).name}")
        self.configure(bg=C["bg"])
        self.geometry("1060x700")
        self.minsize(700, 480)
        self.transient(parent)
        self.grab_set()
        self.lift()
        self.focus_set()

        self.video_path = video_path
        self.frames_data: List[tuple] = []   # (fidx, time_sec, bgr)
        self.selected: set = set()
        self._thumb_refs: list = []
        self._cells: list = []
        self.result: Optional[list] = None   # [(fidx, bgr), ...] set on confirm
        self._extracting = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._extract_frames)

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        top = tk.Frame(self, bg=C["panel"], height=50)
        top.pack(fill="x", padx=6, pady=(6, 3))
        top.pack_propagate(False)

        tk.Label(top, text="采样间隔 (帧):", bg=C["panel"], fg=C["text"],
                 font=("Consolas", 9)).pack(side="left", padx=(10, 4))
        self.interval_var = tk.IntVar(value=10)
        tk.Spinbox(top, from_=1, to=999, textvariable=self.interval_var,
                   width=5, bg=C["card"], fg=C["text"], buttonbackground=C["btn"],
                   font=("Consolas", 9), relief="flat").pack(side="left", padx=4)
        PixelButton(top, "重新采样", command=self._extract_frames,
                    width=88, height=30).pack(side="left", padx=6)

        tk.Frame(top, bg=C["border"], width=1).pack(side="left", fill="y", padx=8, pady=8)

        PixelButton(top, "全选",   command=self._select_all,   width=54, height=30).pack(side="left", padx=3)
        PixelButton(top, "取消全选", command=self._deselect_all, width=76, height=30).pack(side="left", padx=3)

        self.count_lbl = tk.Label(top, text="已选: 0", bg=C["panel"],
                                  fg=C["accent"], font=("Consolas", 9, "bold"))
        self.count_lbl.pack(side="left", padx=12)

        PixelButton(top, "✓  加入待处理队列", command=self._confirm,
                    accent=True, width=160, height=34).pack(side="right", padx=10)

        self.info_lbl = tk.Label(self, text="正在加载视频...",
                                 bg=C["bg"], fg=C["text_dim"], font=("Consolas", 8))
        self.info_lbl.pack(fill="x", padx=12, pady=2)

        outer, self.inner_frame, self.scroll_cv = make_scrollable(self, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=6, pady=(2, 4))

        self.progress_var = tk.StringVar(value="准备中…")
        tk.Label(self, textvariable=self.progress_var,
                 bg=C["bg"], fg=C["text_dim"],
                 font=("Consolas", 8)).pack(side="bottom", fill="x", padx=12, pady=3)

    # ── Frame extraction ──────────────────────────────────────────────────────

    def _extract_frames(self):
        if self._extracting:
            return
        self._extracting = True
        for w in self.inner_frame.winfo_children():
            w.destroy()
        self._thumb_refs.clear()
        self._cells.clear()
        self.frames_data.clear()
        self.selected.clear()
        self._update_count()
        self.progress_var.set("正在读取视频帧，请稍候…")

        interval = max(1, self.interval_var.get())
        path = self.video_path

        def worker():
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                self.after(0, lambda: messagebox.showerror("错误", "无法打开视频文件", parent=self))
                self.after(0, lambda: setattr(self, "_extracting", False))
                return

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps   = cap.get(cv2.CAP_PROP_FPS) or 30
            dur   = total / fps
            info  = (f"文件: {Path(path).name}  |  {fps:.1f} FPS  |  "
                     f"共 {total} 帧  |  时长 {int(dur//60)}:{dur%60:05.2f}  |  "
                     f"间隔 {interval} 帧 ≈ {interval/fps:.2f}s/帧")
            self.after(0, lambda: self.info_lbl.config(text=info))

            frames: list = []
            fidx = 0
            while fidx < total:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append((fidx, fidx / fps, frame))
                fidx += interval
            cap.release()
            self.after(0, lambda f=frames: self._on_extraction_done(f))

        threading.Thread(target=worker, daemon=True).start()

    def _on_extraction_done(self, frames):
        self._extracting = False
        self.frames_data = frames
        n = len(frames)
        self.progress_var.set(
            f"提取完成，共 {n} 帧  —  点击缩略图选中 / 再次点击取消；右上角「加入待处理队列」")
        self._update_count()
        self._display_thumbnails()

    def _display_thumbnails(self):
        tw, th = self.THUMB_W, self.THUMB_H
        for i, (fidx, time_sec, bgr) in enumerate(self.frames_data):
            row, col = i // self.COLS, i % self.COLS
            thumb = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
            tk_img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)))
            self._thumb_refs.append(tk_img)

            cell = tk.Frame(self.inner_frame, bg=C["card"], padx=2, pady=2,
                            highlightthickness=3, highlightbackground=C["border"])
            cell.grid(row=row, column=col, padx=3, pady=3)

            img_lbl = tk.Label(cell, image=tk_img, bg=C["card"], cursor="hand2")
            img_lbl.pack()
            m, s = int(time_sec // 60), time_sec % 60
            tk.Label(cell, text=f"#{fidx}  {m}:{s:05.2f}",
                     bg=C["card"], fg=C["text_dim"], font=("Consolas", 7)).pack()

            self._cells.append(cell)
            for w in (cell, img_lbl):
                w.bind("<Button-1>", lambda e, idx=i: self._toggle(idx))
                w.bind("<MouseWheel>",
                       lambda e: self.scroll_cv.yview_scroll(int(-1*(e.delta/120)), "units"))

    def _toggle(self, idx):
        if idx in self.selected:
            self.selected.discard(idx)
            self._cells[idx].config(highlightbackground=C["border"])
        else:
            self.selected.add(idx)
            self._cells[idx].config(highlightbackground=C["accent"])
        self._update_count()

    def _select_all(self):
        for i, cell in enumerate(self._cells):
            self.selected.add(i)
            cell.config(highlightbackground=C["accent"])
        self._update_count()

    def _deselect_all(self):
        self.selected.clear()
        for cell in self._cells:
            cell.config(highlightbackground=C["border"])
        self._update_count()

    def _update_count(self):
        self.count_lbl.config(
            text=f"已选: {len(self.selected)}/{len(self.frames_data)}")

    def _confirm(self):
        if not self.selected:
            messagebox.showwarning("提示", "请至少选择一帧", parent=self)
            return
        self.result = [(self.frames_data[i][0], self.frames_data[i][2])
                       for i in sorted(self.selected)]
        self._on_close()

    def _on_close(self):
        self.grab_release()
        self.destroy()


# ═════════════════════════════════════════════════════════════════════════════
# Main Application
# ═════════════════════════════════════════════════════════════════════════════

class PixelCharApp(tk.Tk):

    QUEUE_COLS  = 5
    RESULT_COLS = 5

    def __init__(self):
        super().__init__()
        self.title("✦ Pixel Character Generator")
        self.configure(bg=C["bg"])
        self.minsize(1000, 660)
        self.geometry("1300x820")
        _apply_theme()

        # ── App state ──
        self.queue_items:    List[QueueItem]  = []
        self.result_items:   List[ResultItem] = []
        self._sel_queue:     set              = set()
        self._sel_result:    int              = 0    # index of frame shown in preview
        self._sel_result_set: set             = set()  # batch-selected for delete/export
        self._processing:    bool             = False
        self._bg_params:     dict             = {}     # extra params for bg removal

        # ── Current preview sprite (live-editable) ──
        self._sprite:   Optional[np.ndarray] = None
        self._undo_stack: list               = []

        # ── Canvas display ──
        self._disp_scale   = 6
        self._spr_offset   = (0, 0)
        self._eraser_mode  = False
        self._eraser_size  = 3
        self._tk_img       = None

        # ── Animation ──
        self._anim_playing = False
        self._anim_idx     = 0
        self._anim_fps     = 8
        self._anim_after   = None

        # Thumbnail PhotoImage refs (must stay alive)
        self._q_refs: list = []
        self._r_refs: list = []

        self._build_ui()
        self.bind("<Configure>", lambda e: self._refresh_preview()
                  if e.widget is self else None)

    # ══════════════════════════════════════════════════════════════════════════
    # UI Construction
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        top = tk.Frame(self, bg=C["bg"], height=46)
        top.pack(fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="✦ PIXEL CHARACTER GENERATOR",
                 bg=C["bg"], fg=C["accent"],
                 font=("Consolas", 13, "bold")).pack(side="left", padx=18, pady=10)
        tk.Label(top, text="像素角色生成工具  v2",
                 bg=C["bg"], fg=C["text_dim"],
                 font=("Consolas", 8)).pack(side="left")

        main = tk.Frame(self, bg=C["bg"])
        main.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self._build_left(main)
        self._build_tabs(main)

    # ── Left panel ────────────────────────────────────────────────────────────

    def _build_left(self, parent):
        outer = tk.Frame(parent, bg=C["panel"], width=224)
        outer.pack(side="left", fill="y", padx=(0, 8))
        outer.pack_propagate(False)

        scroll_outer, inner, _ = make_scrollable(outer, bg=C["panel"])
        scroll_outer.pack(fill="both", expand=True)
        inner.config(bg=C["panel"])

        section_label(inner, "▸ 抠图方式")
        self.bg_var = tk.StringVar(value="GrabCut（照片）")
        descs = {
            "GrabCut（照片）": "适合人物照片（较慢）",
            "纯色背景":         "适合纯色背景（快速）",
            "不抠图":           "保留原始背景",
        }
        for opt in descs:
            f = tk.Frame(inner, bg=C["panel"])
            f.pack(fill="x", padx=10, pady=1)
            tk.Radiobutton(f, text=opt, variable=self.bg_var, value=opt,
                           bg=C["panel"], fg=C["text"], selectcolor=C["card"],
                           activebackground=C["panel"], activeforeground=C["accent"],
                           font=("Consolas", 8), indicatoron=True).pack(anchor="w")
            tk.Label(f, text=descs[opt], bg=C["panel"], fg=C["text_dim"],
                     font=("Consolas", 7)).pack(anchor="w", padx=18)

        PixelButton(inner, "⚙  精调抠图参数…",
                    command=self._open_bg_tuner,
                    width=200, height=30).pack(padx=12, pady=(4, 2))
        self._bg_params_lbl = tk.Label(
            inner, text="使用默认参数",
            bg=C["panel"], fg=C["text_dim"], font=("Consolas", 7), wraplength=196)
        self._bg_params_lbl.pack(padx=12, anchor="w")

        section_label(inner, "▸ 像素参数")
        self.h_slider = SliderRow(inner, "角色高度", 16, 128, 64, bg=C["panel"])
        self.h_slider.pack(fill="x", padx=6, pady=2)
        self.c_slider = SliderRow(inner, "颜色数量",  2,  32, 16, bg=C["panel"])
        self.c_slider.pack(fill="x", padx=6, pady=2)
        self.s_slider = SliderRow(inner, "预览缩放",  2,  16,  6,
                                  on_change=self._on_scale_change, bg=C["panel"])
        self.s_slider.pack(fill="x", padx=6, pady=2)

        section_label(inner, "▸ 开始处理")
        self.proc_btn = PixelButton(inner, "▶  开始批量处理",
                                    command=self._start_processing,
                                    accent=True, width=200, height=38)
        self.proc_btn.pack(padx=12, pady=(4, 2))
        tk.Label(inner,
                 text="将处理「待处理队列」\n中的所有图片",
                 bg=C["panel"], fg=C["text_dim"],
                 font=("Consolas", 7), justify="center").pack(padx=8)

        # Progress (hidden until processing)
        self.prog_frame = tk.Frame(inner, bg=C["panel"])
        self.prog_bar = ttk.Progressbar(self.prog_frame, mode="determinate",
                                         style="Prog.Horizontal.TProgressbar",
                                         length=196)
        self.prog_bar.pack(fill="x", padx=2, pady=(4, 2))
        self.prog_lbl = tk.Label(self.prog_frame, text="",
                                  bg=C["panel"], fg=C["accent2"],
                                  font=("Consolas", 7), wraplength=200, justify="left")
        self.prog_lbl.pack(anchor="w", padx=2)

        section_label(inner, "▸ 橡皮擦 (在结果页使用)")
        self.erase_btn = PixelButton(inner, "✏  橡皮擦 OFF",
                                     command=self._toggle_eraser,
                                     width=200, height=30)
        self.erase_btn.pack(padx=12, pady=2)
        self.erase_sz = SliderRow(inner, "大小", 1, 10, 3,
                                   on_change=lambda v: setattr(self, "_eraser_size", v),
                                   bg=C["panel"])
        self.erase_sz.pack(fill="x", padx=6, pady=2)
        PixelButton(inner, "↩  撤销上一步",
                    command=self._undo_erase,
                    width=200, height=30).pack(padx=12, pady=2)

        section_label(inner, "▸ 导出")
        for label, cmd in [
            ("⬇  导出当前帧 PNG",     self._export_current),
            ("⬇  导出当前帧 (放大)",   self._export_current_big),
            ("📁  批量导出到文件夹",    self._export_all_folder),
            ("📁  批量导出 (放大)",     self._export_all_folder_big),
            ("▦   导出 Sprite Sheet",  self._export_sheet),
        ]:
            PixelButton(inner, label, command=cmd,
                        width=200, height=30).pack(padx=12, pady=2)

        # Status
        self.status_var = tk.StringVar(value="就绪 — 请在右侧「待处理队列」添加图片或视频")
        tk.Label(inner, textvariable=self.status_var,
                 bg=C["panel"], fg=C["text_dim"],
                 font=("Consolas", 7), wraplength=206,
                 justify="left").pack(padx=10, pady=8, anchor="w")

    # ── Tabs ──────────────────────────────────────────────────────────────────

    def _build_tabs(self, parent):
        right = tk.Frame(parent, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True)

        self.notebook = ttk.Notebook(right, style="Dark.TNotebook")
        self.notebook.pack(fill="both", expand=True)

        self.q_tab = tk.Frame(self.notebook, bg=C["bg"])
        self.notebook.add(self.q_tab, text="  📋  待处理队列  ")
        self._build_queue_tab(self.q_tab)

        self.r_tab = tk.Frame(self.notebook, bg=C["bg"])
        self.notebook.add(self.r_tab, text="  ✨  处理结果  ")
        self._build_result_tab(self.r_tab)

    # ── Queue tab ─────────────────────────────────────────────────────────────

    def _build_queue_tab(self, parent):
        # Toolbar
        bar = tk.Frame(parent, bg=C["panel"], height=48)
        bar.pack(fill="x", padx=4, pady=(4, 2))
        bar.pack_propagate(False)

        PixelButton(bar, "＋ 添加图片",    command=self._q_add_images,
                    width=108, height=34).pack(side="left", padx=(8, 4), pady=7)
        PixelButton(bar, "🎬 导入视频切帧", command=self._q_add_video,
                    width=134, height=34).pack(side="left", padx=4, pady=7)

        tk.Frame(bar, bg=C["border"], width=1).pack(side="left", fill="y", padx=8, pady=8)

        PixelButton(bar, "✕ 删除选中", command=self._q_remove_selected,
                    width=94, height=30, danger=True).pack(side="left", padx=4, pady=9)
        PixelButton(bar, "🗑 清空",    command=self._q_clear,
                    width=60, height=30, danger=True).pack(side="left", padx=4, pady=9)

        self.q_count_lbl = tk.Label(bar, text="队列: 0 项",
                                     bg=C["panel"], fg=C["text_dim"],
                                     font=("Consolas", 8))
        self.q_count_lbl.pack(side="right", padx=14)

        # Hint
        tk.Label(parent,
                 text="  点击图片选中（紫色高亮）可多选 → 点「删除选中」移除 ｜ Ctrl+A 全选 ｜ Delete 键删除",
                 bg=C["bg"], fg=C["text_dim"], font=("Consolas", 7)).pack(
                     fill="x", padx=8, pady=(0, 2))

        # Scrollable grid
        outer, self.q_inner, self.q_cv = make_scrollable(parent, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        parent.bind_all("<Control-a>", lambda e: self._q_select_all()
                        if self.notebook.index("current") == 0 else None)
        parent.bind_all("<Delete>",    lambda e: self._q_remove_selected()
                        if self.notebook.index("current") == 0 else None)

        self._rebuild_queue()

    # ── Result tab ────────────────────────────────────────────────────────────

    def _build_result_tab(self, parent):
        # ── Animation player (top strip) ──────────────────────────────────────
        player = tk.Frame(parent, bg=C["panel"])
        player.pack(fill="x", padx=4, pady=(4, 2))

        # Preview canvas (left)
        pv_frame = tk.Frame(player, bg=C["panel"])
        pv_frame.pack(side="left", padx=(10, 6), pady=8)
        self.preview_cv = CheckerCanvas(pv_frame, width=240, height=240)
        self.preview_cv.pack()
        self.preview_cv.bind("<Motion>",          self._on_pv_move)
        self.preview_cv.bind("<B1-Motion>",       self._on_pv_paint)
        self.preview_cv.bind("<ButtonPress-1>",   self._on_pv_paint)
        self.preview_cv.bind("<ButtonRelease-1>", self._on_pv_end)

        # Controls (right)
        ctrl = tk.Frame(player, bg=C["panel"])
        ctrl.pack(side="left", fill="both", expand=True, padx=6, pady=8)

        tk.Label(ctrl, text="动画预览", bg=C["panel"], fg=C["accent2"],
                 font=("Consolas", 10, "bold")).pack(anchor="w")

        self.frame_lbl = tk.Label(ctrl, text="— / —", bg=C["panel"],
                                   fg=C["text"], font=("Consolas", 14, "bold"))
        self.frame_lbl.pack(anchor="w", pady=(4, 6))

        # Playback buttons
        pb = tk.Frame(ctrl, bg=C["panel"])
        pb.pack(anchor="w", pady=2)
        for label, cmd, w in [
            ("◀◀", self._anim_first, 36),
            ("◀",  self._anim_prev,  30),
            (None, None, 0),
            ("▶",  self._anim_next,  30),
            ("▶▶", self._anim_last,  36),
        ]:
            if label is None:
                self.play_btn = PixelButton(pb, "▶  播放", command=self._toggle_play,
                                            accent=True, width=86, height=32)
                self.play_btn.pack(side="left", padx=2)
            else:
                PixelButton(pb, label, command=cmd, width=w, height=32).pack(side="left", padx=2)

        # Speed
        spd = tk.Frame(ctrl, bg=C["panel"])
        spd.pack(fill="x", pady=4)
        tk.Label(spd, text="速度", bg=C["panel"], fg=C["text_dim"],
                 font=("Consolas", 8)).pack(side="left", padx=(0, 4))
        self.speed_var = tk.DoubleVar(value=8)
        self.speed_lbl = tk.Label(spd, text="8 FPS", bg=C["panel"],
                                   fg=C["accent"], font=("Consolas", 8, "bold"), width=7)
        self.speed_lbl.pack(side="right")
        ttk.Scale(spd, from_=1, to=30, variable=self.speed_var, orient="horizontal",
                  style="Pixel.Horizontal.TScale",
                  command=self._on_speed).pack(side="left", fill="x", expand=True, padx=4)

        self.coord_lbl = tk.Label(ctrl, text="", bg=C["panel"], fg=C["text_dim"],
                                   font=("Consolas", 7))
        self.coord_lbl.pack(anchor="w", pady=2)

        # ── Separator ──────────────────────────────────────────────────────────
        tk.Frame(parent, bg=C["border"], height=1).pack(fill="x", padx=4, pady=2)

        # ── Result toolbar ─────────────────────────────────────────────────────
        rbar = tk.Frame(parent, bg=C["panel"], height=44)
        rbar.pack(fill="x", padx=4, pady=(2, 2))
        rbar.pack_propagate(False)

        PixelButton(rbar, "全选",    command=self._r_select_all,   width=54, height=30).pack(side="left", padx=(8,3), pady=7)
        PixelButton(rbar, "取消全选", command=self._r_deselect_all, width=76, height=30).pack(side="left", padx=3,    pady=7)

        tk.Frame(rbar, bg=C["border"], width=1).pack(side="left", fill="y", padx=8, pady=8)

        PixelButton(rbar, "✕ 删除选中",   command=self._r_remove_selected,
                    width=94,  height=30, danger=True).pack(side="left", padx=3, pady=7)
        PixelButton(rbar, "⬇ 导出选中",   command=self._r_export_selected,
                    width=90,  height=30).pack(side="left", padx=3, pady=7)
        PixelButton(rbar, "⬇ 导出选中(放大)", command=self._r_export_selected_big,
                    width=120, height=30).pack(side="left", padx=3, pady=7)

        self.r_sel_lbl = tk.Label(rbar, text="已选: 0",
                                   bg=C["panel"], fg=C["accent"],
                                   font=("Consolas", 8, "bold"))
        self.r_sel_lbl.pack(side="left", padx=10)

        self.r_count_lbl = tk.Label(rbar, text="共 0 帧",
                                     bg=C["panel"], fg=C["text_dim"], font=("Consolas", 8))
        self.r_count_lbl.pack(side="right", padx=14)

        # Hint
        tk.Label(parent,
                 text="  单击缩略图：预览（青色）并选中（紫色高亮）；再次单击取消选中 ｜ Ctrl+A 全选 ｜ Delete 键删除选中",
                 bg=C["bg"], fg=C["text_dim"], font=("Consolas", 7)).pack(
                     fill="x", padx=8, pady=(0, 2))

        # ── Scrollable result grid ──────────────────────────────────────────────
        outer, self.r_inner, self.r_cv = make_scrollable(parent, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=4, pady=(0, 4))

        parent.bind_all("<Control-A>", lambda e: self._r_select_all())
        parent.bind_all("<Delete>",    lambda e: self._r_remove_selected()
                        if self.notebook.index("current") == 1 else None)

    # ══════════════════════════════════════════════════════════════════════════
    # Queue actions
    # ══════════════════════════════════════════════════════════════════════════

    def _q_add_images(self):
        paths = filedialog.askopenfilenames(
            title="选择图片（可按住 Ctrl 多选）",
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                       ("所有文件", "*.*")])
        if not paths:
            return
        added = 0
        for path in paths:
            try:
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) if img.shape[2] == 4 else img
                self.queue_items.append(QueueItem(bgr, Path(path).stem, f"图片:{path}"))
                added += 1
            except Exception:
                continue
        self._rebuild_queue()
        self._set_status(f"已添加 {added} 张图片，队列共 {len(self.queue_items)} 项")

    def _q_add_video(self):
        path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
                       ("所有文件", "*.*")])
        if not path:
            return
        # Open selector — each call creates a fresh instance
        sel = VideoFrameSelector(self, path)
        self.wait_window(sel)
        if sel.result:
            vname = Path(path).stem
            for fidx, bgr in sel.result:
                name = f"{vname}_f{fidx:06d}"
                self.queue_items.append(QueueItem(bgr, name, f"视频:{path}#{fidx}"))
            n = len(sel.result)
            self._rebuild_queue()
            self._set_status(f"从视频添加 {n} 帧，队列共 {len(self.queue_items)} 项")
            self.notebook.select(0)

    def _q_remove_selected(self):
        if not self._sel_queue:
            return
        for i in sorted(self._sel_queue, reverse=True):
            del self.queue_items[i]
        self._sel_queue.clear()
        self._rebuild_queue()
        self._set_status(f"已删除所选项，剩余 {len(self.queue_items)} 项")

    def _q_clear(self):
        if not self.queue_items:
            return
        if messagebox.askyesno("确认清空", "清空所有待处理图片？"):
            self.queue_items.clear()
            self._sel_queue.clear()
            self._rebuild_queue()
            self._set_status("队列已清空")

    def _q_select_all(self):
        self._sel_queue = set(range(len(self.queue_items)))
        self._rebuild_queue()

    def _rebuild_queue(self):
        for w in self.q_inner.winfo_children():
            w.destroy()
        self._q_refs.clear()

        n = len(self.queue_items)
        self.q_count_lbl.config(text=f"队列: {n} 项")

        if n == 0:
            tk.Label(self.q_inner,
                     text="队列为空\n\n点击上方「＋ 添加图片」或「🎬 导入视频切帧」\n将图片添加到队列，然后点左侧「开始批量处理」",
                     bg=C["bg"], fg=C["text_dim"],
                     font=("Consolas", 10), justify="center").pack(pady=80)
            return

        for i, item in enumerate(self.queue_items):
            r, c = i // self.QUEUE_COLS, i % self.QUEUE_COLS
            sel = i in self._sel_queue

            tk_img = ImageTk.PhotoImage(item.thumb_pil)
            self._q_refs.append(tk_img)

            hl_color = C["accent"] if sel else C["border"]
            cell_bg  = C["sel"]  if sel else C["card"]

            cell = tk.Frame(self.q_inner, bg=cell_bg, padx=2, pady=2,
                            highlightthickness=3, highlightbackground=hl_color)
            cell.grid(row=r, column=c, padx=4, pady=4)

            img_lbl = tk.Label(cell, image=tk_img, bg=cell_bg, cursor="hand2")
            img_lbl.pack()
            tk.Label(cell, text=item.name[:16], bg=cell_bg,
                     fg=C["text"], font=("Consolas", 7)).pack()

            for w in (cell, img_lbl):
                w.bind("<Button-1>", lambda e, idx=i: self._q_toggle(idx))
                w.bind("<MouseWheel>",
                       lambda e: self.q_cv.yview_scroll(int(-1*(e.delta/120)), "units"))

    def _q_toggle(self, idx):
        if idx in self._sel_queue:
            self._sel_queue.discard(idx)
        else:
            self._sel_queue.add(idx)
        self._rebuild_queue()

    # ══════════════════════════════════════════════════════════════════════════
    # Processing
    # ══════════════════════════════════════════════════════════════════════════

    def _open_bg_tuner(self):
        initial_bgr = self.queue_items[0].bgr if self.queue_items else None
        tuner = BgRemovalTuner(
            parent=self,
            initial_bgr=initial_bgr,
            initial_method=self.bg_var.get(),
            initial_params=dict(self._bg_params),
            queue_items=self.queue_items,
        )
        self.wait_window(tuner)
        if tuner.result_method is not None:
            self.bg_var.set(tuner.result_method)
            self._bg_params = tuner.result_params or {}
            # Update the label to summarise the params
            p = self._bg_params
            if p:
                summary = "  ".join(f"{k}={v}" for k, v in p.items())
                self._bg_params_lbl.config(
                    text=f"已自定义: {summary}", fg=C["accent2"])
            else:
                self._bg_params_lbl.config(text="使用默认参数", fg=C["text_dim"])

    def _start_processing(self):
        if not self.queue_items:
            messagebox.showinfo(
                "队列为空",
                "待处理队列为空。\n\n请先在「待处理队列」标签页中\n"
                "点击「添加图片」或「导入视频切帧」添加内容。")
            self.notebook.select(0)
            return
        if self._processing:
            return

        self._processing = True
        self._stop_animation()
        self.proc_btn.config_text("处理中… 请稍候")
        self.prog_frame.pack(fill="x", padx=12, pady=4)
        self.prog_bar.config(value=0, maximum=len(self.queue_items))
        self.prog_lbl.config(text="准备中…")

        bg      = self.bg_var.get()
        px_h    = self.h_slider.get()
        n_col   = self.c_slider.get()
        bp      = dict(self._bg_params)
        items   = list(self.queue_items)

        def worker():
            results: list = []
            times:   list = []
            for i, item in enumerate(items):
                t0 = time.time()
                try:
                    sprite = full_pipeline(item.bgr, bg, px_h, n_col, bg_params=bp)
                    results.append(ResultItem(sprite, item.name))
                except Exception:
                    results.append(None)
                elapsed = time.time() - t0
                times.append(elapsed)
                avg       = sum(times) / len(times)
                remaining = avg * (len(items) - i - 1)
                self.after(0, lambda i=i, rem=remaining, nm=item.name:
                           self._on_progress(i + 1, len(items), rem, nm))
            self.after(0, lambda r=results: self._on_processing_done(r))

        threading.Thread(target=worker, daemon=True).start()

    def _on_progress(self, current: int, total: int, remaining: float, name: str):
        self.prog_bar.config(value=current)
        m, s = int(remaining // 60), int(remaining % 60)
        eta  = f"{m}分{s:02d}秒" if m else f"{s}秒"
        self.prog_lbl.config(
            text=f"处理 {current}/{total}  |  预计还需 {eta}\n当前: {name}")
        self._set_status(f"处理中 {current}/{total}: {name}")

    def _on_processing_done(self, results: list):
        self._processing = False
        self.proc_btn.config_text("▶  开始批量处理")
        self.prog_frame.pack_forget()

        new_items = [r for r in results if r is not None]
        n_fail    = len(results) - len(new_items)

        if not new_items:
            messagebox.showerror("处理失败", "所有帧均处理失败，请检查图片或抠图方式")
            return

        # Width normalisation across this batch
        max_w = max(r.bgra.shape[1] for r in new_items)
        for r in new_items:
            if r.bgra.shape[1] < max_w:
                c = np.zeros((r.bgra.shape[0], max_w, 4), dtype=np.uint8)
                xo = (max_w - r.bgra.shape[1]) // 2
                c[:, xo:xo + r.bgra.shape[1]] = r.bgra
                r.bgra = c
                r.refresh_thumb()

        self.result_items.extend(new_items)

        first_new = len(self.result_items) - len(new_items)
        self._sel_result = first_new
        self._sel_result_set.clear()
        self._rebuild_results()
        self._show_frame(first_new)
        self.notebook.select(1)

        msg = f"处理完成 ✓  {len(new_items)} 帧成功"
        if n_fail:
            msg += f"，{n_fail} 帧失败"
        self._set_status(msg)
        messagebox.showinfo("完成", msg + "\n\n结果已显示在「处理结果」标签页中。")

    # ══════════════════════════════════════════════════════════════════════════
    # Result tab
    # ══════════════════════════════════════════════════════════════════════════

    def _rebuild_results(self):
        for w in self.r_inner.winfo_children():
            w.destroy()
        self._r_refs.clear()

        n = len(self.result_items)
        n_sel = len(self._sel_result_set)
        self.r_count_lbl.config(text=f"共 {n} 帧")
        self.r_sel_lbl.config(text=f"已选: {n_sel}")
        self._update_frame_lbl()

        if n == 0:
            tk.Label(self.r_inner,
                     text="暂无处理结果\n\n请先在「待处理队列」标签页添加图片，\n然后点击左侧「▶ 开始批量处理」",
                     bg=C["bg"], fg=C["text_dim"],
                     font=("Consolas", 10), justify="center").pack(pady=60)
            return

        for i, item in enumerate(self.result_items):
            r, c = i // self.RESULT_COLS, i % self.RESULT_COLS
            is_preview  = (i == self._sel_result)
            is_batch    = (i in self._sel_result_set)

            tk_img = ImageTk.PhotoImage(item.thumb_pil)
            self._r_refs.append(tk_img)

            # Three visual states:
            #   batch-selected  → purple border + dark-blue bg
            #   current preview → teal border + card bg
            #   neither         → dim border + card bg
            if is_batch:
                hl = C["accent"]
                bg = C["sel"]
            elif is_preview:
                hl = C["accent2"]
                bg = C["card"]
            else:
                hl = C["border"]
                bg = C["card"]

            cell = tk.Frame(self.r_inner, bg=bg, padx=2, pady=2,
                            highlightthickness=3, highlightbackground=hl)
            cell.grid(row=r, column=c, padx=4, pady=4)

            img_lbl = tk.Label(cell, image=tk_img, bg=bg, cursor="hand2")
            img_lbl.pack()
            tk.Label(cell, text=item.name[:16], bg=bg,
                     fg=C["text"], font=("Consolas", 7)).pack()

            for w in (cell, img_lbl):
                w.bind("<Button-1>", lambda e, idx=i: self._select_result(idx))
                w.bind("<MouseWheel>",
                       lambda e: self.r_cv.yview_scroll(int(-1*(e.delta/120)), "units"))

    def _select_result(self, idx: int):
        """Click: set as preview frame AND toggle batch selection."""
        self._stop_animation()
        self._sel_result = idx
        self._show_frame(idx)
        # Toggle batch selection
        if idx in self._sel_result_set:
            self._sel_result_set.discard(idx)
        else:
            self._sel_result_set.add(idx)
        self._rebuild_results()

    def _show_frame(self, idx: int):
        if not self.result_items or idx >= len(self.result_items):
            return
        self._sprite = self.result_items[idx].bgra.copy()
        self._undo_stack.clear()
        self._sel_result = idx
        self._update_frame_lbl()
        self._refresh_preview()

    def _update_frame_lbl(self):
        n = len(self.result_items)
        if n == 0:
            self.frame_lbl.config(text="— / —")
        else:
            self.frame_lbl.config(text=f"{self._sel_result + 1}  /  {n}")

    # ── Result batch selection actions ────────────────────────────────────────

    def _r_select_all(self):
        self._sel_result_set = set(range(len(self.result_items)))
        self._rebuild_results()

    def _r_deselect_all(self):
        self._sel_result_set.clear()
        self._rebuild_results()

    def _r_remove_selected(self):
        if not self._sel_result_set:
            return
        indices = sorted(self._sel_result_set, reverse=True)
        for i in indices:
            del self.result_items[i]
        n_del = len(indices)
        self._sel_result_set.clear()
        # Adjust preview index
        self._sel_result = max(0, min(self._sel_result, len(self.result_items) - 1))
        self._sprite = None
        if self.result_items:
            self._show_frame(self._sel_result)
        self._rebuild_results()
        self._set_status(f"已删除 {n_del} 帧，剩余 {len(self.result_items)} 帧")

    def _r_export_selected(self, scale: int = 1):
        targets = sorted(self._sel_result_set)
        if not targets:
            messagebox.showinfo("提示", "请先选中要导出的帧（点击缩略图选中，再次点击取消）")
            return
        if len(targets) == 1:
            # Single frame → save-as dialog
            item = self.result_items[targets[0]]
            path = filedialog.asksaveasfilename(
                defaultextension=".png", filetypes=[("PNG", "*.png")],
                initialfile=item.name,
                title="导出选中帧")
            if not path:
                return
            out = scale_up(item.bgra, scale) if scale > 1 else item.bgra
            bgra_to_pil(out).save(path)
            self._set_status(f"已导出: {Path(path).name}")
        else:
            # Multiple frames → choose folder
            folder = filedialog.askdirectory(title=f"导出 {len(targets)} 帧到文件夹")
            if not folder:
                return
            for i in targets:
                item = self.result_items[i]
                out = scale_up(item.bgra, scale) if scale > 1 else item.bgra
                bgra_to_pil(out).save(os.path.join(folder, f"{item.name}.png"))
            self._set_status(f"已导出 {len(targets)} 帧到: {folder}")
            messagebox.showinfo("导出完成", f"已导出 {len(targets)} 帧到:\n{folder}")

    def _r_export_selected_big(self):
        self._r_export_selected(scale=self._disp_scale)

    # ══════════════════════════════════════════════════════════════════════════
    # Preview canvas
    # ══════════════════════════════════════════════════════════════════════════

    def _refresh_preview(self):
        if self._sprite is None:
            return
        sc = self._disp_scale
        h, w = self._sprite.shape[:2]
        cw = self.preview_cv.winfo_width()
        ch = self.preview_cv.winfo_height()
        if cw < 10 or ch < 10:
            self.after(120, self._refresh_preview)
            return
        # Best-fit integer scale
        fit_sc = max(1, min(cw // max(1, w), ch // max(1, h)))
        actual = min(sc, fit_sc)
        big = scale_up(self._sprite, actual)
        pil = bgra_to_pil(big)
        xo = max(0, (cw - pil.width)  // 2)
        yo = max(0, (ch - pil.height) // 2)
        self._spr_offset = (xo, yo)
        self._actual_scale = actual
        self.preview_cv.delete("sprite")
        self._tk_img = ImageTk.PhotoImage(pil)
        self.preview_cv.create_image(xo, yo, anchor="nw",
                                     image=self._tk_img, tags="sprite")
        # Grid
        self.preview_cv.delete("grid")
        if actual >= 5:
            for gx in range(0, pil.width + 1, actual):
                self.preview_cv.create_line(xo+gx, yo, xo+gx, yo+pil.height,
                                            fill=C["grid"], tags="grid")
            for gy in range(0, pil.height + 1, actual):
                self.preview_cv.create_line(xo, yo+gy, xo+pil.width, yo+gy,
                                            fill=C["grid"], tags="grid")

    def _on_scale_change(self, v: int):
        self._disp_scale = v
        self._refresh_preview()

    def _on_pv_move(self, e):
        if self._sprite is None:
            return
        sc = getattr(self, "_actual_scale", self._disp_scale)
        xo, yo = self._spr_offset
        sx = (e.x - xo) // sc
        sy = (e.y - yo) // sc
        h, w = self._sprite.shape[:2]
        if 0 <= sx < w and 0 <= sy < h:
            px = self._sprite[sy, sx]
            if px[3] > 0:
                self.coord_lbl.config(
                    text=f"({sx},{sy})  RGB({int(px[2])},{int(px[1])},{int(px[0])})")
            else:
                self.coord_lbl.config(text=f"({sx},{sy})  透明")
        else:
            self.coord_lbl.config(text="")

    def _on_pv_paint(self, e):
        if not self._eraser_mode or self._sprite is None:
            return
        sc = getattr(self, "_actual_scale", self._disp_scale)
        xo, yo = self._spr_offset
        sx = (e.x - xo) // sc
        sy = (e.y - yo) // sc
        h, w = self._sprite.shape[:2]
        r = self._eraser_size
        x1, x2 = max(0, sx-r), min(w, sx+r+1)
        y1, y2 = max(0, sy-r), min(h, sy+r+1)
        if x1 >= x2 or y1 >= y2:
            return
        if e.type == tk.EventType.ButtonPress:
            self._undo_stack.append(self._sprite.copy())
            if len(self._undo_stack) > 30:
                self._undo_stack.pop(0)
        self._sprite[y1:y2, x1:x2, 3] = 0
        # Write back to result item
        if 0 <= self._sel_result < len(self.result_items):
            self.result_items[self._sel_result].bgra = self._sprite
            self.result_items[self._sel_result].refresh_thumb()
        self._refresh_preview()

    def _on_pv_end(self, _):
        pass

    def _toggle_eraser(self):
        self._eraser_mode = not self._eraser_mode
        if self._eraser_mode:
            self.erase_btn.config_text("✏  橡皮擦 ON")
            self.preview_cv.config(cursor="crosshair")
        else:
            self.erase_btn.config_text("✏  橡皮擦 OFF")
            self.preview_cv.config(cursor="")

    def _undo_erase(self):
        if not self._undo_stack:
            self._set_status("没有可撤销的操作")
            return
        self._sprite = self._undo_stack.pop()
        if 0 <= self._sel_result < len(self.result_items):
            self.result_items[self._sel_result].bgra = self._sprite
            self.result_items[self._sel_result].refresh_thumb()
        self._refresh_preview()
        self._set_status("撤销成功 ✓")

    # ══════════════════════════════════════════════════════════════════════════
    # Animation
    # ══════════════════════════════════════════════════════════════════════════

    def _toggle_play(self):
        if self._anim_playing:
            self._stop_animation()
        else:
            self._play_animation()

    def _play_animation(self):
        if len(self.result_items) < 2:
            self._set_status("至少需要 2 帧才能播放动画")
            return
        self._anim_playing = True
        self.play_btn.config_text("⏸  暂停")
        self._anim_tick()

    def _stop_animation(self):
        self._anim_playing = False
        self.play_btn.config_text("▶  播放")
        if self._anim_after:
            self.after_cancel(self._anim_after)
            self._anim_after = None

    def _anim_tick(self):
        if not self._anim_playing or not self.result_items:
            return
        self._sel_result = self._anim_idx % len(self.result_items)
        self._show_frame(self._sel_result)
        self._anim_idx += 1
        ms = max(33, int(1000 / max(1, self._anim_fps)))
        self._anim_after = self.after(ms, self._anim_tick)

    def _anim_first(self):
        self._stop_animation()
        self._select_result(0)

    def _anim_last(self):
        self._stop_animation()
        self._select_result(max(0, len(self.result_items) - 1))

    def _anim_prev(self):
        self._stop_animation()
        self._select_result(max(0, self._sel_result - 1))

    def _anim_next(self):
        self._stop_animation()
        self._select_result(min(len(self.result_items) - 1, self._sel_result + 1))

    def _on_speed(self, val):
        v = max(1, int(float(val)))
        self._anim_fps = v
        self.speed_lbl.config(text=f"{v} FPS")

    # ══════════════════════════════════════════════════════════════════════════
    # Export
    # ══════════════════════════════════════════════════════════════════════════

    def _current_spr(self) -> Optional[np.ndarray]:
        if not self.result_items:
            return None
        return self.result_items[self._sel_result].bgra

    def _export_current(self):
        spr = self._current_spr()
        if spr is None:
            messagebox.showwarning("提示", "暂无处理结果")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            title="导出当前帧 PNG")
        if path:
            bgra_to_pil(spr).save(path)
            self._set_status(f"导出: {Path(path).name}")

    def _export_current_big(self):
        spr = self._current_spr()
        if spr is None:
            messagebox.showwarning("提示", "暂无处理结果")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            title=f"导出当前帧 ×{self._disp_scale}")
        if path:
            bgra_to_pil(scale_up(spr, self._disp_scale)).save(path)
            self._set_status(f"导出 ×{self._disp_scale}: {Path(path).name}")

    def _export_all_folder(self, scale: int = 1):
        if not self.result_items:
            messagebox.showwarning("提示", "暂无处理结果")
            return
        folder = filedialog.askdirectory(title="选择导出文件夹")
        if not folder:
            return
        for item in self.result_items:
            out = scale_up(item.bgra, scale) if scale > 1 else item.bgra
            bgra_to_pil(out).save(os.path.join(folder, f"{item.name}.png"))
        n = len(self.result_items)
        self._set_status(f"已导出 {n} 张到: {folder}")
        messagebox.showinfo("导出完成", f"已导出 {n} 张 PNG 到:\n{folder}")

    def _export_all_folder_big(self):
        self._export_all_folder(scale=self._disp_scale)

    def _export_sheet(self):
        if not self.result_items:
            messagebox.showwarning("提示", "暂无处理结果")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")],
            title="导出 Sprite Sheet")
        if not path:
            return
        sprites = [r.bgra for r in self.result_items]
        cols    = max(1, min(8, len(sprites)))
        sheet   = build_sheet(sprites, cols=cols)
        bgra_to_pil(scale_up(sheet, 4)).save(path)
        self._set_status(f"Sprite Sheet 已导出 ({len(sprites)} 帧, ×4)")
        messagebox.showinfo("导出完成", f"Sprite Sheet ({len(sprites)} 帧) 已导出到:\n{path}")

    # ══════════════════════════════════════════════════════════════════════════
    # Misc
    # ══════════════════════════════════════════════════════════════════════════

    def _set_status(self, msg: str):
        self.status_var.set(msg)


# ═════════════════════════════════════════════════════════════════════════════
# Entry
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = PixelCharApp()
    app.mainloop()

"""
Graphical user interface for the traffic signal optimisation system.

Satisfies Objective 2: a user-facing layer for scenario selection, control
method selection, execution and result visualisation, without editing or
running source files directly.

Built on tkinter, which ships with every CPython installation on Windows, so
the system starts on an examiner's machine with nothing extra installed. A
demonstration that fails to launch is worth nothing, whatever it looks like.

Interface structure
===================
    Left   - a scrollable control column: scenario, method, parameters,
             actions, live progress
    Right  - four tabbed views:
               Comparison   summary tiles, results table, improvement chart
               Convergence  best-fitness curve, updating LIVE as the
                            optimiser runs
               Junction     animated signal head, deterministic queue model
                            and cycle-composition ribbons
               Scenario     the demand profile of the selected scenario

The live convergence view is the important one for demonstration: it shows the
search actually improving generation by generation, which is what distinguishes
an optimisation system from a script that prints a number at the end.

Optimisation runs on a background thread; results reach the interface through a
queue, because tkinter widgets may only be touched from the thread that created
them.

Presentation notes
==================
tkinter has no native rounded containers, so panels are drawn as rounded
rectangles on a Canvas with an ordinary Frame placed inside. Because the frame
is filled with the same colour as the rectangle, only the rounded outline is
visible and the frame's square corners never appear.

The control column is inside a scrollable canvas. Without it, shrinking the
window vertically clipped the progress panel off the bottom with no way to
reach it.
"""

import csv
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import (
    SCENARIOS, LOST_TIME, QIGA_PARAMS, SEARCH_SPACE, TRAIN_SEED_BASE,
    WARMUP_TIME, EVAL_DURATION, RESULTS_DIR, SATURATION_FLOW,
)

# ==========================================================================
# Design tokens
# ==========================================================================
# Interface chrome is a cool neutral grey-blue with a single deep teal accent.
# White-on-accent measures 5.36:1 contrast, above the 4.5:1 threshold in
# WCAG 2.1 for normal-size text, so button labels stay legible on a projector.
BG        = "#eef2f6"     # window ground
CARD      = "#ffffff"     # panel surface
BORDER    = "#dbe3ea"
INK       = "#0f172a"     # primary text
INK_2     = "#475569"     # secondary text
INK_3     = "#94a3b8"     # muted text
GRIDC     = "#e6ecf1"

ACCENT      = "#0e7490"   # deep teal - primary action, focus, progress
ACCENT_D    = "#0b5c73"   # pressed / hover
ACCENT_SOFT = "#e2f1f6"   # tinted fill for badges and selection
ACCENT_DIS  = "#a9cdd8"   # disabled primary

GHOST     = "#e8eef4"     # secondary button fill
GHOST_H   = "#dde5ee"
FIELD     = "#f7f9fb"     # input field fill

# Series palette - kept unchanged from the reported figures. These four hues
# were checked for separation under deuteranopia and protanopia simulation and
# for distinct greyscale luminance, so the charts survive a photocopier.
C_BASE    = "#2a78d6"     # blue    fixed-time
C_GA      = "#1baf7a"     # aqua    genetic algorithm
C_QIGA    = "#eb6834"     # orange  quantum-inspired GA
C_ADAPT   = "#4a3aa7"     # violet  adaptive

OK_C      = "#0f8a5f"     # positive improvement
BAD_C     = "#b4433a"     # negative improvement
WARN_C    = "#b45309"

METHODS = [
    ("Fixed-Time (Webster)", C_BASE),
    ("Genetic Algorithm",    C_GA),
    ("QIGA (proposed)",      C_QIGA),
    ("Adaptive (Webster)",   C_ADAPT),
    ("Adaptive (QIGA)",      C_ADAPT),
]
METHOD_COLOUR = dict(METHODS)

# key, heading, width, anchor, tooltip
COLUMNS = [
    ("method",       "Method",      164, "w",
     "Signal control strategy that produced this row."),
    ("plan",         "Green times", 122, "w",
     "Effective green duration of each of the four phases, in seconds:\n"
     "[NS through, NS left, EW through, EW left]."),
    ("cycle",        "Cycle",        52, "e",
     "Total cycle length: the four green times plus 20 s of lost time\n"
     "(4 x 3 s amber + 4 x 2 s all-red)."),
    ("waiting_time", "Wait",         64, "e",
     "Mean waiting time per completed vehicle, in seconds.\n"
     "Taken from SUMO tripinfo. Weight 0.30 in the composite. Lower is better."),
    ("queue_length", "Queue",        60, "e",
     "Mean number of halted vehicles across all approaches,\n"
     "sampled every 5 simulation seconds. Weight 0.20. Lower is better."),
    ("travel_time",  "Travel",       64, "e",
     "Mean total journey duration per completed vehicle, in seconds.\n"
     "Weight 0.15. Lower is better."),
    ("throughput",   "Veh/h",        62, "e",
     "Vehicles completing their trip per hour.\n"
     "Weight 0.10, applied negatively. Higher is better."),
    ("co2",          "CO2 g",        62, "e",
     "Mean CO2 emitted per completed vehicle, in grams.\n"
     "HBEFA3 PC_G_EU4 emission class. Weight 0.10. Lower is better."),
    ("stops",        "Stops",        56, "e",
     "Mean number of times a vehicle comes to a halt.\n"
     "Weight 0.15. Lower is better."),
    ("improvement",  "Improvement", 104, "e",
     "Reduction in the weighted composite objective relative to the\n"
     "Webster fixed-time baseline. Positive is better."),
]

# Phase colours. North-south shares the blue family, east-west the orange
# family, so a glance at the ribbon shows how the cycle is split between the
# two directions. Lost time is grey because it is not usable green.
PHASE_COLOUR = {
    "A": "#2a78d6",   # NS through + right
    "B": "#8fbaee",   # NS protected left
    "C": "#eb6834",   # EW through + right
    "D": "#f4ab90",   # EW protected left
}
PHASE_LABEL = {"A": "NS through", "B": "NS left",
               "C": "EW through", "D": "EW left"}
YELLOW_C  = "#eda100"
ALLRED_C  = "#c9d3dc"
DARK_ROAD = "#31363d"
JUNC_ROAD = "#3d434b"
LANE_MARK = "#79818b"
CAR_C     = "#f1f5f9"
CAR_EDGE  = "#9aa4b0"

SIG_G = "#22c55e"
SIG_Y = "#eda100"
SIG_R = "#dc2626"


# ==========================================================================
# Small drawing and widget helpers
# ==========================================================================
def round_rect(cv, x1, y1, x2, y2, r, **kw):
    """
    Rounded rectangle on a tkinter Canvas.

    Tk has no rounded-rectangle primitive. Doubling the corner points and
    asking for a smoothed polygon produces a clean quarter-round at each
    corner while the straight edges stay straight.
    """
    r = max(0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
           x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


class Card(tk.Frame):
    """
    A panel with rounded corners and a hairline border.

    The rounded shape is painted on a background canvas; `self.body` is an
    ordinary frame inset far enough that its square corners fall inside the
    rounded outline and are never seen.
    """

    def __init__(self, parent, outer=BG, fill=CARD, border=BORDER,
                 radius=12, pad=14, **kw):
        super().__init__(parent, bg=outer, bd=0, highlightthickness=0, **kw)
        self._fill, self._border, self._radius = fill, border, radius
        self._bgcv = tk.Canvas(self, bg=outer, highlightthickness=0, bd=0)
        self._bgcv.place(x=0, y=0, relwidth=1, relheight=1)
        self.body = tk.Frame(self, bg=fill, bd=0, highlightthickness=0)
        self.body.pack(fill="both", expand=True, padx=pad, pady=pad)
        self.bind("<Configure>", self._repaint)

    def _repaint(self, _=None):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        self._bgcv.delete("all")
        round_rect(self._bgcv, 1, 1, w - 1, h - 1, self._radius,
                   fill=self._fill, outline=self._border, width=1)


class RButton(tk.Canvas):
    """
    A rounded push button.

    ttk cannot round a button's corners on Windows without shipping a custom
    theme, so the button is drawn. It behaves like a normal button: hover and
    pressed states, keyboard focus ring, and an enabled/disabled state.
    """

    def __init__(self, parent, text, command, kind="primary",
                 outer=CARD, width=0, height=34, radius=9, px=1.0):
        h = int(height * px)
        super().__init__(parent, bg=outer, highlightthickness=0, bd=0,
                         height=h, width=int(width * px))
        self.text, self.command, self.kind = text, command, kind
        self.radius = int(radius * px)
        self.px = px
        self._enabled = True
        self._hover = False
        self._down = False
        self.bind("<Configure>", lambda e: self._paint())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)

    # -- appearance ---------------------------------------------------
    def _colours(self):
        if self.kind == "primary":
            if not self._enabled:
                return ACCENT_DIS, "#ffffff", ACCENT_DIS
            base = ACCENT_D if (self._down or self._hover) else ACCENT
            return base, "#ffffff", base
        if not self._enabled:
            return "#f2f5f8", INK_3, BORDER
        base = GHOST_H if (self._down or self._hover) else GHOST
        return base, INK, BORDER

    def _paint(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        fill, fg, outline = self._colours()
        round_rect(self, 1, 1, w - 1, h - 1, self.radius,
                   fill=fill, outline=outline, width=1)
        weight = "Segoe UI Semibold" if self.kind == "primary" else "Segoe UI"
        self.create_text(w / 2, h / 2 + (1 if self._down else 0),
                         text=self.text, fill=fg, font=(weight, 9))

    # -- behaviour ----------------------------------------------------
    def _on_enter(self, _):
        self._hover = True
        self.configure(cursor="hand2" if self._enabled else "")
        self._paint()

    def _on_leave(self, _):
        self._hover = self._down = False
        self._paint()

    def _on_press(self, _):
        if self._enabled:
            self._down = True
            self._paint()

    def _on_release(self, _):
        was = self._down
        self._down = False
        self._paint()
        if was and self._enabled and self.command:
            self.command()

    def set_enabled(self, on: bool):
        self._enabled = bool(on)
        self._paint()

    def set_text(self, text: str):
        self.text = text
        self._paint()


class Tooltip:
    """
    A single reusable hover tip.

    One instance serves every widget and every table heading, so there is only
    ever one borrowed toplevel alive instead of one per target.
    """

    def __init__(self, root, px=1.0):
        self.root = root
        self.px = px
        self.win = None
        self.after_id = None
        self.text = None

    def schedule(self, text, x, y, delay=450):
        if text == self.text and self.win:
            return
        self.cancel()
        self.text = text
        self.after_id = self.root.after(delay, lambda: self._show(text, x, y))

    def cancel(self):
        if self.after_id:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None
        self.text = None
        if self.win:
            self.win.destroy()
            self.win = None

    def _show(self, text, x, y):
        if self.win:
            self.win.destroy()
        self.win = tk.Toplevel(self.root)
        self.win.wm_overrideredirect(True)
        self.win.configure(bg=BORDER)
        tk.Label(self.win, text=text, bg="#1e293b", fg="#f1f5f9",
                 font=("Segoe UI", 8), justify="left",
                 padx=int(9 * self.px), pady=int(6 * self.px)).pack(padx=1, pady=1)
        self.win.wm_geometry(f"+{int(x)}+{int(y)}")


def enable_hidpi():
    """
    Make the process DPI-aware BEFORE any Tk window exists.

    Without this, Windows renders a non-aware window at 96 dpi and then
    bitmap-stretches it to the display scale, which is why the interface
    appears soft or blurred on a 125%/150% display. Must run before Tk() is
    constructed - calling it afterwards has no effect.
    """
    if sys.platform != "win32":
        return
    import ctypes
    for attempt in (
        lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2),   # per-monitor v2
        lambda: ctypes.windll.shcore.SetProcessDpiAwareness(1),   # system aware
        lambda: ctypes.windll.user32.SetProcessDPIAware(),        # legacy
    ):
        try:
            attempt()
            return
        except Exception:
            continue


def load_program():
    """
    Read the 12-phase signal program straight from junction.tll.xml.

    Parsing the network file rather than hard-coding the phase strings means
    the diagram can never fall out of step with what the simulation actually
    runs.
    """
    import xml.etree.ElementTree as ET
    from config import NETWORK_DIR
    root = ET.parse(NETWORK_DIR / "junction.tll.xml").getroot()
    tl = root.find("tlLogic")
    return [(int(ph.get("duration")), ph.get("state"), ph.get("name", ""))
            for ph in tl.findall("phase")]


# Which state-string index drives each drawn lane, per approach, ordered as
# the lane appears on screen. Lane 0 is the kerbside (right-turn) lane, which
# sits west of an approach travelling south, east of one travelling north.
APPROACH_LANES = {
    "N": [0, 1, 2, 3],        # travelling south: R T T L, west to east
    "S": [11, 10, 9, 8],      # travelling north: L T T R, west to east
    "E": [4, 5, 6, 7],        # travelling west:  R T T L, north to south
    "W": [15, 14, 13, 12],    # travelling east:  L T T R, north to south
}


def style_axes(ax, fig):
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDC)
    ax.tick_params(colors=INK_3, labelsize=8, length=3)
    ax.grid(axis="y", color=GRIDC, lw=0.9)
    ax.set_axisbelow(True)


def empty_state(ax, fig, title, hint):
    """Placeholder drawn on an axis that has nothing to show yet."""
    ax.clear()
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    ax.axis("off")
    ax.text(0.5, 0.56, title, ha="center", va="center", fontsize=11,
            color=INK_2, transform=ax.transAxes)
    ax.text(0.5, 0.44, hint, ha="center", va="center", fontsize=8.5,
            color=INK_3, transform=ax.transAxes)


# ==========================================================================
class TrafficOptimiserGUI:
    def __init__(self, root):
        self.root = root
        root.title("QIGA Traffic Signal Optimisation System — TP071862")
        root.configure(bg=BG)

        # Once the process is DPI-aware, Tk reports true physical pixels, so
        # window geometry has to be scaled by hand. Point-sized fonts scale
        # automatically once "tk scaling" is set.
        try:
            dpi = root.winfo_fpixels("1i")
            root.tk.call("tk", "scaling", dpi / 72.0)
            self.px = max(1.0, dpi / 96.0)
        except Exception:
            self.px = 1.0
        self.fig_dpi = int(96 * self.px)

        root.geometry(f"{int(1360 * self.px)}x{int(880 * self.px)}")
        root.minsize(int(980 * self.px), int(600 * self.px))

        self.q = queue.Queue()
        self.worker = None
        self.results = []
        self.baseline = None
        self.curves = {}          # label -> (generations, fitness values)
        self.lines = {}           # label -> Line2D, updated in place
        self.curves_dirty = False
        self.last_draw = 0.0
        self.start_time = None
        self.last_runtime = None
        self.tip = Tooltip(root, self.px)

        self._styles()
        self._layout()
        self._on_scenario_change()
        self.root.after(100, self._drain)

    # ------------------------------------------------------------------
    def _styles(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure(".", background=CARD, foreground=INK)
        s.configure("TFrame", background=CARD)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TLabel", background=CARD, foreground=INK)
        s.configure("Bg.TLabel", background=BG, foreground=INK)
        s.configure("H1.TLabel", background=BG, foreground=INK,
                    font=("Segoe UI Semibold", 15))
        s.configure("Sub.TLabel", background=BG, foreground=INK_2,
                    font=("Segoe UI", 9))
        s.configure("Status.TLabel", background=BG, foreground=INK_2,
                    font=("Segoe UI", 8))
        s.configure("Sec.TLabel", background=CARD, foreground=INK_3,
                    font=("Segoe UI Semibold", 8))
        s.configure("Field.TLabel", background=CARD, foreground=INK_2,
                    font=("Segoe UI", 9))
        s.configure("Hint.TLabel", background=CARD, foreground=INK_3,
                    font=("Segoe UI", 8))
        s.configure("Stat.TLabel", background=CARD, foreground=INK,
                    font=("Segoe UI Semibold", 11))

        # Inputs: flat fields with a teal focus ring, matching the buttons.
        s.configure("TCombobox", fieldbackground=FIELD, background=FIELD,
                    bordercolor=BORDER, arrowcolor=INK_2, lightcolor=FIELD,
                    darkcolor=FIELD, padding=4)
        s.map("TCombobox",
              fieldbackground=[("readonly", FIELD)],
              bordercolor=[("focus", ACCENT), ("hover", ACCENT)],
              selectbackground=[("readonly", FIELD)],
              selectforeground=[("readonly", INK)])
        s.configure("TSpinbox", fieldbackground=FIELD, background=FIELD,
                    bordercolor=BORDER, arrowcolor=INK_2,
                    lightcolor=FIELD, darkcolor=FIELD, padding=3)
        s.map("TSpinbox", bordercolor=[("focus", ACCENT)])

        s.configure("TNotebook", background=BG, borderwidth=0,
                    tabmargins=(2, 4, 2, 0))
        s.configure("TNotebook.Tab", background=BG, foreground=INK_2,
                    padding=(18, 9), font=("Segoe UI", 9), borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", CARD), ("active", "#e4ebf2")],
              foreground=[("selected", ACCENT)],
              font=[("selected", ("Segoe UI Semibold", 9))])

        s.configure("Treeview", background=CARD, fieldbackground=CARD,
                    foreground=INK, rowheight=int(28 * self.px), borderwidth=0,
                    font=("Segoe UI", 9))
        s.map("Treeview", background=[("selected", ACCENT_SOFT)],
              foreground=[("selected", INK)])
        s.configure("Treeview.Heading", background="#f1f5f9", foreground=INK_2,
                    font=("Segoe UI Semibold", 8), borderwidth=0,
                    relief="flat", padding=(4, 7))
        s.map("Treeview.Heading", background=[("active", "#e4ebf2")])

        s.configure("Accent.Horizontal.TProgressbar", background=ACCENT,
                    troughcolor="#e4ebf2", borderwidth=0, thickness=int(7 * self.px),
                    lightcolor=ACCENT, darkcolor=ACCENT)
        s.configure("Vertical.TScrollbar", background="#dfe6ee",
                    troughcolor=BG, borderwidth=0, arrowcolor=INK_3,
                    darkcolor="#dfe6ee", lightcolor="#dfe6ee")
        s.map("Vertical.TScrollbar", background=[("active", "#cbd5e1")])
        s.configure("Horizontal.TScrollbar", background="#dfe6ee",
                    troughcolor=CARD, borderwidth=0, arrowcolor=INK_3,
                    darkcolor="#dfe6ee", lightcolor="#dfe6ee")
        s.map("Horizontal.TScrollbar", background=[("active", "#cbd5e1")])

    # ------------------------------------------------------------------
    def _layout(self):
        head = tk.Frame(self.root, bg=BG)
        head.pack(fill="x", padx=int(18 * self.px), pady=(int(14 * self.px), 0))

        title_row = tk.Frame(head, bg=BG)
        title_row.pack(fill="x")
        rule = tk.Canvas(title_row, bg=BG, highlightthickness=0,
                         width=int(4 * self.px), height=int(38 * self.px))
        rule.pack(side="left", padx=(0, int(11 * self.px)))
        round_rect(rule, 0, 0, int(4 * self.px), int(38 * self.px),
                   int(2 * self.px), fill=ACCENT, outline=ACCENT)

        tbox = tk.Frame(title_row, bg=BG)
        tbox.pack(side="left", anchor="w")
        ttk.Label(tbox, text="Quantum-Inspired Optimisation of Traffic Signal Timing",
                  style="H1.TLabel").pack(anchor="w")
        ttk.Label(tbox, text=f"Four-phase signalised intersection   ·   "
                             f"{SEARCH_SPACE:,} candidate timing plans   ·   "
                             f"Mohammed Faris Farook  TP071862",
                  style="Sub.TLabel").pack(anchor="w", pady=(2, 0))

        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x",
                                                      pady=(int(12 * self.px), 0))

        # Packed before the body and anchored to the bottom: an expanding body
        # packed first would push the status bar off the window entirely.
        statuswrap = tk.Frame(self.root, bg=BG)
        statuswrap.pack(side="bottom", fill="x")
        tk.Frame(statuswrap, bg=BORDER, height=1).pack(fill="x")
        self.statusbar = ttk.Label(statuswrap, text="Ready.", style="Status.TLabel",
                                   padding=(int(20 * self.px), int(6 * self.px)))
        self.statusbar.pack(fill="x")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True,
                  padx=int(18 * self.px), pady=(int(12 * self.px), int(8 * self.px)))
        self._controls(body)
        self._views(body)

    # ------------------------------------------------------------------
    # Left column - scrollable so the progress panel is always reachable
    # ------------------------------------------------------------------
    def _controls(self, parent):
        width = int(318 * self.px)
        holder = tk.Frame(parent, bg=BG, width=width)
        holder.pack(side="left", fill="y", padx=(0, int(16 * self.px)))
        holder.pack_propagate(False)
        holder.grid_propagate(False)

        # A canvas gives the column its own viewport. When the window is made
        # short the panels scroll instead of being clipped off the bottom,
        # which is what previously made the progress panel unreachable.
        # Grid, not pack: a scrollbar packed after an expanding canvas is
        # allocated zero width and never becomes visible.
        self.ccanvas = tk.Canvas(holder, bg=BG, highlightthickness=0, bd=0,
                                 width=width)
        self.cscroll = ttk.Scrollbar(holder, orient="vertical",
                                     style="Vertical.TScrollbar",
                                     command=self.ccanvas.yview)
        self.ccanvas.configure(yscrollcommand=self._on_col_scroll)
        self.ccanvas.grid(row=0, column=0, sticky="nsew")
        self.cscroll.grid(row=0, column=1, sticky="ns")
        self.cscroll.grid_remove()
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)

        col = tk.Frame(self.ccanvas, bg=BG)
        self._col_win = self.ccanvas.create_window((0, 0), window=col,
                                                   anchor="nw", width=width)
        col.bind("<Configure>", self._sync_col_scroll)
        self.ccanvas.bind("<Configure>", self._sync_col_width)
        for w in (self.ccanvas, col):
            w.bind("<MouseWheel>", self._on_wheel)
            w.bind("<Button-4>", self._on_wheel)
            w.bind("<Button-5>", self._on_wheel)

        self._configuration_card(col)
        self._actions_card(col)
        self._progress_card(col)
        # The panels have no size until Tk has laid them out, so the first
        # scrollregion has to be computed after the event loop goes idle.
        self.root.after_idle(self._sync_col_scroll)
        self.root.bind("<Configure>", lambda e: self._sync_col_scroll(), add="+")

    def _on_col_scroll(self, first, last):
        """Show the scrollbar only when the column actually overflows."""
        self.cscroll.set(first, last)
        needed = not (float(first) <= 0.0 and float(last) >= 1.0)
        if needed and not self.cscroll.winfo_ismapped():
            self.cscroll.grid()
        elif not needed and self.cscroll.winfo_ismapped():
            self.cscroll.grid_remove()

    def _sync_col_scroll(self, _=None):
        try:
            box = self.ccanvas.bbox("all")
            if not box:
                return
            self.ccanvas.configure(scrollregion=box)
            # yscrollcommand does not always fire on a pure geometry change,
            # so the scrollbar's own visibility is refreshed here too.
            self._on_col_scroll(*self.ccanvas.yview())
        except tk.TclError:
            pass

    def _sync_col_width(self, event):
        self.ccanvas.itemconfigure(self._col_win, width=event.width)

    def _on_wheel(self, event):
        if not self.ccanvas.winfo_exists():
            return
        first, last = self.ccanvas.yview()
        if first <= 0.0 and last >= 1.0:
            return                      # nothing to scroll
        step = -1 if getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0 else 1
        self.ccanvas.yview_scroll(step, "units")

    # ------------------------------------------------------------------
    def _configuration_card(self, col):
        c = Card(col, outer=BG)
        c.pack(fill="x")
        inner = c.body
        self._bind_wheel(c)

        ttk.Label(inner, text="CONFIGURATION", style="Sec.TLabel").pack(anchor="w")

        ttk.Label(inner, text="Traffic scenario", style="Field.TLabel"
                  ).pack(anchor="w", pady=(int(10 * self.px), 3))
        self.scenario_var = tk.StringVar(value="tv_switch")
        cb = ttk.Combobox(inner, textvariable=self.scenario_var, state="readonly",
                          values=list(SCENARIOS.keys()), font=("Segoe UI", 9))
        cb.pack(fill="x")
        cb.bind("<<ComboboxSelected>>", self._on_scenario_change)

        self.badge = tk.Canvas(inner, bg=CARD, highlightthickness=0,
                               height=int(21 * self.px))
        self.badge.pack(fill="x", pady=(int(8 * self.px), 4))
        self._badge_text = ("", ACCENT_SOFT, ACCENT)
        self.badge.bind("<Configure>", lambda e: self._paint_badge())

        self.desc = ttk.Label(inner, text="", style="Hint.TLabel",
                              wraplength=int(258 * self.px), justify="left")
        self.desc.pack(anchor="w")

        ttk.Label(inner, text="Control method", style="Field.TLabel"
                  ).pack(anchor="w", pady=(int(14 * self.px), 3))
        self.method_var = tk.StringVar(value="QIGA (proposed)")
        mb = ttk.Combobox(inner, textvariable=self.method_var, state="readonly",
                          values=[m for m, _ in METHODS], font=("Segoe UI", 9))
        mb.pack(fill="x")
        mb.bind("<<ComboboxSelected>>", lambda e: self._paint_swatch())
        self.swatch = tk.Canvas(inner, bg=CARD, highlightthickness=0,
                                height=int(4 * self.px))
        self.swatch.pack(fill="x", pady=(4, 0))
        self.swatch.bind("<Configure>", lambda e: self._paint_swatch())

        grid = tk.Frame(inner, bg=CARD)
        grid.pack(fill="x", pady=(int(14 * self.px), 0))
        ttk.Label(grid, text="Generations", style="Field.TLabel"
                  ).grid(row=0, column=0, sticky="w")
        self.gens_var = tk.IntVar(value=15)
        ttk.Spinbox(grid, from_=5, to=100, textvariable=self.gens_var, width=6,
                    font=("Segoe UI", 9)).grid(row=0, column=1, sticky="e")
        ttk.Label(grid, text="Traffic seed", style="Field.TLabel"
                  ).grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.seed_var = tk.IntVar(value=TRAIN_SEED_BASE)
        ttk.Spinbox(grid, from_=0, to=999999, textvariable=self.seed_var, width=8,
                    font=("Segoe UI", 9)).grid(row=1, column=1, sticky="e", pady=(6, 0))
        grid.columnconfigure(0, weight=1)

        self.gen_hint = tk.Label(inner, text="", bg=CARD, fg=INK_3,
                                 font=("Segoe UI", 8),
                                 wraplength=int(258 * self.px),
                                 justify="left", anchor="w")
        self.gen_hint.pack(fill="x", pady=(int(9 * self.px), 0))
        self.gens_var.trace_add("write", lambda *a: self._gen_hint())
        self._gen_hint()

    # ------------------------------------------------------------------
    def _actions_card(self, col):
        c = Card(col, outer=BG)
        c.pack(fill="x", pady=(int(14 * self.px), 0))
        a = c.body
        self._bind_wheel(c)
        ttk.Label(a, text="RUN", style="Sec.TLabel").pack(anchor="w",
                                                          pady=(0, int(9 * self.px)))

        self.b_run = RButton(a, "Run selected method", self.on_run,
                             kind="primary", px=self.px, height=36)
        self.b_run.pack(fill="x")
        self.b_all = RButton(a, "Compare all methods", self.on_all,
                             kind="ghost", px=self.px)
        self.b_all.pack(fill="x", pady=(int(7 * self.px), 0))

        row = tk.Frame(a, bg=CARD)
        row.pack(fill="x", pady=(int(7 * self.px), 0))
        self.b_view = RButton(row, "SUMO-GUI", self.on_view, kind="ghost",
                              px=self.px)
        self.b_view.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.b_export = RButton(row, "Export CSV", self.on_export, kind="ghost",
                                px=self.px)
        self.b_export.pack(side="left", fill="x", expand=True, padx=(3, 0))

        row2 = tk.Frame(a, bg=CARD)
        row2.pack(fill="x", pady=(int(7 * self.px), 0))
        self.b_png = RButton(row2, "Save chart", self.on_save_png, kind="ghost",
                             px=self.px)
        self.b_png.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.b_clear = RButton(row2, "Clear", self.on_clear, kind="ghost",
                               px=self.px)
        self.b_clear.pack(side="left", fill="x", expand=True, padx=(3, 0))

        for w, tip in ((self.b_run, "Run only the method selected above."),
                       (self.b_all, "Run Webster, GA, QIGA and the adaptive\n"
                                    "controller in sequence on the same seed."),
                       (self.b_view, "Open the SUMO graphical simulator and watch\n"
                                     "the best plan found so far drive the junction."),
                       (self.b_export, "Write the results table to a CSV file."),
                       (self.b_png, "Save the chart on the visible tab as a\n"
                                    "300 dpi PNG, ready to paste into the report."),
                       (self.b_clear, "Discard all results and reset the charts.")):
            self._attach_tip(w, tip)

    # ------------------------------------------------------------------
    def _progress_card(self, col):
        c = Card(col, outer=BG)
        c.pack(fill="x", pady=(int(14 * self.px), int(4 * self.px)))
        pr = c.body
        self._bind_wheel(c)
        ttk.Label(pr, text="PROGRESS", style="Sec.TLabel").pack(anchor="w")
        self.stat_line = ttk.Label(pr, text="Idle", style="Stat.TLabel")
        self.stat_line.pack(anchor="w", pady=(int(6 * self.px), int(7 * self.px)))
        self.bar = ttk.Progressbar(pr, style="Accent.Horizontal.TProgressbar",
                                   mode="determinate", maximum=100)
        self.bar.pack(fill="x")
        self.sub_line = ttk.Label(pr, text="Choose a scenario and a method, then "
                                           "press Run.", style="Hint.TLabel",
                                  wraplength=int(258 * self.px), justify="left")
        self.sub_line.pack(anchor="w", pady=(int(7 * self.px), 0))

    def _bind_wheel(self, widget):
        """Wheel scrolling works anywhere over the control column."""
        for w in (widget, widget.body):
            w.bind("<MouseWheel>", self._on_wheel)
            w.bind("<Button-4>", self._on_wheel)
            w.bind("<Button-5>", self._on_wheel)

    def _attach_tip(self, widget, text):
        widget.bind("<Enter>", lambda e, t=text, w=widget: self.tip.schedule(
            t, w.winfo_rootx() + 14, w.winfo_rooty() + w.winfo_height() + 6),
            add="+")
        widget.bind("<Leave>", lambda e: self.tip.cancel(), add="+")

    def _paint_badge(self):
        text, bg, fg = self._badge_text
        cv = self.badge
        cv.delete("all")
        if not text:
            return
        h = cv.winfo_height() or int(21 * self.px)
        est = int(len(text) * 5.6 * self.px) + int(18 * self.px)
        w = min(est, cv.winfo_width() or est)
        round_rect(cv, 0, 0, w, h, h / 2, fill=bg, outline=bg)
        cv.create_text(int(9 * self.px), h / 2, anchor="w", text=text, fill=fg,
                       font=("Segoe UI Semibold", 8))

    def _paint_swatch(self):
        cv = self.swatch
        cv.delete("all")
        w = cv.winfo_width() or int(260 * self.px)
        h = cv.winfo_height() or int(4 * self.px)
        colour = METHOD_COLOUR.get(self.method_var.get(), ACCENT)
        round_rect(cv, 0, 0, w, h, h / 2, fill=colour, outline=colour)

    # ------------------------------------------------------------------
    # Right side - tabbed views
    # ------------------------------------------------------------------
    def _views(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(side="left", fill="both", expand=True)
        self.nb = nb
        nb.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self._comparison_tab(nb)
        self._convergence_tab(nb)
        self._junction_tab(nb)
        self._scenario_tab(nb)

    # ------------------------------------------------------------------
    def _comparison_tab(self, nb):
        t = Card(nb, outer=BG, pad=int(14 * self.px))
        nb.add(t, text="Comparison")
        f = t.body

        # ---- summary tiles ------------------------------------------
        strip = tk.Frame(f, bg=CARD)
        strip.pack(fill="x")
        self.tiles = {}
        specs = [
            ("best",   "BEST METHOD",  "—",
             "The method with the largest reduction in the composite objective."),
            ("gain",   "IMPROVEMENT",  "—",
             "Composite improvement of the best method over the Webster\n"
             "fixed-time baseline on this scenario."),
            ("cycle",  "CYCLE LENGTH", "—",
             "Cycle length of the best plan: four green times plus 20 s\n"
             "of lost time."),
            ("wait",   "MEAN WAIT",    "—",
             "Mean waiting time per vehicle under the best plan,\n"
             "and the change against the baseline."),
            ("runs",   "RUNTIME",      "—",
             "Wall-clock time of the last run, and the number of\n"
             "SUMO simulations it consumed."),
        ]
        for i, (key, label, value, tip) in enumerate(specs):
            tile = self._tile(strip, label, value, tip)
            tile.grid(row=0, column=i, sticky="nsew",
                      padx=(0 if i == 0 else int(9 * self.px), 0))
            strip.columnconfigure(i, weight=1, uniform="tile")
            self.tiles[key] = tile

        # ---- results table ------------------------------------------
        table_wrap = tk.Frame(f, bg=CARD)
        table_wrap.pack(fill="x", pady=(int(14 * self.px), 0))

        # A drawn colour chip in the tree column carries the same colour the
        # method uses in every chart, so a row can be matched to a bar or a
        # curve at a glance. Colouring the row TEXT instead would have been
        # simpler but puts pale hues on white, below the contrast threshold.
        self.chips = {label: self._chip_image(colour) for label, colour in METHODS}

        cols = [c[0] for c in COLUMNS]
        self.tree = ttk.Treeview(table_wrap, columns=cols, show="tree headings",
                                 height=5, selectmode="browse")
        self.tree.heading("#0", text="")
        self.tree.column("#0", width=int(26 * self.px), minwidth=int(26 * self.px),
                         stretch=False, anchor="center")
        for key, label, w, anchor, _tip in COLUMNS:
            self.tree.heading(key, text=label, anchor=anchor)
            self.tree.column(key, width=int(w * self.px), anchor=anchor,
                             stretch=(key == "method"))
        self.tree.pack(fill="x")
        # The ten metric columns need more width than a narrow window offers.
        # Rather than truncate a column, the table scrolls sideways, and the
        # scrollbar appears only when it is actually needed.
        self.tscroll = ttk.Scrollbar(table_wrap, orient="horizontal",
                                     style="Horizontal.TScrollbar",
                                     command=self.tree.xview)
        self.tree.configure(xscrollcommand=self._on_table_scroll)
        self.tree.tag_configure("baseline", foreground=INK_2)

        # Column headings carry the definition of each metric and its weight
        # in the composite, so the meaning of a column is one hover away
        # instead of buried in the report.
        self._head_tips = {f"#{i + 1}": c[4] for i, c in enumerate(COLUMNS)}
        self.tree.bind("<Motion>", self._tree_motion)
        self.tree.bind("<Leave>", lambda e: self.tip.cancel())

        self.table_empty = ttk.Label(
            table_wrap,
            text="No results yet — press Run selected method, or Compare all "
                 "methods, to populate this table.",
            style="Hint.TLabel")
        self.table_empty.pack(anchor="w", pady=(int(10 * self.px), 0))

        # ---- improvement chart --------------------------------------
        self.fig1 = Figure(figsize=(7.8, 3.2), dpi=self.fig_dpi)
        self.ax1 = self.fig1.add_subplot(111)
        self._reset_bar_chart()
        self.cv1 = FigureCanvasTkAgg(self.fig1, master=f)
        self.cv1.get_tk_widget().pack(fill="both", expand=True,
                                      pady=(int(12 * self.px), 0))

    def _chip_image(self, colour):
        """A small filled disc used as the row marker in the results table."""
        d = int(12 * self.px)
        img = tk.PhotoImage(width=d, height=d)
        r = d / 2.0
        for y in range(d):
            for x in range(d):
                dist = ((x + 0.5 - r) ** 2 + (y + 0.5 - r) ** 2) ** 0.5
                img.put(colour if dist <= r - 0.6 else CARD, (x, y))
        return img

    def _on_table_scroll(self, first, last):
        self.tscroll.set(first, last)
        needed = not (float(first) <= 0.0 and float(last) >= 1.0)
        if needed and not self.tscroll.winfo_ismapped():
            self.tscroll.pack(fill="x", pady=(2, 0))
        elif not needed and self.tscroll.winfo_ismapped():
            self.tscroll.pack_forget()

    def _tile(self, parent, label, value, tip):
        """One statistic in the summary strip."""
        card = Card(parent, outer=CARD, fill="#f7fafc", border=BORDER,
                    radius=10, pad=int(11 * self.px))
        b = card.body
        b.configure(bg="#f7fafc")
        lab = tk.Label(b, text=label, bg="#f7fafc", fg=INK_3,
                       font=("Segoe UI Semibold", 7), anchor="w")
        lab.pack(anchor="w")
        val = tk.Label(b, text=value, bg="#f7fafc", fg=INK,
                       font=("Segoe UI Semibold", 12), anchor="w")
        val.pack(anchor="w", pady=(int(3 * self.px), 0))
        sub = tk.Label(b, text="", bg="#f7fafc", fg=INK_3,
                       font=("Segoe UI", 8), anchor="w")
        sub.pack(anchor="w")
        card.value_lbl, card.sub_lbl = val, sub
        for w in (card, b, lab, val, sub):
            self._attach_tip(w, tip)
        return card

    def _set_tile(self, key, value, sub="", colour=INK):
        t = self.tiles[key]
        t.value_lbl.config(text=value, fg=colour)
        t.sub_lbl.config(text=sub)

    def _tree_motion(self, event):
        """Show the metric definition when the pointer rests on a heading."""
        if self.tree.identify_region(event.x, event.y) != "heading":
            self.tip.cancel()
            return
        col = self.tree.identify_column(event.x)
        text = self._head_tips.get(col)
        if text:
            self.tip.schedule(text, event.x_root + 12, event.y_root + 20)
        else:
            self.tip.cancel()

    # ------------------------------------------------------------------
    def _convergence_tab(self, nb):
        t = Card(nb, outer=BG, pad=int(14 * self.px))
        nb.add(t, text="Convergence")
        f = t.body
        ttk.Label(f, text="Best fitness found so far, updating live as the search "
                          "runs. Lower is better; the dashed line is the Webster "
                          "fixed-time baseline at 0.80.",
                  style="Hint.TLabel").pack(anchor="w")
        self.fig2 = Figure(figsize=(7.8, 4.6), dpi=self.fig_dpi)
        self.ax2 = self.fig2.add_subplot(111)
        self.cv2 = FigureCanvasTkAgg(self.fig2, master=f)
        self.cv2.get_tk_widget().pack(fill="both", expand=True,
                                      pady=(int(8 * self.px), 0))
        self._reset_conv_chart()

    def _scenario_tab(self, nb):
        t = Card(nb, outer=BG, pad=int(14 * self.px))
        nb.add(t, text="Scenario")
        f = t.body
        ttk.Label(f, text="Traffic demand offered to each approach over the "
                          "measurement period. Steady scenarios hold a constant "
                          "rate; time-varying scenarios change it mid-run, which "
                          "is where a fixed plan loses ground.",
                  style="Hint.TLabel", wraplength=int(760 * self.px),
                  justify="left").pack(anchor="w")
        self.fig3 = Figure(figsize=(7.8, 4.6), dpi=self.fig_dpi)
        self.ax3 = self.fig3.add_subplot(111)
        self.cv3 = FigureCanvasTkAgg(self.fig3, master=f)
        self.cv3.get_tk_widget().pack(fill="both", expand=True,
                                      pady=(int(8 * self.px), 0))

    # ------------------------------------------------------------------
    # Junction view
    # ------------------------------------------------------------------
    def _junction_tab(self, nb):
        t = Card(nb, outer=BG, pad=int(14 * self.px))
        nb.add(t, text="Junction")
        f = t.body

        ttk.Label(f, text="The signal program running on the selected plan. "
                          "Queues shown are a deterministic input–output model "
                          "driven by the scenario's mean demand and the saturation "
                          "flow rate — an illustration of how the plan serves "
                          "each approach, not SUMO output.",
                  style="Hint.TLabel", wraplength=int(760 * self.px),
                  justify="left").pack(anchor="w")

        row = tk.Frame(f, bg=CARD)
        row.pack(fill="x", pady=(int(10 * self.px), 0))

        side = int(388 * self.px)
        self.jcanvas = tk.Canvas(row, width=side, height=side, bg=CARD,
                                 highlightthickness=0)
        self.jcanvas.pack(side="left")

        info = tk.Frame(row, bg=CARD)
        info.pack(side="left", fill="both", expand=True, padx=(int(18 * self.px), 0))

        ttk.Label(info, text="CURRENT PHASE", style="Sec.TLabel").pack(anchor="w")
        self.phase_name = ttk.Label(info, text="—", style="Stat.TLabel")
        self.phase_name.pack(anchor="w", pady=(4, 0))
        self.phase_detail = ttk.Label(info, text="", style="Hint.TLabel",
                                      justify="left")
        self.phase_detail.pack(anchor="w", pady=(2, int(12 * self.px)))

        ttk.Label(info, text="PLAN BEING SHOWN", style="Sec.TLabel").pack(anchor="w")
        self.anim_plan_lbl = ttk.Label(info, text="—", style="Field.TLabel",
                                       justify="left")
        self.anim_plan_lbl.pack(anchor="w", pady=(4, int(10 * self.px)))

        ttk.Label(info, text="MODELLED QUEUE", style="Sec.TLabel").pack(anchor="w")
        self.queue_lbl = ttk.Label(info, text="—", style="Hint.TLabel",
                                   justify="left")
        self.queue_lbl.pack(anchor="w", pady=(4, int(12 * self.px)))

        btns = tk.Frame(info, bg=CARD)
        btns.pack(anchor="w")
        self.b_play = RButton(btns, "Pause", self._toggle_anim, kind="ghost",
                              px=self.px, width=78)
        self.b_play.pack(side="left")
        self.b_best = RButton(btns, "Show best plan",
                              lambda: self._set_anim_plan(None), kind="ghost",
                              px=self.px, width=124)
        self.b_best.pack(side="left", padx=(int(7 * self.px), 0))

        ttk.Label(info, text="Runs at 8x real time. Green durations come from "
                             "the best plan found so far, or the Webster "
                             "baseline before any run.",
                  style="Hint.TLabel", wraplength=int(280 * self.px),
                  justify="left").pack(anchor="w", pady=(int(12 * self.px), 0))

        ttk.Label(f, text="CYCLE COMPOSITION", style="Sec.TLabel"
                  ).pack(anchor="w", pady=(int(14 * self.px), 4))
        self.rcanvas = tk.Canvas(f, height=int(158 * self.px), bg=CARD,
                                 highlightthickness=0)
        self.rcanvas.pack(fill="x")
        self.rcanvas.bind("<Configure>", lambda e: self._draw_ribbons())

        # animation state
        self.program = load_program()
        self.anim_plan = None
        self.anim_i = 0
        self.anim_t = 0.0
        self.anim_running = True
        self.queues = {k: 0.0 for k in ("N", "E", "S", "W")}
        self._set_anim_plan(None)
        self.root.after(60, self._anim_tick)

    # ------------------------------------------------------------------
    def _phase_durations(self, greens):
        """Full 12-phase durations with the four green times substituted in."""
        durs = [d for d, _, _ in self.program]
        for slot, idx in enumerate((0, 3, 6, 9)):
            durs[idx] = int(greens[slot])
        return durs

    def _best_result(self):
        best = None
        for r in self.results:
            if r["improvement"] is not None and (
                    best is None or r["improvement"] > best["improvement"]):
                best = r
        return best

    def _set_anim_plan(self, plan):
        if plan is None:
            best = self._best_result()
            if best is not None:
                plan, src = list(best["plan"]), best["label"]
            else:
                try:
                    from fixed_time import get_baseline_timing
                    plan = get_baseline_timing(self.scenario_var.get())
                except Exception:
                    plan = [30, 15, 30, 15]
                src = "Webster baseline"
        else:
            src = "manual"
        self.anim_plan = plan
        self.anim_i, self.anim_t = 0, 0.0
        self.queues = {k: 0.0 for k in ("N", "E", "S", "W")}
        cyc = sum(plan) + LOST_TIME
        self.anim_plan_lbl.config(text=f"{plan}   ·   cycle {cyc} s\n{src}")
        self._draw_ribbons()

    def _toggle_anim(self):
        self.anim_running = not self.anim_running
        self.b_play.set_text("Pause" if self.anim_running else "Play")

    def _step_queues(self, dt, state):
        """
        Advance the deterministic queue model by dt simulation seconds.

        Vehicles arrive at the scenario's demand rate and discharge at the
        saturation flow rate while the approach holds a green indication. This
        is the same input-output relationship that Webster's uniform delay term
        is derived from, so what the diagram shows is consistent with how the
        baseline plan was computed.
        """
        flows = SCENARIOS[self.scenario_var.get()]["flows"]
        for ap, idxs in APPROACH_LANES.items():
            arrive = flows.get(ap, 0) / 3600.0 * dt
            greens = sum(1 for i in idxs if state[i] in "Gg")
            depart = (SATURATION_FLOW / 3600.0) * greens * dt if greens else 0.0
            q = self.queues[ap] + arrive - depart
            self.queues[ap] = max(0.0, min(q, 40.0))

    def _anim_tick(self):
        try:
            if self.anim_running and self.anim_plan:
                durs = self._phase_durations(self.anim_plan)
                dt = 0.06 * 8.0                       # 8x real time
                self.anim_t += dt
                self._step_queues(dt, self.program[self.anim_i][1])
                if self.anim_t >= durs[self.anim_i]:
                    self.anim_t = 0.0
                    self.anim_i = (self.anim_i + 1) % len(durs)
                if self.nb.index(self.nb.select()) == 2:
                    self._draw_junction()
        except (tk.TclError, AttributeError, IndexError):
            pass
        self.root.after(60, self._anim_tick)

    # ------------------------------------------------------------------
    def _draw_junction(self):
        c = self.jcanvas
        c.delete("all")
        S = int(self.jcanvas.cget("width"))
        k = S / 388.0
        durs = self._phase_durations(self.anim_plan)
        _, state, name = self.program[self.anim_i]

        mid, half = S / 2, 56 * k

        # ---- carriageway --------------------------------------------
        for x0, y0, x1, y1 in (
                (mid - half, 0, mid + half, mid - half),          # north
                (mid - half, mid + half, mid + half, S),          # south
                (mid + half, mid - half, S, mid + half),          # east
                (0, mid - half, mid - half, mid + half)):         # west
            c.create_rectangle(x0, y0, x1, y1, fill=DARK_ROAD, outline="")
        c.create_rectangle(mid - half, mid - half, mid + half, mid + half,
                           fill=JUNC_ROAD, outline="")

        # ---- lane markings ------------------------------------------
        for i in (1, 2, 3):
            off = -half + (2 * half) * i / 4
            c.create_line(mid + off, 0, mid + off, mid - half,
                          fill=LANE_MARK, dash=(4, 4))
            c.create_line(mid + off, mid + half, mid + off, S,
                          fill=LANE_MARK, dash=(4, 4))
            c.create_line(mid + half, mid + off, S, mid + off,
                          fill=LANE_MARK, dash=(4, 4))
            c.create_line(0, mid + off, mid - half, mid + off,
                          fill=LANE_MARK, dash=(4, 4))

        w = (2 * half) / 4
        car_len, gap = 13 * k, 4 * k
        pitch = car_len + gap
        car_w = w * 0.62

        def colour(ch):
            return {"G": SIG_G, "g": SIG_G, "y": SIG_Y, "r": SIG_R}.get(ch, "#555")

        # ---- queued vehicles ----------------------------------------
        # The modelled queue is shared equally between the approach's four
        # lanes, drawn backwards from the stop line.
        for ap, idxs in APPROACH_LANES.items():
            per_lane = self.queues[ap] / 4.0
            n_draw = int(per_lane)
            frac = per_lane - n_draw
            for n in range(4):
                cx_or_cy = mid - half + (n + 0.5) * w
                for j in range(min(n_draw + (1 if frac > 0.25 else 0), 9)):
                    d0 = 12 * k + j * pitch
                    d1 = d0 + car_len
                    if ap == "N":
                        box = (cx_or_cy - car_w / 2, mid - half - d1,
                               cx_or_cy + car_w / 2, mid - half - d0)
                    elif ap == "S":
                        box = (cx_or_cy - car_w / 2, mid + half + d0,
                               cx_or_cy + car_w / 2, mid + half + d1)
                    elif ap == "E":
                        box = (mid + half + d0, cx_or_cy - car_w / 2,
                               mid + half + d1, cx_or_cy + car_w / 2)
                    else:
                        box = (mid - half - d1, cx_or_cy - car_w / 2,
                               mid - half - d0, cx_or_cy + car_w / 2)
                    if box[0] < -car_len or box[1] < -car_len:
                        continue
                    round_rect(c, *box, 3 * k, fill=CAR_C, outline=CAR_EDGE)

        # ---- signal indicators at each stop line ---------------------
        for ap, idxs in APPROACH_LANES.items():
            for n, li in enumerate(idxs):
                col = colour(state[li])
                if ap == "N":
                    x = mid - half + n * w
                    c.create_rectangle(x + 2, mid - half - 9 * k, x + w - 2,
                                       mid - half - 3 * k, fill=col, outline="")
                elif ap == "S":
                    x = mid - half + n * w
                    c.create_rectangle(x + 2, mid + half + 3 * k, x + w - 2,
                                       mid + half + 9 * k, fill=col, outline="")
                elif ap == "E":
                    y = mid - half + n * w
                    c.create_rectangle(mid + half + 3 * k, y + 2,
                                       mid + half + 9 * k, y + w - 2,
                                       fill=col, outline="")
                else:
                    y = mid - half + n * w
                    c.create_rectangle(mid - half - 9 * k, y + 2,
                                       mid - half - 3 * k, y + w - 2,
                                       fill=col, outline="")

        # ---- compass and per-approach queue counts -------------------
        for txt, x, y in (("N", mid, 13 * k), ("S", mid, S - 13 * k),
                          ("E", S - 13 * k, mid), ("W", 13 * k, mid)):
            c.create_text(x, y, text=txt, fill=INK_3,
                          font=("Segoe UI Semibold", 9))

        # Each queue counter sits in the quadrant next to the approach it
        # belongs to, so the number never has to be traced back to an arm.
        chip_w = 62 * k
        chips = (("N", mid + half + 8 * k, 10 * k),
                 ("W", 8 * k, mid - half - 24 * k),
                 ("S", mid - half - chip_w - 8 * k, S - 26 * k),
                 ("E", S - chip_w - 8 * k, mid + half + 10 * k))
        for ap, x, y in chips:
            txt = f"{ap}  {self.queues[ap]:.0f} veh"
            wpx = chip_w
            round_rect(c, x, y, x + wpx, y + 16 * k, 8 * k,
                       fill="#f1f5f9", outline=BORDER)
            c.create_text(x + wpx / 2, y + 8 * k, text=txt, fill=INK_2,
                          font=("Segoe UI", 8))

        remaining = max(0, durs[self.anim_i] - self.anim_t)
        pretty = name.replace("_", " ") if name else f"phase {self.anim_i}"
        self.phase_name.config(text=pretty)
        self.phase_detail.config(
            text=f"{durs[self.anim_i]} s total   ·   {remaining:.0f} s remaining\n"
                 f"program phase {self.anim_i + 1} of {len(durs)}")
        total_q = sum(self.queues.values())
        worst = max(self.queues, key=lambda a: self.queues[a])
        self.queue_lbl.config(
            text=f"{total_q:.0f} vehicles waiting in total\n"
                 f"longest approach: {worst} with {self.queues[worst]:.0f}")

    # ------------------------------------------------------------------
    def _draw_ribbons(self):
        """One horizontal bar per method, showing how its cycle is divided."""
        c = self.rcanvas
        c.delete("all")
        W = c.winfo_width()
        if W < 50:
            return
        rows = list(self.results) or [{"label": "Selected plan",
                                       "plan": self.anim_plan,
                                       "improvement": None}]
        pad_l = int(158 * self.px)
        bar_h = int(21 * self.px)
        gap = int(10 * self.px)
        longest = max(sum(r["plan"]) + LOST_TIME for r in rows)
        avail = max(60, W - pad_l - int(74 * self.px))

        for i, r in enumerate(rows):
            y = i * (bar_h + gap) + int(4 * self.px)
            c.create_oval(int(6 * self.px), y + bar_h / 2 - int(3 * self.px),
                          int(12 * self.px), y + bar_h / 2 + int(3 * self.px),
                          fill=METHOD_COLOUR.get(r["label"], INK_3), outline="")
            c.create_text(int(18 * self.px), y + bar_h / 2, anchor="w",
                          text=r["label"], fill=INK_2, font=("Segoe UI", 8))
            durs = self._phase_durations(r["plan"])
            cyc = sum(durs)
            x = pad_l
            for j, d in enumerate(durs):
                wpx = avail * d / longest
                if j in (0, 3, 6, 9):
                    fill = PHASE_COLOUR["ABCD"[(0, 3, 6, 9).index(j)]]
                elif j in (1, 4, 7, 10):
                    fill = YELLOW_C
                else:
                    fill = ALLRED_C
                c.create_rectangle(x, y, x + wpx, y + bar_h, fill=fill,
                                   outline=CARD, width=1)
                if wpx > 22 * self.px and j in (0, 3, 6, 9):
                    c.create_text(x + wpx / 2, y + bar_h / 2, text=str(d),
                                  fill="white", font=("Segoe UI Semibold", 8))
                x += wpx
            c.create_text(x + int(8 * self.px), y + bar_h / 2, anchor="w",
                          text=f"{cyc}s", fill=INK_3, font=("Segoe UI", 8))

        # legend
        y = len(rows) * (bar_h + gap) + int(8 * self.px)
        x = pad_l
        chip = int(11 * self.px)
        for key in "ABCD":
            c.create_rectangle(x, y, x + chip, y + chip,
                               fill=PHASE_COLOUR[key], outline="")
            c.create_text(x + chip + int(5 * self.px), y + chip / 2, anchor="w",
                          text=PHASE_LABEL[key], fill=INK_3,
                          font=("Segoe UI", 8))
            x += int(98 * self.px)
        c.create_rectangle(x, y, x + chip, y + chip, fill=ALLRED_C, outline="")
        c.create_text(x + chip + int(5 * self.px), y + chip / 2, anchor="w",
                      text="lost time (amber + all-red)", fill=INK_3,
                      font=("Segoe UI", 8))

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------
    def _reset_bar_chart(self):
        self.ax1.clear()
        style_axes(self.ax1, self.fig1)
        self.ax1.set_ylabel("Improvement over fixed-time (%)", fontsize=9,
                            color=INK_2)
        self.ax1.axhline(0, color=GRIDC, lw=1.2)

    def _reset_conv_chart(self):
        self.ax2.clear()
        style_axes(self.ax2, self.fig2)
        self.ax2.set_xlabel("Generation", fontsize=9, color=INK_2)
        self.ax2.set_ylabel("Best fitness (lower is better)", fontsize=9,
                            color=INK_2)
        self.ax2.axhline(0.80, color=C_BASE, lw=1.4, ls="--", alpha=0.85,
                         label="Fixed-time baseline")
        self.ax2.legend(loc="upper right", frameon=False, fontsize=8)
        self._conv_hint = None
        if not self.curves:
            self.ax2.set_xlim(0, max(5, int(self.gens_var.get() or 15)))
            self.ax2.set_ylim(0.60, 0.86)
            self._conv_hint = self.ax2.text(0.5, 0.42,
                          "The search curve is drawn here, one point per "
                          "generation,\nwhile a method runs.",
                          ha="center", va="center", fontsize=9, color=INK_3,
                          transform=self.ax2.transAxes)
        self.fig2.tight_layout()
        self.cv2.draw_idle()

    def _draw_demand(self):
        spec = SCENARIOS[self.scenario_var.get()]
        self.ax3.clear()
        style_axes(self.ax3, self.fig3)
        # East-West is dashed and slightly thinner so that it stays visible
        # when both directions carry identical demand, as in every steady
        # scenario - otherwise one line hides completely beneath the other.
        pairs = [("N", "North–South", C_QIGA, "-", 3.0),
                 ("E", "East–West", C_BASE, (0, (6, 3)), 2.0)]
        peak = 0
        for key, label, colour, dash, width in pairs:
            xs, ys = [], []
            for (b, e, flows) in spec["profile"]:
                xs += [b, e]
                ys += [flows[key], flows[key]]
                peak = max(peak, flows[key])
            self.ax3.plot(xs, ys, lw=width, color=colour, label=label,
                          linestyle=dash)
        self.ax3.axvspan(0, WARMUP_TIME, color="#0f172a", alpha=0.05, lw=0)
        self.ax3.text(WARMUP_TIME / 2, 0.94, "warm-up", ha="center",
                      transform=self.ax3.get_xaxis_transform(),
                      fontsize=8, color=INK_3)
        self.ax3.set_xlim(0, WARMUP_TIME + EVAL_DURATION)
        self.ax3.set_ylim(0, peak * 1.22)
        self.ax3.set_xlabel("Simulation time (s)", fontsize=9, color=INK_2)
        self.ax3.set_ylabel("Demand per approach (veh/h)", fontsize=9, color=INK_2)
        self.ax3.legend(loc="upper right", frameon=False, fontsize=8.5)
        self.fig3.tight_layout()
        self.cv3.draw_idle()

    def _redraw_bars(self):
        rows = [r for r in self.results if r["improvement"] is not None]
        if not rows:
            empty_state(self.ax1, self.fig1,
                        "Nothing to compare yet",
                        "Improvement against the Webster baseline appears here "
                        "once a method has run.")
            self.fig1.tight_layout()
            self.cv1.draw_idle()
            return
        self._reset_bar_chart()
        labels = [r["label"].replace(" (", "\n(") for r in rows]
        vals = [r["improvement"] for r in rows]
        cols = [METHOD_COLOUR.get(r["label"], ACCENT) for r in rows]
        bars = self.ax1.bar(labels, vals, color=cols, width=0.42)
        for b, v in zip(bars, vals):
            self.ax1.annotate(f"{v:+.1f}%",
                              (b.get_x() + b.get_width() / 2, v),
                              textcoords="offset points",
                              xytext=(0, 4 if v >= 0 else -12),
                              ha="center", fontsize=9, color=INK,
                              fontweight="semibold")
        pad = max(3.0, max(abs(v) for v in vals) * 0.3)
        self.ax1.set_ylim(min(0, min(vals)) - pad, max(0, max(vals)) + pad)
        self.ax1.tick_params(axis="x", labelsize=8.5)
        self.fig1.tight_layout()
        self.cv1.draw_idle()

    def _update_curves(self):
        """
        Update the existing line objects in place rather than rebuilding the
        figure. Clearing and re-plotting every generation is what made the
        window stop responding during a run.
        """
        rescale = False
        for label, (xs, ys) in self.curves.items():
            if not xs:
                continue
            line = self.lines.get(label)
            if line is None:
                (line,) = self.ax2.plot(xs, ys, lw=2.2,
                                        color=METHOD_COLOUR.get(label, ACCENT),
                                        label=label)
                self.lines[label] = line
                self.ax2.legend(loc="upper right", frameon=False, fontsize=8)
                rescale = True
            else:
                line.set_data(xs, ys)
                rescale = True
        if rescale:
            # The placeholder hint is only for the empty chart.
            if getattr(self, "_conv_hint", None) is not None:
                self._conv_hint.remove()
                self._conv_hint = None
            # The limits were fixed when the chart was reset, which turns off
            # matplotlib autoscaling, so relim/autoscale_view alone never moved
            # them: a 50-generation run ran off the right edge after the
            # generation count shown at launch, and fitness values above 0.86
            # were clipped. Widen the limits to fit every point; never shrink.
            xs_all = [x for xs, _ in self.curves.values() for x in xs]
            ys_all = [y for _, ys in self.curves.values() for y in ys]
            if xs_all:
                lo, hi = self.ax2.get_xlim()
                want = max(hi, max(xs_all), getattr(self, "_conv_target", 0))
                if want > hi:
                    self.ax2.set_xlim(lo, want)
                lo, hi = self.ax2.get_ylim()
                new_lo = min(lo, min(ys_all) - 0.02)
                new_hi = max(hi, max(ys_all) + 0.02)
                if (new_lo, new_hi) != (lo, hi):
                    self.ax2.set_ylim(new_lo, new_hi)
        self.cv2.draw_idle()

    def _redraw_curves(self):
        """Full rebuild - used when results are cleared, not during a run."""
        self.lines.clear()
        self._reset_conv_chart()
        self._update_curves()
        self.fig2.tight_layout()
        self.cv2.draw_idle()

    # ------------------------------------------------------------------
    def _on_scenario_change(self, *_):
        spec = SCENARIOS[self.scenario_var.get()]
        steady = spec["family"] == "steady"
        self._badge_text = (
            "STEADY  ·  validation control" if steady
            else "TIME-VARYING  ·  primary test",
            "#e8effa" if steady else ACCENT_SOFT,
            C_BASE if steady else ACCENT)
        self._paint_badge()
        self.desc.config(text=spec["description"] + ".")
        self._paint_swatch()
        self._draw_demand()
        if hasattr(self, "cv1") and not self.results:
            self._redraw_bars()
        if hasattr(self, "jcanvas") and not self.results:
            self._set_anim_plan(None)

    def _on_tab_change(self, *_):
        """Draw any pending convergence updates when that tab becomes visible."""
        try:
            if self.nb.index(self.nb.select()) == 1 and self.curves_dirty:
                self._update_curves()
                self.curves_dirty = False
        except (tk.TclError, AttributeError):
            pass

    def _gen_hint(self):
        """Warn when the search budget is too small to converge."""
        try:
            g = int(self.gens_var.get())
        except (tk.TclError, ValueError):
            return
        full = QIGA_PARAMS["generations"]
        if g < 25:
            self.gen_hint.config(
                fg=WARN_C,
                text=f"⚠  {g} generations is below the {full} used for the "
                     f"reported results. The search may not converge, and "
                     f"results can come out worse than the baseline.")
        else:
            self.gen_hint.config(
                fg=INK_3,
                text=f"Reported results used {full} generations.")

    # ------------------------------------------------------------------
    # Threading
    # ------------------------------------------------------------------
    def _post(self, kind, payload=None):
        self.q.put((kind, payload))

    def _busy(self, busy):
        for b in (self.b_run, self.b_all, self.b_view, self.b_clear,
                  self.b_export, self.b_png):
            b.set_enabled(not busy)
        self.root.configure(cursor="watch" if busy else "")

    def _drain(self):
        try:
            while True:
                kind, p = self.q.get_nowait()
                if kind == "stat":
                    self.stat_line.config(text=p)
                elif kind == "sub":
                    self.sub_line.config(text=p)
                    self.statusbar.config(text=p.replace("\n", "   ·   "))
                elif kind == "bar":
                    self.bar["value"] = p
                elif kind == "curve":
                    # Only accumulate here. Redrawing the whole figure on every
                    # generation saturates the UI thread and makes the window
                    # stop responding; the actual draw is throttled below.
                    label, gen, fit = p
                    xs, ys = self.curves.setdefault(label, ([], []))
                    xs.append(gen)
                    ys.append(fit)
                    self.curves_dirty = True
                elif kind == "result":
                    self._add_row(p)
                elif kind == "done":
                    self._busy(False)
                    self.bar["value"] = 0
                    self.stat_line.config(text="Complete")
                    self.sub_line.config(text=p or "")
                    self.statusbar.config(text=(p or "Complete").replace("\n", "   "))
                elif kind == "error":
                    self._busy(False)
                    self.bar["value"] = 0
                    self.stat_line.config(text="Failed")
                    self.statusbar.config(text="Run failed — see the error dialog.")
                    messagebox.showerror("Error", p)
        except queue.Empty:
            pass

        # One redraw per batch, at most five times a second, and only when the
        # convergence tab is actually visible.
        now = time.time()
        if self.curves_dirty and now - self.last_draw > 0.2:
            try:
                if self.nb.index(self.nb.select()) == 1:
                    self._update_curves()
                    self.last_draw = now
                    self.curves_dirty = False
            except tk.TclError:
                pass

        self.root.after(100, self._drain)

    # ------------------------------------------------------------------
    def _add_row(self, res):
        # Re-running a method replaces its previous row rather than adding a
        # second one. Duplicate labels are silently merged by the bar chart,
        # so the table and the chart would otherwise disagree.
        for i, old in enumerate(self.results):
            if old["label"] == res["label"]:
                if old.get("iid") and self.tree.exists(old["iid"]):
                    self.tree.delete(old["iid"])
                self.results.pop(i)
                break
        self.results.append(res)
        m = res["metrics"]

        tags = ("baseline",) if res["improvement"] is None else ()
        res["iid"] = self.tree.insert(
            "", "end", tags=tags,
            image=self.chips.get(res["label"], ""),
            values=(f"  {res['label']}", str(res["plan"]),
                    sum(res["plan"]) + LOST_TIME,
                    f"{m['waiting_time']:.2f}",
                    f"{m['queue_length']:.1f}",
                    f"{m['travel_time']:.2f}",
                    f"{m['throughput']:.0f}",
                    f"{m['co2']:.1f}",
                    f"{m['stops']:.2f}",
                    "baseline" if res["improvement"] is None
                    else f"{res['improvement']:+.1f}%"))
        self.table_empty.pack_forget()
        self.tree.configure(height=max(5, len(self.results)))
        self._refresh_tiles()
        self._redraw_bars()
        try:
            self._set_anim_plan(None)
        except AttributeError:
            pass

    def _refresh_tiles(self):
        """Recompute the summary strip from the current result set."""
        best = self._best_result()
        if best is None:
            for k in self.tiles:
                self._set_tile(k, "—")
            if self.baseline is not None:
                self._set_tile("wait", f"{self.baseline['waiting_time']:.1f} s",
                               "baseline")
            return

        gain = best["improvement"]
        colour = OK_C if gain >= 0 else BAD_C
        self._set_tile("best", best["label"].split(" (")[0],
                       best["label"].split(" (")[1].rstrip(")")
                       if " (" in best["label"] else "")
        self._set_tile("gain", f"{gain:+.1f}%", "vs Webster fixed-time", colour)
        self._set_tile("cycle", f"{sum(best['plan']) + LOST_TIME} s",
                       f"greens {best['plan']}")
        w = best["metrics"]["waiting_time"]
        if self.baseline:
            dw = (self.baseline["waiting_time"] - w) / max(self.baseline["waiting_time"], 1e-9) * 100
            self._set_tile("wait", f"{w:.1f} s", f"{dw:+.1f}% vs baseline",
                           OK_C if dw >= 0 else BAD_C)
        else:
            self._set_tile("wait", f"{w:.1f} s")
        if self.last_runtime is not None:
            self._set_tile("runs", f"{self.last_runtime:.0f} s",
                           f"{len(self.results)} method(s) evaluated")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def on_clear(self):
        self.results.clear()
        self.curves.clear()
        self.baseline = None
        self.last_runtime = None
        for i in self.tree.get_children():
            self.tree.delete(i)
        self.tree.configure(height=5)
        self.table_empty.pack(anchor="w", pady=(int(10 * self.px), 0))
        self._refresh_tiles()
        self._redraw_bars()
        self._redraw_curves()
        self.stat_line.config(text="Idle")
        self.sub_line.config(text="Choose a scenario and a method, then press Run.")
        self.statusbar.config(text="Results cleared.")

    def on_export(self):
        if not self.results:
            messagebox.showinfo("Export", "No results to export yet.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialdir=str(RESULTS_DIR),
            initialfile=f"gui_results_{self.scenario_var.get()}.csv")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["scenario", "method", "green_times", "cycle",
                        "waiting_time", "queue_length", "travel_time",
                        "throughput", "co2", "stops", "improvement_pct"])
            for r in self.results:
                m = r["metrics"]
                w.writerow([self.scenario_var.get(), r["label"],
                            " ".join(map(str, r["plan"])),
                            sum(r["plan"]) + LOST_TIME,
                            f"{m['waiting_time']:.3f}", f"{m['queue_length']:.3f}",
                            f"{m['travel_time']:.3f}", f"{m['throughput']:.1f}",
                            f"{m['co2']:.3f}", f"{m['stops']:.3f}",
                            "" if r["improvement"] is None
                            else f"{r['improvement']:.2f}"])
        self.statusbar.config(text=f"Exported {len(self.results)} rows to {path}")

    def on_save_png(self):
        """
        Save the chart on the visible tab at 300 dpi.

        Screenshots of a screen-resolution chart look poor once a report is
        printed, so the figure is re-rendered at print resolution instead.
        """
        figs = {0: (self.fig1, "improvement"),
                1: (self.fig2, "convergence"),
                3: (self.fig3, "demand_profile")}
        idx = self.nb.index(self.nb.select())
        if idx not in figs:
            messagebox.showinfo(
                "Save chart",
                "The Junction tab is an animation rather than a chart.\n"
                "Switch to Comparison, Convergence or Scenario and try again.")
            return
        fig, stem = figs[idx]
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG image", "*.png")],
            initialdir=str(RESULTS_DIR),
            initialfile=f"{stem}_{self.scenario_var.get()}.png")
        if not path:
            return
        fig.savefig(path, dpi=300, facecolor=CARD, bbox_inches="tight")
        self.statusbar.config(text=f"Chart saved at 300 dpi to {path}")

    def on_view(self):
        scen = self.scenario_var.get()
        best = self._best_result()
        plan = ",".join(map(str, best["plan"])) if best else "webster"
        self.statusbar.config(text=f"Opening SUMO-GUI — {scen}, plan {plan}")
        subprocess.Popen([sys.executable, "visualise.py", scen, plan],
                         cwd=os.path.dirname(os.path.abspath(__file__)))

    def on_run(self):
        self._start([self.method_var.get()])

    def on_all(self):
        self._start(["Fixed-Time (Webster)", "Genetic Algorithm",
                     "QIGA (proposed)", "Adaptive (Webster)"])

    def _start(self, methods):
        if self.worker and self.worker.is_alive():
            return
        self._busy(True)
        self.bar["value"] = 0
        self.start_time = time.time()
        # Size the convergence axis to the generation count chosen now, not
        # the one in force when the window opened.
        self._conv_target = int(self.gens_var.get())
        if not self.curves:
            self._redraw_curves()
        self.nb.select(1)                      # show convergence while running
        self.worker = threading.Thread(
            target=self._work,
            args=(self.scenario_var.get(), methods,
                  int(self.gens_var.get()), int(self.seed_var.get())),
            daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    def _work(self, scen, methods, gens, seed):
        try:
            from simulation import run_simulation
            from fixed_time import get_baseline_timing
            from fitness import (FitnessEvaluator, composite_from_metrics,
                                 BASELINE_FITNESS)
            from ga import run_ga
            from qiga import run_qiga
            from adaptive import run_adaptive

            base_plan = get_baseline_timing(scen)
            if self.baseline is None:
                self._post("stat", "Webster baseline")
                self._post("sub", f"Simulating {scen} with plan {base_plan}")
                self.baseline = run_simulation(scen, base_plan, seed=seed)

            def improvement(m):
                return (BASELINE_FITNESS - composite_from_metrics(m, self.baseline)) \
                       / BASELINE_FITNESS * 100.0

            for label in methods:
                self._post("bar", 0)
                self._post("stat", label)

                if label == "Fixed-Time (Webster)":
                    self._post("sub", "Analytical solution — no search required")
                    self._post("result", {"label": label, "plan": base_plan,
                                          "metrics": self.baseline,
                                          "improvement": None})
                    self._post("bar", 100)
                    continue

                if label.startswith("Adaptive"):
                    mode = "webster" if "Webster" in label else "qiga"
                    self._post("sub", "Simulating with live re-timing every 90 s")
                    m = run_adaptive(scen, mode=mode, seed=seed,
                                     window=90, cycle_cap=110)
                    self._post("result", {"label": label,
                                          "plan": m["applied_plans"][-1][1],
                                          "metrics": m,
                                          "improvement": improvement(m)})
                    self._post("bar", 100)
                    continue

                ev = FitnessEvaluator(scen, seed)
                runner = run_ga if label == "Genetic Algorithm" else run_qiga
                t0 = time.time()

                def on_gen(g, total, best, plan, _l=label, _t0=t0):
                    self._post("bar", 100.0 * g / max(total, 1))
                    self._post("curve", (_l, g, best))
                    el = time.time() - _t0
                    eta = el / max(g, 1) * (total - g)
                    self._post("sub",
                               f"Generation {g} of {total}   ·   best {best:.4f}\n"
                               f"plan {plan}   ·   {el:.0f}s elapsed, ~{eta:.0f}s left")

                res = runner(ev, seed=seed, params={"generations": gens},
                             on_generation=on_gen)
                metrics = run_simulation(scen, res["best_greens"], seed=seed)
                self._post("result", {"label": label, "plan": res["best_greens"],
                                      "metrics": metrics,
                                      "improvement": improvement(metrics)})

            total = time.time() - self.start_time
            self.last_runtime = total
            note = f"{len(methods)} method(s) in {total:.0f}s"
            improved = [r for r in self.results if r["improvement"] is not None]
            if improved and all(r["improvement"] < 0 for r in improved):
                if SCENARIOS[scen]["family"] == "steady":
                    note += ("   —   expected: this is a steady-demand control "
                             "scenario, where the fixed-time plan is already "
                             "near-optimal.")
                if gens < 25:
                    note += (f"   Only {gens} generations were used; the search "
                             f"may not have converged.")
            self._post("done", note)
        except Exception as exc:
            import traceback
            self._post("error", f"{exc}\n\n{traceback.format_exc()}")


def main():
    enable_hidpi()
    root = tk.Tk()
    TrafficOptimiserGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

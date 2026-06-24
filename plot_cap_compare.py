#!/usr/bin/env python3
"""MaxBounce=32 vs MaxBounce=1000 record-cap comparison (1 photon / event run).

After raising sseq::SLOTS 32 -> 112 (NSEQ=7) and rebuilding simphony, the GPU
per-photon step record can hold up to ~100 points, so a photon allowed to bounce
past 32 is now actually RECORDED past 32 -- we can finally SEE the longer path,
not just the changed fate.

Two runs, 1 isotropic 128 nm photon per event, 1000 events, IDENTICAL fixed seed
(/random/setSeeds 12345 67890); the ONLY difference is the GPU transport bounce
cap (EDEP_SIMPHONY_MAXBOUNCE):
    output/photon_b32.root     MaxBounce=32   (the old guillotine)
    output/photon_b1000.root   MaxBounce=1000 (effectively uncapped)

Selection (per user spec): events whose GPU photon HIT THE 32-bounce cap in the
b32 run (NStep >= 32). Randomly pick 10 of them (fixed RNG seed -> reproducible).
For each chosen event we draw the SAME event at both caps so the cap problem is
directly visible: at b32 the track is chopped at 32 points; at b1000 it keeps
random-walking until it is physically absorbed/detected (or runs much longer).

Caveat (unchanged): the two runs share the CLHEP engine, so only event 0 is
bit-identical photon-for-photon. For other events the b1000 photon is a DIFFERENT
random photon than the b32 one -- still the same primary vertex and seed family,
so it is a fair like-for-like example of "what a photon does without the cap",
which is the comparison asked for. Event 0 is the one rigorous 1:1 match.

Outputs (two multi-page PDFs, 1 event per page, b32 then b1000 on neighbouring
pages):
    output/cap_compare_full.pdf   full-trajectory view (auto-zoom to bbox)
    output/cap_compare_zoom.pdf   zoom to a 10 cm (+-50 mm) box around the endpoint
Also writes output/cap_compare.png (a contact-sheet preview of the first events).

Geometry layers drawn on every projection (the "projection layers" asked for):
    grey   = active-LAr edge
    purple = pTP 200 um            (pTP)
    blue   = TPB acrylic 6 mm      (WLS)
    green--= detector shell 1 mm   (detection)
Marker key:  *=TO(birth) o=SC(scatter) s=AB(absorb) D=RE(WLS reemit)
             v=BR(reflect) ^=BT(transmit) X=SD(DETECTED);  big*=start open-o=end.
"""
import os
import collections
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
F_B32 = os.path.join(OUT, "photon_b32.root")
F_B1000 = os.path.join(OUT, "photon_b1000.root")
PDF_FULL = os.path.join(OUT, "cap_compare_full.pdf")
PDF_ZOOM = os.path.join(OUT, "cap_compare_zoom.pdf")
PNG = os.path.join(OUT, "cap_compare.png")

CAP_NSTEP = 32        # a b32 photon that reached >= this many record points was capped
N_EVENTS = 10         # how many capped events to compare
RNG_SEED = 20260623   # reproducible random pick of capped events
ZOOM_HALF = 50.0      # mm -> +-50 mm = 10 cm window for the zoom PDF

# benchmark geometry half-extents (mm) and the thin coating layers
H_LAR = (30000.0, 6750.0, 6500.0)
H_PTP = tuple(h + 0.2 for h in H_LAR)    # pTP 200 um
H_TPB = tuple(h + 6.2 for h in H_LAR)    # TPB acrylic 6 mm (WLS)
H_SHELL = tuple(h + 7.2 for h in H_LAR)  # detector shell 1 mm (detection)

FLAG_STYLE = {
    "TO": ("k",        "*", 6, 60),   # birth
    "SC": ("C0",       "o", 3, 12),   # Rayleigh scatter (bulk)
    "AB": ("C1",       "s", 5, 34),   # bulk absorb
    "RE": ("magenta",  "D", 7, 40),   # WLS re-emit
    "BR": ("red",      "v", 6, 40),   # boundary reflect
    "BT": ("darkorange","^", 6, 40),  # boundary transmit
    "SD": ("lime",     "X", 8, 90),   # surface detect (DETECTED!)
}
FATE = {"SD": "DETECTED", "AB": "absorbed", "SC": "cap@scatter",
        "BR": "cap@reflect", "BT": "cap@transmit", "RE": "cap@reemit",
        "TO": "torch"}
PROJS = [(0, 1, "x [mm]", "y [mm]"),
         (0, 2, "x [mm]", "z [mm]"),
         (1, 2, "y [mm]", "z [mm]")]


def load(fn):
    """Return {event_id: {photon_id: [(step,x,y,z,flag), ...]}} and detected map."""
    f = ROOT.TFile.Open(fn)
    gs = f.Get("GPUPhotonSteps")
    ba = bytearray(8); gs.SetBranchAddress("FlagAbbr", ba)
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in range(gs.GetEntries()):
        gs.GetEntry(i)
        p = gs.Pos
        T[int(gs.EventId)][int(gs.PhotonId)].append(
            (int(gs.Step), p.X(), p.Y(), p.Z(),
             ba.split(b"\x00")[0].decode("ascii", "ignore")))
    gs.ResetBranchAddresses()
    gt = f.Get("GPUPhotonTracks")
    det = collections.defaultdict(dict)
    for i in range(gt.GetEntries()):
        gt.GetEntry(i)
        det[int(gt.EventId)][int(gt.PhotonId)] = int(gt.Detected)
    f.Close()
    for ev in T:
        for k in T[ev]:
            T[ev][k].sort()
    return T, det


def draw_box(ax, half, ai, bi, **kw):
    a, b = half[ai], half[bi]
    ax.add_patch(mpatches.Rectangle((-a, -b), 2*a, 2*b, fill=False, **kw))


def plot_proj(ax, pts, ai, bi, alabel, blabel, legend=False, zoom=False):
    xs = [p[1+ai] for p in pts]
    ys = [p[1+bi] for p in pts]
    flags = [p[4] for p in pts]

    # geometry layers (lowest zorder)
    draw_box(ax, H_LAR,   ai, bi, edgecolor="0.55",   lw=1.0, ls="-",  zorder=0)
    draw_box(ax, H_PTP,   ai, bi, edgecolor="purple",  lw=1.0, ls="-",  zorder=0)
    draw_box(ax, H_TPB,   ai, bi, edgecolor="blue",    lw=1.0, ls="-",  zorder=0)
    draw_box(ax, H_SHELL, ai, bi, edgecolor="green",   lw=1.2, ls="--", zorder=0)

    ax.plot(xs, ys, "-", color="0.3", lw=0.6, alpha=0.6, zorder=2)
    for fl in sorted([f for f in FLAG_STYLE if f in flags],
                     key=lambda f: FLAG_STYLE[f][2]):
        col, mk, zo, sz = FLAG_STYLE[fl]
        idx = [i for i, f in enumerate(flags) if f == fl]
        ax.scatter([xs[i] for i in idx], [ys[i] for i in idx],
                   s=sz, c=col, marker=mk, zorder=zo, edgecolor="k",
                   linewidths=0.4, label=(fl if legend else None))
    ax.scatter([xs[0]], [ys[0]], s=90, marker="*", c="k", zorder=9)
    ax.scatter([xs[-1]], [ys[-1]], s=120, marker="o", facecolor="none",
               edgecolor="k", linewidths=1.4, zorder=10)
    ax.set_xlabel(alabel, fontsize=8); ax.set_ylabel(blabel, fontsize=8)
    ax.tick_params(labelsize=7)

    if zoom:
        # 10 cm box centred on the photon END point
        cx, cy = xs[-1], ys[-1]
        ax.set_xlim(cx - ZOOM_HALF, cx + ZOOM_HALF)
        ax.set_ylim(cy - ZOOM_HALF, cy + ZOOM_HALF)
        ax.set_aspect("equal", adjustable="box")
    else:
        pad = max(600.0, 0.05 * max(max(xs)-min(xs), max(ys)-min(ys), 1.0))
        ax.set_xlim(min(xs)-pad, max(xs)+pad)
        ax.set_ylim(min(ys)-pad, max(ys)+pad)


def choose_events(T32):
    """Events whose GPU photon hit the 32-bounce cap in the b32 run, then a
    reproducible random pick of N_EVENTS of them (sorted for determinism)."""
    capped = []
    for ev in sorted(T32):
        # 1 photon/event, but be robust: take any photon that reached the cap
        for pid, pts in T32[ev].items():
            if len(pts) >= CAP_NSTEP:
                capped.append((ev, pid))
                break
    rng = random.Random(RNG_SEED)
    pick = sorted(rng.sample(capped, min(N_EVENTS, len(capped))))
    return capped, pick


def photon_for(T, ev):
    """The (pid, pts) for an event; for >1 photon take the longest track."""
    if ev not in T or not T[ev]:
        return None, None
    pid = max(T[ev], key=lambda k: len(T[ev][k]))
    return pid, T[ev][pid]


def page(pdf, ev, pid, pts, cap_lab, det, zoom):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fend = pts[-1][4]
    fate = FATE.get(fend, fend)
    detd = det.get(ev, {}).get(pid, 0)
    capped_here = (len(pts) >= CAP_NSTEP and cap_lab == "32")
    for c, (ai, bi, al, bl) in enumerate(PROJS):
        plot_proj(axes[c], pts, ai, bi, al, bl, legend=(c == 2), zoom=zoom)
        if c == 2:
            axes[c].legend(fontsize=6.5, loc="upper right", ncol=2, framealpha=0.9)
    col = "green" if fend == "SD" else ("C3" if capped_here else "k")
    win = "  [ZOOM 10cm @ end]" if zoom else ""
    fig.suptitle(
        "event %d  |  MaxBounce=%s  |  GPU photon %d  |  nstep=%d  "
        "end=%s -> %s  detected=%d%s\n"
        "layers: grey=LAr edge  purple=pTP(200um)  blue=TPB/WLS(6mm)  "
        "green--=detector shell(1mm);  *=start  o=end"
        % (ev, cap_lab, pid, len(pts), fend, fate, detd, win),
        fontsize=10, color=col)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    pdf.savefig(fig)
    plt.close(fig)


def main():
    print("loading b32  ..."); T32, det32 = load(F_B32)
    print("loading b1000..."); T1k, det1k = load(F_B1000)

    capped, pick = choose_events(T32)
    print("b32: %d events hit the %d-bounce cap; comparing %d of them:"
          % (len(capped), CAP_NSTEP, len(pick)))

    for which, (pdf_path, zoom) in enumerate(
            [(PDF_FULL, False), (PDF_ZOOM, True)]):
        with PdfPages(pdf_path) as pdf:
            for (ev, pid32) in pick:
                # b32 page (the capped one), then the SAME event at b1000
                pts32 = T32[ev][pid32]
                page(pdf, ev, pid32, pts32, "32", det32, zoom)
                pid1k, pts1k = photon_for(T1k, ev)
                if pts1k is None:
                    continue
                page(pdf, ev, pid1k, pts1k, "1000", det1k, zoom)
        print("wrote: %s  (%d pages)" % (pdf_path, 2*len(pick)))

    # ---- PNG contact sheet: first 5 chosen events, b32 (top) / b1000 (bottom) ----
    show = pick[:5]
    fig, axes = plt.subplots(len(show)*2, 3, figsize=(13, 3.0*len(show)*2))
    if len(show) == 1:
        axes = np.atleast_2d(axes)
    for r, (ev, pid32) in enumerate(show):
        for sub, (T, det, lab) in enumerate(
                [(T32, det32, "32"), (T1k, det1k, "1000")]):
            pid, pts = (pid32, T32[ev][pid32]) if lab == "32" else photon_for(T, ev)
            if pts is None:
                continue
            rowi = r*2 + sub
            fend = pts[-1][4]; fate = FATE.get(fend, fend)
            for c, (ai, bi, al, bl) in enumerate(PROJS):
                ax = axes[rowi][c]
                plot_proj(ax, pts, ai, bi, al, bl, legend=(rowi == 0 and c == 2))
                if c == 0:
                    col = "green" if fend == "SD" else "k"
                    ax.set_title("ev%d MaxBounce=%s n=%d end=%s->%s det=%d"
                                 % (ev, lab, len(pts), fend, fate,
                                    det.get(ev, {}).get(pid, 0)),
                                 fontsize=8.5, color=col)
                if rowi == 0 and c == 2:
                    ax.legend(fontsize=6.5, loc="upper right", ncol=2,
                              framealpha=0.9)
    fig.suptitle(
        "MaxBounce 32 (upper of each pair) vs 1000 (lower) -- events that hit the "
        "32-bounce cap in b32\nlayers: grey=LAr edge purple=pTP blue=TPB/WLS "
        "green--=detector shell;  raising sseq::SLOTS to 112 lets the b1000 path "
        "record the FULL longer trajectory", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(PNG, dpi=110)
    plt.close(fig)
    print("wrote: %s" % PNG)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the trajectories of 10 GPU photons that hit the 32-slot sseq record cap.

For each chosen photon draw its xy, xz and yz projections (one row per photon),
overlaying the benchmark geometry layer boundaries:
    active LAr   : half = (30000, 6750, 6500) mm
    + pTP 200um  : +0.2 mm
    + TPB 6 mm   : +6 mm   (the wavelength-shifting / heavily-scattering skin)
    + shell 1 mm : +1 mm   (idealized 100% photon detector)

We deliberately look for a photon whose final recorded points pile up INSIDE the
thin wall skin (pTP/TPB/shell, the heavily-scattering region near a wall): a
photon that random-walks to a wall and then cycles BT/RE/BR inside the coating.
The title is coloured by the TRUE terminating fate:
  green = end=SD = DETECTED (it reached the sensor on its last slot -- NOT killed)
  red   = end=BT/BR/RE/SC in the skin = the 32-cap killed it mid-cycle in the
          coating, before it could convert+detect
  black = ordinary cap@scatter death out in the bulk

Marker key (drawn in ascending zorder so rare flags stay on top of the many SC):
  *=TO(birth)  o=SC(scatter)  s=AB(absorb)  D=RE(WLS reemit)  v=BR(reflect)
  ^=BT(transmit)  X=SD(detect);  big *=start, open o=end.
Geometry layers: grey=active-LAr edge, purple=pTP(200um), blue=TPB acrylic(6mm),
green dashed=detector shell(1mm).

Selection: distinct (deduped, no RNG) photons with >= 32 recorded steps -- a few
that ended in the wall skin first, then bulk-death cases.

Writes output/capped_events.png.  (Companion: plot_cap_compare.py shows the SAME
event-0 photons at MaxBounce 31 vs 1000.)
"""
import os
import collections
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOTF = os.path.join(OUT, "photon.root")
PNG = os.path.join(OUT, "capped_events.png")

GPU_CAP = 32
# geometry half-extents (mm)
H_LAR = (30000.0, 6750.0, 6500.0)
H_PTP = tuple(h + 0.2 for h in H_LAR)
H_TPB = tuple(h + 6.2 for h in H_LAR)
H_SHELL = tuple(h + 7.2 for h in H_LAR)
WALL_SKIN_INNER = H_LAR          # anything beyond this |coord| is in the skin


def load_gpu_steps():
    f = ROOT.TFile.Open(ROOTF)
    gs = f.Get("GPUPhotonSteps")
    ba = bytearray(8); gs.SetBranchAddress("FlagAbbr", ba)
    tracks = collections.defaultdict(list)
    for i in range(gs.GetEntries()):
        gs.GetEntry(i)
        p = gs.Pos
        tracks[(int(gs.EventId), int(gs.PhotonId))].append(
            (int(gs.Step), p.X(), p.Y(), p.Z(),
             ba.split(b"\x00")[0].decode("ascii", "ignore")))
    gs.ResetBranchAddresses()
    f.Close()
    for k in tracks:
        tracks[k].sort()
    return tracks


def in_skin(x, y, z):
    """True if the point lies in the wall coating (beyond active-LAr extent)."""
    return (abs(x) > H_LAR[0] or abs(y) > H_LAR[1] or abs(z) > H_LAR[2])


def real_points(pts):
    """Return the points as (step,x,y,z,flag) -- kept as-is; the trailing in-place
    bounce cluster IS the 'stuck in the wall skin' signature we want to show."""
    return list(pts)


def frac_in_skin_tail(pts, ntail=8):
    """fraction of the LAST ntail recorded points that sit in the wall skin."""
    tail = pts[-ntail:]
    if not tail:
        return 0.0
    return sum(1 for (_, x, y, z, _) in tail if in_skin(x, y, z)) / len(tail)


def _sig(v):
    """A coarse signature of a trajectory (start+end rounded) so we can drop the
    RNG-replay DUPLICATE photons (same photon index re-simulated identically in
    consecutive events) and show 10 geometrically DISTINCT trajectories."""
    x0, y0, z0 = v[0][1], v[0][2], v[0][3]
    x1, y1, z1 = v[-1][1], v[-1][2], v[-1][3]
    return (round(x1/50.), round(y1/50.), round(z1/50.),
            round(x0/50.), round(y0/50.), round(z0/50.))


def choose_photons(tracks):
    capped = {k: v for k, v in tracks.items() if len(v) >= GPU_CAP}
    # score by how much the tail sits in the wall skin (died mid-scatter in coating)
    scored = sorted(capped.items(),
                    key=lambda kv: (-frac_in_skin_tail(kv[1]), kv[0]))
    chosen = []
    seen_sig = set()
    # first: a few DISTINCT trajectories that clearly died in the wall skin
    for k, v in scored:
        if frac_in_skin_tail(v) >= 0.6:
            s = _sig(v)
            if s not in seen_sig:
                chosen.append(k); seen_sig.add(s)
        if len(chosen) >= 4:
            break
    # then: fill to 10 with distinct bulk-death trajectories, spread over events
    rest = [(k, v) for k, v in sorted(capped.items()) if k not in chosen]
    for k, v in rest:
        if len(chosen) >= 10:
            break
        s = _sig(v)
        if s not in seen_sig:
            chosen.append(k); seen_sig.add(s)
    return chosen[:10]


# flag -> (colour, marker, zorder, display size).  SC sits UNDER everything;
# the rarer interaction flags are drawn on top with edged markers + higher
# zorder so they stay visible even when several pile up at the same wall point.
FLAG_STYLE = {
    "TO": ("k",  "*", 6, 60),   # birth
    "SC": ("C0", "o", 3, 12),   # Rayleigh scatter (bulk)
    "AB": ("C1", "s", 5, 34),   # bulk absorb
    "RE": ("magenta", "D", 7, 40),  # WLS re-emit (in a WLS layer)
    "BR": ("red",  "v", 6, 40),     # boundary reflect
    "BT": ("darkorange", "^", 6, 40),  # boundary transmit
    "SD": ("lime", "X", 8, 90),     # surface detect (DETECTED!)
}


def draw_box(ax, half, ai, bi, **kw):
    a, b = half[ai], half[bi]
    ax.add_patch(mpatches.Rectangle((-a, -b), 2*a, 2*b, fill=False, **kw))


def plot_proj(ax, pts, ai, bi, alabel, blabel, want_legend=False):
    xs = [p[1+ai] for p in pts]
    ys = [p[1+bi] for p in pts]
    flags = [p[4] for p in pts]

    # ---- geometry layers (drawn first, lowest zorder) -----------------------
    # active LAr (solid grey), then the thin shells: pTP (200um) + TPB acrylic
    # (6mm) WLS layers, then the detector shell (1mm).
    draw_box(ax, H_LAR,   ai, bi, edgecolor="0.55", lw=1.0, ls="-",  zorder=0)
    draw_box(ax, H_PTP,   ai, bi, edgecolor="purple", lw=1.0, ls="-", zorder=0)
    draw_box(ax, H_TPB,   ai, bi, edgecolor="blue",   lw=1.0, ls="-", zorder=0)
    draw_box(ax, H_SHELL, ai, bi, edgecolor="green",  lw=1.2, ls="--", zorder=0)

    # ---- trajectory polyline ------------------------------------------------
    ax.plot(xs, ys, "-", color="0.3", lw=0.6, alpha=0.6, zorder=2)

    # ---- points, drawn in ascending zorder so rare flags end up on top ------
    present = [fl for fl in FLAG_STYLE if fl in flags]
    for fl in sorted(present, key=lambda f: FLAG_STYLE[f][2]):
        col, mk, zo, sz = FLAG_STYLE[fl]
        idx = [i for i, f in enumerate(flags) if f == fl]
        ax.scatter([xs[i] for i in idx], [ys[i] for i in idx],
                   s=sz, c=col, marker=mk, zorder=zo,
                   edgecolor="k", linewidths=0.4,
                   label=(fl if want_legend else None))
    # explicit start / end emphasis (end marker on very top)
    ax.scatter([xs[0]], [ys[0]], s=90, marker="*", c="k", zorder=9)
    ax.scatter([xs[-1]], [ys[-1]], s=120, marker="o", facecolor="none",
               edgecolor="k", linewidths=1.4, zorder=10)

    ax.set_xlabel(alabel); ax.set_ylabel(blabel)
    # NOTE: not equal-aspect -- the wall photons have very different x/y spans and
    # equal-aspect would override our zoom; we keep the bbox zoom so the thin
    # pTP/TPB/shell layers near a wall stay separable.
    # auto-zoom to the trajectory bounding box (+ margin) so local structure is
    # visible despite the 60 m box; if the photon reached a wall, frame the wall
    # skin tightly (small pad) so the pTP/TPB/shell lines are separable.
    pad = 600.0
    lo_x, hi_x = min(xs)-pad, max(xs)+pad
    lo_y, hi_y = min(ys)-pad, max(ys)+pad
    if max(abs(min(xs)), abs(max(xs))) > H_LAR[ai]:
        wall = math.copysign(H_SHELL[ai], xs[-1])
        lo_x, hi_x = min(lo_x, wall-pad), max(hi_x, wall+pad)
    if max(abs(min(ys)), abs(max(ys))) > H_LAR[bi]:
        wall = math.copysign(H_SHELL[bi], ys[-1])
        lo_y, hi_y = min(lo_y, wall-pad), max(hi_y, wall+pad)
    ax.set_xlim(lo_x, hi_x); ax.set_ylim(lo_y, hi_y)


def main():
    tracks = load_gpu_steps()
    chosen = choose_photons(tracks)
    print("chosen %d capped photons:" % len(chosen))

    n = len(chosen)
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.0*n))
    if n == 1:
        axes = np.array([axes])
    projs = [(0, 1, "x [mm]", "y [mm]"),
             (0, 2, "x [mm]", "z [mm]"),
             (1, 2, "y [mm]", "z [mm]")]

    # human-readable fate from the terminating flag
    FATE = {"SD": "DETECTED", "AB": "absorbed", "SC": "cap@scatter",
            "BR": "cap@reflect", "BT": "cap@transmit", "RE": "cap@reemit"}

    for r, k in enumerate(chosen):
        pts = real_points(tracks[k])
        nstep = len(pts)
        fend = pts[-1][4]
        fate = FATE.get(fend, fend)
        skin_tail = frac_in_skin_tail(tracks[k])
        in_skin = skin_tail >= 0.6
        detected = (fend == "SD")
        print("  ev=%d ph=%d  nstep=%d  end=%s (%s)  skin_tail=%.0f%%"
              % (k[0], k[1], nstep, fend, fate, 100*skin_tail))
        for c, (ai, bi, al, bl) in enumerate(projs):
            ax = axes[r][c]
            plot_proj(ax, pts, ai, bi, al, bl, want_legend=(r == 0 and c == 2))
            if c == 0:
                # green title if detected, red if killed by the cap in the skin,
                # black otherwise.
                col = "green" if detected else ("C3" if in_skin else "k")
                tag = "  [in WLS skin]" if in_skin else ""
                ax.set_title("ev%d ph%d  n=%d  end=%s -> %s%s"
                             % (k[0], k[1], nstep, fend, fate, tag),
                             fontsize=9, color=col)
            if r == 0 and c == 2:
                ax.legend(fontsize=6.5, loc="upper right", ncol=2,
                          framealpha=0.9)

    fig.suptitle(
        "GPU photons that used all 32 record slots -- xy / xz / yz projections\n"
        "layers: grey=active LAr edge, purple=pTP(200um), blue=TPB acrylic(6mm), "
        "green dashed=detector shell(1mm);  *=start  o=end\n"
        "green title = DETECTED (SD);  red title = cap killed it mid-cycle in the "
        "WLS skin (BT/BR/RE/SC)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PNG, dpi=110)
    print("\nwrote: %s" % PNG)


if __name__ == "__main__":
    main()

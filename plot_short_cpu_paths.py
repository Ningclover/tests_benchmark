#!/usr/bin/env python3
"""Plot the full trajectory of CPU optical photons that have only 1-2 recorded
trajectory points (the big low-end spike in 'points per photon').

A photon's full path = its creation point (CPUPhotonTracks.StartPos) followed by
its post-step points (CPUPhotonSteps.Pos), in xy / xz / yz projections.

The <=2-point set is actually TWO populations, coloured separately here:
  * primaries  — born at the detector CENTRE (the fired 128 nm photons), that
                 were absorbed within 1-2 steps;
  * WLS daughters — born at the WALL wavelength-shifter coatings (a new TrackId
                 with ParentId>0), that take 1-2 short steps right there.
Writes output/short_cpu_paths.png.
"""
import os
import collections

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOTF = os.path.join(OUT, "photon.root")
PNG = os.path.join(OUT, "short_cpu_paths.png")

MAX_POINTS = 2          # select photons with <= this many step points
MAX_DRAW = 300          # cap drawn paths per population (readability)
CENTRE_R = 100.0        # mm: birth within this radius of origin = "primary"


def read_char(tree, branch, n):
    buf = bytearray(64)
    tree.SetBranchAddress(branch, buf)
    out = []
    for i in range(n):
        tree.GetEntry(i)
        out.append(buf.split(b"\x00")[0].decode("ascii", "ignore"))
    tree.ResetBranchAddresses()
    return out


def main():
    f = ROOT.TFile.Open(ROOTF)

    # step points per (event,track), in order
    cs = f.Get("CPUPhotonSteps")
    ns = cs.GetEntries()
    steps = collections.defaultdict(list)
    for i in range(ns):
        cs.GetEntry(i)
        p = cs.Pos
        steps[(int(cs.EventId), int(cs.TrackId))].append((p.X(), p.Y(), p.Z()))

    # start position + parent + fate per (event,track)
    ct = f.Get("CPUPhotonTracks")
    nt = ct.GetEntries()
    fates = read_char(ct, "Fate", nt)
    start, parent, fate = {}, {}, {}
    for i in range(nt):
        ct.GetEntry(i)
        k = (int(ct.EventId), int(ct.TrackId))
        s = ct.StartPos
        start[k] = (s.X(), s.Y(), s.Z())
        parent[k] = int(ct.ParentId)
        fate[k] = fates[i]
    f.Close()

    # select short photons, split into primaries (born centre) vs WLS daughters
    prim, daughter = [], []
    for k, v in steps.items():
        if len(v) > MAX_POINTS:
            continue
        s = start.get(k)
        if s is None:
            continue
        pts = np.array([s] + v)                 # prepend creation point
        born_centre = (s[0]**2 + s[1]**2 + s[2]**2) ** 0.5 < CENTRE_R
        (prim if born_centre else daughter).append((pts, fate.get(k, "?")))

    print(f"CPU photons with <= {MAX_POINTS} step points: {len(prim)+len(daughter)}")
    print(f"  primaries born at centre : {len(prim)}")
    print(f"  WLS daughters born at wall: {len(daughter)}")

    projections = [("x", "y", 0, 1), ("x", "z", 0, 2), ("y", "z", 1, 2)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))

    def draw(ax, paths, ia, ib, color, label):
        for j, (pts, _fa) in enumerate(paths[:MAX_DRAW]):
            a = pts[:, ia] / 1000.0             # mm -> m
            b = pts[:, ib] / 1000.0
            ax.plot(a, b, "-", color=color, lw=0.6, alpha=0.5,
                    label=label if j == 0 else None)
            ax.plot(a[0], b[0], ".", color=color, ms=3)   # birth point

    for ax, (la, lb, ia, ib) in zip(axes, projections):
        draw(ax, prim, ia, ib, "C0", f"primary @centre ({len(prim)})")
        draw(ax, daughter, ia, ib, "C3", f"WLS daughter @wall ({len(daughter)})")
        ax.set_xlabel(f"{la} [m]")
        ax.set_ylabel(f"{lb} [m]")
        ax.set_title(f"{la}{lb} projection")
        ax.set_aspect("equal", "box")
    axes[0].legend(fontsize=8, loc="upper right")

    fig.suptitle(
        f"Full trajectories of CPU photons with <= {MAX_POINTS} step points "
        f"(N={len(prim)+len(daughter)}): primaries absorbed near the centre vs "
        f"WLS daughters born at the walls",
        fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PNG, dpi=120)
    print(f"wrote: {PNG}")


if __name__ == "__main__":
    main()

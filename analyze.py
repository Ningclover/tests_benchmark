#!/usr/bin/env python3
"""Compare CPU-only vs GPU-plugin photon hits and produce stats + PNG.

Reads:
  output/cpu.root  -> EDepSimEvents.Event.PhotonDetectors (TG4PhotonHit)
  output/gpu.root  -> GPUPhotonHits flat TTree
Writes:
  output/comparison.png
  output/stats.txt
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "output")
CPU_ROOT = os.path.join(OUT, "cpu.root")
GPU_ROOT = os.path.join(OUT, "gpu.root")
PNG_OUT  = os.path.join(OUT, "comparison.png")
TXT_OUT  = os.path.join(OUT, "stats.txt")

HC_eV_nm = 1239.84  # h*c [eV*nm]


def read_cpu(path: str):
    """CPU-side hits: TG4PhotonHit.GetEnergyDeposit() in MeV,
    GetPosition().T() in ns."""
    f = ROOT.TFile(path)
    t = f.Get("EDepSimEvents")
    if not t:
        f.Close()
        return np.array([]), np.array([]), np.zeros(0, dtype=int)
    wl, ts = [], []
    per_event = []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        ev = t.Event
        n = 0
        for k in ev.PhotonDetectors:
            for h in k.second:
                E_MeV = h.GetEnergyDeposit()
                if E_MeV <= 0:
                    continue
                wl.append(HC_eV_nm / (E_MeV * 1e6))
                ts.append(h.GetPosition().T())
                n += 1
        per_event.append(n)
    f.Close()
    return np.array(wl), np.array(ts), np.array(per_event, dtype=int)


def read_gpu(path: str, n_events_expected: int):
    """GPU-side hits: Wavelength in nm, HitPos.T() in ns."""
    f = ROOT.TFile(path)
    t = f.Get("GPUPhotonHits")
    if not t:
        f.Close()
        return np.array([]), np.array([]), np.zeros(n_events_expected, dtype=int)
    wl, ts = [], []
    per_event = {}
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        wl.append(float(t.Wavelength))
        ts.append(float(t.HitPos.T()))
        eid = int(t.EventId)
        per_event[eid] = per_event.get(eid, 0) + 1
    f.Close()
    pe = np.array([per_event.get(i, 0) for i in range(n_events_expected)], dtype=int)
    return np.array(wl), np.array(ts), pe


def ks2(a: np.ndarray, b: np.ndarray):
    """Two-sample Kolmogorov-Smirnov: returns (D, p)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    a = np.sort(a)
    b = np.sort(b)
    n1, n2 = len(a), len(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / n1
    cdf_b = np.searchsorted(b, grid, side="right") / n2
    D = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n1 * n2 / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * D
    s = 0.0
    for k in range(1, 101):
        s += 2 * (-1) ** (k - 1) * math.exp(-2 * (k * lam) ** 2)
    p = max(0.0, min(1.0, s))
    return D, p


def stats(name, wl, ts, pe):
    return {
        "name": name,
        "n_hits": int(len(wl)),
        "n_events": int(len(pe)),
        "n_events_with_hits": int((pe > 0).sum()),
        "mean_hits_per_event": float(pe.mean()) if len(pe) else float("nan"),
        "max_hits_per_event": int(pe.max()) if len(pe) else 0,
        "wl_mean": float(wl.mean()) if len(wl) else float("nan"),
        "wl_median": float(np.median(wl)) if len(wl) else float("nan"),
        "wl_min": float(wl.min()) if len(wl) else float("nan"),
        "wl_max": float(wl.max()) if len(wl) else float("nan"),
        "t_mean": float(ts.mean()) if len(ts) else float("nan"),
        "t_median": float(np.median(ts)) if len(ts) else float("nan"),
        "t_min": float(ts.min()) if len(ts) else float("nan"),
        "t_max": float(ts.max()) if len(ts) else float("nan"),
    }


def fmt_block(s) -> str:
    return (
        f"=== {s['name']} ===\n"
        f"  events processed       : {s['n_events']}\n"
        f"  events with >=1 hit    : {s['n_events_with_hits']}\n"
        f"  total photon hits      : {s['n_hits']}\n"
        f"  mean hits / event      : {s['mean_hits_per_event']:.3f}\n"
        f"  max  hits / event      : {s['max_hits_per_event']}\n"
        f"  wavelength mean,median : {s['wl_mean']:.2f}, {s['wl_median']:.2f} nm\n"
        f"  wavelength min..max    : {s['wl_min']:.2f} .. {s['wl_max']:.2f} nm\n"
        f"  hit time   mean,median : {s['t_mean']:.2f}, {s['t_median']:.2f} ns\n"
        f"  hit time   min..max    : {s['t_min']:.2f} .. {s['t_max']:.2f} ns\n"
    )


def main():
    if not os.path.exists(CPU_ROOT):
        print(f"ERROR: missing {CPU_ROOT}", file=sys.stderr); sys.exit(2)
    if not os.path.exists(GPU_ROOT):
        print(f"ERROR: missing {GPU_ROOT}", file=sys.stderr); sys.exit(2)

    print(f"reading CPU : {CPU_ROOT}")
    wl_c, t_c, pe_c = read_cpu(CPU_ROOT)
    n_events = max(len(pe_c), 1)
    print(f"reading GPU : {GPU_ROOT}")
    wl_g, t_g, pe_g = read_gpu(GPU_ROOT, n_events_expected=n_events)

    s_c = stats("CPU-only (edep-sim)", wl_c, t_c, pe_c)
    s_g = stats("GPU plugin (edep-sim + eic-opticks)", wl_g, t_g, pe_g)

    # K-S tests
    D_wl, p_wl = ks2(wl_c, wl_g)
    D_t,  p_t  = ks2(t_c,  t_g)

    # ratios
    if s_c["n_hits"] > 0 and s_g["n_hits"] > 0:
        ratio = s_g["n_hits"] / s_c["n_hits"]
        ratio_se = ratio * math.sqrt(1.0 / s_c["n_hits"] + 1.0 / s_g["n_hits"])
    else:
        ratio, ratio_se = float("nan"), float("nan")

    summary = (
        fmt_block(s_c) + "\n" + fmt_block(s_g) +
        "\n=== Two-sample Kolmogorov-Smirnov ===\n"
        f"  wavelength : D = {D_wl:.4f}   p = {p_wl:.3e}\n"
        f"  hit time   : D = {D_t:.4f}   p = {p_t:.3e}\n"
        "\n=== Yield ratio ===\n"
        f"  hits_gpu / hits_cpu = {ratio:.3f}  +/- {ratio_se:.3f}\n"
    )
    print(); print(summary)
    with open(TXT_OUT, "w") as fh:
        fh.write(summary)
    print(f"wrote: {TXT_OUT}")

    # ----------------------- 2x2 plot -----------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # wavelength raw
    ax = axes[0, 0]
    if len(wl_c) or len(wl_g):
        lo = min(wl_c.min() if len(wl_c) else 1e9, wl_g.min() if len(wl_g) else 1e9)
        hi = max(wl_c.max() if len(wl_c) else -1,  wl_g.max() if len(wl_g) else -1)
        bins = np.linspace(max(0, lo - 10), hi + 10, 60)
        if len(wl_c):
            ax.hist(wl_c, bins=bins, alpha=0.55, color="C0",
                    edgecolor="k", linewidth=0.3, label=f"CPU (N={len(wl_c)})")
        if len(wl_g):
            ax.hist(wl_g, bins=bins, alpha=0.55, color="C3",
                    edgecolor="k", linewidth=0.3, label=f"GPU (N={len(wl_g)})")
    ax.set_xlabel("Wavelength [nm]"); ax.set_ylabel("Hits")
    ax.set_title("Photon hit wavelength"); ax.legend(); ax.grid(alpha=0.3)

    # wavelength normalised PDF
    ax = axes[0, 1]
    if len(wl_c) or len(wl_g):
        lo = min(wl_c.min() if len(wl_c) else 1e9, wl_g.min() if len(wl_g) else 1e9)
        hi = max(wl_c.max() if len(wl_c) else -1,  wl_g.max() if len(wl_g) else -1)
        bins = np.linspace(max(0, lo - 10), hi + 10, 60)
        if len(wl_c):
            ax.hist(wl_c, bins=bins, alpha=0.55, color="C0", density=True,
                    edgecolor="k", linewidth=0.3, label="CPU")
        if len(wl_g):
            ax.hist(wl_g, bins=bins, alpha=0.55, color="C3", density=True,
                    edgecolor="k", linewidth=0.3, label="GPU")
    ax.set_xlabel("Wavelength [nm]"); ax.set_ylabel("PDF")
    ax.set_title(f"Wavelength shape (K-S D={D_wl:.3f}, p={p_wl:.1e})")
    ax.legend(); ax.grid(alpha=0.3)

    # time (log y, log x if range is wide)
    ax = axes[1, 0]
    if len(t_c) or len(t_g):
        lo = min(t_c.min() if len(t_c) else 1e9, t_g.min() if len(t_g) else 1e9)
        hi = max(t_c.max() if len(t_c) else -1,  t_g.max() if len(t_g) else -1)
        if lo > 0 and hi / lo > 50:
            bins = np.logspace(np.log10(lo), np.log10(hi + 1), 60)
            ax.set_xscale("log")
        else:
            bins = np.linspace(lo, hi, 60)
        if len(t_c):
            ax.hist(t_c, bins=bins, alpha=0.55, color="C0",
                    edgecolor="k", linewidth=0.3, label=f"CPU (N={len(t_c)})")
        if len(t_g):
            ax.hist(t_g, bins=bins, alpha=0.55, color="C3",
                    edgecolor="k", linewidth=0.3, label=f"GPU (N={len(t_g)})")
    ax.set_xlabel("Hit time [ns]"); ax.set_ylabel("Hits")
    ax.set_yscale("log")
    ax.set_title(f"Photon hit time (K-S D={D_t:.3f}, p={p_t:.1e})")
    ax.legend(); ax.grid(alpha=0.3, which="both")

    # hits per event
    ax = axes[1, 1]
    maxhit = max(pe_c.max() if len(pe_c) else 0,
                 pe_g.max() if len(pe_g) else 0)
    bins = np.arange(-0.5, maxhit + 1.5, 1)
    if len(pe_c):
        ax.hist(pe_c, bins=bins, alpha=0.55, color="C0",
                edgecolor="k", linewidth=0.3,
                label=f"CPU mu={pe_c.mean():.2f}")
    if len(pe_g):
        ax.hist(pe_g, bins=bins, alpha=0.55, color="C3",
                edgecolor="k", linewidth=0.3,
                label=f"GPU mu={pe_g.mean():.2f}")
    ax.set_xlabel("Hits per event"); ax.set_ylabel("Events")
    ax.set_title(f"Hits-per-event (GPU/CPU = {ratio:.2f} +/- {ratio_se:.2f})")
    ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(f"benchmark (60x13.5x13 m LAr, 14.7 kt) 1 MeV e-, "
                 f"{n_events} events: CPU vs GPU plugin",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PNG_OUT, dpi=140)
    print(f"wrote: {PNG_OUT}")


if __name__ == "__main__":
    main()

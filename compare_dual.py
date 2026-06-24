#!/usr/bin/env python3
"""Single-event DUAL comparison of the CPU (edep-sim G4Scintillation +
tracking) vs GPU (eic-opticks genstep) light paths.

Two comparisons, both from one dual run (output/dual.log + output/dual.root):

(1) MeanNumberOfPhotons per scintillation step
    CPU : "[G4Scintillation]   MeanNumberOfPhotons=... NumPhotons=... trk=..."
    GPU : "[SimphonyScintProcess] MeanNumberOfPhotons=... trk=..."
    These are sampled on the SAME steps (same primaries/RNG/visE), so we pair
    them by matching visE and report the per-step agreement.

(2) Detected-hit distributions: Time, Energy, Wavelength, CopyNo
    CPU : Event.PhotonDetectors["PhotonDetector"]  (TG4PhotonHit)
    GPU : GPUPhotonHits TTree
    NOTE on CopyNo: the benchmark geometry's detector is ONE continuous shell,
    not tiled. The CPU TG4PhotonHit.GetProcess() returns the optical-boundary
    code (34), not a tile index, and the GPU tree has no CopyNo branch. So there
    is no meaningful per-tile copyNo here; we report it as such and instead
    summarise the hit-position spread (the spatial analogue).
"""
import os
import re

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
LOG = os.path.join(OUT, "dual.log")
ROOTF = os.path.join(OUT, "dual.root")

# ---- log regexes --------------------------------------------------------
CPU_RE = re.compile(
    r"\[G4Scintillation\] MeanNumberOfPhotons=([\d.eE+-]+) "
    r"NumPhotons=(\d+) \(visE=([\d.eE+-]+) MeV")
GPU_RE = re.compile(
    r"\[SimphonyScintProcess\] MeanNumberOfPhotons=([\d.eE+-]+) "
    r"\(visE=([\d.eE+-]+) MeV")


def q(a, name):
    a = np.asarray(a, float)
    if a.size == 0:
        return f"  {name:<10} (no entries)"
    return ("  {:<10} n={:<5d} min={:8.3f}  median={:8.3f}  "
            "mean={:8.3f}  max={:10.3f}".format(
                name, a.size, a.min(), np.median(a), a.mean(), a.max()))


# ======================================================================
# (1) MeanNumberOfPhotons per step
# ======================================================================
def mean_photons():
    cpu, gpu = [], []
    with open(LOG, errors="ignore") as f:
        for line in f:
            m = CPU_RE.search(line)
            if m:
                cpu.append((float(m.group(1)), int(m.group(2)),
                            float(m.group(3))))
                continue
            m = GPU_RE.search(line)
            if m:
                gpu.append((float(m.group(1)), float(m.group(2))))

    # keep only physics steps that actually scintillate (visE > 0)
    cpu = [c for c in cpu if c[2] > 0]
    print("=" * 78)
    print("(1) MeanNumberOfPhotons per scintillation step (visE>0)")
    print("=" * 78)
    print(f"  CPU [G4Scintillation]   steps with visE>0 : {len(cpu)}")
    print(f"  GPU [SimphonyScintProcess] steps          : {len(gpu)}")

    # Pair by nearest visE. GPU prints visE to ~4 sig figs, CPU to full
    # precision, so exact matching fails — match on relative tolerance.
    def match_gpu(vise):
        best, bestmean = 1e9, None
        for gmean, gv in gpu:
            d = abs(gv - vise) / vise if vise else abs(gv - vise)
            if d < best and d < 5e-3:        # within 0.5% of visE = same step
                best, bestmean = d, gmean
        return bestmean

    print(f"\n  {'visE(MeV)':>11} {'CPU mean':>10} {'GPU mean':>10} "
          f"{'CPU Npois':>10}  {'mean rel.diff':>13}")
    rel = []
    poisson_dev = []
    for cmean, npois, vise in sorted(cpu, key=lambda x: -x[2]):
        gmean = match_gpu(vise)
        if gmean is None:
            tag = "(no GPU match)"
            print(f"  {vise:11.6f} {cmean:10.3f} {'-':>10} "
                  f"{npois:10d}  {tag:>13}")
            continue
        rd = (cmean - gmean) / gmean if gmean else 0.0
        rel.append(rd)
        poisson_dev.append((npois - cmean) / cmean if cmean else 0.0)
        print(f"  {vise:11.6f} {cmean:10.3f} {gmean:10.3f} "
              f"{npois:10d}  {rd:+13.5%}")

    if rel:
        rel = np.array(rel)
        print(f"\n  paired steps: {rel.size}")
        print(f"  CPU vs GPU MeanNumberOfPhotons  max |rel diff| = "
              f"{np.abs(rel).max():.3e}  (mean {rel.mean():+.3e})")
        pd = np.array(poisson_dev)
        print(f"  CPU NumPhotons (Poisson draw) vs its own mean: "
              f"mean dev {pd.mean():+.3%}, rms {pd.std():.3%}")
    print()


# ======================================================================
# (2) Hit distributions
# ======================================================================
def hit_distributions():
    f = ROOT.TFile.Open(ROOTF)

    # ---- CPU: PhotonDetectors (TG4PhotonHit) ----
    t = f.Get("EDepSimEvents")
    t.GetEntry(0)
    ev = t.Event
    c_t, c_e_ev, c_wl, c_proc, c_pos = [], [], [], [], []
    for k in ev.PhotonDetectors:
        for h in k.second:
            if h.GetEnergyDeposit() <= 0:
                continue
            e_mev = h.GetEnergyDeposit()
            c_e_ev.append(e_mev * 1e6)                 # MeV -> eV
            c_wl.append(1239.84 / (e_mev * 1e6))       # nm
            c_t.append(h.GetStart().T())               # ns
            c_proc.append(h.GetProcess())
            st = h.GetStop()
            c_pos.append((st.X(), st.Y(), st.Z()))

    # ---- GPU: GPUPhotonHits ----
    gt = f.Get("GPUPhotonHits")
    g_t, g_e_ev, g_wl, g_proc, g_pos = [], [], [], [], []
    for i in range(gt.GetEntries()):
        gt.GetEntry(i)
        if int(gt.EventId) != 0:
            continue
        wl = gt.Wavelength                              # nm
        g_wl.append(wl)
        g_e_ev.append(1239.84 / wl if wl else 0.0)      # eV
        g_t.append(gt.HitPos.T())                       # ns
        g_proc.append(int(gt.GetLeaf("Process").GetValue()))
        hp = gt.HitPos
        g_pos.append((hp.X(), hp.Y(), hp.Z()))
    f.Close()

    print("=" * 78)
    print("(2) Detected-hit distributions  (event 0)")
    print("=" * 78)
    print(f"  CPU detected hits : {len(c_t)}")
    print(f"  GPU detected hits : {len(g_t)}")
    print(f"  hit ratio GPU/CPU : {len(g_t)/max(len(c_t),1):.4f}\n")

    for name, cpu_a, gpu_a in (
        ("Time [ns]", c_t, g_t),
        ("Energy [eV]", c_e_ev, g_e_ev),
        ("Wavelength [nm]", c_wl, g_wl),
    ):
        print(f"  --- {name} ---")
        print(q(cpu_a, "CPU"))
        print(q(gpu_a, "GPU"))
        # KS test
        if cpu_a and gpu_a:
            d = ks_2samp(cpu_a, gpu_a)
            print(f"  {'KS D':<10} = {d:.4f}")
        print()

    # CopyNo
    print("  --- CopyNo ---")
    print(f"  CPU TG4PhotonHit.GetProcess() values (NOT a tile index — this is")
    print(f"      the optical-boundary code): {set(c_proc)}")
    print(f"  GPU Process branch values (0=Cerenkov 2=Scint): {set(g_proc)}")
    print(f"  NOTE: benchmark detector is a single continuous shell -> there is")
    print(f"        no per-tile copyNo on either path. Spatial spread instead:")
    cp = np.array(c_pos); gp = np.array(g_pos)
    for lbl, P in (("CPU", cp), ("GPU", gp)):
        if P.size:
            r = np.sqrt((P**2).sum(1))
            print(f"  {lbl} hit |pos| mm: min={r.min():.0f} "
                  f"median={np.median(r):.0f} max={r.max():.0f}   "
                  f"x[{P[:,0].min():.0f},{P[:,0].max():.0f}] "
                  f"y[{P[:,1].min():.0f},{P[:,1].max():.0f}] "
                  f"z[{P[:,2].min():.0f},{P[:,2].max():.0f}]")
    print()


def ks_2samp(a, b):
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    allv = np.concatenate([a, b])
    ca = np.searchsorted(a, allv, side="right") / a.size
    cb = np.searchsorted(b, allv, side="right") / b.size
    return np.abs(ca - cb).max()


if __name__ == "__main__":
    mean_photons()
    hit_distributions()

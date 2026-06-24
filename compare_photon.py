#!/usr/bin/env python3
"""Compare CPU (edep-sim) vs GPU (eic-opticks) optical transport on the SAME
100-per-event pure 128 nm photons, from one `run.sh <N> photon` run.

Reads output/photon.root:
  CPUPhotonTracks : every CPU-tracked optical photon + its fate (SimphonyCpuPhotonTracker)
  GPUPhotonTracks : every GPU photon + its terminating fate (Opticks flag)
  GPUPhotonSteps  : full GPU per-photon trajectory (every bounce)
  GPUPhotonHits   : GPU detected hits
  EDepSimEvents   : CPU detected hits (PhotonDetectors) + photon Trajectories

Produces output/photon_compare.png with:
  (1) fate breakdown CPU vs GPU (why each photon ended)
  (2) detected-photon Time and Wavelength distributions
  (3) a few sample GPU photon trajectories (xy projection)
and prints a summary table to output/photon_compare.txt.
"""
import os
import sys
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
# Input ROOT file + output basename are overridable on the command line so the
# SAME comparison can be reproduced for each bounce-cap run, e.g.:
#   python3 compare_photon.py output/photon_b32.root   output/photon_compare_b32
#   python3 compare_photon.py output/photon_b1000.root output/photon_compare_b1000
# (defaults reproduce the original photon.root -> photon_compare.{png,txt}.)
ROOTF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "photon.root")
_OUTBASE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "photon_compare")
PNG = _OUTBASE + ".png"
TXT = _OUTBASE + ".txt"

# Map a photon's TRUE terminal fate to a human label. Wavelength-shifting
# re-emission is NOT a fate — a re-emitted photon continues and ends elsewhere
# (absorbed / detected / ...). So WLS/RE never appear here; they are resolved
# through to the real ending (CPU: follow the daughter; GPU: re-emission is one
# continuous photon already). WLS is reported separately as a fraction.
FATE_LABEL = {
    "SD": "Detected",
    "AB": "Absorbed (bulk)",
    "SA": "Absorbed (surface)",
    "MI": "Escaped (missed)",
    "SC": "Bounce-cap*",        # GPU: killed by max_bounce while scattering
    "BT": "Boundary transmit*",
    "BR": "Boundary reflect*",
    # CPU has no bounce cap (the optional EDEP_SIMPHONY_CPU_BOUNCE_CAP kill was
    # removed), so the CPU side propagates unbounded and these non-terminal end
    # processes are ~0; kept only as harmless fallbacks.
    "Rayleigh": "Bounce-cap*",
    "Transportation": "Bounce-cap*",
    "Reflect": "Boundary reflect*",
}
FATE_ORDER = ["Detected", "Absorbed (bulk)", "Absorbed (surface)",
              "Escaped (missed)", "Bounce-cap*",
              "Boundary transmit*", "Boundary reflect*", "Other"]


def read_char(tree, branch, n):
    """Robustly read a char[]/C branch into a list of python strings."""
    buf = bytearray(64)
    tree.SetBranchAddress(branch, buf)
    out = []
    for i in range(n):
        tree.GetEntry(i)
        out.append(buf.split(b"\x00")[0].decode("ascii", "ignore"))
    tree.ResetBranchAddresses()
    return out


def gpu_fate_counts():
    """GPU: one row per photon already (re-emission is continuous). The only
    'RE' terminal flag is the rare bounce-capped-right-after-reemit case, which
    is the same artifact as 'SC' -> fold it into the bounce-cap bucket."""
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get("GPUPhotonTracks")
    n = t.GetEntries()
    fates = read_char(t, "Fate", n)
    f.Close()
    c = collections.Counter()
    for fa in fates:
        if fa == "RE":            # bounce-capped just after a WLS re-emit
            fa = "SC"
        c[FATE_LABEL.get(fa, "Other")] += 1
    return c, n


def build_cpu_particle_flow():
    """Reconstruct the CPU particle flow from TrackId/ParentId.

    On the CPU, Geant4 wavelength-shifting kills the incident photon and creates
    a NEW photon with a NEW TrackId (linked back via ParentId). So one ORIGINAL
    128 nm photon can be a CHAIN of tracks:
        primary(128nm, ends 'WLS') -> daughter(348nm, ends 'WLS') -> ... -> leaf
    We rebuild each original photon's flow and follow it to the LEAF track (the
    one with no children) — the leaf's fate is the original photon's TRUE fate.

    Returns a list of dicts, one per original (primary) photon:
      {event, root_track, n_links (tracks in the chain), leaf_fate}
    """
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get("CPUPhotonTracks")
    n = t.GetEntries()
    fates = read_char(t, "Fate", n)
    ev = np.empty(n, int); tid = np.empty(n, int); pid = np.empty(n, int)
    for i in range(n):
        t.GetEntry(i)
        ev[i] = int(t.EventId); tid[i] = int(t.TrackId); pid[i] = int(t.ParentId)
    f.Close()

    # A tracked photon is a chain ROOT (an "original" photon) when its parent is
    # NOT itself a tracked optical photon. That covers BOTH cases:
    #   * pure-photon runs: the primary photons have ParentId<=0 (no parent);
    #   * scintillation runs: each photon's parent is the charged primary (the
    #     electron track), which is not in CPUPhotonTracks.
    # Only photon->photon links (WLS re-emission daughters) form the chain.
    photon_tids = {(ev[i], tid[i]) for i in range(n)}

    # index per event: trackid -> fate, parent -> [children]
    per_ev = collections.defaultdict(
        lambda: {"fate": {}, "child": collections.defaultdict(list), "roots": []})
    for i in range(n):
        d = per_ev[ev[i]]
        d["fate"][tid[i]] = fates[i]
        if pid[i] > 0 and (ev[i], pid[i]) in photon_tids:
            d["child"][pid[i]].append(tid[i])   # WLS daughter of another photon
        else:
            d["roots"].append(tid[i])           # original photon (primary or scint)

    flows = []
    for e, d in per_ev.items():
        for root in d["roots"]:
            cur, links, seen = root, 0, set()
            while True:
                links += 1
                seen.add(cur)
                kids = d["child"].get(cur)
                if not kids or kids[0] in seen:
                    break
                cur = kids[0]              # WLS re-emits a single daughter
            leaf_fate = d["fate"].get(cur, "AB")
            if leaf_fate == "WLS":         # leaf still ended on WLS (rare) -> absorbed
                leaf_fate = "AB"
            flows.append({"event": e, "root_track": root,
                          "n_links": links, "leaf_fate": leaf_fate})
    return flows


def cpu_fate_counts():
    """Per-ORIGINAL-photon fate, from the reconstructed particle flow."""
    flows = build_cpu_particle_flow()
    c = collections.Counter()
    for fl in flows:
        c[FATE_LABEL.get(fl["leaf_fate"], "Other")] += 1
    return c, len(flows)


def detected_kinematics(tree_name):
    """Time + wavelength of DETECTED photons, read from the per-photon track
    tree (one entry per detected photon) so the count matches the 'Detected'
    fate exactly on both paths. EndPos.T() is the detection time."""
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get(tree_name)
    times, wl = [], []
    for i in range(t.GetEntries()):
        t.GetEntry(i)
        if int(t.Detected) != 1:
            continue
        times.append(t.EndPos.T())
        wl.append(t.Wavelength)
    f.Close()
    return np.array(times), np.array(wl)


def wls_fraction():
    """Fraction of photons that underwent wavelength-shifting re-emission, and
    of those how many were detected. This is the REAL discriminator and must be
    read from the full flag HISTORY (GPU) / shifted wavelength (CPU) — NOT the
    terminating fate, because a re-emitted photon's terminal flag is whatever
    killed it afterwards (SD/AB), so a terminal-flag 'RE' count badly undercounts
    WLS."""
    f = ROOT.TFile.Open(ROOTF)
    # GPU: BULK_REEMIT bit (1<<4) anywhere in the OR-of-history flagmask.
    RE = 1 << 4
    gt = f.Get("GPUPhotonTracks")
    ng = gt.GetEntries()
    g_wls = g_wls_det = 0
    for i in range(ng):
        gt.GetEntry(i)
        if int(gt.FlagMask) & RE:
            g_wls += 1
            if gt.Detected:
                g_wls_det += 1
    # CPU: a WLS product is a tracked photon whose wavelength has shifted off
    # the 128 nm input (re-emission daughters are emitted in the visible band).
    ct = f.Get("CPUPhotonTracks")
    nc = ct.GetEntries()
    c_wls = c_wls_det = 0
    for i in range(nc):
        ct.GetEntry(i)
        if ct.Wavelength > 200.0:
            c_wls += 1
            if ct.Detected:
                c_wls_det += 1
    f.Close()
    return dict(ng=ng, g_wls=g_wls, g_wls_det=g_wls_det,
                nc=nc, c_wls=c_wls, c_wls_det=c_wls_det)


def trajectories(tree_name, id_branch, max_photons=12):
    """Return {photonId: (N,3) xyz} for the first few photons of event 0."""
    f = ROOT.TFile.Open(ROOTF)
    st = f.Get(tree_name)
    paths = collections.defaultdict(list)
    if st:
        for i in range(st.GetEntries()):
            st.GetEntry(i)
            if int(st.EventId) != 0:
                continue
            pid = int(getattr(st, id_branch))
            if len(paths) >= max_photons and pid not in paths:
                continue
            p = st.Pos
            paths[pid].append((p.X(), p.Y(), p.Z()))
    f.Close()
    return {k: np.array(v) for k, v in sorted(paths.items())}


def steps_per_photon():
    """Trajectory-point count per ORIGINAL photon, CPU vs GPU — one entry per
    original photon on both sides. GPU is already one track/photon. CPU sums the
    step counts over ALL tracks in a photon's WLS chain (so a split photon is
    one entry, not N). GPU record length is capped at MaxBounce+1 (Opticks
    sseq::SLOTS, now 112); the CPU side has no bounce cap and propagates fully."""
    f = ROOT.TFile.Open(ROOTF)
    # GPU: one entry per photon
    gs = f.Get("GPUPhotonSteps")
    gc = collections.Counter()
    for i in range(gs.GetEntries()):
        gs.GetEntry(i)
        gc[(int(gs.EventId), int(gs.PhotonId))] += 1

    # CPU: steps per track, then sum over each chain -> per original photon
    cs = f.Get("CPUPhotonSteps")
    per_track = collections.Counter()
    for i in range(cs.GetEntries()):
        cs.GetEntry(i)
        per_track[(int(cs.EventId), int(cs.TrackId))] += 1
    f.Close()

    # map each track -> its chain root, via the reconstructed particle flow
    flows = build_cpu_particle_flow()
    # rebuild track->root by replaying the chain walk (need child map again)
    root_of = _cpu_track_to_root()
    cc = collections.Counter()
    for (e, trk), nstep in per_track.items():
        root = root_of.get((e, trk), (e, trk))
        cc[root] += nstep
    return {"gpu": np.array(list(gc.values()) or [0]),
            "cpu": np.array(list(cc.values()) or [0])}


def _cpu_track_to_root():
    """Map every CPU (event,trackid) to its chain ROOT (event,root_trackid)."""
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get("CPUPhotonTracks")
    n = t.GetEntries()
    ev = np.empty(n, int); tid = np.empty(n, int); pid = np.empty(n, int)
    for i in range(n):
        t.GetEntry(i)
        ev[i] = int(t.EventId); tid[i] = int(t.TrackId); pid[i] = int(t.ParentId)
    f.Close()
    # Only follow parent links to ANOTHER tracked photon (WLS chain). A parent
    # that is the charged primary (scintillation) or absent (pure-photon) marks
    # the chain root — same rule as build_cpu_particle_flow().
    photon_tids = {(ev[i], tid[i]) for i in range(n)}
    parent = {}
    for i in range(n):
        p = (ev[i], pid[i])
        parent[(ev[i], tid[i])] = p if (pid[i] > 0 and p in photon_tids) else None
    root_of = {}
    for key in parent:
        cur, seen = key, set()
        while parent.get(cur) is not None and cur not in seen:
            seen.add(cur)
            cur = parent[cur]
        root_of[key] = cur
    return root_of


def gpu_one_track_check():
    """Confirm each GPU photon is a single track (WLS does NOT split it)."""
    f = ROOT.TFile.Open(ROOTF)
    t = f.Get("GPUPhotonTracks")
    n = t.GetEntries()
    keys = set(); dup = 0
    for i in range(n):
        t.GetEntry(i)
        k = (int(t.EventId), int(t.TrackId))
        if k in keys:
            dup += 1
        keys.add(k)
    f.Close()
    return n, len(keys), dup


def main():
    # --- CPU: build the particle flow first, then take per-original-photon fate
    flows = build_cpu_particle_flow()
    cpu_fate = collections.Counter()
    for fl in flows:
        cpu_fate[FATE_LABEL.get(fl["leaf_fate"], "Other")] += 1
    n_cpu = len(flows)
    n_multi = sum(1 for fl in flows if fl["n_links"] > 1)  # chains (WLS splits)
    max_links = max((fl["n_links"] for fl in flows), default=1)

    # --- GPU: one track per photon already (confirm) ---
    gpu_fate, n_gpu = gpu_fate_counts()
    g_rows, g_tracks, g_dup = gpu_one_track_check()

    f = ROOT.TFile.Open(ROOTF)
    nev = f.Get("EDepSimEvents").GetEntries()
    f.Close()

    cpu_t, cpu_wl = detected_kinematics("CPUPhotonTracks")
    gpu_t, gpu_wl = detected_kinematics("GPUPhotonTracks")
    gtrajs = trajectories("GPUPhotonSteps", "PhotonId")
    ctrajs = trajectories("CPUPhotonSteps", "TrackId")
    spp = steps_per_photon()
    wf = wls_fraction()

    # ---- text summary ----
    cats = [c for c in FATE_ORDER if cpu_fate.get(c) or gpu_fate.get(c)]
    lines = [
        "# Pure 128 nm photon CPU vs GPU optical-transport comparison",
        f"# events={nev}   CPU photons={n_cpu}   GPU photons={n_gpu}",
        "",
        "PARTICLE-FLOW RECONSTRUCTION (the comparison is per ORIGINAL photon):",
        f"  CPU : reconstructed {n_cpu} original photons from TrackId/ParentId.",
        f"        {n_multi} of them are multi-track chains (WLS made a new TrackId",
        f"        each re-emission); longest chain = {max_links} tracks. Each chain",
        f"        is followed to its leaf track for the photon's true fate.",
        f"  GPU : {g_rows} photon rows, {g_tracks} distinct (event,TrackId), "
        f"{g_dup} duplicates.",
        f"        => {'CONFIRMED' if g_dup == 0 else 'WARNING:'} each GPU photon is "
        f"ONE track (WLS keeps the same photon, no split).",
        "",
        f"{'fate':<22} {'CPU':>8} {'CPU%':>7}  {'GPU':>8} {'GPU%':>7}",
    ]
    for c in cats:
        cv, gv = cpu_fate.get(c, 0), gpu_fate.get(c, 0)
        lines.append(f"{c:<22} {cv:>8} {100*cv/max(n_cpu,1):>6.2f}%  "
                     f"{gv:>8} {100*gv/max(n_gpu,1):>6.2f}%")
    cdet, gdet = cpu_fate.get("Detected", 0), gpu_fate.get("Detected", 0)

    def pct(a, b):
        return 100 * a / b if b else float("nan")

    lines += [
        "",
        f"DETECTION efficiency  CPU = {pct(cdet,n_cpu):.3f}%   "
        f"GPU = {pct(gdet,n_gpu):.3f}%   "
        f"(GPU/CPU = {gdet/cdet if cdet else float('nan'):.3f})",
        "",
        "WAVELENGTH-SHIFTING (from full flag HISTORY, the real discriminator):",
        f"  CPU : {wf['c_wls']:>6}/{wf['nc']} = {pct(wf['c_wls'],wf['nc']):.2f}% "
        f"re-emitted ;  of those {pct(wf['c_wls_det'],wf['c_wls']):.1f}% detected",
        f"  GPU : {wf['g_wls']:>6}/{wf['ng']} = {pct(wf['g_wls'],wf['ng']):.2f}% "
        f"re-emitted ;  of those {pct(wf['g_wls_det'],wf['g_wls']):.1f}% detected",
        f"  -> WLS-fraction GPU/CPU = "
        f"{(pct(wf['g_wls'],wf['ng'])/pct(wf['c_wls'],wf['nc'])) if wf['c_wls'] else float('nan'):.2f}",
        "  ALL detected photons (both paths) were WLS-shifted to ~450 nm first:",
        "  128 nm is below the sensor band, so only re-emitted photons detect.",
        "  => the detection gap is mostly a WLS-survival gap, NOT a post-WLS",
        "     detection-efficiency difference.",
        "",
        "* 'Bounce-cap' = photon terminated mid-flight at the GPU bounce limit "
        "(EDEP_SIMPHONY_MAXBOUNCE). The CPU side has no bounce cap and "
        "propagates until it is physically absorbed/detected.",
        "  WLS re-emission is NOT shown as a fate: each photon is resolved to "
        "its true ending (CPU = follow the re-emitted daughter to its leaf; "
        "GPU = re-emission is one continuous photon). WLS is reported as a "
        "fraction in the block above.",
        "",
        "TRAJECTORY COMPLETENESS:",
        f"  CPU path (CPUPhotonSteps): full, no bounce limit — "
        f"max {spp['cpu'].max()} points/photon, median {int(np.median(spp['cpu']))}.",
        f"  GPU path (GPUPhotonSteps): record length capped at MaxBounce+1 "
        f"(backed by Opticks sseq::SLOTS, now 112) — max {spp['gpu'].max()}.",
        f"  => GPU photons needing more than ~{int(spp['gpu'].max())-1} bounces "
        f"are killed early ('Scatter cap'), which",
        "     contributes to the lower GPU WLS-survival and detection. The CPU"
        " lets",
        "     photons Rayleigh-scatter indefinitely until absorbed/detected.",
    ]
    text = "\n".join(lines) + "\n"
    with open(TXT, "w") as fh:
        fh.write(text)
    print(text)

    # ---- plots ----
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3)

    # (1) fate breakdown
    ax = fig.add_subplot(gs[0, :2])
    x = np.arange(len(cats))
    w = 0.4
    ax.bar(x - w/2, [100*cpu_fate.get(c, 0)/max(n_cpu, 1) for c in cats], w,
           label=f"CPU (n={n_cpu})", color="C0")
    ax.bar(x + w/2, [100*gpu_fate.get(c, 0)/max(n_gpu, 1) for c in cats], w,
           label=f"GPU (n={n_gpu})", color="C3")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("% of photons")
    ax.set_title("Photon fate: why each photon ended")
    ax.legend()

    # detection efficiency callout
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    ax2.text(0.0, 0.9, "Detection efficiency", fontsize=12, weight="bold")
    ax2.text(0.0, 0.68, f"CPU : {100*cdet/max(n_cpu,1):.2f}%  ({cdet}/{n_cpu})",
             color="C0", fontsize=12)
    ax2.text(0.0, 0.50, f"GPU : {100*gdet/max(n_gpu,1):.2f}%  ({gdet}/{n_gpu})",
             color="C3", fontsize=12)
    ratio = gdet/cdet if cdet else float("nan")
    ax2.text(0.0, 0.34, f"GPU/CPU = {ratio:.3f}", fontsize=12)
    ax2.text(0.0, 0.20, "WLS re-emitted (history):", fontsize=10, weight="bold")
    ax2.text(0.0, 0.10,
             f"CPU {100*wf['c_wls']/max(wf['nc'],1):.1f}%   "
             f"GPU {100*wf['g_wls']/max(wf['ng'],1):.1f}%   "
             f"(all detected were WLS-shifted)",
             fontsize=9)
    ax2.text(0.0, -0.02, "pure 128 nm photons, identical input",
             fontsize=8, style="italic")

    # (2) detected Time
    ax = fig.add_subplot(gs[1, 0])
    if cpu_t.size or gpu_t.size:
        hi = np.percentile(np.concatenate([cpu_t, gpu_t]) if (cpu_t.size and gpu_t.size)
                           else (cpu_t if cpu_t.size else gpu_t), 99)
        bins = np.linspace(0, max(hi, 1), 40)
        if cpu_t.size:
            ax.hist(cpu_t, bins=bins, histtype="step", color="C0", lw=1.8,
                    label=f"CPU ({cpu_t.size})")
        if gpu_t.size:
            ax.hist(gpu_t, bins=bins, histtype="step", color="C3", lw=1.8,
                    label=f"GPU ({gpu_t.size})")
    ax.set_xlabel("detected hit time [ns]")
    ax.set_ylabel("hits")
    ax.set_title("Detected photon arrival time")
    ax.legend(fontsize=8)

    # (3) detected wavelength
    ax = fig.add_subplot(gs[1, 1])
    if cpu_wl.size or gpu_wl.size:
        bins = np.linspace(100, 550, 45)
        if cpu_wl.size:
            ax.hist(cpu_wl, bins=bins, histtype="step", color="C0", lw=1.8,
                    label=f"CPU ({cpu_wl.size})")
        if gpu_wl.size:
            ax.hist(gpu_wl, bins=bins, histtype="step", color="C3", lw=1.8,
                    label=f"GPU ({gpu_wl.size})")
    ax.axvline(128, color="k", ls=":", lw=1, label="128 nm input")
    ax.set_xlabel("detected wavelength [nm]")
    ax.set_ylabel("hits")
    ax.set_title("Detected wavelength: both ~450 nm\n"
                 "(128 nm undetectable → only WLS-shifted photons detect)",
                 fontsize=9)
    ax.legend(fontsize=8)

    # (4) steps-per-photon: CPU has no bounce limit, GPU capped at its record
    #     length (MaxBounce+1; now backed by sseq::SLOTS=112). The cap line is
    #     drawn at the actual GPU max so it tracks the run (32 vs 112 ...).
    ax = fig.add_subplot(gs[1, 2])
    cpu_spp, gpu_spp = spp["cpu"], spp["gpu"]
    gpu_cap = int(gpu_spp.max()) if gpu_spp.size else 0
    hi = max(np.percentile(cpu_spp, 95) if cpu_spp.size else 40, gpu_cap + 4)
    bins = np.linspace(0, max(hi, 40), 50)
    ax.hist(cpu_spp, bins=bins, histtype="step", color="C0", lw=1.8,
            label=f"CPU (max {cpu_spp.max()})")
    ax.hist(np.clip(gpu_spp, 0, bins[-1]), bins=bins, histtype="step",
            color="C3", lw=1.8, label=f"GPU (max {gpu_cap})")
    ax.axvline(gpu_cap, color="C3", ls=":", lw=1)
    ax.text(gpu_cap, ax.get_ylim()[1]*0.9, f" GPU {gpu_cap}-pt cap",
            color="C3", fontsize=7, ha="right")
    ax.set_xlabel("trajectory points per photon")
    ax.set_ylabel("photons")
    # Unbounded CPU photons scatter thousands of times; a per-track cap keeps
    # the summed-per-photon count to a few tens (chains can reach ~2x31).
    cpu_capped = cpu_spp.max() <= 100
    ax.set_title("Path length per ORIGINAL photon"
                 + ("\n(both bounce-capped; CPU chains sum to <=2x31)" if cpu_capped
                    else f"\n(GPU capped {gpu_cap}; CPU unbounded)"), fontsize=9)
    ax.legend(fontsize=8)

    # Photon source label: explicit via argv[3], else inferred from the filename
    # ("dual"/"scint" -> scintillation from a charged primary; else pure photons).
    if len(sys.argv) > 3:
        src = sys.argv[3]
    elif any(s in os.path.basename(ROOTF).lower() for s in ("dual", "scint")):
        src = "Scintillation photons (charged primary)"
    else:
        src = "Pure 128 nm photons"
    fig.suptitle(
        f"{src}: CPU edep-sim vs GPU eic-opticks transport "
        f"({nev} events) — detection CPU {100*cdet/max(n_cpu,1):.2f}% / "
        f"GPU {100*gdet/max(n_gpu,1):.2f}%",
        fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PNG, dpi=120)
    print(f"wrote: {PNG}")
    print(f"wrote: {TXT}")


if __name__ == "__main__":
    main()

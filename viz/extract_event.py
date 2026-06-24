#!/usr/bin/env python3
"""
extract_event.py — Build the WHOLE particle flow of one dual-mode event and
write it out in two forms, ready for the next step and for the 3D viewer.

INPUT  (default): ../output/dual_traj.root
  A single 1 MeV e- fired at the detector centre, run in DUAL mode so the SAME
  scintillation light is transported BOTH by edep-sim (CPU) and eic-opticks (GPU).
  Trees used:
    EDepSimEvents    : TG4Event  -> charge: e- + secondary trajectories,
                                     SegmentDetectors["lar"] dE/dx hits, primary vtx
    CPUPhotonTracks  : every CPU optical photon + fate (+ ParentId for WLS chains)
    CPUPhotonSteps   : full CPU per-photon trajectory (every step, NO bounce cap)
    GPUPhotonTracks  : every GPU optical photon + fate
    GPUPhotonSteps   : GPU per-photon trajectory (bounce-by-bounce, capped ~112)
    GPUPhotonHits     : GPU detected hits
    EDepSimGeometry  : TGeoManager (the nested-shell geometry)

PARTICLE FLOW
  starting from the electron:
    e-  --(ionisation)-->  charge segments (dE/dx) in LAr   [CHARGE]
        --(scintillation)--> optical photons                [LIGHT]
                              -> CPU transport (full life path, WLS chains folded)
                              -> GPU transport (one continuous photon)

  CPU "full life path" requirement: Geant4 wavelength-shifting kills a photon and
  makes a NEW TrackId for the re-emitted daughter.  We rebuild each ORIGINAL
  photon as the CHAIN of tracks (parent->daughter via ParentId) and concatenate
  their step polylines, so every CPU light track shown is a WHOLE photon life
  from its scintillation birth in LAr — NOT a fragment that starts at the WLS.

OUTPUT
  1. Two slimmed ROOT files (canonical, ready for the next sim step):
        ../output/light_cpu.root   = geometry + charge + CPU light tracks
        ../output/light_gpu.root   = geometry + charge + GPU light tracks
     Each carries:  Geometry (cloned TGeoManager), Charge (TTree of charge
     trajectories + segment hits), Light (TTree of full light tracks for that path).
  2. One viewer JSON (gzip):  ../output/event_view.json.gz
        geometry boxes, charge tracks + segments, and ALL light tracks for both
        CPU and GPU (the viewer samples the % to show client-side, so re-rolling
        never needs the ROOT files again).

Usage:
    python3 extract_event.py [input.root]
"""
import os
import sys
import gzip
import json
import collections

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gSystem.Load("libedepsim.so")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "output"))
INF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "dual_traj.root")

PHOTON_PDG = (22, -22)   # edep-sim stores optical photons as PDG -22 (and 22)

# ----- Geant4 trajectory-colour convention (by PDG) --------------------------
# Geant4's standard G4TrajectoryDrawByCharge / common vis convention:
#   negative charge = red, positive = blue, neutral = green.
# We also break out a few species the way most LArTPC displays do, but the
# charge-based rule is the authority for the viewer legend.
def g4_color(pdg):
    if pdg in PHOTON_PDG:
        return "#ffd24d"          # optical photon: handled separately (light)
    if pdg == 11:                 # e-
        return "#ff3b30"          # negative -> red
    if pdg == -11:                # e+
        return "#0a84ff"          # positive -> blue
    if pdg == 22:                 # gamma
        return "#34c759"          # neutral -> green
    if pdg in (13,):              # mu-
        return "#ff3b30"
    if pdg in (-13,):             # mu+
        return "#0a84ff"
    if pdg in (211, 321, 2212):   # pi+, K+, proton (positive)
        return "#0a84ff"
    if pdg in (-211, -321):       # pi-, K- (negative)
        return "#ff3b30"
    if pdg in (2112, 111, 130, 310):  # neutron, pi0, K0 (neutral)
        return "#34c759"
    return "#cfcfcf"              # default grey


# ============================================================================
# 1.  GEOMETRY  -> a list of nested boxes (half-extents + material + colour)
# ============================================================================
def read_geometry(f):
    gm = f.Get("EDepSimGeometry")
    boxes = []
    if not gm:
        return boxes
    # walk the node tree, accumulating absolute centre by summing local
    # translations (this geometry is all origin-centred, so centres are ~0).
    def walk(node, ox, oy, oz):
        vol = node.GetVolume()
        shape = vol.GetShape()
        # This geometry was exported with mm as the GDML length unit, so the
        # TGeoBBox half-lengths and node translations are already in mm.
        hx, hy, hz = shape.GetDX(), shape.GetDY(), shape.GetDZ()
        mat = vol.GetMaterial().GetName()
        boxes.append(dict(name=vol.GetName(), material=mat,
                          cx=round(ox, 2), cy=round(oy, 2), cz=round(oz, 2),
                          hx=round(hx, 2), hy=round(hy, 2), hz=round(hz, 2)))
        for i in range(node.GetNdaughters()):
            d = node.GetDaughter(i)
            m = d.GetMatrix()
            t = m.GetTranslation()
            walk(d, ox+t[0], oy+t[1], oz+t[2])
    walk(gm.GetTopNode(), 0., 0., 0.)
    return boxes


# ============================================================================
# 2.  CHARGE  -> charged trajectories (polylines) + LAr dE/dx segment hits
# ============================================================================
def read_charge(f):
    t = f.Get("EDepSimEvents")
    ev = ROOT.TG4Event()
    t.SetBranchAddress("Event", ev)
    t.GetEntry(0)

    tracks = []
    for i in range(ev.Trajectories.size()):
        tr = ev.Trajectories[i]
        pdg = tr.GetPDGCode()
        if pdg in PHOTON_PDG:
            continue                       # photons are LIGHT, not charge
        pts = []
        for j in range(tr.Points.size()):
            p = tr.Points[j].GetPosition()
            pts.append([round(p.X(), 3), round(p.Y(), 3), round(p.Z(), 3)])
        if len(pts) < 2:
            continue
        tracks.append(dict(
            trackId=tr.GetTrackId(), parentId=tr.GetParentId(),
            pdg=pdg, name=str(tr.GetName()),
            E=round(tr.GetInitialMomentum().E(), 4),
            color=g4_color(pdg), pts=pts))

    segments = []
    seg = ev.SegmentDetectors
    for pair in seg:
        hits = pair.second
        for j in range(hits.size()):
            h = hits[j]
            a, b = h.GetStart(), h.GetStop()
            segments.append(dict(
                edep=round(h.GetEnergyDeposit(), 5),
                start=[round(a.X(),3), round(a.Y(),3), round(a.Z(),3)],
                stop=[round(b.X(),3), round(b.Y(),3), round(b.Z(),3)]))

    prim = ev.Primaries[0].GetPosition()
    primary = dict(x=round(prim.X(),3), y=round(prim.Y(),3), z=round(prim.Z(),3))
    t.ResetBranchAddresses()
    return dict(tracks=tracks, segments=segments, primary=primary)


# ============================================================================
# helpers to read char[] branches
# ============================================================================
def read_char_branch(tree, branch, n, size=64):
    buf = bytearray(size)
    tree.SetBranchAddress(branch, buf)
    out = []
    for i in range(n):
        tree.GetEntry(i)
        out.append(buf.split(b"\x00")[0].decode("ascii", "ignore"))
    tree.ResetBranchAddresses()
    return out


# ============================================================================
# 3a. CPU LIGHT  -> full-life-path photons (WLS chains folded into one polyline)
# ============================================================================
def read_cpu_light(f):
    tt = f.Get("CPUPhotonTracks")
    n = tt.GetEntries()
    ev = np.empty(n, int); tid = np.empty(n, int); pid = np.empty(n, int)
    det = np.empty(n, int)
    wl = np.empty(n, float)
    for i in range(n):
        tt.GetEntry(i)
        ev[i] = int(tt.EventId); tid[i] = int(tt.TrackId); pid[i] = int(tt.ParentId)
        det[i] = int(tt.Detected); wl[i] = float(tt.Wavelength)
    fate = read_char_branch(tt, "Fate", n, 16)

    # chain reconstruction (same rule as compare_photon.py): a track is a chain
    # ROOT (an ORIGINAL photon born in scintillation) when its parent is NOT
    # another tracked photon — i.e. parent is the e- (not in this tree) or none.
    photon_tids = {(ev[i], tid[i]) for i in range(n)}
    child = collections.defaultdict(list)   # (ev,parent) -> [(ev,tid)...]
    info = {}                               # (ev,tid) -> dict
    roots = []
    for i in range(n):
        key = (ev[i], tid[i])
        info[key] = dict(det=det[i], wl=wl[i], fate=fate[i])
        if pid[i] > 0 and (ev[i], pid[i]) in photon_tids:
            child[(ev[i], pid[i])].append(key)
        else:
            roots.append(key)

    # full per-track step polylines from CPUPhotonSteps
    cs = f.Get("CPUPhotonSteps")
    ncs = cs.GetEntries()
    steps = collections.defaultdict(list)   # (ev,tid) -> [(step,x,y,z)]
    for i in range(ncs):
        cs.GetEntry(i)
        steps[(int(cs.EventId), int(cs.TrackId))].append(
            (int(cs.Step), cs.Pos.X(), cs.Pos.Y(), cs.Pos.Z()))

    tracks = []
    for root in roots:
        # walk the WLS chain root->leaf, concatenating each track's polyline.
        poly = []
        cur = root
        seen = set()
        n_links = 0
        wls = False
        while True:
            n_links += 1
            seen.add(cur)
            seg = sorted(steps.get(cur, []), key=lambda s: s[0])
            for (_s, x, y, z) in seg:
                p = [round(x, 2), round(y, 2), round(z, 2)]
                if not poly or poly[-1] != p:
                    poly.append(p)
            kids = child.get(cur)
            if not kids or kids[0] in seen:
                break
            wls = True               # had at least one WLS re-emission daughter
            cur = kids[0]
        leaf = info.get(cur, {})
        leaf_fate = leaf.get("fate", "AB")
        if leaf_fate == "WLS":
            leaf_fate = "AB"
        if len(poly) < 2:
            continue
        tracks.append(dict(
            id=int(root[1]), detected=int(leaf.get("det", 0)),
            fate=leaf_fate, wls=bool(wls),
            wavelength=round(float(leaf.get("wl", 0.0)), 1),
            nlinks=n_links, pts=poly))
    return tracks


# ============================================================================
# 3b. GPU LIGHT  -> one continuous photon per track
# ============================================================================
# Opticks step-flag bits (FlagAbbr): SI gen, SC scatter, AB absorb, RE reemit,
# BR boundary-reflect, BT boundary-transmit, SD detected.
def read_gpu_light(f):
    gt = f.Get("GPUPhotonTracks")
    ng = gt.GetEntries()
    meta = {}
    pid = np.empty(ng, int); det = np.empty(ng, int); wl = np.empty(ng, float)
    fm = np.empty(ng, np.uint32)
    for i in range(ng):
        gt.GetEntry(i)
        pid[i] = int(gt.PhotonId); det[i] = int(gt.Detected); wl[i] = float(gt.Wavelength)
        fm[i] = int(gt.FlagMask)
    fate = read_char_branch(gt, "Fate", ng, 16)
    RE_BIT = 1 << 4
    for i in range(ng):
        meta[pid[i]] = dict(det=det[i], wl=wl[i], fate=fate[i],
                            wls=bool(int(fm[i]) & RE_BIT))

    gs = f.Get("GPUPhotonSteps")
    ngs = gs.GetEntries()
    steps = collections.defaultdict(list)
    for i in range(ngs):
        gs.GetEntry(i)
        steps[int(gs.PhotonId)].append(
            (int(gs.Step), gs.Pos.X(), gs.Pos.Y(), gs.Pos.Z()))

    tracks = []
    for p, seg in steps.items():
        seg.sort(key=lambda s: s[0])
        poly = []
        for (_s, x, y, z) in seg:
            q = [round(x, 2), round(y, 2), round(z, 2)]
            if not poly or poly[-1] != q:
                poly.append(q)
        if len(poly) < 2:
            continue
        m = meta.get(p, {})
        f8 = m.get("fate", "AB")
        tracks.append(dict(
            id=int(p), detected=int(m.get("det", 0)),
            fate=f8, wls=bool(m.get("wls", False)),
            wavelength=round(float(m.get("wl", 0.0)), 1),
            pts=poly))
    return tracks


# ============================================================================
# slimmed ROOT writer
# ============================================================================
def write_slim_root(path, src_geom_file, charge, light_tracks, label):
    """One slimmed ROOT: cloned geometry + Charge tree + Light tree."""
    out = ROOT.TFile.Open(path, "RECREATE")

    # clone geometry object straight across
    gm = src_geom_file.Get("EDepSimGeometry")
    if gm:
        out.cd()
        gm.Write("EDepSimGeometry")

    # ---- Charge tree: one entry per charged trajectory ----
    import array
    out.cd()
    ct = ROOT.TTree("Charge", "charged trajectories + dE/dx (%s)" % label)
    b_pdg = array.array("i", [0]); b_tid = array.array("i", [0])
    b_par = array.array("i", [0]); b_e = array.array("f", [0.])
    b_np = array.array("i", [0])
    MAXP = 100000
    b_x = array.array("f", [0.]*MAXP); b_y = array.array("f", [0.]*MAXP); b_z = array.array("f", [0.]*MAXP)
    ct.Branch("Pdg", b_pdg, "Pdg/I"); ct.Branch("TrackId", b_tid, "TrackId/I")
    ct.Branch("ParentId", b_par, "ParentId/I"); ct.Branch("E", b_e, "E/F")
    ct.Branch("NPoint", b_np, "NPoint/I")
    ct.Branch("X", b_x, "X[NPoint]/F"); ct.Branch("Y", b_y, "Y[NPoint]/F"); ct.Branch("Z", b_z, "Z[NPoint]/F")
    for tr in charge["tracks"]:
        pts = tr["pts"][:MAXP]
        b_pdg[0] = tr["pdg"]; b_tid[0] = tr["trackId"]; b_par[0] = tr["parentId"]
        b_e[0] = tr["E"]; b_np[0] = len(pts)
        for j, p in enumerate(pts):
            b_x[j], b_y[j], b_z[j] = p
        ct.Fill()
    ct.Write()

    # ---- Segments tree: LAr dE/dx hits ----
    st = ROOT.TTree("ChargeSegments", "LAr dE/dx segment hits")
    s_e = array.array("f", [0.])
    s_x0 = array.array("f",[0.]); s_y0=array.array("f",[0.]); s_z0=array.array("f",[0.])
    s_x1 = array.array("f",[0.]); s_y1=array.array("f",[0.]); s_z1=array.array("f",[0.])
    st.Branch("Edep", s_e, "Edep/F")
    st.Branch("X0", s_x0, "X0/F"); st.Branch("Y0", s_y0, "Y0/F"); st.Branch("Z0", s_z0, "Z0/F")
    st.Branch("X1", s_x1, "X1/F"); st.Branch("Y1", s_y1, "Y1/F"); st.Branch("Z1", s_z1, "Z1/F")
    for sg in charge["segments"]:
        s_e[0] = sg["edep"]
        s_x0[0], s_y0[0], s_z0[0] = sg["start"]
        s_x1[0], s_y1[0], s_z1[0] = sg["stop"]
        st.Fill()
    st.Write()

    # ---- Light tree: one entry per full light track ----
    lt = ROOT.TTree("Light", "full light tracks (%s)" % label)
    l_id = array.array("i",[0]); l_det = array.array("i",[0]); l_wls = array.array("i",[0])
    l_wl = array.array("f",[0.]); l_np = array.array("i",[0])
    MAXL = 5000
    l_x = array.array("f",[0.]*MAXL); l_y=array.array("f",[0.]*MAXL); l_z=array.array("f",[0.]*MAXL)
    l_fate = bytearray(16)
    lt.Branch("PhotonId", l_id, "PhotonId/I"); lt.Branch("Detected", l_det, "Detected/I")
    lt.Branch("Wls", l_wls, "Wls/I"); lt.Branch("Wavelength", l_wl, "Wavelength/F")
    lt.Branch("Fate", l_fate, "Fate/C")
    lt.Branch("NPoint", l_np, "NPoint/I")
    lt.Branch("X", l_x, "X[NPoint]/F"); lt.Branch("Y", l_y, "Y[NPoint]/F"); lt.Branch("Z", l_z, "Z[NPoint]/F")
    for tk in light_tracks:
        pts = tk["pts"][:MAXL]
        l_id[0]=tk["id"]; l_det[0]=tk["detected"]; l_wls[0]=1 if tk["wls"] else 0
        l_wl[0]=tk["wavelength"]; l_np[0]=len(pts)
        fb = tk["fate"].encode("ascii")[:15]
        l_fate[:] = fb + b"\x00"*(16-len(fb))
        for j,p in enumerate(pts):
            l_x[j],l_y[j],l_z[j]=p
        lt.Fill()
    lt.Write()
    out.Close()


def main():
    print(f"[extract] reading {INF}")
    f = ROOT.TFile.Open(INF)

    geom = read_geometry(f)
    print(f"[extract] geometry: {len(geom)} boxes")
    charge = read_charge(f)
    print(f"[extract] charge: {len(charge['tracks'])} tracks, "
          f"{len(charge['segments'])} dE/dx segments")
    cpu = read_cpu_light(f)
    print(f"[extract] CPU light: {len(cpu)} full-life-path photons "
          f"({sum(t['detected'] for t in cpu)} detected, "
          f"{sum(t['wls'] for t in cpu)} WLS)")
    gpu = read_gpu_light(f)
    print(f"[extract] GPU light: {len(gpu)} photons "
          f"({sum(t['detected'] for t in gpu)} detected, "
          f"{sum(t['wls'] for t in gpu)} WLS)")

    # ---- slimmed ROOT files (canonical) ----
    cpu_root = os.path.join(OUT, "light_cpu.root")
    gpu_root = os.path.join(OUT, "light_gpu.root")
    write_slim_root(cpu_root, f, charge, cpu, "CPU edep-sim")
    write_slim_root(gpu_root, f, charge, gpu, "GPU eic-opticks")
    print(f"[extract] wrote {cpu_root}")
    print(f"[extract] wrote {gpu_root}")
    f.Close()

    # ---- viewer JSON (gzip) with BOTH paths' full light sets ----
    view = dict(
        meta=dict(source=os.path.basename(INF),
                  primary="1 MeV e- at detector centre, +x",
                  cpu_label="CPU (edep-sim)", gpu_label="GPU (eic-opticks)"),
        geometry=geom,
        charge=charge,
        light=dict(cpu=cpu, gpu=gpu),
        color_legend={
            "e-/mu-/negative": "#ff3b30",
            "e+/mu+/positive": "#0a84ff",
            "gamma/neutral": "#34c759",
            "optical photon (detected)": "#ffd24d",
            "optical photon (lost)": "#5a6a8a",
        },
    )
    payload = json.dumps(view, separators=(",", ":"))
    # Plain JSON for the viewer to fetch over file:// (browsers don't auto-gunzip
    # .gz from file://), plus a gzip copy for compact storage / sharing.
    jpath = os.path.join(OUT, "event_view.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        fh.write(payload)
    gzpath = jpath + ".gz"
    with gzip.open(gzpath, "wt", encoding="utf-8") as fh:
        fh.write(payload)
    print(f"[extract] wrote {jpath}  ({os.path.getsize(jpath)/1e6:.1f} MB)")
    print(f"[extract] wrote {gzpath}  ({os.path.getsize(gzpath)/1e6:.1f} MB gz)")


if __name__ == "__main__":
    main()

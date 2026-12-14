"""The three brains in one form for the touch-gate test: FlyWire (F, development), BANC (B) and the male CNS (M), both held out.

Built from the demonstration session's brain-{F,B,M}.npz/json (read only). Rules, fixed on F and on the tables of names and
transmitters before any connection of B or M was read:
  signs     F: the published model's, with AN_multi_28 and the lineage LB7 = 07B made exciting (signs.py: experiment, lineage).
            B: transmitter by experiment where the table has one (first entry), else the predicted one; M: consensus, as built.
            In both: the lineage 07B excites; bristle (BM) and Johnston's organ (JO) neurons excite.
  weight    one synapse counts (F's synapses per neuron) / (this brain's synapses per neuron) of F's weight: one number a brain.
  touch     the antennal bristles: BM_Ant in F and B; in M the unspecified face bristles "BM", which hold them (no finer label).
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import collections, csv, json, sys
import numpy as np
from scipy import sparse
import mech_common as M
from fast import Fast
from tln.spiking import build_spiking

O = str(_REPO / "data/other-connectomes") + "/"
PER_NEURON_F = None
_C = {}


def load(X):
    if X in _C: return _C[X]
    z = np.load(M.DEMO / f"brain-{X}.npz"); meta = json.loads((M.DEMO / f"brain-{X}.json").read_text())
    n = int(z["n"]); pre, post, syn = z["pre"].astype(np.int64), z["post"].astype(np.int64), z["syn"].astype(np.float64)
    typ = np.array([x.replace("auto:", "") for x in meta["type"]]); role = np.array(meta["role"]); raw = np.array(meta["sensory_raw"]); side = np.array(meta["side"])
    lineage = np.array(["" for _ in range(n)], dtype=object); force = np.zeros(n, dtype=int)
    if X == "F":
        lin = {r["root_id"]: r["ito_lee_hemilineage"] for r in csv.DictReader(open(M.MAIN / "data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv"), delimiter="\t")}
        lineage = np.array([lin.get(x, "") or "" for x in meta["ids"]], dtype=object); fly = typ.copy()
        force[(typ == "AN_multi_28") | (lineage == "LB7")] = 1
    elif X == "B":
        import pyarrow.feather as f
        t = f.read_table(O + "banc/banc_888_meta.feather", columns=["banc_888_id", "hemilineage", "fafb_cell_type", "neurotransmitter_verified"]).to_pandas().drop_duplicates("banc_888_id").set_index("banc_888_id")
        t.index = t.index.astype(str); t = t.reindex(meta["ids"])
        lineage = np.array([x if isinstance(x, str) else "" for x in t["hemilineage"]], dtype=object); fly = np.array([x.replace("auto:", "") if isinstance(x, str) else "" for x in t["fafb_cell_type"]])
        s = {"acetylcholine": 1, "gaba": -1, "glutamate": -1}
        force = np.array([s.get(str(x).split(",")[0].strip().lower(), 0) for x in t["neurotransmitter_verified"]]); force[(lineage == "07B") | (lineage == "LB7")] = 1
    else:
        import pyarrow.feather as f
        t = f.read_table(O + "malecns/v1.0/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "itoleeHl", "trumanHl", "flywireType"]).to_pandas().drop_duplicates("bodyId").set_index("bodyId")
        t = t.reindex([int(x) for x in meta["ids"]]); tl = np.array([x if isinstance(x, str) else "" for x in t["trumanHl"]], dtype=object)
        lineage = np.array([x if isinstance(x, str) else "" for x in t["itoleeHl"]], dtype=object); fly = np.array([x if isinstance(x, str) else "" for x in t["flywireType"]])
        force[(tl == "07B") | (lineage == "LB7")] = 1
    isbm = np.char.startswith(raw.astype(str), "BM") & (role == "sensory"); isjo = np.char.startswith(raw.astype(str), "JO") & (role == "sensory")
    if X != "F": force[isbm | isjo] = 1
    base = np.abs(syn); sgn = np.sign(syn); fp = force[pre]; sgn = np.where(fp != 0, fp, sgn); syn = base * sgn
    per = base.sum() / n; _C.setdefault("perF", per if X == "F" else float(np.abs(np.load(M.DEMO / "brain-F.npz")["syn"]).sum()) / 138639)
    factor = 1.0 if X == "F" else _C["perF"] / per
    w = sparse.csr_matrix((syn, (post, pre)), shape=(n, n)); wc = w.tocsc()
    sends = np.sign(np.asarray(w.sum(axis=0)).ravel()).astype(int)
    touch = np.flatnonzero(isbm & (raw == ("BM_Ant" if X != "M" else "BM")))
    b = dict(X=X, n=n, w=w, wc=wc, type=typ, fly=fly, role=role, raw=raw, side=side, lineage=lineage, sign=sends, factor=factor, T=161.6277169204011 / factor, touch=touch,
             jo=np.flatnonzero(isjo), bristles=np.flatnonzero(isbm & ~np.isin(np.arange(n), touch)), outputs=np.flatnonzero(role == "output"), sensory=np.flatnonzero((role == "sensory") | (role == "sensory_other")),
             pre=pre, post=post, syn=syn)
    _C[X] = b
    return b


def engine(b):
    net = build_spiking(b["n"], b["pre"], b["post"], b["syn"])
    return Fast(net, net.synapses * net.parameters.weight * b["factor"])


def name(b, i): return f"{b['type'][i]}_{ {'left':'L','right':'R'}.get(b['side'][i],'C') }"


if __name__ == "__main__":       # loading only: how many neurons each group has (names and totals; nothing about any neuron's partners)
    for X in sys.argv[1:]:
        b = load(X); print(X, "neurons", b["n"], "weight factor", round(b["factor"], 3), "threshold in synapses", round(b["T"], 1), "touch", len(b["touch"]), "JO", len(b["jo"]), "other bristles", len(b["bristles"]), "outputs", len(b["outputs"]),
                           "| WEDa1 inhibiting", int(((b["lineage"] == "WEDa1") & (b["sign"] < 0)).sum()), "CB1231 family", int(np.char.startswith(b["fly"].astype(str), "CB1231").sum()))

"""Which of the manuscript's stored designs contain a neuron whose sign in the model is contradicted
by transmitters established by experiment in the other two data sets (list written by the session
Novel Mechanism, notes/mechanism-2026-12-10/signs.py on main). Reads stored files only."""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]
import json, collections
import numpy as np, pandas as pd

ROOT = str(_REPO) + "/"
T = ROOT + "notes/manuscript-2026-12-10/tables/"
comp = pd.read_csv(ROOT + "data/shiu-model/Completeness_783.csv")
root = comp.iloc[:, 0].astype("int64").to_numpy()
idx_of = {int(r): i for i, r in enumerate(root)}
con = pd.read_parquet(ROOT + "data/shiu-model/Connectivity_783.parquet", columns=["Presynaptic_Index", "Excitatory"])
sign = np.zeros(len(root), dtype=int)
first = con.drop_duplicates("Presynaptic_Index")
sign[first.Presynaptic_Index.to_numpy()] = np.where(first.Excitatory.to_numpy() > 0, 1, -1)
del con
flip = json.load(open(ROOT + "data/fly-runs/mechanism-2026-12-10/signs-contradicted.json"))
ann = pd.read_csv(ROOT + "data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv", sep="\t", usecols=["root_id", "super_class"])
sup = dict(zip(ann.root_id.astype("int64"), ann.super_class.astype(str)))
SENS = {"sensory", "ascending_sensory", "sensory_ascending"}
bad = {}
for t, g in flip.items():
    for i in g:
        kind = "sensory" if sup.get(int(root[i]), "") in SENS else "central"
        bad[int(i)] = (t, ("model inhibits" if sign[i] < 0 else "model excites") + ", " + kind)
print("contradicted neurons:", len(bad), collections.Counter(v[1] for v in bad.values()))

def ids(cell):
    if not isinstance(cell, str) or not cell.strip():
        return []
    return [idx_of[int(x)] for x in cell.replace(",", ";").split(";") if x.strip() and int(x) in idx_of]

def report(name, df, col, keep):
    df = df[keep(df)]
    hit = collections.Counter(); kinds = collections.Counter(); n_any = 0; n_inh = 0; n_cen = 0
    for cell in df[col]:
        m = [bad[i] for i in ids(cell) if i in bad]
        if m:
            n_any += 1
            n_inh += any(k.startswith("model inhibits") for _, k in m)
            n_cen += any(k == "model excites, central" for _, k in m)
            for t, k in m:
                hit[(t, k)] += 1
    print(f"\n{name}: {len(df)} designs; with a contradicted neuron {n_any}; with one the model makes inhibitory {n_inh}; with a central neuron the model makes excitatory {n_cen}")
    for (t, k), c in hit.most_common(12):
        print(f"   {t:14s} {k:15s} in {c}")

sv = pd.read_csv(T + "sensory_volleys.csv")
report("sensory volleys, output addresses (72)", sv, "volley_root_ids", lambda d: d.output_with_address.astype(str).str.lower().eq("yes"))
report("sensory volleys, all addresses (667)", sv, "volley_root_ids", lambda d: d.sim_only_the_target_spikes.astype(str).str.lower().isin(["yes", "true", "1"]))
ts = pd.read_csv(T + "train_sets.csv")
report("train sets (154)", ts, "set_root_ids", lambda d: d.index >= 0)
pv = pd.read_csv(T + "partner_volleys.csv")
print("\npartner statuses:", pv.status.value_counts().to_dict())
report("partner volleys with a volley", pv, "partner_root_ids", lambda d: d.partner_root_ids.notna())
ct = pd.read_csv(T + "celltype_addresses.csv")
types_bad = collections.defaultdict(set)
for i, (t, k) in bad.items():
    types_bad[t].add(k)
n = 0; nin = 0; ncen = 0; hits = collections.Counter()
for _, r in ct[ct.has_address.astype(str).str.lower().eq("yes")].iterrows():
    u = [x.split("(")[0].strip() for x in str(r.address_cell_types).split(";") if x.strip()]
    m = [x for x in u if x in types_bad]
    if m:
        n += 1
        nin += any(any(k.startswith("model inhibits") for k in types_bad[x]) for x in m)
        ncen += any("model excites, central" in types_bad[x] for x in m)
        hits.update(m)
print(f"\ncell-type addresses with has_address=yes: {ct.has_address.astype(str).str.lower().eq('yes').sum()}; with a contradicted type {n}; with one the model makes inhibitory {nin}; with a central type the model makes excitatory {ncen}; {hits.most_common(10)}")

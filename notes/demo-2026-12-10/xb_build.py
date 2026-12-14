"""Builds the three brains in one form (xb_common.py). No number about any neuron's inputs is printed here:
only how many neurons, connections and synapses each brain has, and how many sensory neurons each class has on
each side (the tables of names).

usage: python -I xb_build.py F|B|M
"""
import collections
import csv
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xb_common import DATA, OTHER, OUT, CLASSES, sensory_class

NEGATIVE = {"gaba", "glutamate"}


def save(brain, n, pre, post, syn, ids, kind, side, role, cls, raw):
    keep = pre != post
    np.savez(OUT / f"brain-{brain}.npz", n=n, pre=pre[keep].astype(np.int32), post=post[keep].astype(np.int32), syn=syn[keep].astype(np.int32))
    (OUT / f"brain-{brain}.json").write_text(json.dumps(dict(ids=ids, type=kind, side=side, role=role, sensory_class=cls, sensory_raw=raw)))
    role_count = collections.Counter(role)
    print(f"{brain}: neurons {n}; connections {int(keep.sum())}; synapses {int(np.abs(syn[keep]).sum())}; inhibiting connections {int((syn[keep] < 0).sum())}; roles {dict(role_count)}")
    table = collections.Counter((c, s) for c, s, r in zip(cls, side, role) if c and r == "sensory")
    for c in CLASSES:
        print(f"   {c:16s} left {table[(c, 'left')]:5d}  right {table[(c, 'right')]:5d}  other {sum(v for (cc, s), v in table.items() if cc == c and s not in ('left', 'right')):4d}")


def build_f():
    from fly_batch import load_wiring
    desc = json.loads((DATA / "fly-runs" / "stimuli_783.json").read_text())
    net = load_wiring(DATA / "shiu-model", "783")
    pre = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
    with open(DATA / "shiu-model" / "Completeness_783.csv") as f:
        roots = [row[0] for row in csv.reader(f)][1:]
    found = {}
    with open(DATA / "flywire-annotations" / "Supplemental_file1_neuron_annotations.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            found[row["root_id"]] = row
    n = net.count
    kind = [(found.get(r, {}).get("cell_type") or found.get(r, {}).get("hemibrain_type") or "") for r in roots]
    side = [found.get(r, {}).get("side", "") for r in roots]
    role = ["other"] * n
    raw = [""] * n
    for c in desc["channels"]:
        for i in c["neurons"]:
            role[i], raw[i] = "sensory", c["name"]
    for j in desc["outputs"]:
        role[j] = "output"
    # every other neuron the annotations call sensory (the visual ones) is marked, so that it is never taken for an interneuron
    for i, r in enumerate(roots):
        if role[i] == "other" and found.get(r, {}).get("super_class") in ("sensory",):
            role[i] = "sensory_other"
    cls = [sensory_class(x) or "" for x in raw]
    save("F", n, pre, net.targets.astype(np.int64), net.synapses.astype(np.int64), roots, kind, side, role, cls, raw)


def build_b():
    meta = feather.read_feather(OTHER / "banc" / "banc_888_meta.feather", columns=["banc_888_id", "proofread", "super_class", "cell_class", "cell_type", "fafb_cell_type",
                                                                                 "side", "region", "neurotransmitter_predicted"])
    bad = {"glia", "not_a_neuron", "trachea"}
    meta = meta[(meta["proofread"].astype(str) == "TRUE") & meta["super_class"].notna() & ~meta["super_class"].isin(bad)].drop_duplicates("banc_888_id").reset_index(drop=True)
    ids = meta["banc_888_id"].astype(str).tolist()
    index = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    edges = feather.read_feather(OTHER / "banc" / "banc_888_edgelist_simple_v3.feather", columns=["pre", "post", "count"])
    a = edges["pre"].map(index)
    b = edges["post"].map(index)
    ok = a.notna() & b.notna()
    pre, post, count = a[ok].to_numpy(dtype=np.int64), b[ok].to_numpy(dtype=np.int64), edges["count"][ok].to_numpy(dtype=np.int64)
    sign = np.where(meta["neurotransmitter_predicted"].astype(str).str.lower().isin(NEGATIVE).to_numpy(), -1, 1)
    kind = [x if isinstance(x, str) else "" for x in meta["cell_type"]]
    fafb = [x if isinstance(x, str) else "" for x in meta["fafb_cell_type"]]
    side = [x if isinstance(x, str) else "" for x in meta["side"]]
    sup = [x if isinstance(x, str) else "" for x in meta["super_class"]]
    region = [x if isinstance(x, str) else "" for x in meta["region"]]
    cclass = [x if isinstance(x, str) else "" for x in meta["cell_class"]]
    role, raw = [], []
    for i in range(n):
        if sup[i] in ("descending",) or (sup[i] == "motor" and region[i] != "ventral_nerve_cord"):
            role.append("output")
        elif sup[i] in ("sensory", "sensory_descending") and region[i] == "central_brain" and "photoreceptor" not in cclass[i]:
            role.append("sensory")
        elif sup[i] in ("sensory", "sensory_ascending", "sensory_descending"):
            role.append("sensory_other")
        else:
            role.append("other")
        raw.append(kind[i] or fafb[i] if role[-1] == "sensory" else "")
    cls = [(sensory_class(kind[i]) or sensory_class(fafb[i]) or "") if role[i] == "sensory" else "" for i in range(n)]
    kind = [kind[i] or fafb[i].replace("auto:", "") for i in range(n)]
    save("B", n, pre, post, count * sign[pre], ids, kind, side, role, cls, raw)


def build_m():
    base = OTHER / "malecns" / "v1.0" / "flat-connectome"
    ann = feather.read_feather(base / "body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "status", "superclass", "type", "flywireType", "somaSide", "rootSide"])
    ann = ann[ann["status"] == "Traced"].drop_duplicates("bodyId").reset_index(drop=True)
    nt = feather.read_feather(base / "body-neurotransmitters-male-cns-v1.0.feather", columns=["body", "consensus_nt"]).drop_duplicates("body").set_index("body")["consensus_nt"]
    ids = ann["bodyId"].astype(np.int64).tolist()
    index = pd.Series(np.arange(len(ids)), index=ids)
    n = len(ids)
    edges = feather.read_feather(base / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather", columns=["body_pre", "body_post", "weight"])
    a = edges["body_pre"].map(index)
    b = edges["body_post"].map(index)
    ok = a.notna() & b.notna()
    pre, post, count = a[ok].to_numpy(dtype=np.int64), b[ok].to_numpy(dtype=np.int64), edges["weight"][ok].to_numpy(dtype=np.int64)
    mine = nt.reindex(ids).astype(str).str.lower()
    sign = np.where(mine.isin(NEGATIVE).to_numpy(), -1, 1)
    sup = [x if isinstance(x, str) else "" for x in ann["superclass"]]
    own = [x if isinstance(x, str) else "" for x in ann["type"]]
    fw = [x if isinstance(x, str) else "" for x in ann["flywireType"]]
    names = {"L": "left", "R": "right", "M": "center"}
    soma = [names.get(x, "") for x in ann["somaSide"]]
    root = [names.get(x, "") for x in ann["rootSide"]]
    role, raw, side = [], [], []
    for i in range(n):
        if sup[i] in ("descending_neuron", "cb_motor"):
            role.append("output")
        elif sup[i] == "cb_sensory":
            role.append("sensory")
        elif "sensory" in sup[i]:
            role.append("sensory_other")
        else:
            role.append("other")
        raw.append(own[i] or fw[i] if role[-1] == "sensory" else "")
        side.append((root[i] or soma[i]) if "sensory" in role[-1] else (soma[i] or root[i]))
    cls = [(sensory_class(own[i]) or sensory_class(fw[i]) or "") if role[i] == "sensory" else "" for i in range(n)]
    kind = [own[i] or fw[i] for i in range(n)]
    save("M", n, pre, post, count * sign[pre], [str(x) for x in ids], kind, side, role, cls, raw)
    # the male table's own type and its FlyWire type, kept for matching outputs
    (OUT / "brain-M-flywire-type.json").write_text(json.dumps(fw))


if __name__ == "__main__":
    dict(F=build_f, B=build_b, M=build_m)[sys.argv[1]]()

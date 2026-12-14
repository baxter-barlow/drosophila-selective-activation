"""Signs by experiment. The model gives every neuron the sign of its PREDICTED transmitter. The tables of the other two brains
carry transmitters established by experiment (BANC: neurotransmitter_verified; male CNS: ground_truth). Matched by cell type
name only; no connection of B or M is read. Writes the list of FlyWire neurons whose sign in the model is contradicted."""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import collections, json
import numpy as np, pandas as pd, pyarrow.feather as f
import mech_common as M
S={"acetylcholine":1,"gaba":-1,"glutamate":-1}
O=str(_REPO / "data/other-connectomes") + "/"
def one(vals):
    v=[S[x] for s in vals for x in [str(s).split(",")[0].strip().lower()] if x in S]
    return (v[0] if len(set(v))==1 else 0) if v else None
B=f.read_table(O+"banc/banc_888_meta.feather",columns=["fafb_cell_type","neurotransmitter_verified","neurotransmitter_predicted","hemilineage"]).to_pandas()
B["t"]=B.fafb_cell_type.astype(str).str.replace("auto:","",regex=False)
ver={t:one(g.neurotransmitter_verified.dropna()) for t,g in B[B.neurotransmitter_verified.notna()].groupby("t")}
P="malecns/v1.0/flat-connectome/"
a=f.read_table(O+P+"body-annotations-male-cns-v1.0-minconf-0.5.feather",columns=["bodyId","flywireType","trumanHl","itoleeHl"]).to_pandas(); n=f.read_table(O+P+"body-neurotransmitters-male-cns-v1.0.feather",columns=["body","ground_truth","celltype_predicted_nt","consensus_nt"]).to_pandas()
m=a.merge(n,left_on="bodyId",right_on="body"); m=m[m.flywireType.notna()]; g2={t:one(g.ground_truth.dropna()) for t,g in m[m.ground_truth.notna()].groupby("flywireType")}
cons={t:one(g.consensus_nt.dropna()) for t,g in m.groupby("flywireType")}; predB={t:one(g.neurotransmitter_predicted.dropna()) for t,g in B.groupby("t")}
if __name__=="__main__":
    b=M.brain(); sg=M.sign(); ty=b["type"]; w=b["w"]; size=np.asarray(abs(w).sum(axis=0)).ravel(); out=b["outputs"]; onout=np.asarray(abs(w[out]).sum(axis=0)).ravel()
    flip=collections.defaultdict(list); known=0; disagree=0
    for i in np.flatnonzero(sg!=0):
        t=str(ty[i]); e=[x for x in (ver.get(t),g2.get(t)) if x in(1,-1)]
        if not e: continue
        known+=1
        if len(set(e))>1: disagree+=1; continue
        if e[0]!=sg[i]: flip[t].append(int(i))
    N=sum(map(len,flip.values())); print(f"neurons that send: {(sg!=0).sum()}; with a transmitter by experiment (either table, by type): {known}; the two tables disagree: {disagree}; contradicted signs: {N} neurons in {len(flip)} types")
    print("the contradicted types with most synapses in the model:")
    for t,g in sorted(flip.items(),key=lambda kv:-size[kv[1]].sum())[:26]: print(f"  {t:16s} {len(g):3d} neurons; model {'inhibits' if sg[g[0]]<0 else 'excites'}, by experiment the other; synapses {size[g].sum():.0f}, onto outputs {onout[g].sum():.0f}; {b['superclass'][g[0]]}, {b['nt'][g[0]]}; BANC {ver.get(t)}, male {g2.get(t)}")
    json.dump({t:g for t,g in flip.items()},open(M.OUT/"signs-contradicted.json","w"))
    inh_out=-np.asarray(w[out].minimum(0).sum(axis=0)).ravel(); bad=np.concatenate([g for t,g in flip.items()]).astype(int)
    print(f"share of all inhibition onto the 1,409 outputs that comes from neurons that excite by experiment: {inh_out[bad].sum()/inh_out.sum():.3f}")
    print("\nthe gates' evidence (FlyWire predicted; BANC verified / predicted; male ground truth / consensus; lineage):")
    for t in ("CB1231a","CB1231b","CB1231c","CB0442","CB0443","CB0496","CB3905","CB0104","CB0010","CB3876","CB0307","SAD014","CB0435","CB3320","CB0989","CB2440","AN_multi_28","AN_GNG_109","DNg98"):
        bt="CB1231" if t.startswith("CB1231") else t; h=sorted(set(m[m.flywireType==t].trumanHl.dropna())); i=np.flatnonzero(ty==t)
        print(f"  {t:12s} {collections.Counter(str(x)[:5] for x in b['nt'][i]).most_common(2)}; BANC {ver.get(bt)} / {predB.get(bt)}; male {g2.get(t)} / {cons.get(t)}; lineage {h}")

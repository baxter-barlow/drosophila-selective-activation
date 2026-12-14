"""Are the two cells that the referee silenced ('fam2': the two of the family that bring most inhibition to the outputs under touch) the two that HEAR TOUCH MOST, a rule that looks at
the wiring only? And what do they contact? In each of the three brains."""
import json, numpy as np, rooms as R, brains, mech_common as M
from percept import fed
for X in "FMB":
    b=R.load(X); E=R.engine(b); w=b["w"]; fam=np.flatnonzero(np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0)); t=np.asarray(w[fam][:,b["touch"]].sum(axis=1)).ravel(); r=np.mean([E.run(5000,R.chance(b["touch"],5000,150,np.random.default_rng([800,s]))) for s in range(12)],0)*2
    a,_=fed(b); J=np.flatnonzero(a&np.isin(np.arange(b["n"]),b["outputs"])&(r==0)); d=-np.asarray(w[J][:,fam].sum(axis=0)).ravel()*r[fam]; ids=json.load(open(M.DEMO/f"brain-{X}.json"))["ids"]; H,S=np.argsort(-t,kind="stable"),np.argsort(-d,kind="stable"); ref=json.load(open(M.OUT/"referee-3"/f"measure-{X}-touch.json"))["mutes"]["fam2"]
    W=-w.minimum(0).tocsc(); sec=np.flatnonzero(a); on=lambda i,g: int(W[g][:,[i]].sum()); tot=lambda i: int(W[:,[i]].sum()); print(f"{X}: of the family's {len(fam)} cells the two with most touch synapses: {[(brains.name(b,fam[k]),ids[fam[k]],int(t[k]),round(float(r[fam[k]]),1)) for k in H[:2]]}; the next {[(brains.name(b,fam[k]),int(t[k])) for k in H[2:4]]}")
    print(f"   the referee silenced {ref}; by their rule, computed here: {[(brains.name(b,fam[k]),ids[fam[k]]) for k in S[:2]]}; the same two cells: {set(H[:2])==set(S[:2])}; the two get {t[H[:2]].sum()/t.sum():.2f} of the family's touch synapses")
    for k in H[:2]: i=fam[k]; print(f"      {ids[i]}: of {tot(i)} inhibiting synapses {on(i,sec)} on the {len(sec)} neurons that the organ feeds, {on(i,b['jo'])} on the organ's axons")
    rest=[fam[k] for k in H[2:]]; print(f"      the other {len(rest)}: of {sum(map(tot,rest))}, {sum(on(i,sec) for i in rest)} and {sum(on(i,b['jo']) for i in rest)}")

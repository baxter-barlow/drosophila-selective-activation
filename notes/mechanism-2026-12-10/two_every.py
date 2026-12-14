"""What no simulation can show: with the TWO cells firing (regular trains at 100 a second, nothing else in the brain firing), which outputs can NO pattern of the senses set off directly any more, whatever it is? A pattern is any spikes of any of the head's sensory neurons, each neuron's
spikes 66 steps or more apart (150 a second at most): infinitely many. 'Directly': as the first neuron to fire, before anything that the pattern wakes. Each output named is proved in exact fractions (exact_gate.prove: the solver only proposes, whole numbers check).
Weights: those at which each brain is stable (rooms.WEIGHT). Controls: forty pairs of other inhibitors, matched to the two in side and in inhibition onto the outputs. usage: python two_every.py F|M|B [processes]"""
import sys, json, numpy as np
from multiprocessing import Pool
import brains, rooms as R
X=sys.argv[1]; R.load(X)                                  # sets the stable weight in the one table that gate_test reads
import gate_test as G, exact_gate as E, mech_common as M
b=G.b; w=b["w"]; C=G.CARR; s_=lambda j,S: float(w[j][:,S].maximum(0).sum()); NAMED=("DNg29","DNg24","DNp01","DNp73","DNpe017","DNp12","DNp02","DNg106","DNge130")
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else 8; full=np.full(len(G.ROWS),b["T"]); G.ROOM["rest"]=(full,full,np.empty(0,int)); fam=np.flatnonzero(np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0)); two=fam[np.argsort(-np.asarray(w[fam][:,b["touch"]].sum(axis=1)).ravel(),kind="stable")[:2]]
    with Pool(n) as p: L0={j:v for _,j,v in p.map(G.lead,[("rest",int(j)) for j in b["outputs"]],chunksize=16)}
    can=[j for j,v in L0.items() if v>1]; ear=[j for j in can if s_(j,b["jo"])>=0.5*s_(j,C)]; oth=[j for j in can if j not in set(ear)]
    out=-np.asarray(b["wc"][b["outputs"]].minimum(0).sum(axis=0)).ravel(); inh=np.flatnonzero((b["sign"]<0)&(b["role"]=="other")&~np.isin(np.arange(b["n"]),fam)); rng=np.random.default_rng(33)
    ctl=[np.array([rng.choice(c[np.argsort(np.abs(out[c]-out[k]))[:50]]) for k in two for c in [inh[b["side"][inh]==b["side"][k]]]]) for _ in range(40)]
    G.ROOM["two"]=G.rooms(two,100)
    for q,g in enumerate(ctl): G.ROOM[f"c{q}"]=G.rooms(np.unique(g),100)
    with Pool(n) as p:
        L1={j:v for _,j,v in p.map(G.lead,[("two",j) for j in can],chunksize=8)}; q0,_=G.train(100); J=[(f"c{q}",j) for q,g in enumerate(ctl) for j in can if q0*-float(w[j][:,np.unique(g)].minimum(0).sum())>=(L0[j]-1)*b["T"]]; c=np.zeros((40,2),int); A_=set(ear)
        for tag,j,v in p.map(G.lead,J,chunksize=8): c[int(tag[1:]),0 if j in A_ else 1]+=v<=1
    le=[j for j in ear if L1[j]<=1]; lo=[j for j in oth if L1[j]<=1]; pr={j:E.prove(j,two,100) for j in le+lo}; nm=lambda j: brains.name(b,j)
    print(f"{X} (weight {b['factor']}, threshold {b['T']:.0f} synapses): outputs that some pattern can set off directly {len(can)}, {len(ear)} of them fed mostly by the ear. With the two cells {[nm(i) for i in two]} firing: {len(le)} of those {len(ear)}, and {len(lo)} of the other {len(oth)}, by NO pattern; proved in exact fractions {sum(v[0] for v in pr.values())} of {len(pr)}")
    print("   proved:",", ".join(f"{nm(j)} {L0[j]:.2f} -> {L1[j]:.2f}" for j in sorted(pr,key=lambda j:L1[j]))); print(f"   matched pairs of other inhibitors: {c[:,0].mean():.1f} of the ear's on average, {c[:,0].max()} at most; as many as the two or more in {int((c[:,0]>=len(le)).sum())} of 40")
    t=b["type"].astype(str); print("   the named types, how far ahead of every other neuron the best pattern can bring them (above 1: it can fire them first), at rest and with the two:",[(nm(j),round(L0[j],2),round(L1.get(j,float('nan')),2)) for j in b["outputs"].tolist() if t[j] in NAMED and L0[j]>1]); json.dump(dict(can=len(can),ear=len(ear),lost_ear=[nm(j) for j in le],lost_other=[nm(j) for j in lo],proved=int(sum(v[0] for v in pr.values())),control=c.tolist()),open(M.OUT/f"two-every-{X}.json","w"))

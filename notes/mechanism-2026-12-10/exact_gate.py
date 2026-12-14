"""Proof, in exact fractions, of the statements 'for every stimulus' (TG7): with the gate neurons G firing regular trains 110 steps
apart and nothing else in the brain firing, output j cannot be the first neuron to fire, whatever the sensory neurons do with
spikes 66 steps or more apart.

For ANY numbers lam_k >= 0 and any activity 0 <= y <= P:   c_j.y <= sum_k lam_k (c_k.y) + P sum_i max(0, c_ji - sum_k lam_k c_ki).
While no other neuron k has fired, c_k.y <= T + p w_k (its room at the most, p the peak of the gate's train), and j fires only if
c_j.y > T + q w_j (its room at the least, q the trough). So if     sum_k lam_k (T + p w_k) + P sum_i max(0, .) <= T + q w_j
j does not fire before some k does. The solver only proposes lam; the check below is whole numbers and fractions, with T, P, p
rounded up and q rounded down by one part in a million, against the claim."""
import json, sys
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
import gate_test as G, brains, mech_common as M
b=G.b; w=b["w"]; X=b["X"]
def up(x): return Fr(int(np.ceil(x*10**9*(1+1e-6))),10**9)
def dn(x): return Fr(int(np.floor(x*10**9*(1-1e-6))),10**9)
def prove(j,gate,gap=110):
    q,p=G.train(gap); lo,hi,drop=G.rooms(gate,gap); J=G.PLACE[j]; A=G.A; r=A.getrow(J); ex=r.indices[r.data>0]
    could=np.asarray(G.AC[:,ex].maximum(0).sum(axis=1)).ravel()*G.P; could[J]=0; could[drop]=0; k=np.flatnonzero(could>hi)
    sh=G.NEG[np.unique(G.AN[k].indices)] if len(G.NEG) and len(k) else np.empty(0,int); cols=np.union1d(ex,sh); a=G.AC[:,cols].tocsr(); g=np.asarray(a.getrow(J).todense()).ravel()
    lam={}
    if len(k):
        s=linprog(-g,A_ub=a[k],b_ub=hi[k],bounds=(0,G.P),method="highs"); m=np.maximum(-s.ineqlin.marginals,0); lam={int(k[z]):Fr(float(m[z])).limit_denominator(10**6) for z in np.flatnonzero(m>1e-9)}
    inh=lambda row:int(round(-float(w[G.ROWS[row]][:,gate].minimum(0).sum())))
    T=Fr(0)
    Tu,Td=up(b["T"]),dn(b["T"]); left=sum((l*(Tu+up(p)*inh(z)) for z,l in lam.items()),Fr(0)); res={int(i):Fr(int(round(v))) for i,v in zip(r.indices,r.data)}
    for z,l in lam.items():
        o=A.getrow(z)
        for i,v in zip(o.indices,o.data): res[int(i)]=res.get(int(i),Fr(0))-l*int(round(v))
    left+=up(G.P)*sum((v for v in res.values() if v>0),Fr(0)); right=Td+dn(q)*inh(J)
    return bool(left<=right),float(left/right),[(brains.name(b,G.ROWS[z]),round(float(l),3)) for z,l in sorted(lam.items(),key=lambda t:-t[1])]
if __name__=="__main__":
    d=np.mean([G.drive(s) for s in G.SEEDS],0); hot=np.flatnonzero((b["lineage"]=="WEDa1")&(b["sign"]<0)&(d>=5)); C=np.flatnonzero(b["role"]=="sensory")
    G.ROOM["rest"]=(np.full(len(G.ROWS),b["T"]),np.full(len(G.ROWS),b["T"]),np.empty(0,int)); G.ROOM["gate"]=G.rooms(hot,110); s_=lambda j,S:float(w[j][:,S].maximum(0).sum())
    can=[int(j) for j in b["outputs"] if s_(j,C)*G.P>b["T"] and G.lead(("rest",int(j)))[2]>1]; lost=[j for j in can if G.lead(("gate",j))[2]<=1]; n=0
    for j in lost:
        ok,v,l=prove(j,hot); n+=ok; print(f"   {brains.name(b,j):10s} {'proved' if ok else 'NOT proved'}: at most {v:.4f} of its room; rest lead {G.lead(('rest',j))[2]:.3f}; neurons that go before it: {l[:6]}")
    print(f"{X}: gate of {len(hot)} neurons {[brains.name(b,i) for i in hot]}; outputs lost for every stimulus {len(lost)}, proved in exact fractions {n}")
    json.dump([brains.name(b,j) for j in lost],open(M.OUT/f"exact-gate-{X}.json","w"))

"""SB4 (marks-sense.md): could trial and error have found what the two cells close? For each output that two_every.py proves closed: 100,000 patterns by lot against the one that the programme designs. usage: python need_method.py F|M|B [processes]"""
import sys, json, numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
import brains, rooms as R
X=sys.argv[1]; R.load(X)
import gate_test as G, mech_common as M
from fast import Fast
from tln.spiking import build_spiking
b=G.b; w=b["w"]; T=b["T"]; P=G.P; N_=100_000; BATCH=2000; AREA=317.4803697106754; E=None
fam=np.flatnonzero(np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0)); TWO=fam[np.argsort(-np.asarray(w[fam][:,b["touch"]].sum(axis=1)).ravel(),kind="stable")[:2]]; FULL=np.full(len(G.ROWS),T); G.ROOM["rest"]=(FULL,FULL,np.empty(0,int)); G.ROOM["two"]=G.rooms(TWO,100)
def design(j):
    """the programme's own pattern at rest: which of the head's sensory neurons, how strongly"""
    J=G.PLACE[j]; r=G.A.getrow(J); ex=r.indices[r.data>0]; could=np.asarray(G.AC[:,ex].maximum(0).sum(axis=1)).ravel()*P; could[J]=0; k=np.flatnonzero(could>T); sh=G.NEG[np.unique(G.AN[k].indices)] if len(G.NEG) and len(k) else np.empty(0,int); cols=np.union1d(ex,sh); a=G.AC[:,cols].tocsr(); g=np.asarray(a.getrow(J).todense()).ravel()
    s=linprog(-g,A_ub=a[k],b_ub=FULL[k],bounds=(0,P),method="highs") if len(k) else None; y=s.x if s is not None else np.full(len(cols),P); return ex,cols,k,y
def trial(a):
    j,kind=a; ex,cols,k,_=design(j); c=ex if kind=="exciting" else cols; J=G.PLACE[j]; sub=G.AC[:,c].tocsr(); cj=np.asarray(sub.getrow(J).todense()).ravel(); Ak=sub[np.setdiff1d(k,[J])]; rng=np.random.default_rng([55,int(j),0 if kind=="exciting" else 1]); hit=0; best=0.0
    for _ in range(N_//BATCH):
        m=rng.integers(1,len(c)+1,BATCH); Y=rng.exponential(1.0,(len(c),BATCH))*(rng.random((len(c),BATCH)).argsort(0)<m); Y*=P/np.maximum(Y.max(0),1e-12); rj=cj@Y; ro=(Ak@Y).max(0) if Ak.shape[0] else np.zeros(BATCH); ok=rj>=T; hit+=int((ok&(rj>=ro)).sum()); l=np.where(ok,rj/np.maximum(ro,1e-9),0); best=max(best,float(l.max()))
    return int(j),kind,hit,best
def play(a):
    """the designed pattern in the whole brain, its strength rising slowly from 0.8 to 1.15 of what the output needs: who fires first (no sensory neuron, not the two cells)? alone, and with the two cells firing"""
    global E
    j,two,s=a
    if E is None: n=build_spiking(b["n"],b["pre"],b["post"],b["syn"]); E=Fast(n,n.synapses*n.parameters.weight*b["factor"])
    _,cols,_,y=design(j); S=G.CARR[cols]; on=y>1e-6; S,y=S[on],y[on]; need=T/float(np.asarray(w[j][:,S].todense()).ravel()@y); rng=np.random.default_rng([56,int(j),s]); ST=10000; K=[]
    for i,v in zip(S,y):                                  # a train whose rate rises with the ramp, its phase by lot
        rate=lambda t: v*need/AREA*(0.8+0.35*t/ST); t=rng.random()/rate(0)
        while t<ST: K.append((int(t),int(i))); t+=max(1/rate(t),23)
    K=np.array(K)
    if two:
        for i in TWO: t=np.arange(int(rng.integers(0,100)),ST,100); K=np.concatenate([K,np.stack([t,np.full(len(t),int(i))],1)])
    _,sp=E.run(ST,K,record=True); q=sp[~np.isin(sp[:,1],np.concatenate([b["sensory"],TWO]))]; return int(j),two,(int(q[0,1]) if len(q) else -1),bool((q[:,1]==j).any())
if __name__=="__main__":
    n=int(sys.argv[2]) if len(sys.argv)>2 else 10; C=G.CARR; s_=lambda j,S: float(w[j][:,S].maximum(0).sum()); ear=[int(j) for j in b["outputs"] if s_(j,b["jo"])>=.5*s_(j,C) and s_(j,C)*P>T]; nm=lambda j: brains.name(b,j)
    with Pool(n) as p:
        L0={j:v for _,j,v in p.map(G.lead,[("rest",j) for j in ear],chunksize=4)}; L1={j:v for _,j,v in p.map(G.lead,[("two",j) for j in ear if L0[j]>1],chunksize=4)}; closed=[j for j in L1 if L1[j]<=1]
        Z=p.map(trial,[(j,k) for j in closed for k in ("exciting","all the programme may use")],chunksize=1); H={(j,k):(h,m) for j,k,h,m in Z}; Q=p.map(play,[(j,t,s) for j in closed for t in (0,1) for s in range(10)],chunksize=2)
    none=0; print(f"{X}: {len(closed)} outputs of the ear closed by the two cells. Lead: how far ahead of every other neuron a pattern brings the output; above 1 it fires first")
    for j in closed:
        h,m=H[j,"exciting"]; h2,m2=H[j,"all the programme may use"]; none+=h==0; f=lambda t: sum(a==j for i,tt,a,_ in Q if i==j and tt==t); print(f"   {nm(j):11s} designed pattern: lead {L0[j]:.2f} at rest, {L1[j]:.2f} with the two; in the simulated brain the first to fire in {f(0)} of 10 at rest, {f(1)} of 10 with the two | by lot, 100,000: {h} succeed (best lead {m:.2f}); 100,000 over all the receptors the programme may use: {h2} (best {m2:.2f})")
    print(f"   not one success by lot: {none} of {len(closed)}"); json.dump(dict(closed=[nm(j) for j in closed],hits=[H[j,"exciting"][0] for j in closed],none=none),open(M.OUT/f"need-{X}.json","w"))

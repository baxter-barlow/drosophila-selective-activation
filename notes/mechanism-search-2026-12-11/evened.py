"""The other two brains with every cell's input evened to FlyWire's: names 'M2' and 'B2'.

Why: the data sets recovered different shares of the synapses, and differently from cell to cell (complete.py: the middle central neuron has 1.9 times its FlyWire namesake's input in the male and 0.55 times in BANC, the tenth and the ninetieth percentile lie a factor of three to five apart), so one weight for a whole brain makes some
pathways too strong and others too weak.
Rule: the synapses that neuron j receives are multiplied by one factor, (what its FlyWire type receives, mean over its cells) / (what j receives), both counted over partners that have a FlyWire type present in both data sets (a descending or ascending neuron's synapses in the nerve cord do not count, since FlyWire has no nerve cord). Who its partners are and
in what proportion stays the brain's own. A neuron without a FlyWire type, or with fewer than LEAST such synapses, gets the middle factor of its brain. Factors are kept within LIMIT. The weight of a synapse is then FlyWire's (1.0).
Nothing of any run, and of no brake, enters the rule."""
import numpy as np, collections, sys
from scipy import sparse
import inputs as I
LEAST,LIMIT=20,(0.1,10.0); _E={}
def even(X):
    """factor of every neuron of X"""
    if X in _E: return _E[X]
    F=I.load("F"); b=I.load(X); tF=F["type"].astype(str); known={t for t in b["of_type"] if t not in("","nan","?")}; inF=np.isin(tF,list(known)); f=np.asarray(abs(F["w"])[:,np.flatnonzero(inF)].sum(1)).ravel(); m=collections.defaultdict(list); [m[t].append(v) for t,v in zip(tF,f)]; m={t:float(np.mean(v)) for t,v in m.items()}
    S=set(tF.tolist()); mapped=np.zeros(b["n"],bool); want=np.zeros(b["n"]); n=np.zeros(b["n"])
    for t,i in b["of_type"].items():
        if t in S and t not in("","nan","?"): mapped[i]=True; want[i]+=m[t]; n[i]+=1
    want=np.where(n>0,want/np.maximum(n,1),0); have=np.asarray(abs(b["w"])[:,np.flatnonzero(mapped)].sum(1)).ravel(); ok=mapped&(have>=LEAST)&(want>=LEAST); g=np.ones(b["n"]); g[ok]=want[ok]/have[ok]; mid=float(np.median(g[ok])); g[~ok]=mid; _E[X]=np.clip(g,*LIMIT),ok,mid; return _E[X]
def load(Y):
    """brain 'M2' or 'B2': the table of M or B with evened inputs"""
    X=Y[0]; b=dict(I.load(X)); g,ok,mid=even(X); d=sparse.diags(g); b["w"]=(d@b["w"]).tocsr(); b["wc"]=b["w"].tocsc(); b["syn"]=b["syn"]*g[b["post"]]; b["factor"]=1.0; b["T"]=161.6277169204011; b["X"]=Y; I._B.pop(X,None); return b
if __name__=="__main__":
    for X in "MB":
        g,ok,mid=even(X); b=I.load(X); s=b["super"]; print(X,f"neurons with a factor of their own {ok.sum()} of {b['n']}, middle factor {mid:.2f}; by class (10th, 25th, middle, 75th, 90th):"); [print(f"   {c:20s} {(ok&(s==c)).sum():6d} {np.percentile(g[ok&(s==c)],[10,25,50,75,90]).round(2)}") for c,_ in collections.Counter(s[ok]).most_common(9)]; print("   factors at a limit",int(((g<=LIMIT[0])|(g>=LIMIT[1])).sum()))

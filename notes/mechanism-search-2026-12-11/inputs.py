"""The inputs of the search, under the same names in all three brains: every labelled class of the head's sensory neurons, every type of visual projection neuron, every type of ascending neuron.

Everything that enters the central brain comes through one of these three doors. Sensory classes carry the label of the brain's own table (the male's 'BM' is the face bristles that FlyWire splits in seven). The other two doors
are defined by FlyWire's classes and looked up by FlyWire type name in the other two brains.

load(X)     the brain as the touch-and-hearing work runs it (signs corrected, stable weight), with `names`: for every neuron the set of FlyWire types it answers to
inputs(X)   {name: neurons}, with the door in front: s: (sensory), v: (visual projection), a: (ascending)
"""
import sys, csv, json, re, collections
from pathlib import Path
import numpy as np
OLD=Path(__file__).resolve().parents[1]/"mechanism-2026-12-10"; sys.path.insert(0,str(OLD))
import mech_common as M, rooms as R                                     # noqa: E402  (the brains, the weights, the compiled loop)
OUT=M.RUNS/"mechanism-search-2026-12-11"; _B={}; _K={}
MIN={"s":2,"v":2,"a":1}

def classes():
    """FlyWire's super class of every type (the commonest over its neurons)"""
    if not _K:
        c=collections.defaultdict(collections.Counter)
        for r in csv.DictReader(open(M.MAIN/"data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv"),delimiter="\t"): c[r["cell_type"] or r["hemibrain_type"]][r["super_class"]]+=1
        _K.update({t:v.most_common(1)[0][0] for t,v in c.items() if t})
    return _K

def parts(s): return [p.strip() for p in re.split(r"[,;/]",s) if p.strip()]

def load(X):
    if X not in _B and X.endswith("2"):                                # the same brain with every cell's input evened to FlyWire's (evened.py)
        import evened; _B[X]=evened.load(X)
    if X not in _B and "@" in X:                                       # a brain at another weight, such as 'M@0.527' (weigh.py's rule)
        Y,f=X.split("@"); b=dict(load(Y) if not Y.endswith("v") else voted(Y[:-1])); b["factor"]=float(f); b["T"]=161.6277169204011/float(f); b["X"]=X; _B.pop(Y,None); _B[X]=b
    if X not in _B:
        b=R.load(X); k=classes(); b["fly"]=b["fly"].astype(str); f=b["fly"]; u,ix=np.unique(f,return_inverse=True); sc=[collections.Counter(k.get(p,"") for p in parts(t)).most_common(1)[0][0] if parts(t) else "" for t in u]
        b["super"]=np.array(sc)[ix]; by=collections.defaultdict(list)
        for q,t in enumerate(u):
            for p in parts(t): by[p].append(q)
        b["of_type"]={p:np.flatnonzero(np.isin(ix,q)) for p,q in by.items()}; b["driven"]=np.isin(np.arange(b["n"]),b["sensory"]); _B[X]=b
    return _B[X]

def voted(Y):
    """brain Y with the sign of every central neuron set to the vote of the three data sets (votes.json, votes.py), where its FlyWire type has one; sensory neurons stay as they are"""
    b=dict(load(Y)); v=json.load(open(Path(__file__).resolve().parent/"votes.json")); want=np.zeros(b["n"],int)
    for t,i in b["of_type"].items():
        if t in v: want[i]+=v[t]
    f=np.where((want*b["sign"]<0)&~b["driven"],-1.0,1.0); from scipy import sparse; b["w"]=(b["w"]@sparse.diags(f)).tocsr(); b["wc"]=b["w"].tocsc(); b["syn"]=b["syn"]*f[b["pre"]]; b["sign"]=(b["sign"]*f).astype(int); b["flipped"]=int((f<0).sum()); _B.pop(Y,None); return b

_I={}
def inputs(X):
    if X not in _I: _I[X]=_inputs(X)
    return _I[X]

def _inputs(X):
    b=load(X); raw=b["raw"].astype(str); s=b["role"]=="sensory"; k=classes(); out={}
    for t,n in sorted(collections.Counter(raw[s]).items()):
        if t and t!="nan" and n>=MIN["s"]: out["s:"+t]=np.flatnonzero(s&(raw==t))
    for t,i in sorted(b["of_type"].items()):
        d={"visual_projection":"v","ascending":"a","sensory_ascending":"a"}.get(k.get(t,""))
        if d and len(i:=i[~s[i]])>=MIN[d]: out[f"{d}:{t}"]=i
    return out

if __name__=="__main__":
    I={X:inputs(X) for X in "FMB"}
    for X in "FMB": print(X,{d:sum(n.startswith(d) for n in I[X]) for d in "sva"},"neurons",{d:sum(len(v) for n,v in I[X].items() if n.startswith(d)) for d in "sva"})
    print("inputs of the same name in all three:",{d:len([n for n in I["F"] if n.startswith(d) and n in I["M"] and n in I["B"]]) for d in "sva"})

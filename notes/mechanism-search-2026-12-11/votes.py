"""Do the three data sets agree on who excites and who inhibits? The sign of each FlyWire type in each brain (commonest over its cells, as the models use it), and how much of a brain's output comes from cells whose sign goes against the other two. No run."""
import collections, numpy as np, inputs as I
S={}; N={}; W={}
for X in "FMB":
    b=I.load(X); out=np.asarray(abs(b["w"]).sum(0)).ravel(); s={}; tys=b["type"].astype(str)
    it=((t,np.flatnonzero(tys==t)) for t in set(tys)) if X=="F" else b["of_type"].items()
    for t,i in it:
        if t in("","nan","?") or not len(i): continue
        c=collections.Counter(b["sign"][i].tolist()); c.pop(0,None)
        if c: s[t]=(c.most_common(1)[0][0],float(out[i].sum()),len(i),bool(b["driven"][i].all()))
    S[X]=s; N[X]=b["n"]; W[X]=out.sum()
T=[t for t in S["F"] if t in S["M"] and t in S["B"]]; print("types with a sign in all three:",len(T)); 
for X in "FMB":
    o=[Y for Y in "FMB" if Y!=X]; bad=[t for t in T if S[o[0]][t][0]==S[o[1]][t][0]!=S[X][t][0]]; print(f"{X}: alone against the other two in {len(bad)} types, {sum(S[X][t][2] for t in bad)} cells, {sum(S[X][t][1] for t in bad)/W[X]:.3f} of the brain's synapses; inhibiting by the vote but exciting here {sum(S[X][t][1] for t in bad if S[X][t][0]>0)/W[X]:.3f}; largest: {[(t,'excites here' if S[X][t][0]>0 else 'inhibits here',int(S[X][t][1])) for t in sorted(bad,key=lambda t:-S[X][t][1])[:14]]}")
    # the vote itself: the sign that at least two of the three data sets give a type
import json
V={t:(1 if S["F"][t][0]+S["M"][t][0]+S["B"][t][0]>0 else -1) for t in T}; json.dump(V,open("votes.json","w")); print("votes written:",len(V),"types, exciting",sum(v>0 for v in V.values()))

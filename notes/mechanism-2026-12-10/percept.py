"""Does touch on the antenna block the COMMANDS that hearing gives and leave the brain's own copy of the sound alone? For every neuron that Johnston's
organ feeds directly (rooms.py's rule: half of its exciting sensory synapses or more from JO, and enough of them to lift it at 150 a second), the
number rho of rooms.py under touch alone, for outputs (descending and motor) and for the other neurons (the brain's own second stage of hearing)."""
import sys, numpy as np, rooms as R
from scipy import stats
def fed(b):
    S=np.flatnonzero(b["role"]=="sensory"); p=b["w"].maximum(0).tocsc(); jo=np.asarray(p[:,b["jo"]].sum(axis=1)).ravel(); al=np.asarray(p[:,S].sum(axis=1)).ravel(); sens=np.isin(np.arange(b["n"]),b["sensory"])
    return (jo*4.897>b["T"])&(jo>=.5*al)&~sens,jo
if __name__=="__main__":
    for X in sys.argv[1:]:
        b=R.load(X); E=R.engine(b); a,jo=fed(b); out=np.isin(np.arange(b["n"]),b["outputs"]); fam=np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0); lin=(b["lineage"]=="WEDa1")&(b["sign"]<0); inh=b["sign"]<0; w=b["w"]
        print(f"{X}: neurons fed by Johnston's organ: {a.sum()}, of them outputs {(a&out).sum()}, others {(a&~out).sum()} ({(a&~out&inh).sum()} inhibit, {(a&~out&lin).sum()} of WEDa1)")
        G={"outputs":a&out,"others that excite":a&~out&(b["sign"]>0),"others that inhibit, not WEDa1":a&~out&inh&~lin,"WEDa1 itself":a&lin}
        for hz in (100,150):
            r=R.rates(b,E,hz); rho=R.factor(b,r,np.arange(b["n"]))
            for g,m in G.items():
                q=m&(r<0.5); v=rho[q]; arr=-np.asarray(w[np.flatnonzero(q)][:,np.flatnonzero(inh)]@(r[inh]*R.AREA)).ravel()/b["T"]; f=-np.asarray(w[np.flatnonzero(q)][:,np.flatnonzero(fam)]@(r[fam]*R.AREA)).ravel()/b["T"]
                print(f"   touch {hz}/s, {g:31s}: {q.sum():3d} of {m.sum():3d} silent; factor quartiles {np.percentile(v,[10,25,50,75,90]).round(2)}; a tenth or more harder {np.mean(v>=1.1):.2f}, a quarter or more {np.mean(v>=1.25):.2f}; inhibition arriving {arr.mean():.2f} thresholds, from the family {f.mean():.2f}")
            x,y=rho[G['outputs']&(r<.5)],rho[G['others that excite']&(r<.5)]; print(f"      outputs against the others that excite: the output stands higher in {stats.mannwhitneyu(x,y)[0]/len(x)/len(y):.2f} of pairs, p = {stats.mannwhitneyu(x,y)[1]:.1e}")
        # the wiring: where the family's synapses go, by how much touch each of its neurons hears
        F=np.flatnonzero(fam); t=np.asarray(w[F][:,b["touch"]].sum(axis=1)).ravel(); W=-w.tocsc()[:,F].tocsr(); col=lambda m: np.asarray(W[np.flatnonzero(m)].sum(axis=0)).ravel(); jm=np.isin(np.arange(b["n"]),b["jo"])
        D,C,J=col(a&out),col(a&~out),col(jm); tot=np.asarray(W.sum(axis=0)).ravel(); print(f"   the family's inhibiting synapses: onto the outputs fed by JO {D.sum():.0f}, the other neurons fed by JO {C.sum():.0f}, JO's axons {J.sum():.0f}, everything {tot.sum():.0f}"); o=np.argsort(-t)
        for i in o: print(f"      {b['fly'][F[i]]:9s} {b['side'][F[i]]:6s} touch {t[i]:4.0f}: outputs {D[i]:5.0f}, other JO-fed {C[i]:5.0f}, JO axons {J[i]:5.0f}, all {tot[i]:6.0f}")

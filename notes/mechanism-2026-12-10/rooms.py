"""The threshold factor. While a neuron is silent its potential is a fixed linear reading of what the others send (the project's Lemma 0 and
Theorem 1). So under a running stimulus R (here touch on the antenna, nothing else) a silent output j stands, on average, at

    room_j / T  =  rho_j  =  1 - (sum over i of c_ji a_i) / T ,        a_i = rate_i x (the kernel's area in peaks, 317.5 steps)

and any added pattern y of sensory spikes brings it to threshold only if its reading c_j . y reaches rho_j T where at rest it needs T:
ONE factor for EVERY pattern. rho > 1: the pattern has to be that much louder. The sum splits exactly among the neurons that send.

Outputs are sorted by what feeds them directly: 'antenna' (half of their exciting sensory synapses or more from Johnston's organ, and enough
of them to lift it at 150 a second) and 'other' (enough sensory synapses from the rest of the head, less than half from JO)."""
import sys, json, numpy as np, brains
from fast import Fast, chance
from tln.spiking import build_spiking
WEIGHT={"F":1.0,"B":1.0,"M":0.293}; AREA=317.4803697106754e-4        # peaks for one spike a second
STEPS=10000


def load(X):
    b=brains.load(X); f=WEIGHT[X]; b["factor"]=f; b["T"]=161.6277169204011/f; return b


def engine(b):
    n=build_spiking(b["n"],b["pre"],b["post"],b["syn"]); return Fast(n,n.synapses*n.parameters.weight*b["factor"])


def groups(b):
    out=b["outputs"]; S=np.flatnonzero(b["role"]=="sensory"); p=b["w"][out].maximum(0).tocsc(); jo=np.asarray(p[:,b["jo"]].sum(axis=1)).ravel(); al=np.asarray(p[:,S].sum(axis=1)).ravel()
    bm=np.asarray(p[:,np.union1d(b["touch"],b["bristles"])].sum(axis=1)).ravel(); return out,(jo*4.897>b["T"])&(jo>=.5*al),(al*4.897>b["T"])&(jo<.5*al),bm


def rates(b,E,hz,seeds=range(6),sil=None):
    c=[]
    for s in seeds: c.append(E.run(STEPS,chance(b["touch"],STEPS,hz,np.random.default_rng([900,s])),silenced=sil))
    return np.mean(c,0)                                             # spikes a second (one-second runs)


def factor(b,r,rows): return 1-np.asarray(b["w"][rows]@(r*AREA)).ravel()/b["T"]


if __name__=="__main__":
    for X in sys.argv[1:]:
        b=load(X); E=engine(b); out,ant,oth,_=groups(b); fam=np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0); lin=(b["lineage"]=="WEDa1")&(b["sign"]<0); inh=b["sign"]<0
        print(f"{X}: outputs fed by the antenna {ant.sum()}, by other senses of the head {oth.sum()}")
        for hz in (50,100,150):
            r=rates(b,E,hz); silent=r[out]<0.5; rho=factor(b,r,out)
            for tag,g in (("antenna",ant),("other",oth)):
                m=g&silent; v=rho[m]; i_all=-np.asarray(b["w"][out[m]][:,inh]@(r[inh]*AREA)).ravel(); i_f=-np.asarray(b["w"][out[m]][:,fam]@(r[fam]*AREA)).ravel(); i_l=-np.asarray(b["w"][out[m]][:,lin]@(r[lin]*AREA)).ravel()
                print(f"   touch {hz:3d}/s, {tag:7s}: {m.sum()} of {g.sum()} stay silent; threshold factor quartiles {np.percentile(v,[25,50,75]).round(3)}, raised by a twentieth or more {(v>=1.05).sum()}, by a quarter {(v>=1.25).sum()}, lowered by a twentieth {(v<=.95).sum()}; inhibition arriving, in thresholds, mean {(i_all/b['T']).mean():.3f}, share of the family {i_f.sum()/i_all.sum():.2f}, of the lineage {i_l.sum()/i_all.sum():.2f}")

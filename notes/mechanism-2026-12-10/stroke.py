"""One stroke of the antenna, one pulse of sound. Everything before used touch that goes on and on, and patterns of chosen receptors.

Stroke     every touch bristle fires five spikes 5 ms apart; the first at its own moment within 10 ms (a leg passing over the antenna).
Pulse      receptors of the WHOLE sound class (JO-A, JO-B) or the whole wind class (JO-C, JO-E) fire three spikes 5 ms apart, the first within 2 ms.
           Its strength is how many of the class it recruits: one random order for each draw, 24 levels from 3% to all, each the last times 1.165.
Read       for every output at once: the least number of receptors that fires it within 40 ms of the pulse's start, in half of the draws or more.
           Factor = that number after the stroke over the number without it. Nothing that the pulse wakes is switched off.
Lag        from the start of the stroke to the start of the pulse.
Arms       all; two: the two cells of CB1231 with most bristle synapses silenced (two_cells.py's rule, wiring only); others2: the two other inhibitors that bring
           most inhibition to the outputs during the stroke, with hindsight; rand0, rand1, ...: two inhibitors that the stroke fires, by lot.
Forecast   from the stroke ALONE: V_j(t) by the project's reading of a silent neuron (kernel times spikes), against the time course of a pulse s(t) with peak 1:
           factor = min over t of (1 - V_j(t)/T) / s(t).

usage: python stroke.py F|M|B [processes] [drive]      drive: touch (default) or a control: 'other:<k>' = as many other sensory neurons of the head (no bristle, not the organ) drawn by
lot; 'label:<name>' = as many of one labelled class; 'touch:<spikes>:<fraction>' = a weaker or longer stroke. Controls run the arm 'all' only. family: the whole of CB1231.
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import rooms as R, brains, mech_common as M
from percept import fed
X=sys.argv[1]; NP=int(sys.argv[2]) if len(sys.argv)>2 else 8; DR=sys.argv[3] if len(sys.argv)>3 else "touch"
b=R.load(X); w=b["w"]; n=b["n"]; T=b["T"]; E=None; T0=300; LAGS=(0,10,20,30,50,80,150); LEV=0.03*1.165**np.arange(24); LEV=np.minimum(LEV,1.0); SEEDS=range(10); WIN=400
raw=b["raw"].astype(str); jo=b["jo"]; has=lambda *p: jo[np.any([np.char.startswith(raw[jo],q) for q in p],axis=0)]; CLASS={"sound":has("JO-A","JO-B"),"wind":has("JO-C","JO-E")}
FAM=np.flatnonzero(np.char.startswith(b["fly"].astype(str),"CB1231")&(b["sign"]<0)); SENS=np.isin(np.arange(n),b["sensory"]); TWO=FAM[np.argsort(-np.asarray(w[FAM][:,b["touch"]].sum(axis=1)).ravel(),kind="stable")[:2]]
SP=5
if DR=="touch": D=b["touch"]
elif DR.startswith("touch:"): SP,fr=int(DR.split(":")[1]),float(DR.split(":")[2]); D=np.random.default_rng(94).permutation(b["touch"])[:max(1,int(round(fr*len(b["touch"]))))]
elif DR.startswith("label:"): q=np.flatnonzero((b["role"]=="sensory")&(raw==DR.split(":")[1])); D=np.random.default_rng(92).choice(q,min(len(q),len(b["touch"])),replace=False)
else: k=int(DR.split(":")[1]); pool=np.flatnonzero((b["role"]=="sensory")&~np.isin(np.arange(n),jo)&~np.char.startswith(raw,"BM")); D=np.random.default_rng([91,k]).choice(pool,len(b["touch"]),replace=False)
a_,_=fed(b); OUT=b["outputs"][a_[b["outputs"]]]
def eng():
    global E
    if E is None: E=R.engine(b)
    return E
def stroke(s): g=np.random.default_rng([900,s]); t=T0+g.integers(0,100,len(D)); return np.concatenate([np.stack([t+50*k,D],1) for k in range(SP)])
def pulse(c,q,lag,s): g=np.random.default_rng([901,s,0 if c=="sound" else 1]); m=CLASS[c]; o=g.permutation(len(m)); t=T0+10*lag+g.integers(0,20,len(m)); z=o[:max(1,int(round(LEV[q]*len(m))))]; return np.concatenate([np.stack([t[z]+50*k,m[z]],1) for k in range(3)])
def job(a):
    c,q,lag,s,on,sil=a; k=pulse(c,q,lag if on else 0,s); k=np.concatenate([k,stroke(s)]) if on else k; st=T0+(10*lag if on else 0); _,sp=eng().run(st+WIN+20,k,silenced=sil,record=True); z=sp[(sp[:,0]>=st)&(sp[:,0]<st+WIN),1]; return np.isin(OUT,z)
def alone(a): s,sil=a; _,sp=eng().run(T0+2600,stroke(s),silenced=sil,record=True); return sp
def K():
    t=np.arange(0,2000)*0.1; k=np.exp(-t/20.0)-np.exp(-t/5.0); return k/k.max()
def forecast(P,sil):
    """V_j(t)/T from the stroke alone, mean over draws, then the factor for a pulse at each lag"""
    k=K(); d=18; L=T0+2600; V=np.zeros((len(OUT),L)); c=w[OUT]
    for sp in P:
        u=sp if sil is None else sp[~np.isin(sp[:,1],sil)]; who,ix=np.unique(u[:,1],return_inverse=True); tr=np.zeros((len(who),L)); np.add.at(tr,(ix,u[:,0]),1.0); V+=np.asarray(c[:,who]@tr)
    F=np.fft.rfft(V/len(P),2*L); H=np.fft.rfft(np.concatenate([np.zeros(d),k])[:2*L],2*L); V=np.fft.irfft(F*H,2*L)[:,:L]/T; s=np.zeros(600)
    for q in range(3):
        for j in range(20): s[d+50*q+j:]+=k[:600-d-50*q-j]
    s/=s.max(); ok=s>0.2; out={}
    for lag in LAGS: g=V[:,T0+10*lag:T0+10*lag+600]; out[lag]=np.min((1-g[:,ok])/s[ok],axis=1)
    return out,V
def least(A): m=A.mean(0)>=.5; return np.where(m.any(0),LEV[m.argmax(0)],np.inf)      # A: draws x levels x outputs
if __name__=="__main__":
    t0=time.time(); N=(2,0)
    with Pool(NP) as p:
        P=p.map(alone,[(s,None) for s in range(20)]); fires=np.mean([np.isin(OUT,sp[:,1]) for sp in P],0); cnt=np.mean([np.bincount(sp[:,1],minlength=n) for sp in P],0); inh=np.flatnonzero((b["sign"]<0)&~SENS&(cnt>=.5)); br=-np.asarray(w[OUT][:,inh].sum(axis=0)).ravel()*cnt[inh]; oth=inh[~np.isin(inh,np.flatnonzero(b["lineage"]=="WEDa1"))]; oth=oth[np.argsort(-br[~np.isin(inh,np.flatnonzero(b["lineage"]=="WEDa1"))],kind="stable")]
        ARMS={"all":None,"two":TWO,"others2":oth[:2],"family":FAM,"others":oth[:len(FAM)]} if DR=="touch" else {"all":None}; g=np.random.default_rng(93); pool=inh[~np.isin(inh,FAM)]
        for k in range(4 if DR=="touch" else 0): ARMS[f"rand{k}"]=g.choice(pool,2,replace=False) if len(pool)>=2 else None
        res={}
        for arm,sil in ARMS.items():
            J=[(c,q,lag,s,on,sil) for c in CLASS for on,lags in ((0,(0,)),(1,LAGS)) for lag in lags for s in SEEDS for q in range(len(LEV))]; Z=np.array(p.map(job,J,chunksize=24)); i=0
            for c in CLASS:
                for on,lags in ((0,(0,)),(1,LAGS)):
                    for lag in lags: A=Z[i:i+len(SEEDS)*len(LEV)].reshape(len(SEEDS),len(LEV),len(OUT)); i+=len(SEEDS)*len(LEV); res[f"{arm}|{c}|{'off' if not on else lag}"]=least(A).tolist()
            f,V=forecast(P if sil is None else p.map(alone,[(s,sil) for s in range(20)]),sil); res[f"forecast|{arm}"]={str(k):v.tolist() for k,v in f.items()}
    json.dump(dict(X=X,drive=DR,outputs=[brains.name(b,i) for i in OUT],fires=fires.tolist(),lit=float((cnt>0).sum()),two=[brains.name(b,i) for i in TWO],two_spikes=cnt[TWO].tolist(),others2=[brains.name(b,i) for i in oth[:2]],lags=LAGS,res=res),open(M.OUT/f"stroke-{X}-{DR.replace(':','')}.json","w"))
    print(f"{X} [{DR}] {time.time()-t0:.0f} s: the stroke fires {cnt[~SENS].astype(bool).sum()} neurons in the mean draw set, {int((fires>=.5).sum())} of {len(OUT)} outputs; the two cells give {cnt[TWO].round(1)} spikes; strongest others {[brains.name(b,i) for i in oth[:2]]}",flush=True)

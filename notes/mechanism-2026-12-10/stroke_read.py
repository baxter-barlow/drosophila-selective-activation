"""Reads stroke.py's results. One value for an output: the mean over the two classes (sound, wind) that can fire it of the log of its factor."""
import json, sys, warnings, numpy as np, mech_common as M
warnings.filterwarnings("ignore")
from scipy import stats
NAMED=("DNg29","DNg24","DNp01","DNpe017","DNg106","DNp73","DNp12")       # the seven that TH6 could measure in the male
def get(X,dr="touch"): return json.load(open(M.OUT/f"stroke-{X}-{dr}.json"))
def factors(d,arm,lag,room=0.5):
    """class -> array of log factors (nan where the pulse cannot fire the output without the stroke, or only with more than `room` of the class)"""
    o={}
    for c in ("sound","wind"):
        off,on=(np.array([np.inf if v is None else v for v in d["res"][f"{arm}|{c}|{k}"]],float) for k in ("off",lag)); f=np.log(np.where(np.isfinite(on),on,1.165)/off); f[~np.isfinite(off)|(off>room)]=np.nan; o[c]=f
    return o
def one(d,arm,lag): f=factors(d,arm,lag); a=np.array([f["sound"],f["wind"]]); k=np.isfinite(a); return np.where(k.any(0),np.nansum(np.where(k,a,0),0)/np.maximum(k.sum(0),1),np.nan)
def peak(d,arm="all",lags=(10,20,30)): return np.nanmean([one(d,arm,l) for l in lags],0)
def show(X,dr="touch",lags=(10,20,30)):
    d=get(X,dr); nm=np.array([x.rsplit("_",1)[0] for x in d["outputs"]]); ok=np.isfinite(peak(d)); print(f"{X} [{dr}]: {ok.sum()} of {len(ok)} outputs that a pulse on half of a class or less can fire; the stroke by itself fires {sum(v>=.5 for v in d['fires'])}; the two cells {d['two']} give {np.round(d['two_spikes'],1).tolist()} spikes a stroke")
    print("   lag, ms        harder by a tenth  easier   summed log factor up, down   median factor   rank corr. with the forecast")
    for l in d["lags"]:
        m=one(d,"all",l); f=np.log(np.maximum(np.array(d["res"]["forecast|all"][str(l)]),.05)); k=np.isfinite(m); print(f"   {l:5d} {int((m[k]>=np.log(1.1)).sum()):18d} {int((m[k]<=-np.log(1.1)).sum()):9d} {m[k][m[k]>0].sum():16.1f} {-m[k][m[k]<0].sum():7.1f} {np.exp(np.median(m[k])):18.2f} {stats.spearmanr(m[k],f[k])[0]:15.2f}")
    p=peak(d,"all",lags); up=ok&(p>=np.log(1.1)); print(f"   at lags {lags}: by type {[(t,round(float(np.exp(np.mean(p[ok&(nm==t)]))),2)) for t in NAMED if (ok&(nm==t)).any()]}")
    for arm in [a for a in ("two","others2","family","others","rand0","rand1","rand2","rand3") if f"{a}|sound|off" in d["res"]]:
        q=peak(d,arm,lags); k=up&np.isfinite(q); print(f"   silencing {arm:8s}: takes {1-q[k].sum()/p[k].sum():5.2f} of the rise over the {k.sum()} outputs made harder; median {np.exp(np.median(p[k])):.2f} -> {np.exp(np.median(q[k])):.2f}")
if __name__=="__main__": [show(*a.split(":",1)) if ":" in a else show(a) for a in sys.argv[1:]]

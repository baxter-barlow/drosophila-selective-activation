"""The marks ST1 to ST4 of marks-st1.md for one brain, from what stroke.py stored: the touch run with its arms, and the same stroke on every other labelled sense."""
import glob, json, sys, numpy as np, stroke_read as S, mech_common as M
X=sys.argv[1]; LAGS=(10,20,30); d=S.get(X); nm=np.array([x.rsplit("_",1)[0] for x in d["outputs"]]); p=S.peak(d); ok=np.isfinite(p)
def named(p,ok,nm): t={x:float(np.mean(p[ok&(nm==x)])) for x in S.NAMED if (ok&(nm==x)).any()}; return (float(np.exp(np.mean(list(t.values())))) if t else np.nan),t
v=lambda x,a,c: "pass" if x>=a else "caution" if x>=c else "FAIL"; out={}
med=float(np.exp(np.median(p[ok]))) if ok.any() else np.nan; g,t=named(p,ok,nm); few=ok.sum()<8; few2=len(t)<4
out["ST1"]=(med,"not readable" if few else v(med,1.25,1.1)); out["ST2"]=(g,"not readable" if few2 else v(g,1.5,1.2))
print(f"{X}: {int(ok.sum())} outputs that a pulse on half of a class or less can fire; the two cells {d['two']} give {np.round(d['two_spikes'],1).tolist()} spikes a stroke"); print(f"   ST1 the middle output needs {med:.2f} times the receptors: {out['ST1'][1]}  (harder by a tenth {int((p[ok]>=np.log(1.1)).sum())}, easier {int((p[ok]<=-np.log(1.1)).sum())})"); print(f"   ST2 the named types, {g:.2f} times: {out['ST2'][1]}  {({k:round(float(np.exp(x)),2) for k,x in t.items()})}")
C=[]
for f in glob.glob(str(M.OUT/f"stroke-{X}-label*.json")):
    k=f.split(f"stroke-{X}-label")[1][:-5]; e=S.get(X,"label"+k); q=S.peak(e); o=np.isfinite(q); C.append((named(q,o,nm)[0],float(np.exp(np.median(q[o]))),k,e["lit"]))
C.sort(reverse=True); other=[c for c in C if not c[2].startswith("BM")]; above=[c for c in other if c[0]>=g]; out["ST3"]=(len(above)+1,"not readable" if len(other)<5 else "pass" if not above else "caution" if len(above)==1 else "FAIL"); print(f"   ST3 rank of touch among {len(other)} other senses that are not bristles, by the named types: {len(above)+1}: {out['ST3'][1]}  (the next {[(c[2],round(c[0],2)) for c in other[:3]]}; other bristles {[(c[2],round(c[0],2)) for c in C if c[2].startswith('BM')][:4]})")
up=ok&(p>=np.log(1.1)); take={}
for a in ("two","others2","rand0","rand1","rand2","rand3","family","others"):
    q=S.peak(d,a); k=up&np.isfinite(q); take[a]=float(1-q[k].sum()/p[k].sum()) if k.any() else np.nan
w=take["two"]; r=max(take[f"rand{i}"] for i in range(4)); out["ST4"]=(w,"not readable" if up.sum()<5 else "pass" if w>=.15 and w>=3*take["others2"] and r<=w/3 else "caution" if w>=.07 and w>take["others2"] else "FAIL"); print(f"   ST4 silencing the two cells takes {w:.2f} of the rise over {int(up.sum())} outputs; the two strongest others {take['others2']:.2f}, random pairs at most {r:.2f}: {out['ST4'][1]}  (the whole family {take['family']:.2f}, as many strongest others {take['others']:.2f})")
m=[S.one(d,"all",l) for l in d["lags"]]; print("   not marked: the middle output at each lag",{l:round(float(np.exp(np.nanmedian(x))),2) for l,x in zip(d["lags"],m)}); V=[out[k][1] for k in ("ST1","ST2","ST3")]; out["stroke"]="STANDS" if V==["pass"]*3 else "FALLS" if out["ST2"][1]=="FAIL" else "PARTLY"; out["cells"]={"pass":"STANDS","caution":"PARTLY","FAIL":"FALLS"}.get(out["ST4"][1],"NOT READABLE"); print(f"{X}: by the rule 'one stroke raises the bar' {out['stroke']}; 'the two cells carry part of it' {out['cells']}"); json.dump(out,open(M.OUT/f"stroke-marks-{X}.json","w"))

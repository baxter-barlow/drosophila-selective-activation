"""Does the touch-and-hearing mechanism of 2026-12-10 survive the calibration that this search found to be right? Yesterday's own test (../mechanism-2026-12-10/stroke.py and stroke_marks.py, untouched) on the same brains at the new weights, with the signs by vote.
Not a blind test and no new mark: the old lines are printed again for the new numbers. Results go to OUT/recheck/, the old ones are not touched.
usage: python recheck_stroke.py F|M|B brain-name processes      for example: M Mv@0.527 4"""
import sys, runpy, inputs as I
X,Y,NP=sys.argv[1:4]; D=I.OUT/"recheck"; D.mkdir(exist_ok=True); b=I.load(Y); b["X"]=X; ENG=I.R.engine(b); [b.pop(k,None) for k in ("pre","post","syn")]; I.R.load=lambda x: b; I.R.engine=lambda q: ENG; I.M.OUT=D; OLD=I.OLD
print(f"{X} as {Y}: factor {b['factor']}, threshold {b['T']:.0f} synapses, signs turned by the vote {b.get('flipped',0)}",flush=True)
for s,a in (("stroke.py",[X,NP]),("stroke_marks.py",[X])): sys.argv=[str(OLD/s)]+a; runpy.run_path(str(OLD/s),run_name="__main__")

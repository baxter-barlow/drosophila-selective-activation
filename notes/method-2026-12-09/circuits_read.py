"""The six predictions of circuits.md read from the comparison's stored results (counts only; nothing is run).

usage: python -I circuits_read.py circuits-pairs.json circuits-check.json
"""
import json
import sys

import numpy as np

listing = json.load(open(sys.argv[1]))
res = json.load(open(sys.argv[2]))
group = {p["row"]: p["group"] for p in listing["pairs"]}
pairs = res["pairs"]
for r in pairs:
    r["group"] = group[r["row"]]


def fires(r, arm):
    return r["target"] in r[arm]["types_whole"]


def company(r, arm):
    return [k for k in r[arm]["types_whole"] if k != r["target"]]


def block(title, rows):
    live = [r for r in rows if r["scope"]]
    print(f"{title}: {len(rows)} pairs, in scope {len(live)}" + ("" if len(live) == len(rows) else "; out of scope: " + "; ".join(f"{r['driver']} -> {r['target']} ({r['why']})" for r in rows if not r["scope"])))
    if not live:
        return
    n = len(live)
    t_fire = [r for r in live if fires(r, "trains")]
    print(f"   CP1  with trains on the driver the target fires (every member, most draws): {len(t_fire)} of {n}")
    print(f"   CP2  one volley of the driver reaches threshold on every member (the sums): {sum(r['sums']['volley_reaches'] for r in live)} of {n}; "
          f"trains can reach it by the sums (34 synapses or more): {sum(r['sums']['trains_reach'] for r in live)} of {n}; in the run the volley fires the target: {sum(fires(r, 'volley') for r in live)} of {n}")
    print(f"   CP3  where the target fires with trains, another output type fires whole too: {sum(1 for r in t_fire if company(r, 'trains'))} of {len(t_fire)}; "
          f"alone by the sums of one volley: {sum(r['sums']['alone'] for r in live)} of {n}; in the volley's run the target fires and no other type fires whole: "
          f"{sum(1 for r in live if fires(r, 'volley') and not company(r, 'volley'))} of {n}")
    has = [r for r in live if r["address"]["exists"]]
    b_in = sum(r["beside"]["in_fewest"] for r in has)
    b_n = sum(r["beside"]["types"] for r in has)
    print(f"   CP4  targets with an address in whole cell types: {len(has)} of {n}; the driver is in the fewest address: {sum(r['address']['in_fewest'] for r in has)} of {len(has)}; "
          f"the ten strongest other partners are: {b_in} of {b_n}; an address that contains the driver exists: "
          f"{sum(1 for r in live if r['address']['one_with_driver'])} of {sum(1 for r in live if r['address']['one_with_driver'] is not None)} "
          f"(for the strongest other partners: {sum(r['beside']['one_with'] for r in live)} of {sum(r['beside']['types'] for r in live)})")
    print(f"        other output types firing whole with trains, per pair: {sorted(len(company(r, 'trains')) for r in live)}; by one volley (run): {sorted(len(company(r, 'volley')) for r in live)}")


for g, title in (("counted", "COUNTED (grades A and B, names by the rule as written)"), ("wider", "WIDER (two more pairs if a subtype suffix with an underscore is accepted)"),
                 ("beside", "BESIDE (grades N, C or not gradable)"), ("negative", "NEGATIVE OR INHIBITORY IN THE FLY")):
    block(title, [r for r in pairs if r["group"] == g])

print()
for label, groups in (("as written", ("counted", "beside")), ("with the wider set", ("counted", "wider", "beside"))):
    live = [r for r in pairs if r["scope"] and r["group"] in groups]
    by = {}
    for r in live:
        by.setdefault(r["driver"], []).append(r)
    multi = {d: rs for d, rs in by.items() if len(rs) >= 2}
    total = sum(len(rs) for rs in multi.values())
    hit = sum(fires(r, "trains") for rs in multi.values() for r in rs)
    print(f"CP5 ({label})  drivers with two or more listed targets in scope: {len(multi)} ({', '.join(f'{d}: {len(rs)}' for d, rs in multi.items())}); "
          f"of their {total} pairs the target fires whole with trains on the driver in {hit}")
    for d, rs in multi.items():
        got = [r["target"] for r in rs if fires(r, "trains")]
        listed = [r["target"] for r in rs]
        extra = sorted(set(rs[0]["trains"]["types_whole"]) - set(listed))
        print(f"      {d}: listed {listed}; fire whole with trains {got}; other output types that fire whole: {len(extra)}")

print()
rec = [r for r in res["recruiters"] if r["scope"]]
yes = [r for r in rec if r["reported"].startswith("recruits")]
no = [r for r in rec if r["reported"].startswith("not needed")]
others = lambda r, arm, key: len([k for k in r[arm][key] if k != r["type"]])
print(f"CP6  reported to recruit: {len(yes)}; with trains on the type another output type has a member firing in {sum(1 for r in yes if others(r, 'trains', 'types_any') > 0)}; "
      f"other types with a member firing, per type: {[others(r, 'trains', 'types_any') for r in yes]} (median {np.median([others(r, 'trains', 'types_any') for r in yes]):g})")
print(f"     reported not to need others: {len(no)}; other types with a member firing: {[others(r, 'trains', 'types_any') for r in no]} "
      f"(median {np.median([others(r, 'trains', 'types_any') for r in no]):g})")
print(f"     by one volley: recruiters {[others(r, 'volley', 'types_any') for r in yes]}, the others {[others(r, 'volley', 'types_any') for r in no]}")
for r in rec:
    print(f"      {r['row']} {r['type']} ({r['members']} members; {r['reported']}): trains, other types firing whole {others(r, 'trains', 'types_whole')}, with a member firing {others(r, 'trains', 'types_any')}; "
          f"volley {others(r, 'volley', 'types_whole')}, {others(r, 'volley', 'types_any')}")

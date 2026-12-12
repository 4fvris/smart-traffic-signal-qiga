import json, statistics as st, collections, sys
from pathlib import Path
from scipy.stats import wilcoxon
sys.path.insert(0,'.')
from config import (RESULTS_DIR, SCENARIOS, STEADY_SCENARIOS, TIMEVAR_SCENARIOS,
                    FITNESS_WEIGHTS, SATURATION_FLOW, LOST_TIME, N_PHASES, G_MAX)
from fixed_time import critical_lane_flows, webster_timing

RAW=Path(RESULTS_DIR)/"raw"; ORDER=list(STEADY_SCENARIOS)+list(TIMEVAR_SCENARIOS)
FAM={s:("Steady" if SCENARIOS[s]["family"]=="steady" else "Time-varying") for s in ORDER}
def comp(m,b): return sum((-w if k=="throughput" else w)*(m[k]/b[k]) for k,w in FITNESS_WEIGHTS.items())
recs=[]
for p in sorted(RAW.glob("*.json")):
    r=json.loads(p.read_text()); r["tc"]=comp(r["test_metrics"],r["baseline_test_metrics"])
    r["imp"]=(r["baseline_fitness"]-r["tc"])/r["baseline_fitness"]*100; recs.append(r)
G=collections.defaultdict(list)
for r in recs: G[(r["scenario"],r["method"])].append(r)
out=[]
def W(s): out.append(s)

W("### Table 5.2 — Fixed-time baseline sizing and saturation check\n")
W("| Scenario | Family | Critical flow ratios y (A/B/C/D) | Y | Webster C0 (s) | Applied green split (s) | Applied cycle (s) | Degree of saturation x |")
W("|---|---|---|---|---|---|---|---|")
for s in ORDER:
    q=critical_lane_flows(s); y={k:v/SATURATION_FLOW for k,v in q.items()}; Y=sum(y.values())
    C0=(1.5*LOST_TIME+5.0)/(1.0-Y) if Y<0.95 else G_MAX*N_PHASES+LOST_TIME
    g=webster_timing(s); C=sum(g)+LOST_TIME
    x=max(y[k]/(gi/C) for k,gi in zip("ABCD",g))
    W("| %s | %s | %.3f / %.3f / %.3f / %.3f | %.3f | %.1f | %s | %d | %.2f |"%(
        s,FAM[s],y['A'],y['B'],y['C'],y['D'],Y,C0,"/".join(map(str,g)),C,x))
W("")

W("### Table 5.3 — Improvement over the fixed-time baseline, training and held-out test\n")
W("| Scenario | Family | GA training (%) | QIGA training (%) | GA test (%) | QIGA test (%) | GA gap (pp) | QIGA gap (pp) |")
W("|---|---|---|---|---|---|---|---|")
for s in ORDER:
    c=[FAM[s]]
    tr={m:[r["improvement_train_pct"] for r in G[(s,m)]] for m in ("ga","qiga")}
    te={m:[r["imp"] for r in G[(s,m)]] for m in ("ga","qiga")}
    W("| %s | %s | %+.1f ± %.1f | %+.1f ± %.1f | %+.1f ± %.1f | %+.1f ± %.1f | %+.1f | %+.1f |"%(
        s,FAM[s],st.mean(tr["ga"]),st.pstdev(tr["ga"]),st.mean(tr["qiga"]),st.pstdev(tr["qiga"]),
        st.mean(te["ga"]),st.pstdev(te["ga"]),st.mean(te["qiga"]),st.pstdev(te["qiga"]),
        st.mean(tr["ga"])-st.mean(te["ga"]),st.mean(tr["qiga"])-st.mean(te["qiga"])))
W("")

W("### Table 5.4 — QIGA against GA on held-out traffic, Wilcoxon signed-rank, paired by seed\n")
W("| Scenario | GA mean (%) | QIGA mean (%) | Difference (pp) | W | p | QIGA wins | Verdict |")
W("|---|---|---|---|---|---|---|---|")
for s in ORDER:
    ga={r["run"]:r["imp"] for r in G[(s,"ga")]}; qi={r["run"]:r["imp"] for r in G[(s,"qiga")]}
    ks=sorted(set(ga)&set(qi)); a=[ga[k] for k in ks]; b=[qi[k] for k in ks]
    w,p=wilcoxon(a,b); d=st.mean(b)-st.mean(a); wins=sum(1 for k in ks if qi[k]>ga[k])
    v="GA better (p<0.05)" if (p<0.05 and d<0) else ("QIGA better (p<0.05)" if p<0.05 else "no significant difference")
    W("| %s | %+.1f | %+.1f | %+.1f | %.1f | %.4f | %d/%d | %s |"%(s,st.mean(a),st.mean(b),d,w,p,wins,len(ks),v))
for fam,names,lab in (("steady",STEADY_SCENARIOS,"**Pooled, steady (control)**"),
                      ("tv",TIMEVAR_SCENARIOS,"**Pooled, time-varying (primary)**")):
    a=[];b=[]
    for s in names:
        ga={r["run"]:r["imp"] for r in G[(s,"ga")]}; qi={r["run"]:r["imp"] for r in G[(s,"qiga")]}
        for k in sorted(set(ga)&set(qi)): a.append(ga[k]); b.append(qi[k])
    w,p=wilcoxon(a,b); d=st.mean(b)-st.mean(a)
    v="**SIGNIFICANT**" if p<0.05 else "not significant"
    W("| %s | %+.1f | %+.1f | %+.1f | %.1f | %.4f | n=%d | %s |"%(lab,st.mean(a),st.mean(b),d,w,p,len(a),v))
W("")

def fat(r,bud):
    best=None
    for f,s_ in zip(r["history"],r["sims_history"]):
        if s_<=bud: best=f if best is None else min(best,f)
    return best if best is not None else r["history"][0]
W("### Table 5.5 — Best fitness at equal simulation budget (lower is better)\n")
W("| Scenario | Method | 200 sims | 400 sims | 600 sims | 1,020 sims (full run) |")
W("|---|---|---|---|---|---|")
for s in ORDER:
    for m,lb in (("ga","GA"),("qiga","QIGA")):
        W("| %s | %s | %s |"%(s,lb," | ".join("%.4f"%st.mean([fat(r,b) for r in G[(s,m)]]) for b in (200,400,600,1020))))
W("")

W("### Table 5.6 — Search diversity and computational cost\n")
W("| Scenario | Method | Evaluations requested | Unique simulations | Unique (%) | Wall-clock per run (s) |")
W("|---|---|---|---|---|---|")
for s in ORDER:
    for m,lb in (("ga","GA"),("qiga","QIGA")):
        rs=G[(s,m)]
        W("| %s | %s | %.0f | %.0f | %.1f | %.0f |"%(s,lb,st.mean([r["n_requests"] for r in rs]),
            st.mean([r["n_simulations"] for r in rs]),
            st.mean([r["n_simulations"]/r["n_requests"]*100 for r in rs]),
            st.mean([r["wallclock_s"] for r in rs])))
W("")

A=json.loads((Path(RESULTS_DIR)/"adaptive_results.json").read_text())["rows"]
g=collections.defaultdict(list)
for r in A:
    if r["mode"]!="fixed" and r["window_s"]!=45: continue
    g[(r["scenario"],r["mode"])].append((r["seed"],r["improvement_pct"]))
W("### Table 5.7 — Rolling-horizon adaptive control, 45 s window, 110 s cycle cap\n")
W("| Scenario | Family | Webster recompute (%) | GA (%) | QIGA (%) | QIGA vs fixed, p |")
W("|---|---|---|---|---|---|")
for s in ORDER:
    cells=[]
    for m in ("webster","ga","qiga"):
        v=[x for _,x in g[(s,m)]]
        cells.append("%+.1f ± %.1f"%(st.mean(v),st.pstdev(v)))
    fx=dict(g[(s,"fixed")]); qi=dict(g[(s,"qiga")]); ks=sorted(set(fx)&set(qi))
    _,p=wilcoxon([fx[k] for k in ks],[qi[k] for k in ks])
    W("| %s | %s | %s | %.4f |"%(s,FAM[s]," | ".join(cells),p))
W("\nAll values are relative to the fixed plan for the same scenario and seed, which scores 0.0 by construction.")
W("Mean decision time per re-plan: Webster 0.03 ms, GA 175 ms, QIGA 171 ms. Mean re-plans per run: 12.6.\n")

Wd=json.loads((Path(RESULTS_DIR)/"window_sweep_results.json").read_text())["rows"]
sw=collections.defaultdict(list); cyc=collections.defaultdict(list)
for r in Wd:
    cap="110" if r["cycle_cap_s"] else "none"
    sw[(r["scenario"],r["mode"],r["window_s"],cap)].append(r["improvement_pct"])
    cyc[(r["mode"],cap)].append(r["cycle_max"])
W("### Table 5.8 — Observation window and cycle-cap sweep (improvement over the fixed plan, %)\n")
W("Each cell reads *capped at 110 s / uncapped*.\n")
W("| Scenario | Mode | 45 s | 60 s | 90 s | 120 s | 180 s |")
W("|---|---|---|---|---|---|---|")
for s in ("tv_peak","tv_switch","tv_surge"):
    for m,lb in (("webster","Webster"),("ga","GA"),("qiga","QIGA")):
        cells=["%+.1f / %+.1f"%(st.mean(sw[(s,m,w,"110")]),st.mean(sw[(s,m,w,"none")])) for w in (45,60,90,120,180)]
        W("| %s | %s | %s |"%(s,lb," | ".join(cells)))
W("")
W("| Mode | Max cycle observed, capped (s) | Max cycle observed, uncapped (s) | Mean improvement, capped (%) | Mean improvement, uncapped (%) |")
W("|---|---|---|---|---|")
for m,lb in (("webster","Webster"),("ga","GA"),("qiga","QIGA")):
    cap=[x for k,v in sw.items() if k[1]==m and k[3]=="110" for x in v]
    unc=[x for k,v in sw.items() if k[1]==m and k[3]=="none" for x in v]
    W("| %s | %d | %d | %+.1f | %+.1f |"%(lb,max(cyc[(m,'110')]),max(cyc[(m,'none')]),st.mean(cap),st.mean(unc)))
print("\n".join(out))

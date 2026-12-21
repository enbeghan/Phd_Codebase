"""Queue metrics of the static and re-planned plans of the days in a schedules file.

    python day_metrics.py [week1_schedules.json] [week1_metrics.json]
"""
import json, numpy as np, sys
import scenario as sc, phase3_orchestrator as orch, phase3_queue as q, service_level as SL
from staff_roles import NP
SRC = sys.argv[1] if len(sys.argv) > 1 else 'week1_schedules.json'
DST = sys.argv[2] if len(sys.argv) > 2 else 'week1_metrics.json'
D = json.load(open(SRC))
scn = sc.default_scenario(); scn["n_eval_days"] = 28
vol, shk = orch.sample_factors(scn)
res = {}
for ds, d in D['days'].items():
    dd = int(ds)
    streams = orch.day_streams(scn, dd)
    shock_on = streams["shock"].random() < scn["shock_prob"]
    sh_hours = ()
    if shock_on:
        h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1)); sh_hours = tuple(range(h0, h0 + scn["shock_len"]))
    beta = float(shk[dd]) if shock_on else 1.0
    assert list(sh_hours) == d['surge_hours']
    lam = q.node_lambda(scn, scn["daily_volume"] * vol[dd], sh_hours, beta)
    # arrivals use their own stream, drawn after absences in paper2; replicate order
    A = q.draw_arrivals(lam, streams["arrival"])
    out = {}
    for pol, key in (("static", "cov_static"), ("redeploy", "cov_redeploy")):
        cov = np.array(d[key])
        sim = q.simulate(cov, A, rng=np.random.default_rng(int(scn["seed"]) * 1000 + dd), mu_scale=float(scn.get("mu_scale", 1.0)))
        sl = SL.achieved_service_level(lam, cov, scn["W_bar"], mu_scale=float(scn.get("mu_scale", 1.0)))
        out[pol] = dict(queue_hours=round(float(sim["total"]), 1), wait_min=round(60 * sl["mean_wait"], 2),
                        met_pct=round(sl["pct_patients_target_met"], 1), saturated=int(sl["n_station_hours_saturated"]),
                        qh_by_node=[round(float(x), 1) for x in sim["by_node"]])
    res[ds] = out
    print(ds, out["static"]["queue_hours"], out["redeploy"]["queue_hours"], out["static"]["met_pct"], out["redeploy"]["met_pct"], out["static"]["wait_min"], out["redeploy"]["wait_min"])
json.dump(res, open(DST, 'w'))

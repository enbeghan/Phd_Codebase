"""
extract_day_schedule.py -- the worker-by-hour schedules of selected base-case days.

Re-runs the Paper 2 base case set-up (same scenario, same random streams) and,
for each requested day, records:
  * the master-roster shift and base node of every worker on duty,
  * the committed (static) hourly station plan,
  * the realised whole-day and mid-shift absences and the surge window,
  * the re-planned (redeploy, anchored, Mmax default) hourly station plan,
and writes them to day_schedules.json for the thesis tables.

    python extract_day_schedule.py --days 0 3 20
"""
from __future__ import annotations
import argparse, json, time
import numpy as np

import roster as pr
import scenario as sc
import phase3_orchestrator as orch
from staff_roles import NP, POOL_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[0, 3, 20])
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--master-limit", type=float, default=90.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="day_schedules.json")
    a = ap.parse_args()

    scn = sc.default_scenario()
    scn["n_eval_days"] = max(28, max(a.days) + 1)
    mp = dict(max_blocks=2, c_slack=200, time_limit_s=a.master_limit)
    t0 = time.time()
    workers, month = orch.build_committed_roster(scn, mp=mp)
    print(f"master roster {month['status']} in {time.time()-t0:.0f}s; {len(workers)} workers", flush=True)
    pattern = month["pattern"]
    W = len(workers)
    vol, shk = orch.sample_factors(scn)
    wr = orch.ward_rounds_of(scn)
    mean_req = orch.c_req_for(scn, scn["daily_volume"])

    def rp_with(**ov):
        rp = pr.default_roster_params()
        rp["time_limit_s"] = a.limit
        rp["num_workers"] = a.threads
        rp.update(ov)
        return rp

    out = dict(nodes=list(POOL_NAMES), op_hours=list(pr.OP_HOURS),
               shift_hours={k: v for k, v in pr.SHIFT_HOURS.items()},
               ward_rounds=list(wr[0]) if wr else [], ward_round_load=int(wr[1]) if wr else 0,
               workers=[dict(id=w["id"], role=w["role"], elig=[int(n) for n in w["elig"]])
                        for w in workers],
               days={})
    for d in a.days:
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None) for w in range(W)}
        committed = pr.solve_day(mean_req, workers, rp=rp_with(), fix_shifts=day_shifts,
                                 ward_rounds=wr)
        streams = orch.day_streams(scn, d)
        shock_on = streams["shock"].random() < scn["shock_prob"]
        shock_hours = ()
        if shock_on:
            h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
            shock_hours = tuple(range(h0, h0 + scn["shock_len"]))
        beta = float(shk[d]) if shock_on else 1.0
        whole, mid_who, unavail = orch.realised_absences(scn, day_shifts, streams)
        creq = orch.c_req_for(scn, scn["daily_volume"] * vol[d])
        if shock_on:
            creq = orch.apply_shock(creq, scn, shock_hours[0], beta)
        cplan = committed["worker_nodes"]
        red = pr.solve_day(creq, workers, rp=rp_with(), fix_roster=committed["roster"],
                           unavail=unavail, ward_rounds=wr, anchor=cplan)
        cov_s = pr.static_plan_coverage(cplan, workers, unavail)
        sh_s = sum(max(0.0, float(creq[n, h]) - cov_s[n, h]) for n in range(NP) for h in pr.OP_HOURS)
        sh_r = sum(max(0.0, float(creq[n, h]) - red["assign_eff"][n, h])
                   for n in range(NP) for h in pr.OP_HOURS)
        rec = dict(
            vol_mult=float(vol[d]), surge=beta, surge_hours=list(shock_hours),
            shifts={str(w): s for w, s in day_shifts.items() if s is not None},
            base={str(w): [int(month["base_node"][w, d][0]), month["base_node"][w, d][1]]
                  for w in range(W) if (w, d) in month["base_node"]},
            committed={str(w): {str(h): int(n) for h, n in hrs.items()} for w, hrs in cplan.items()},
            redeploy={str(w): {str(h): int(n) for h, n in hrs.items()} for w, hrs in red["worker_nodes"].items()},
            moves=[[int(w), int(h)] for (w, h, _r) in red["moves"]],
            whole=sorted(int(w) for w in whole),
            mid=sorted(int(w) for w in mid_who),
            unavail=sorted([int(w), int(h)] for (w, h) in unavail),
            creq_mean=np.asarray(mean_req).round(2).tolist(),
            creq_real=np.asarray(creq).round(2).tolist(),
            cov_static=np.asarray(cov_s).round(2).tolist(),
            cov_redeploy=np.asarray(red["assign_eff"]).round(2).tolist(),
            shortfall_static=round(sh_s, 2), shortfall_redeploy=round(sh_r, 2),
            committed_status=committed["status"], redeploy_status=red["status"],
            wr_short_redeploy=red.get("ward_round_shortfall"),
        )
        out["days"][str(d)] = rec
        print(f"day {d}: vol x{vol[d]:.2f} surge {beta:.2f} hours {shock_hours} | whole {len(whole)} "
              f"mid {len(mid_who)} | shortfall static {sh_s:.1f} redeploy {sh_r:.1f} | "
              f"moves {len(red['moves'])}", flush=True)
        json.dump(out, open(a.out, "w"))
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
